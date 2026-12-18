# File: src/vla_arm_nodes/vla_arm_nodes/vla_inference_node.py
"""Autonomous 25 Hz ROS 2 deployment node with watchdogs, video recording & 'r' homing."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import datetime
import json
import math
import os
from pathlib import Path
import queue
import shutil
import threading
import time
from typing import Any, Callable, Generic, Optional, TypeVar
from urllib.parse import urlsplit, urlunsplit

import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from std_msgs.msg import Int32MultiArray

from vla_arm_nodes.adapters import KeyboardTeleopAdapter, OpenCVCameraAdapter
from vla_arm_nodes.arm_controller import ArmController
from vla_arm_nodes.config_schema import RobotConfig, load_config
from vla_arm_nodes.policy_runner import ACTPolicyRunner, InferenceResult
from vla_arm_nodes.ports import CameraPort, TeleopPort

T = TypeVar("T")

_VIDEO_QUEUE_MAXSIZE = 128
_VIDEO_MAX_BUFFER_BYTES = 64 * 1024 * 1024
_VIDEO_MIN_FREE_DISK_BYTES = 50 * 1024 * 1024
_VIDEO_DISK_CHECK_INTERVAL_FRAMES = 250
_VIDEO_SHUTDOWN_DRAIN_S = 0.45
_VIDEO_MAX_CONSECUTIVE_ERRORS = 10
_VIDEO_DROP_LOG_INTERVAL_S = 5.0
_HOME_HOTKEY_DEBOUNCE_S = 0.35
_DEFAULT_HOME_SETTLE_S = 1.0


class _LatestSlot(Generic[T]):
    """Non-blocking latest-only single-element queue (maxsize=1) for inter-thread handoff."""

    def __init__(self) -> None:
        self._queue: queue.Queue[T] = queue.Queue(maxsize=1)
        self._lock = threading.Lock()
        self._event = threading.Event()

    def put_latest(self, item: T) -> None:
        """Overwrite any unconsumed item with the newest item without blocking."""
        with self._lock:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                pass
            self._queue.put_nowait(item)
            self._event.set()

    def get_latest(self, timeout: float = 0.05) -> Optional[T]:
        """Wait up to timeout for a fresh item and consume it atomically."""
        if not self._event.wait(timeout=timeout):
            return None
        with self._lock:
            try:
                item = self._queue.get_nowait()
            except queue.Empty:
                item = None
            finally:
                self._event.clear()
            return item

    def get_nowait(self) -> Optional[T]:
        """Consume the latest item immediately if present, else return None."""
        with self._lock:
            try:
                item = self._queue.get_nowait()
            except queue.Empty:
                item = None
            finally:
                self._event.clear()
            return item

    def wake(self) -> None:
        """Unblock any thread waiting on get_latest() during teardown."""
        self._event.set()


@dataclass(frozen=True, slots=True)
class _VideoFrameRecord:
    """Immutable frame + telemetry snapshot handed off to the async video writer."""

    frame: np.ndarray
    elapsed_s: float
    mode: str
    angles: tuple[int, ...]
    camera_age_ms: float
    infer_latency_ms: float
    action_idx: int
    chunk_len: int
    frame_index: int
    dropped_count: int
    is_stale_frame: bool
    settle_remaining_s: float
    wall_ts: float


def _redact_url_credentials(source: str) -> str:
    """Mask embedded username/password in stream URLs before saving metadata sidecars."""
    try:
        parsed = urlsplit(source)
        if (
            parsed.username is None
            and parsed.password is None
            and "@" not in parsed.netloc
        ):
            return source
        host = parsed.hostname or ""
        if ":" in host and not host.startswith("["):
            host = f"[{host}]"
        host_port = f"{host}:{parsed.port}" if parsed.port is not None else host
        return urlunsplit(
            (
                parsed.scheme,
                f"***@{host_port}",
                parsed.path,
                parsed.query,
                parsed.fragment,
            )
        )
    except ValueError:
        return source


def _resolve_video_dir(configured_dir: str) -> Path:
    """Resolve deployment video output directory (ROS param -> env var -> act_outputs)."""
    cleaned = configured_dir.strip()
    if cleaned:
        return Path(cleaned).expanduser().resolve()
    env_dir = os.environ.get("VLA_ARM_VIDEO_DIR", "").strip()
    if env_dir:
        return Path(env_dir).expanduser().resolve()
    return (Path.cwd() / "act_outputs" / "deploy_videos").resolve()


def _build_codec_candidates(preferred: str) -> list[tuple[str, str]]:
    """Build ordered (fourcc, file_extension) fallback chain safe for headless Docker."""
    default_chain: list[tuple[str, str]] = [
        ("mp4v", ".mp4"),
        ("avc1", ".mp4"),
        ("MJPG", ".avi"),
    ]
    pref = preferred.strip()
    if not pref or pref.lower() == "auto":
        return default_chain

    code = pref[:4]
    ext_map = {
        "mp4v": ".mp4",
        "avc1": ".mp4",
        "h264": ".mp4",
        "x264": ".mp4",
        "mjpg": ".avi",
        "xvid": ".avi",
    }
    ext = ext_map.get(code.lower(), ".mp4")
    candidates: list[tuple[str, str]] = [(code, ext)]
    for item in default_chain:
        if item[0].lower() != code.lower():
            candidates.append(item)
    return candidates


class _AsyncVideoRecorder:
    """Non-blocking bounded-memory background video writer with atomic staging promotion."""

    def __init__(
        self,
        *,
        enabled: bool,
        output_dir: Path,
        width: int,
        height: int,
        fps: float,
        overlay: bool,
        codec: str,
        open_timeout_ms: int,
        read_timeout_ms: int,
        logger: Any,
        metadata: dict[str, Any],
        hold_count_fn: Callable[[], int],
        home_count_fn: Callable[[], int],
    ) -> None:
        self._enabled: bool = bool(enabled)
        self._output_dir: Path = output_dir
        self._staging_dir: Path = output_dir / "_staging"
        self._width: int = max(2, int(width) & ~1)
        self._height: int = max(2, int(height) & ~1)
        self._fps: float = max(1.0, float(fps))
        self._overlay: bool = bool(overlay)
        self._codec_pref: str = codec
        self._open_timeout_ms: int = int(open_timeout_ms)
        self._read_timeout_ms: int = int(read_timeout_ms)
        self._logger = logger
        self._metadata: dict[str, Any] = dict(metadata)
        self._hold_count_fn = hold_count_fn
        self._home_count_fn = home_count_fn

        self._queue: queue.Queue[_VideoFrameRecord] = queue.Queue(
            maxsize=_VIDEO_QUEUE_MAXSIZE
        )
        self._stop_event = threading.Event()
        self._running: bool = False
        self._failed: bool = False
        self._thread: Optional[threading.Thread] = None

        self._pool_lock = threading.Lock()
        self._free_buffers: deque[np.ndarray] = deque()
        self._allocated_bytes: int = 0
        self._expected_pool_shape: tuple[int, ...] = ()
        self._expected_pool_dtype: Optional[np.dtype[Any]] = None

        self._enqueued_frames: int = 0
        self._dropped_frames: int = 0
        self._write_errors: int = 0
        self._consecutive_errors: int = 0
        self._last_drop_log_ts: float = 0.0
        self._first_enqueue_mono_ts: Optional[float] = None

        self._cv2: Any = None
        self._writer: Any = None
        self._active_codec: str = ""
        self._staging_path: Optional[Path] = None
        self._final_path: Optional[Path] = None
        self._sidecar_staging_path: Optional[Path] = None
        self._sidecar_final_path: Optional[Path] = None
        self._started_at_iso: str = ""
        self._frames_written: int = 0
        self._first_frame_wall_ts: float = 0.0
        self._last_frame_wall_ts: float = 0.0
        self._last_saved_path: Optional[Path] = None

    @property
    def is_accepting(self) -> bool:
        """Fast lock-free check used by the 25 Hz control loop."""
        return (
            self._enabled
            and self._running
            and not self._stop_event.is_set()
            and not self._failed
        )

    @property
    def video_path(self) -> Optional[Path]:
        """Target/finalized video path once writer opens, else None."""
        return (
            self._last_saved_path
            if self._last_saved_path is not None
            else self._final_path
        )

    def start(self) -> None:
        """Validate output directory and launch dedicated video writer daemon thread."""
        if not self._enabled or self._running:
            return
        try:
            self._output_dir.mkdir(parents=True, exist_ok=True)
            free_bytes = shutil.disk_usage(self._output_dir).free
            if free_bytes < _VIDEO_MIN_FREE_DISK_BYTES:
                self._failed = True
                self._logger.error(
                    f"Video recording disabled: insufficient disk space "
                    f"({free_bytes / (1024 * 1024):.1f} MB free at {self._output_dir})"
                )
                return
        except OSError as exc:
            self._failed = True
            self._logger.error(
                f"Video recording disabled: cannot prepare {self._output_dir}: {exc}"
            )
            return

        # Set FFmpeg timeouts before first cv2 import and disable OpenCV thread pool
        try:
            open_us = max(100_000, self._open_timeout_ms * 1000)
            read_us = max(100_000, self._read_timeout_ms * 1000)
            os.environ.setdefault(
                "OPENCV_FFMPEG_CAPTURE_OPTIONS",
                f"timeout;{open_us}|rw_timeout;{read_us}",
            )
            import cv2  # noqa: PLC0415

            cv2.setNumThreads(0)
            self._cv2 = cv2
        except Exception as exc:
            self._failed = True
            self._logger.error(f"Video recording disabled: OpenCV import failed: {exc}")
            return

        self._stop_event.clear()
        self._running = True
        self._thread = threading.Thread(
            target=self._worker_loop,
            name="vla_video_writer",
            daemon=True,
        )
        self._thread.start()
        self._logger.info(
            f"Video recording enabled | dir={self._output_dir} "
            f"| size={self._width}x{self._height} | fps={self._fps:.1f} "
            f"| codec={self._codec_pref} | overlay={self._overlay}"
        )

    def _log_drop_throttled(self, reason: str) -> None:
        wall_now = time.perf_counter()
        if wall_now - self._last_drop_log_ts >= _VIDEO_DROP_LOG_INTERVAL_S:
            self._last_drop_log_ts = wall_now
            self._logger.warn(
                f"Video writer dropped frame ({reason}); total_dropped={self._dropped_frames}"
            )

    def _acquire_buffer(
        self, shape: tuple[int, ...], dtype: np.dtype[Any]
    ) -> Optional[np.ndarray]:
        nbytes = int(np.prod(shape)) * int(dtype.itemsize)
        if nbytes <= 0 or nbytes > _VIDEO_MAX_BUFFER_BYTES:
            return None

        with self._pool_lock:
            self._expected_pool_shape = shape
            self._expected_pool_dtype = dtype
            while self._free_buffers:
                cand = self._free_buffers.pop()
                if cand.shape == shape and cand.dtype == dtype:
                    return cand
                self._allocated_bytes = max(0, self._allocated_bytes - cand.nbytes)
            if self._allocated_bytes + nbytes > _VIDEO_MAX_BUFFER_BYTES:
                return None
            buf = np.empty(shape, dtype=dtype)
            self._allocated_bytes += buf.nbytes
            return buf

    def _release_buffer(self, buf: np.ndarray) -> None:
        with self._pool_lock:
            if (
                buf.shape == self._expected_pool_shape
                and buf.dtype == self._expected_pool_dtype
                and len(self._free_buffers) < _VIDEO_QUEUE_MAXSIZE
            ):
                self._free_buffers.append(buf)
            else:
                self._allocated_bytes = max(0, self._allocated_bytes - buf.nbytes)

    def enqueue(
        self,
        *,
        frame: np.ndarray,
        now_ts: float,
        mode: str,
        angles: tuple[int, ...],
        camera_age_ms: float,
        infer_latency_ms: float,
        action_idx: int,
        chunk_len: int,
        is_stale_frame: bool,
        settle_remaining_s: float,
    ) -> bool:
        """Copy frame into a pooled buffer and enqueue without blocking the 25 Hz loop."""
        if not self.is_accepting:
            return False
        if self._queue.full():
            self._dropped_frames += 1
            self._log_drop_throttled("queue full")
            return False

        buf = self._acquire_buffer(frame.shape, frame.dtype)
        if buf is None:
            self._dropped_frames += 1
            self._log_drop_throttled("buffer memory ceiling reached")
            return False

        try:
            np.copyto(buf, frame)
        except Exception as exc:
            self._release_buffer(buf)
            self._dropped_frames += 1
            self._log_drop_throttled(f"copy failed: {exc}")
            return False

        if self._first_enqueue_mono_ts is None:
            self._first_enqueue_mono_ts = now_ts
        elapsed_s = max(0.0, now_ts - self._first_enqueue_mono_ts)

        record = _VideoFrameRecord(
            frame=buf,
            elapsed_s=elapsed_s,
            mode=mode,
            angles=angles,
            camera_age_ms=camera_age_ms,
            infer_latency_ms=infer_latency_ms,
            action_idx=action_idx,
            chunk_len=chunk_len,
            frame_index=self._enqueued_frames,
            dropped_count=self._dropped_frames,
            is_stale_frame=is_stale_frame,
            settle_remaining_s=settle_remaining_s,
            wall_ts=time.perf_counter(),
        )
        try:
            self._queue.put_nowait(record)
        except queue.Full:
            self._release_buffer(buf)
            self._dropped_frames += 1
            self._log_drop_throttled("queue full")
            return False

        self._enqueued_frames += 1
        return True

    def request_stop(self) -> None:
        """Signal the writer thread to begin bounded queue draining immediately."""
        if self._running:
            self._stop_event.set()

    def close(self, timeout_s: float = 0.8) -> None:
        """Wait for bounded drain, MP4 release, and atomic promotion into output_dir."""
        if not self._running:
            return
        self._stop_event.set()
        thread = self._thread
        if (
            thread is not None
            and thread is not threading.current_thread()
            and thread.is_alive()
        ):
            thread.join(timeout=timeout_s)
            if thread.is_alive():
                self._logger.warn(
                    "Video writer thread did not exit within shutdown timeout; "
                    "leaving staging file intact without unsafe concurrent release."
                )
        self._running = False

    def _open_writer(self) -> bool:
        cv2 = self._cv2
        if cv2 is None:
            self._failed = True
            return False
        try:
            free_bytes = shutil.disk_usage(self._output_dir).free
            if free_bytes < _VIDEO_MIN_FREE_DISK_BYTES:
                self._failed = True
                self._logger.error(
                    f"Video recording skipped: insufficient disk space "
                    f"({free_bytes / (1024 * 1024):.1f} MB free)"
                )
                return False
            self._staging_dir.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            self._failed = True
            self._logger.error(f"Video staging setup failed: {exc}")
            return False

        stem = datetime.now().strftime("deploy_%Y%m%d_%H%M%S_%f")[:-3]
        for codec_name, ext in _build_codec_candidates(self._codec_pref):
            staging_path = self._staging_dir / f"{stem}{ext}"
            final_path = self._output_dir / f"{stem}{ext}"
            writer = None
            try:
                fourcc = int(cv2.VideoWriter_fourcc(*codec_name))
                writer = cv2.VideoWriter(
                    str(staging_path), fourcc, self._fps, (self._width, self._height)
                )
                if writer is not None and writer.isOpened():
                    self._writer = writer
                    self._active_codec = codec_name
                    self._staging_path = staging_path
                    self._final_path = final_path
                    self._sidecar_staging_path = self._staging_dir / f"{stem}.json"
                    self._sidecar_final_path = self._output_dir / f"{stem}.json"
                    self._started_at_iso = datetime.now().astimezone().isoformat()
                    self._logger.info(
                        f"Started deploy video capture -> {final_path} "
                        f"| codec={codec_name} | {self._width}x{self._height}@{self._fps:.1f}fps"
                    )
                    return True
            except Exception as exc:
                self._logger.warn(f"Video codec '{codec_name}' failed to open: {exc}")

            if writer is not None:
                try:
                    writer.release()
                except Exception:
                    pass
            try:
                if staging_path.exists():
                    staging_path.unlink()
            except OSError:
                pass

        self._failed = True
        self._logger.error(
            "All OpenCV video codecs failed to open; video recording disabled."
        )
        return False

    def _to_bgr_canvas(self, frame: np.ndarray) -> np.ndarray:
        cv2 = self._cv2
        arr = frame
        if arr.dtype != np.uint8:
            arr = np.clip(arr, 0, 255).astype(np.uint8)
        if arr.ndim == 2:
            arr = cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
        elif arr.ndim == 3 and arr.shape[2] == 4:
            arr = cv2.cvtColor(arr, cv2.COLOR_BGRA2BGR)
        elif arr.ndim != 3 or arr.shape[2] != 3:
            raise ValueError(f"Unsupported video frame shape: {arr.shape}")
        if arr.shape[1] != self._width or arr.shape[0] != self._height:
            arr = cv2.resize(
                arr, (self._width, self._height), interpolation=cv2.INTER_LINEAR
            )
        if not arr.flags["C_CONTIGUOUS"]:
            arr = np.ascontiguousarray(arr)
        return arr

    def _render_overlay(self, canvas: np.ndarray, rec: _VideoFrameRecord) -> None:
        h, w = canvas.shape[:2]
        if h < 60 or w < 160:
            return
        cv2 = self._cv2
        bar_h = 18
        canvas[0:bar_h] >>= 1
        canvas[h - bar_h : h] >>= 1

        if rec.mode == "ACTIVE":
            dot_color = (60, 220, 60)
            mode_tag = "ACTIVE"
        elif rec.mode == "WARMUP_GRACE":
            dot_color = (0, 200, 255)
            mode_tag = "WARMUP"
        elif rec.mode == "HOMING":
            dot_color = (255, 210, 40)
            mode_tag = "HOMING"
        elif rec.mode == "HOME_SETTLE":
            dot_color = (255, 180, 0)
            mode_tag = f"SETTLE({rec.settle_remaining_s:.1f}s)"
        else:
            dot_color = (50, 50, 240)
            mode_tag = rec.mode

        cv2.circle(canvas, (10, 9), 4, dot_color, -1, cv2.LINE_AA)
        cam_str = (
            "INF"
            if not math.isfinite(rec.camera_age_ms)
            else (
                ">9.9s" if rec.camera_age_ms > 9999.0 else f"{rec.camera_age_ms:.0f}ms"
            )
        )
        ai_str = f"{rec.infer_latency_ms:.0f}ms" if rec.infer_latency_ms > 0.0 else "--"
        line1 = f"{mode_tag} t={rec.elapsed_s:5.1f}s C:{cam_str} AI:{ai_str}"
        if rec.action_idx >= 0 and rec.chunk_len > 0:
            line1 += f" k:{rec.action_idx}/{rec.chunk_len}"

        cv2.putText(
            canvas,
            line1,
            (19, 13),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.34,
            (245, 245, 245),
            1,
            cv2.LINE_AA,
        )
        if rec.is_stale_frame and w >= 320:
            cv2.putText(
                canvas,
                "DUP",
                (w - 28, 13),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.34,
                (0, 180, 255),
                1,
                cv2.LINE_AA,
            )

        angles_str = ",".join(f"{a:3d}" for a in rec.angles)
        line2 = f"J:[{angles_str}] f={rec.frame_index} d={rec.dropped_count}"
        cv2.putText(
            canvas,
            line2,
            (6, h - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.35,
            (245, 245, 245),
            1,
            cv2.LINE_AA,
        )

    def _process_record(self, rec: _VideoFrameRecord) -> None:
        if self._failed:
            self._dropped_frames += 1
            return
        if self._writer is None and not self._open_writer():
            self._dropped_frames += 1
            return
        if (
            self._frames_written > 0
            and self._frames_written % _VIDEO_DISK_CHECK_INTERVAL_FRAMES == 0
        ):
            try:
                if (
                    shutil.disk_usage(self._output_dir).free
                    < _VIDEO_MIN_FREE_DISK_BYTES
                ):
                    self._failed = True
                    self._dropped_frames += 1
                    self._logger.error(
                        "Stopping video recording early: disk free space below 50 MB."
                    )
                    return
            except OSError:
                pass

        try:
            canvas = self._to_bgr_canvas(rec.frame)
            if self._overlay:
                self._render_overlay(canvas, rec)
            self._writer.write(canvas)
            if self._frames_written == 0:
                self._first_frame_wall_ts = rec.wall_ts
            self._last_frame_wall_ts = rec.wall_ts
            self._frames_written += 1
            self._consecutive_errors = 0
        except Exception as exc:
            self._write_errors += 1
            self._consecutive_errors += 1
            self._dropped_frames += 1
            self._logger.warn(f"Video frame encode error: {exc}")
            if self._consecutive_errors >= _VIDEO_MAX_CONSECUTIVE_ERRORS:
                self._failed = True
                self._logger.error(
                    "Disabling video recording after repeated frame encode errors."
                )

    def _cleanup_empty_staging_dir(self) -> None:
        try:
            self._staging_dir.rmdir()
        except OSError:
            pass

    def _finalize_writer(self) -> None:
        writer = self._writer
        self._writer = None
        if writer is not None:
            try:
                writer.release()
            except Exception as exc:
                self._logger.warn(f"VideoWriter release error: {exc}")

        staging_path = self._staging_path
        final_path = self._final_path
        if staging_path is None or final_path is None:
            self._cleanup_empty_staging_dir()
            return

        try:
            has_valid_file = (
                self._frames_written > 0
                and staging_path.is_file()
                and staging_path.stat().st_size > 0
            )
        except OSError:
            has_valid_file = False

        if not has_valid_file:
            try:
                if staging_path.exists():
                    staging_path.unlink()
            except OSError:
                pass
            self._cleanup_empty_staging_dir()
            return

        try:
            os.replace(staging_path, final_path)
            self._last_saved_path = final_path
        except OSError as exc:
            self._logger.error(
                f"Failed to promote video {staging_path} -> {final_path}: {exc}"
            )
            return

        duration_s = (
            max(0.0, self._last_frame_wall_ts - self._first_frame_wall_ts)
            if self._frames_written > 1
            else 0.0
        )
        effective_fps = (
            (self._frames_written / duration_s) if duration_s > 0.0 else self._fps
        )
        sidecar_staging = self._sidecar_staging_path
        sidecar_final = self._sidecar_final_path
        if sidecar_staging is not None and sidecar_final is not None:
            summary = {
                **self._metadata,
                "video_file": final_path.name,
                "codec": self._active_codec,
                "width": self._width,
                "height": self._height,
                "target_fps": self._fps,
                "overlay_enabled": self._overlay,
                "frames_written": self._frames_written,
                "dropped_frames": self._dropped_frames,
                "write_errors": self._write_errors,
                "duration_s": round(duration_s, 3),
                "effective_fps": round(effective_fps, 2),
                "hold_transitions": int(self._hold_count_fn()),
                "home_triggers": int(self._home_count_fn()),
                "started_at": self._started_at_iso,
                "ended_at": datetime.now().astimezone().isoformat(),
                "shutdown_graceful": True,
            }
            try:
                sidecar_staging.write_text(
                    json.dumps(summary, indent=2) + "\n", encoding="utf-8"
                )
                os.replace(sidecar_staging, sidecar_final)
            except OSError as exc:
                self._logger.warn(f"Failed to write video metadata sidecar: {exc}")
                try:
                    if sidecar_staging.exists():
                        sidecar_staging.unlink()
                except OSError:
                    pass

        self._cleanup_empty_staging_dir()
        self._logger.info(
            f"Saved deploy video -> {final_path} | frames={self._frames_written} "
            f"| dropped={self._dropped_frames} | duration={duration_s:.2f}s "
            f"| eff_fps={effective_fps:.1f} | codec={self._active_codec}"
        )

    def _worker_loop(self) -> None:
        deadline: Optional[float] = None
        try:
            while True:
                if self._stop_event.is_set() and deadline is None:
                    deadline = time.perf_counter() + _VIDEO_SHUTDOWN_DRAIN_S
                if deadline is not None and time.perf_counter() >= deadline:
                    while True:
                        try:
                            leftover = self._queue.get_nowait()
                        except queue.Empty:
                            break
                        self._dropped_frames += 1
                        self._release_buffer(leftover.frame)
                    break
                try:
                    record = self._queue.get(timeout=0.05)
                except queue.Empty:
                    if self._stop_event.is_set():
                        break
                    continue
                try:
                    self._process_record(record)
                finally:
                    self._release_buffer(record.frame)
        finally:
            self._finalize_writer()
            with self._pool_lock:
                self._free_buffers.clear()
                self._allocated_bytes = 0


def _resolve_model_path(configured_path: str) -> Path:
    """Resolve ONNX model path across installed share and source tree locations."""
    candidate = Path(configured_path).expanduser()
    if candidate.is_file():
        return candidate

    here = Path(__file__).resolve()
    fallbacks = [
        Path.cwd() / configured_path,
        Path.cwd() / "src" / "vla_arm_nodes" / "models" / candidate.name,
        here.parent.parent / "models" / candidate.name,
    ]
    for fb in fallbacks:
        if fb.is_file():
            return fb
    return candidate


class VLAInferenceNode(Node):
    """Async 25 Hz VLA inference, watchdogs, optional video recording & 'r' homing node."""

    def __init__(
        self,
        camera: CameraPort | None = None,
        runner: Any | None = None,
        clock: Callable[[], float] = time.perf_counter,
        config: RobotConfig | None = None,
        start_workers: bool = True,
        teleop: TeleopPort | None = None,
        enable_home_hotkey: bool | None = None,
        home_settle_s: float | None = None,
        record_video: bool | None = None,
        video_dir: str | Path | None = None,
        video_overlay: bool | None = None,
        video_codec: str | None = None,
    ) -> None:
        super().__init__("vla_inference_node")

        # Declare exact ROS 2 parameters passed by deploy.launch.py
        self.declare_parameter("config_path", "")
        self.declare_parameter("camera_source", "")
        self.declare_parameter("model_path", "")
        self.declare_parameter("device", "")
        self.declare_parameter("topic_name", "")

        # Optional parameters (default ON for live deploy, OFF for injected camera tests)
        is_live_mode = camera is None
        self.declare_parameter(
            "enable_home_hotkey",
            is_live_mode if enable_home_hotkey is None else bool(enable_home_hotkey),
        )
        self.declare_parameter(
            "home_settle_s",
            _DEFAULT_HOME_SETTLE_S if home_settle_s is None else float(home_settle_s),
        )
        self.declare_parameter(
            "record_video",
            is_live_mode if record_video is None else bool(record_video),
        )
        self.declare_parameter("video_dir", "" if video_dir is None else str(video_dir))
        self.declare_parameter(
            "video_overlay",
            True if video_overlay is None else bool(video_overlay),
        )
        self.declare_parameter(
            "video_codec",
            "auto" if video_codec is None else str(video_codec),
        )

        param_config_path = (
            self.get_parameter("config_path").get_parameter_value().string_value.strip()
        )
        param_camera_source = (
            self.get_parameter("camera_source")
            .get_parameter_value()
            .string_value.strip()
        )
        param_model_path = (
            self.get_parameter("model_path").get_parameter_value().string_value.strip()
        )
        param_device = (
            self.get_parameter("device").get_parameter_value().string_value.strip()
        )
        param_topic_name = (
            self.get_parameter("topic_name").get_parameter_value().string_value.strip()
        )

        effective_home_hotkey = (
            bool(enable_home_hotkey)
            if enable_home_hotkey is not None
            else bool(
                self.get_parameter("enable_home_hotkey")
                .get_parameter_value()
                .bool_value
            )
        )
        effective_home_settle_s = max(
            0.0,
            float(home_settle_s)
            if home_settle_s is not None
            else float(
                self.get_parameter("home_settle_s").get_parameter_value().double_value
            ),
        )
        effective_record_video = (
            bool(record_video)
            if record_video is not None
            else bool(
                self.get_parameter("record_video").get_parameter_value().bool_value
            )
        )
        param_video_dir = (
            str(video_dir)
            if video_dir is not None
            else self.get_parameter("video_dir")
            .get_parameter_value()
            .string_value.strip()
        )
        effective_video_overlay = (
            bool(video_overlay)
            if video_overlay is not None
            else bool(
                self.get_parameter("video_overlay").get_parameter_value().bool_value
            )
        )
        effective_video_codec = (
            str(video_codec).strip()
            if video_codec is not None
            else self.get_parameter("video_codec")
            .get_parameter_value()
            .string_value.strip()
        )

        if config is not None:
            self._config: RobotConfig = config
        else:
            overrides: dict[str, Any] = {}
            if param_camera_source:
                overrides["camera_source"] = param_camera_source
            if param_model_path:
                overrides["model_path"] = param_model_path
            if param_device:
                overrides["device"] = param_device
            if param_topic_name:
                overrides["topic_name"] = param_topic_name
            self._config = load_config(
                path=param_config_path if param_config_path else None,
                overrides=overrides,
            )

        # Keep injectable monotonic clock separate from rclpy.node.Node._clock
        self._mono_clock: Callable[[], float] = clock
        self._period_s: float = 1.0 / float(self._config.arm.fps)
        self._grace_period_s: float = float(self._config.control.startup_grace_period_s)
        self._camera_timeout_s: float = float(self._config.control.camera_timeout_s)
        self._ai_timeout_s: float = float(self._config.control.ai_timeout_s)
        cfg_chunk_size = int(self._config.control.chunk_size)
        cfg_exec_steps = getattr(self._config.control, "exec_chunk_steps", None)
        if cfg_exec_steps is None:
            self._exec_chunk_steps: int = cfg_chunk_size
        else:
            exec_steps_val = int(cfg_exec_steps)
            if exec_steps_val < 1 or exec_steps_val > cfg_chunk_size:
                raise ValueError(
                    f"control.exec_chunk_steps ({exec_steps_val}) must be in [1, chunk_size={cfg_chunk_size}]"
                )
            self._exec_chunk_steps = exec_steps_val
        self._home_settle_s: float = effective_home_settle_s

        self._controller = ArmController(self._config.arm)
        self._home_pose: np.ndarray = np.asarray(
            self._config.arm.home_pose, dtype=np.int32
        )
        self._home_pose.setflags(write=False)
        self._publisher = self.create_publisher(
            Int32MultiArray, self._config.control.ros_topic, 10
        )

        if camera is not None:
            self._camera: CameraPort = camera
        else:
            self._camera = OpenCVCameraAdapter(
                source=self._config.camera.source,
                width=self._config.camera.width,
                height=self._config.camera.height,
                fps=self._config.camera.fps,
                buffer_size=self._config.camera.buffer_size,
                open_timeout_ms=self._config.camera.open_timeout_ms,
                read_timeout_ms=self._config.camera.read_timeout_ms,
            )

        if runner is not None:
            self._runner: Any = runner
        else:
            resolved_model = _resolve_model_path(self._config.control.model_path)
            self._runner = ACTPolicyRunner(
                model_path=resolved_model,
                img_size=(self._config.camera.width, self._config.camera.height),
                num_joints=self._config.arm.num_joints,
                n_obs_steps=self._config.control.n_obs_steps,
                device=self._config.control.device,
                intra_op_num_threads=self._config.control.intra_op_num_threads,
                strict_stats=True,
            )

        # TeleopPort for 'r' homing hotkey (enabled by default only in live deploy)
        self._teleop_lock = threading.Lock()
        self._teleop_error_logged: bool = False
        if teleop is not None:
            self._teleop: Optional[TeleopPort] = teleop
        elif is_live_mode and effective_home_hotkey:
            try:
                self._teleop = KeyboardTeleopAdapter()
            except Exception as exc:
                self._teleop = None
                self.get_logger().warn(
                    f"Home hotkey 'r' disabled: TTY init failed ({exc})"
                )
        else:
            self._teleop = None

        # Shared concurrency, epoch & watchdog state
        self._stop_event = threading.Event()
        self._shutdown_lock = threading.Lock()
        self._is_shut_down: bool = False

        self._camera_lock = threading.Lock()
        self._latest_frame: Optional[np.ndarray] = None
        self._latest_frame_ts: float = 0.0
        self._last_submitted_frame_ts: float = 0.0
        self._last_recorded_frame_ts: float = 0.0

        self._obs_slot: _LatestSlot[tuple[np.ndarray, np.ndarray, float]] = (
            _LatestSlot()
        )
        self._result_slot: _LatestSlot[InferenceResult] = _LatestSlot()

        self._epoch_lock = threading.Lock()
        self._request_epoch: int = 0
        self._request_runner_reset: bool = False

        now_init = float(self._mono_clock())
        self._start_time: float = now_init
        self._grace_deadline: float = now_init + self._grace_period_s
        self._in_post_home_grace: bool = False
        self._home_settle_start_ts: float = 0.0
        self._last_home_key_ts: float = float("-inf")
        self._mode: str = "WARMUP_GRACE"
        self._hold_transitions: int = 0
        self._home_triggers: int = 0
        self._active_result: Optional[InferenceResult] = None
        self._pending_result: Optional[InferenceResult] = None
        self._chunk_exec_ticks: int = 0
        self._last_valid_ai_time: float = 0.0
        self._nan_fault_active: bool = False
        self._last_infer_error: str = ""

        resolved_video_dir = _resolve_video_dir(param_video_dir)
        self._video_recorder = _AsyncVideoRecorder(
            enabled=effective_record_video,
            output_dir=resolved_video_dir,
            width=self._config.camera.width,
            height=self._config.camera.height,
            fps=float(self._config.arm.fps),
            overlay=effective_video_overlay,
            codec=effective_video_codec,
            open_timeout_ms=self._config.camera.open_timeout_ms,
            read_timeout_ms=self._config.camera.read_timeout_ms,
            logger=self.get_logger(),
            metadata={
                "camera_source": _redact_url_credentials(
                    str(self._config.camera.source)
                ),
                "model_path": str(self._config.control.model_path),
                "device": str(self._config.control.device),
                "ros_topic": str(self._config.control.ros_topic),
                "home_settle_s": self._home_settle_s,
            },
            hold_count_fn=lambda: self._hold_transitions,
            home_count_fn=lambda: self._home_triggers,
        )

        self._camera_thread: Optional[threading.Thread] = None
        self._inference_thread: Optional[threading.Thread] = None
        self._control_thread: Optional[threading.Thread] = None

        # Periodic 10 Hz poll timer so rclpy.spin() exits cleanly if stop is requested
        self._lifecycle_timer = self.create_timer(0.1, self._on_lifecycle_poll)

        self.get_logger().info(
            f"Initialized VLAInferenceNode | topic={self._config.control.ros_topic} "
            f"| fps={self._config.arm.fps} | grace={self._grace_period_s:.1f}s "
            f"| cam_wdt={self._camera_timeout_s:.1f}s | ai_wdt={self._ai_timeout_s:.1f}s "
            f"| home_key={'r' if self._teleop is not None else 'OFF'} "
            f"(settle={self._home_settle_s:.1f}s) "
            f"| video_rec={'ON' if effective_record_video else 'OFF'} "
            f"| exec_chunk_steps={self._exec_chunk_steps}/{cfg_chunk_size}"
        )

        if start_workers:
            self.start()

    @property
    def mode(self) -> str:
        """Current state ('WARMUP_GRACE', 'ACTIVE', 'HOMING', 'HOME_SETTLE', or 'HOLD')."""
        return self._mode

    @property
    def controller(self) -> ArmController:
        """Expose ArmController for inspection in tests."""
        return self._controller

    @property
    def video_path(self) -> Optional[Path]:
        """Expose active/saved deployment video path for inspection in tests."""
        return self._video_recorder.video_path

    def _on_lifecycle_poll(self) -> None:
        if self._stop_event.is_set() and rclpy.ok():
            rclpy.try_shutdown()

    def request_stop(self) -> None:
        """Signal all background worker loops to exit immediately."""
        self._stop_event.set()
        self._obs_slot.wake()
        self._result_slot.wake()

    def start(self) -> None:
        """Start CameraWorker, InferenceWorker, 25 Hz ControlLoop & optional VideoWriter."""
        if self._camera_thread is not None:
            return
        now_start = float(self._mono_clock())
        self._start_time = now_start
        self._grace_deadline = now_start + self._grace_period_s
        self._video_recorder.start()
        self._camera_thread = threading.Thread(
            target=self._camera_worker_loop,
            name="vla_camera_worker",
            daemon=True,
        )
        self._inference_thread = threading.Thread(
            target=self._inference_worker_loop,
            name="vla_inference_worker",
            daemon=True,
        )
        self._control_thread = threading.Thread(
            target=self._control_worker_loop,
            name="vla_control_loop",
            daemon=True,
        )
        self._camera_thread.start()
        self._inference_thread.start()
        self._control_thread.start()

    def _set_mode(self, new_mode: str, reason: str) -> None:
        if new_mode == self._mode:
            return
        prev_mode = self._mode
        self._mode = new_mode
        if new_mode == "HOLD":
            self._hold_transitions += 1
            self.get_logger().warn(f"Watchdog transition {prev_mode} -> HOLD: {reason}")
        else:
            self.get_logger().info(
                f"Control state transition {prev_mode} -> {new_mode}: {reason}"
            )

    def _publish_angles(self, angles: np.ndarray) -> None:
        if self._stop_event.is_set() or self._is_shut_down:
            return
        msg = Int32MultiArray()
        msg.data = [int(v) for v in angles.tolist()]
        try:
            self._publisher.publish(msg)
        except Exception:
            pass

    def _poll_home_hotkey(self, current_now: float) -> bool:
        """Poll TeleopPort non-blockingly and trigger smooth homing on 'r'/'R'."""
        teleop = self._teleop
        if teleop is None:
            return False
        with self._teleop_lock:
            if self._teleop is None or self._is_shut_down:
                return False
            try:
                key_str = teleop.poll_keys()
            except Exception as exc:
                if not self._teleop_error_logged:
                    self._teleop_error_logged = True
                    self.get_logger().warn(
                        f"Disabling home hotkey 'r' after TTY read error: {exc}"
                    )
                self._teleop = None
                try:
                    teleop.close()
                except Exception:
                    pass
                return False

        if not key_str or not any(ch in ("r", "R") for ch in key_str):
            return False
        if (current_now - self._last_home_key_ts) < _HOME_HOTKEY_DEBOUNCE_S:
            return False
        if self._mode == "HOMING":
            return False

        self._last_home_key_ts = current_now
        self._home_triggers += 1

        if self._mode == "HOME_SETTLE":
            self._home_settle_start_ts = current_now
            self.get_logger().info(
                f"Restarting home settle hold ({self._home_settle_s:.1f}s) on 'r' press"
            )
            return True

        # Bump epoch so any in-flight pre-'r' inference result is discarded cleanly
        with self._epoch_lock:
            self._request_epoch += 1
            self._request_runner_reset = True

        self._active_result = None
        self._pending_result = None
        self._chunk_exec_ticks = 0
        self._nan_fault_active = False
        self._in_post_home_grace = False
        self._obs_slot.get_nowait()
        self._result_slot.get_nowait()
        self._set_mode("HOMING", "Operator pressed 'r' - returning smoothly to home")
        return True

    def _camera_worker_loop(self) -> None:
        """Thread 1: Continuous IP camera capture with exponential reconnect backoff."""
        min_backoff = float(self._config.camera.reconnect_min_s)
        max_backoff = float(self._config.camera.reconnect_max_s)
        backoff = min_backoff
        connected = False

        while not self._stop_event.is_set():
            if not connected:
                try:
                    connected = bool(self._camera.open())
                except Exception:
                    connected = False

                if self._stop_event.is_set():
                    break
                if not connected:
                    self._stop_event.wait(backoff)
                    backoff = min(max_backoff, backoff * 2.0)
                    continue

                backoff = min_backoff

            try:
                ok, frame, _ = self._camera.read()
            except Exception:
                ok, frame = False, None

            if self._stop_event.is_set():
                break

            now_ts = float(self._mono_clock())
            if ok and frame is not None:
                backoff = min_backoff
                with self._camera_lock:
                    self._latest_frame = frame
                    self._latest_frame_ts = now_ts
            else:
                connected = False
                try:
                    self._camera.release()
                except Exception:
                    pass
                self._stop_event.wait(backoff)
                backoff = min(max_backoff, backoff * 2.0)

    def _inference_worker_loop(self) -> None:
        """Thread 2: Exclusive owner of ACTPolicyRunner consuming latest obs slot."""
        while not self._stop_event.is_set():
            obs = self._obs_slot.get_latest(timeout=0.05)
            if obs is None or self._stop_event.is_set():
                continue

            with self._epoch_lock:
                job_epoch = self._request_epoch
                do_reset = self._request_runner_reset
                if do_reset:
                    self._request_runner_reset = False

            if do_reset and hasattr(self._runner, "reset"):
                try:
                    self._runner.reset()
                except Exception:
                    pass

            frame, joint_state, obs_ts = obs
            try:
                result = self._runner.predict(frame, joint_state, obs_timestamp=obs_ts)
            except Exception as exc:
                err_msg = str(exc)
                if err_msg != self._last_infer_error:
                    self._last_infer_error = err_msg
                    self.get_logger().error(
                        f"ACTPolicyRunner inference exception: {err_msg}"
                    )
                continue

            # Drop stale result if 'r' homing superseded this in-flight pass
            with self._epoch_lock:
                stale_job = job_epoch != self._request_epoch
            if stale_job:
                continue

            self._last_infer_error = ""
            if (
                result is None
                or not bool(result.valid)
                or not bool(np.all(np.isfinite(result.action_chunk)))
            ):
                self._nan_fault_active = True
                continue

            self._nan_fault_active = False
            self._result_slot.put_latest(result)

    def control_tick(self, now: Optional[float] = None) -> np.ndarray:
        """Execute one deterministic 25 Hz control, homing & watchdog step."""
        current_now = float(self._mono_clock()) if now is None else float(now)

        with self._camera_lock:
            frame = self._latest_frame
            frame_ts = self._latest_frame_ts

        has_frame = frame is not None and frame_ts > 0.0
        camera_age = (current_now - frame_ts) if has_frame else float("inf")
        camera_ok = has_frame and (camera_age <= self._camera_timeout_s)

        # Check non-blocking 'r' homing hotkey (never interrupts camera or ESP32 links)
        self._poll_home_hotkey(current_now)

        infer_latency_ms = 0.0
        chunk_len = 0
        action_idx = -1
        settle_remaining_s = 0.0

        # Active homing / stabilization phase: keep camera alive & 25 Hz output flowing
        if self._mode == "HOMING":
            self._obs_slot.get_nowait()
            self._result_slot.get_nowait()
            cmd_angles = self._controller.step_to_target(self._home_pose)
            if np.array_equal(cmd_angles, self._home_pose):
                self._home_settle_start_ts = current_now
                settle_remaining_s = self._home_settle_s
                with self._epoch_lock:
                    self._request_runner_reset = True
                self._set_mode(
                    "HOME_SETTLE",
                    f"Reached home_pose; holding {self._home_settle_s:.1f}s to stabilize",
                )
        elif self._mode == "HOME_SETTLE":
            self._obs_slot.get_nowait()
            self._result_slot.get_nowait()
            cmd_angles = self._controller.hold_position()
            elapsed_settle = current_now - self._home_settle_start_ts
            if elapsed_settle >= self._home_settle_s:
                with self._epoch_lock:
                    self._request_runner_reset = True
                self._pending_result = None
                self._chunk_exec_ticks = 0
                self._nan_fault_active = False
                if camera_ok and frame is not None:
                    self._in_post_home_grace = True
                    self._grace_deadline = current_now + min(
                        self._grace_period_s, self._ai_timeout_s
                    )
                    self._last_submitted_frame_ts = frame_ts
                    self._obs_slot.put_latest(
                        (frame, self._controller.get_state(), frame_ts)
                    )
                    self._set_mode(
                        "WARMUP_GRACE",
                        "Home settle complete; waiting for fresh policy inference",
                    )
                else:
                    self._in_post_home_grace = False
                    self._set_mode(
                        "HOLD",
                        f"Camera stream timeout after home settle "
                        f"(age={camera_age:.3f}s > {self._camera_timeout_s:.2f}s)",
                    )
            else:
                settle_remaining_s = max(0.0, self._home_settle_s - elapsed_settle)
        else:
            # Consume freshest valid inference result if available
            latest_res = self._result_slot.get_nowait()
            if (
                latest_res is not None
                and bool(latest_res.valid)
                and bool(np.all(np.isfinite(latest_res.action_chunk)))
            ):
                self._last_valid_ai_time = current_now
                self._nan_fault_active = False
                if self._active_result is None:
                    self._active_result = latest_res
                    self._pending_result = None
                    self._chunk_exec_ticks = 0
                else:
                    self._pending_result = latest_res

            # Submit latest observation pair (frame, state, obs_ts) to InferenceWorker
            if frame is not None and frame_ts > self._last_submitted_frame_ts:
                self._last_submitted_frame_ts = frame_ts
                self._obs_slot.put_latest(
                    (frame, self._controller.get_state(), frame_ts)
                )

            # Swap to freshest pending chunk after executing _EXEC_CHUNK_STEPS ticks
            if self._active_result is not None:
                active_chunk_len = int(self._active_result.action_chunk.shape[0])
                swap_limit = min(active_chunk_len, self._exec_chunk_steps)
                if (
                    self._chunk_exec_ticks >= swap_limit
                    and self._pending_result is not None
                ):
                    self._active_result = self._pending_result
                    self._pending_result = None
                    self._chunk_exec_ticks = 0

            in_grace = (self._mode == "WARMUP_GRACE") and (
                current_now < self._grace_deadline
            )
            has_result = self._active_result is not None and bool(
                self._active_result.valid
            )
            ai_age = (
                (current_now - self._last_valid_ai_time) if has_result else float("inf")
            )
            if has_result and self._active_result is not None:
                raw_cursor = int(
                    (current_now - self._active_result.obs_timestamp) // self._period_s
                )
                chunk_len = int(self._active_result.action_chunk.shape[0])
                chunk_exhausted = raw_cursor >= chunk_len
                has_unconsumed_obs = (
                    self._last_submitted_frame_ts > self._active_result.obs_timestamp
                )
                infer_latency_ms = float(
                    getattr(self._active_result, "latency_ms", 0.0)
                )
            else:
                chunk_exhausted = True
                has_unconsumed_obs = False

            nan_fault = self._nan_fault_active
            ai_stalled = (
                has_unconsumed_obs and (ai_age > self._ai_timeout_s) and chunk_exhausted
            )

            if nan_fault:
                self._in_post_home_grace = False
                self._set_mode("HOLD", "Non-finite (NaN/Inf) model prediction rejected")
                cmd_angles = self._controller.hold_position()
            elif (
                in_grace
                and not self._in_post_home_grace
                and (not camera_ok or not has_result)
            ):
                # Initial startup grace: hold safely without false watchdog warnings
                cmd_angles = self._controller.hold_position()
            elif not camera_ok:
                self._in_post_home_grace = False
                with self._epoch_lock:
                    self._request_runner_reset = True
                self._set_mode(
                    "HOLD",
                    f"Camera stream timeout (age={camera_age:.3f}s > {self._camera_timeout_s:.2f}s)",
                )
                cmd_angles = self._controller.hold_position()
            elif in_grace and self._in_post_home_grace and not has_result:
                # Short post-home wait for fresh inference chunk from home_pose
                cmd_angles = self._controller.hold_position()
            elif not has_result or ai_stalled:
                self._in_post_home_grace = False
                self._set_mode(
                    "HOLD",
                    f"Inference stale and chunk exhausted (ai_age={ai_age:.3f}s > {self._ai_timeout_s:.2f}s)",
                )
                cmd_angles = self._controller.hold_position()
            else:
                assert self._active_result is not None
                self._in_post_home_grace = False
                self._set_mode("ACTIVE", "Camera stream and ONNX policy healthy")
                action_idx = min(chunk_len - 1, self._chunk_exec_ticks)
                self._chunk_exec_ticks += 1
                target_deg = self._active_result.action_chunk[action_idx]
                try:
                    cmd_angles = self._controller.step_to_target(target_deg)
                except ValueError as exc:
                    self._set_mode("HOLD", f"Rejected target command: {exc}")
                    cmd_angles = self._controller.hold_position()
                    action_idx = -1

        self._publish_angles(cmd_angles)

        if self._video_recorder.is_accepting and frame is not None and has_frame:
            is_stale = frame_ts <= self._last_recorded_frame_ts
            if not is_stale:
                self._last_recorded_frame_ts = frame_ts
            self._video_recorder.enqueue(
                frame=frame,
                now_ts=current_now,
                mode=self._mode,
                angles=tuple(int(v) for v in cmd_angles.tolist()),
                camera_age_ms=(
                    camera_age * 1000.0 if math.isfinite(camera_age) else float("inf")
                ),
                infer_latency_ms=infer_latency_ms,
                action_idx=action_idx,
                chunk_len=chunk_len,
                is_stale_frame=is_stale,
                settle_remaining_s=settle_remaining_s,
            )

        return cmd_angles

    def _control_worker_loop(self) -> None:
        """Thread 3: Monotonic 25 Hz (40 ms) control loop without catch-up bursts."""
        next_tick = float(self._mono_clock())
        while not self._stop_event.is_set():
            now = float(self._mono_clock())
            self.control_tick(now)

            next_tick += self._period_s
            after = float(self._mono_clock())
            if next_tick < after:
                # Reset phase cleanly on transient jitter; never emit catch-up bursts
                next_tick = after + self._period_s
                sleep_s = self._period_s
            else:
                sleep_s = next_tick - after
            self._stop_event.wait(sleep_s)

    def shutdown(self) -> None:
        """Stop threads, restore TTY, publish final hold_position() & finalize video."""
        with self._shutdown_lock:
            if self._is_shut_down:
                return
            self.request_stop()

            hold_angles = self._controller.hold_position()
            msg = Int32MultiArray()
            msg.data = [int(v) for v in hold_angles.tolist()]
            try:
                if rclpy.ok():
                    self._publisher.publish(msg)
            except Exception:
                pass

            current_thread = threading.current_thread()
            if (
                self._control_thread is not None
                and self._control_thread is not current_thread
                and self._control_thread.is_alive()
            ):
                self._control_thread.join(timeout=0.3)

            # Restore terminal immediately after control loop stops polling keys
            with self._teleop_lock:
                teleop = self._teleop
                self._teleop = None
            if teleop is not None:
                try:
                    teleop.close()
                except Exception:
                    pass

            # Drain video writer in parallel with inference & camera teardown
            self._video_recorder.request_stop()

            if (
                self._inference_thread is not None
                and self._inference_thread is not current_thread
                and self._inference_thread.is_alive()
            ):
                self._inference_thread.join(timeout=0.3)

            try:
                self._camera.release()
            except Exception:
                pass

            if (
                self._camera_thread is not None
                and self._camera_thread is not current_thread
                and self._camera_thread.is_alive()
            ):
                self._camera_thread.join(timeout=0.3)

            self._video_recorder.close(timeout_s=0.8)
            self._is_shut_down = True

    def destroy_node(self) -> bool:
        """Ensure graceful teardown before destroying the ROS 2 node."""
        self.shutdown()
        return super().destroy_node()


def main(args: list[str] | None = None) -> None:
    """Entry point for vla_inference_node preserving rclpy C++ SIGINT/SIGTERM handling."""
    rclpy.init(args=args)
    node: Optional[VLAInferenceNode] = None
    try:
        node = VLAInferenceNode()
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if node is not None:
            node.shutdown()
            try:
                node.destroy_node()
            except Exception:
                pass
        if rclpy.ok():
            rclpy.try_shutdown()


if __name__ == "__main__":
    main()
