# File: src/vla_arm_nodes/vla_arm_nodes/data_collector_node.py
"""Monotonic 25 Hz teleoperated data collection node with atomic _staging promotion."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import queue
import re
import shutil
import sys
import threading
import time
from typing import Any, Optional

import cv2
import numpy as np
import rclpy  # type: ignore[import-untyped]
from rclpy.node import Node  # type: ignore[import-untyped]
from std_msgs.msg import Int32MultiArray  # type: ignore[import-untyped]

from vla_arm_nodes.adapters import KeyboardTeleopAdapter, OpenCVCameraAdapter
from vla_arm_nodes.arm_controller import ArmController
from vla_arm_nodes.config_schema import (
    RobotConfig,
    load_config,
    resolve_default_config_path,
)
from vla_arm_nodes.ports import CameraPort, TeleopPort

RECORD_TOGGLE_KEYS: frozenset[str] = frozenset({"\r", "\n", " "})
RECORD_DEBOUNCE_S: float = 0.35
WRITER_QUEUE_MAXSIZE: int = 512
TAKE_CATEGORIES: tuple[str, ...] = ("standard", "recover", "dagger")


@dataclass(slots=True)
class FrameRecord:
    """Single synchronized observation-action sample queued for async disk writing."""

    frame_index: int
    bgr_frame: np.ndarray
    state: np.ndarray
    action: np.ndarray
    tick_timestamp_s: float
    frame_timestamp_s: float
    skew_ms: float


def sanitize_mode_label(raw_label: str) -> str:
    """Normalize user-entered task/mode label into a safe filesystem identifier."""
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "_", raw_label.strip().lower()).strip("_")
    return cleaned if cleaned else "pick_place"


def evaluate_pair_skew(
    tick_timestamp_s: float,
    frame_timestamp_s: float,
    max_skew_s: float,
) -> tuple[bool, float]:
    """Return (is_within_threshold, skew_ms) checking frame-to-control alignment."""
    skew_s = abs(tick_timestamp_s - frame_timestamp_s)
    return (skew_s <= max_skew_s), (skew_s * 1000.0)


class CameraFrameBuffer:
    """Background IP camera reader thread with exponential reconnect backoff (0.05s -> 1.0s)."""

    def __init__(
        self,
        camera: CameraPort,
        backoff_min_s: float = 0.05,
        backoff_max_s: float = 1.0,
    ) -> None:
        self._camera: CameraPort = camera
        self._backoff_min_s: float = float(backoff_min_s)
        self._backoff_max_s: float = float(backoff_max_s)
        self._lock = threading.Lock()
        self._latest_frame: Optional[np.ndarray] = None
        self._latest_ts: float = 0.0
        self._connected: bool = False
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def start(self) -> None:
        """Start the background camera acquisition daemon thread."""
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._run, name="collector-camera-reader", daemon=True
        )
        self._thread.start()

    def _run(self) -> None:
        backoff_s = self._backoff_min_s
        opened = False
        try:
            while not self._stop_event.is_set():
                if not opened:
                    opened = self._camera.open()
                    with self._lock:
                        self._connected = opened
                    if not opened:
                        self._stop_event.wait(backoff_s)
                        backoff_s = min(self._backoff_max_s, backoff_s * 2.0)
                        continue
                    backoff_s = self._backoff_min_s

                ok, frame, ts = self._camera.read()
                if not ok or frame is None:
                    opened = False
                    with self._lock:
                        self._connected = False
                    try:
                        self._camera.release()
                    except Exception:
                        pass
                    if self._stop_event.is_set():
                        break
                    self._stop_event.wait(backoff_s)
                    backoff_s = min(self._backoff_max_s, backoff_s * 2.0)
                    continue

                backoff_s = self._backoff_min_s
                with self._lock:
                    self._latest_frame = frame
                    self._latest_ts = ts
                    self._connected = True
        finally:
            with self._lock:
                self._connected = False
            try:
                self._camera.release()
            except Exception:
                pass

    def get_latest(self) -> tuple[bool, Optional[np.ndarray], float]:
        """Return (connected, latest_frame_ref, monotonic_ts) in O(1) without blocking."""
        with self._lock:
            return self._connected, self._latest_frame, self._latest_ts

    def stop(self) -> None:
        """Signal the reader thread to exit, join it first, then release camera safely."""
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=2.5)
            self._thread = None
        try:
            self._camera.release()
        except Exception:
            pass


class AsyncTakeWriter:
    """Bounded Queue(maxsize=512) background writer writing into _staging/take_<ms>/."""

    def __init__(self, staging_dir: Path, num_joints: int = 4) -> None:
        self.staging_dir: Path = staging_dir
        self.images_dir: Path = staging_dir / "images"
        self.meta_csv_path: Path = staging_dir / "meta.csv"
        self._num_joints: int = int(num_joints)
        self._queue: queue.Queue[Optional[FrameRecord]] = queue.Queue(
            maxsize=WRITER_QUEUE_MAXSIZE
        )
        self._written_count: int = 0
        self._write_errors: int = 0
        self._thread: Optional[threading.Thread] = None

    @property
    def written_count(self) -> int:
        """Number of frames successfully flushed to disk."""
        return self._written_count

    @property
    def write_errors(self) -> int:
        """Number of disk I/O errors encountered during background writing."""
        return self._write_errors

    def start(self) -> None:
        """Create staging directories and start the background writer thread."""
        self.images_dir.mkdir(parents=True, exist_ok=True)
        self._thread = threading.Thread(
            target=self._worker, name="collector-async-writer", daemon=True
        )
        self._thread.start()

    def enqueue(self, record: FrameRecord) -> bool:
        """Non-blocking enqueue; returns False if the bounded queue is full."""
        try:
            self._queue.put_nowait(record)
            return True
        except queue.Full:
            return False

    def stop_and_flush(self, timeout_s: float = 30.0) -> None:
        """Flush all pending records to disk and join the background writer thread."""
        if self._thread is None:
            return
        self._queue.put(None)
        self._thread.join(timeout=timeout_s)
        self._thread = None

    def _worker(self) -> None:
        header = ["frame_index", "timestamp_s", "frame_timestamp_s", "skew_ms"]
        header.extend([f"state_{i}" for i in range(self._num_joints)])
        header.extend([f"action_{i}" for i in range(self._num_joints)])

        with self.meta_csv_path.open("w", newline="", encoding="utf-8") as csv_file:
            writer = csv.writer(csv_file)
            writer.writerow(header)

            while True:
                item = self._queue.get()
                try:
                    if item is None:
                        break

                    img_name = f"frame_{item.frame_index:06d}.jpg"
                    img_path = self.images_dir / img_name
                    ok = cv2.imwrite(
                        str(img_path),
                        item.bgr_frame,
                        [int(cv2.IMWRITE_JPEG_QUALITY), 95],
                    )
                    if not ok:
                        self._write_errors += 1
                        continue

                    row: list[Any] = [
                        item.frame_index,
                        f"{item.tick_timestamp_s:.6f}",
                        f"{item.frame_timestamp_s:.6f}",
                        f"{item.skew_ms:.3f}",
                    ]
                    row.extend([int(x) for x in item.state.tolist()])
                    row.extend([int(x) for x in item.action.tolist()])
                    writer.writerow(row)
                    self._written_count += 1
                except Exception:
                    self._write_errors += 1
                finally:
                    self._queue.task_done()

            csv_file.flush()
            os.fsync(csv_file.fileno())


def _next_take_directory(output_dir: Path) -> Path:
    """Allocate the next zero-padded dataset_raw/take_XXX directory name."""
    output_dir.mkdir(parents=True, exist_ok=True)
    max_idx = -1
    for entry in output_dir.iterdir():
        if entry.is_dir() and entry.name.startswith("take_"):
            suffix = entry.name[len("take_") :]
            if suffix.isdigit():
                max_idx = max(max_idx, int(suffix))
    return output_dir / f"take_{max_idx + 1:03d}"


def cleanup_stale_staging(output_dir: Path) -> int:
    """Remove abandoned _staging/take_* folders from interrupted prior sessions."""
    staging_root = output_dir / "_staging"
    if not staging_root.is_dir():
        return 0
    removed = 0
    for child in staging_root.iterdir():
        if child.is_dir():
            shutil.rmtree(child, ignore_errors=True)
            removed += 1
    return removed


class DataCollectorNode(Node):
    """ROS 2 node executing monotonic 25 Hz teleoperated capture into atomic _staging/."""

    def __init__(
        self,
        camera_port: Optional[CameraPort] = None,
        teleop_port: Optional[TeleopPort] = None,
    ) -> None:
        super().__init__("data_collector_node")

        self.declare_parameter("config_path", "")
        self.declare_parameter("camera_source", "")
        self.declare_parameter("output_dir", "")
        self.declare_parameter("topic_name", "")

        param_config_path = str(self.get_parameter("config_path").value or "").strip()
        param_camera_source = str(
            self.get_parameter("camera_source").value or ""
        ).strip()
        param_output_dir = str(self.get_parameter("output_dir").value or "").strip()
        param_topic_name = str(self.get_parameter("topic_name").value or "").strip()

        overrides: dict[str, Any] = {}
        if param_camera_source:
            overrides["camera_source"] = param_camera_source
        if param_output_dir:
            overrides["dataset_raw_dir"] = param_output_dir
        if param_topic_name:
            overrides["ros_topic"] = param_topic_name

        cfg_path = (
            Path(param_config_path).expanduser()
            if param_config_path
            else resolve_default_config_path()
        )
        self.cfg: RobotConfig = load_config(
            path=cfg_path if cfg_path.is_file() else None,
            overrides=overrides,
        )

        self.output_dir = Path(self.cfg.control.dataset_raw_dir).expanduser()
        self.staging_root = self.output_dir / "_staging"
        stale_count = cleanup_stale_staging(self.output_dir)
        if stale_count > 0:
            self.get_logger().warn(
                f"Cleaned {stale_count} stale folder(s) from {self.staging_root}"
            )

        self.controller = ArmController(self.cfg.arm)
        self.publisher = self.create_publisher(
            Int32MultiArray, self.cfg.control.ros_topic, 10
        )

        cam: CameraPort = (
            camera_port
            if camera_port is not None
            else OpenCVCameraAdapter(
                source=self.cfg.camera.source,
                width=self.cfg.camera.width,
                height=self.cfg.camera.height,
                fps=self.cfg.camera.fps,
                buffer_size=self.cfg.camera.buffer_size,
                open_timeout_ms=self.cfg.camera.open_timeout_ms,
                read_timeout_ms=self.cfg.camera.read_timeout_ms,
            )
        )
        self.camera_buffer = CameraFrameBuffer(
            camera=cam,
            backoff_min_s=0.05,
            backoff_max_s=1.0,
        )
        self.teleop: TeleopPort = (
            teleop_port if teleop_port is not None else KeyboardTeleopAdapter()
        )

        self._recording: bool = False
        self._returning_home: bool = False
        self._active_writer: Optional[AsyncTakeWriter] = None
        self._record_start_ts: float = 0.0
        self._last_toggle_ts: float = -10.0
        self._enqueued_frames: int = 0
        self._dropped_frames: int = 0
        self._skew_warnings: int = 0
        self._last_skew_warn_ts: float = 0.0
        self._last_cam_warn_ts: float = 0.0
        self._last_status_ts: float = 0.0

    def _publish_angles(self, angles: np.ndarray) -> None:
        msg = Int32MultiArray()
        msg.data = [int(v) for v in angles.tolist()]
        self.publisher.publish(msg)

    def _prompt_user(self, prompt: str) -> str:
        """Read interactive operator input via controlling TTY without ros2 launch buffering."""
        prompt_fn = getattr(self.teleop, "prompt_line", None)
        if callable(prompt_fn):
            return str(prompt_fn(prompt))
        self.teleop.pause()
        try:
            sys.stdout.write(prompt)
            sys.stdout.flush()
            return input()
        finally:
            self.teleop.resume()

    def _start_recording(self, now: float) -> None:
        take_stamp_ms = int(time.time() * 1000)
        staging_dir = self.staging_root / f"take_{take_stamp_ms}"
        writer = AsyncTakeWriter(
            staging_dir=staging_dir, num_joints=self.cfg.arm.num_joints
        )
        writer.start()

        self._active_writer = writer
        self._recording = True
        self._returning_home = False  # Cancel any in-flight 'r' homing on new take
        self._record_start_ts = now
        self._enqueued_frames = 0
        self._dropped_frames = 0
        self._skew_warnings = 0

        print(
            f"\n[REC ●] Recording started -> {staging_dir} "
            "(Press Enter or Space to STOP)\n"
            "[INFO] Key 'r' (Return to Home) is DISABLED while recording.\n",
            flush=True,
        )

    def _discard_active_recording(self) -> None:
        if self._active_writer is not None:
            writer = self._active_writer
            self._active_writer = None
            self._recording = False
            writer.stop_and_flush()
            shutil.rmtree(writer.staging_dir, ignore_errors=True)

    def _stop_and_prompt_commit(self, now: float) -> None:
        if self._active_writer is None:
            return

        writer = self._active_writer
        self._active_writer = None
        self._recording = False

        elapsed_s = max(1e-6, now - self._record_start_ts)
        writer.stop_and_flush()

        written = writer.written_count
        dropped = self._dropped_frames + writer.write_errors
        actual_fps = written / elapsed_s

        print(
            "\n---------------------------------------------------------------------",
            flush=True,
        )
        print(
            f"[DISCARDED] Removed empty/aborted take -> {writer.staging_dir}",
            flush=True,
        )

        if written == 0:
            shutil.rmtree(writer.staging_dir, ignore_errors=True)
            print(
                "[DISCARDED] Zero valid frames captured; staging folder removed.\n"
                "[INFO] Key 'r' (Return to Home) is ENABLED again.\n",
                flush=True,
            )
            return

        print(
            "\n[PROMPT] Save this take to dataset_raw? Type 'y' to save or 'n' to discard, then press Enter.",
            flush=True,
        )
        save_ans = (
            self._prompt_user("Save this take to dataset_raw? [y/N]: ").strip().lower()
        )
        if save_ans not in {"y", "yes"}:
            shutil.rmtree(writer.staging_dir, ignore_errors=True)
            print(
                "[DISCARDED] Take deleted from _staging.\n"
                "[INFO] Key 'r' (Return to Home) is ENABLED again.\n",
                flush=True,
            )
            return

        print(
            "\n[PROMPT] Choose target folder inside dataset_raw:\n"
            "  1) standard (dataset_raw/standard)\n"
            "  2) recover  (dataset_raw/recover)\n"
            "  3) dagger   (dataset_raw/dagger)\n",
            " Type 1/2/3 then press Enter",
            flush=True,
        )
        category_map = {
            "": "standard",
            "1": "standard",
            "standard": "standard",
            "2": "recover",
            "recover": "recover",
            "3": "dagger",
            "dagger": "dagger",
        }
        while True:
            raw_category = (
                self._prompt_user(
                    "Save into folder [1=standard, 2=recover, 3=dagger] [standard]: "
                )
                .strip()
                .lower()
            )
            if raw_category in category_map:
                category = category_map[raw_category]
                break
            print(
                f"[WARN] Invalid folder {raw_category!r}. Enter 1, 2, 3, or standard/recover/dagger.",
                flush=True,
            )

        print(
            "\n[PROMPT] Enter task/mode label (press Enter for default: pick_place).",
            flush=True,
        )
        raw_mode = self._prompt_user(
            "Enter task/mode label (e.g. pick_place, reach, stack) [pick_place]: "
        )
        mode_label = sanitize_mode_label(raw_mode)

        (writer.staging_dir / "mode.txt").write_text(
            mode_label + "\n", encoding="utf-8"
        )
        take_meta = {
            "category": category,
            "mode": mode_label,
            "fps": self.cfg.arm.fps,
            "actual_fps": round(actual_fps, 3),
            "num_frames": written,
            "dropped_frames": dropped,
            "skew_warnings": self._skew_warnings,
            "joint_names": list(self.cfg.arm.joint_names),
            "joint_min": list(self.cfg.arm.joint_min),
            "joint_max": list(self.cfg.arm.joint_max),
            "home_pose": list(self.cfg.arm.home_pose),
            "img_width": self.cfg.camera.width,
            "img_height": self.cfg.camera.height,
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
        }
        (writer.staging_dir / "take_meta.json").write_text(
            json.dumps(take_meta, indent=2) + "\n", encoding="utf-8"
        )

        dest_dir = _next_take_directory(self.output_dir / category)
        shutil.move(str(writer.staging_dir), str(dest_dir))
        print(
            f"[COMMITTED] Promoted take atomically -> {dest_dir} "
            f"(category={category!r}, mode={mode_label!r}, frames={written})\n"
            "[INFO] Key 'r' (Return to Home) is ENABLED again.\n",
            flush=True,
        )

    def run_collection_loop(self) -> None:
        """Execute burst-free monotonic 25 Hz teleop & staged capture loop."""
        fps = self.cfg.arm.fps
        period_s = 1.0 / float(fps)
        half_period_s = 1.0 / (2.0 * float(fps))
        max_stale_skew_s = float(self.cfg.camera.max_frame_age_s)

        self.camera_buffer.start()
        initial_angles = self.controller.reset()
        self._publish_angles(initial_angles)

        print(
            "\n=====================================================================",
            flush=True,
        )
        print("  cheap_arm_act Monotonic 25 Hz Data Collector", flush=True)
        print(
            "=====================================================================",
            flush=True,
        )
        print(
            f"IP Camera URL : {self.cfg.camera.source!r} ({self.cfg.camera.width}x{self.cfg.camera.height} @ {fps} Hz)",
            flush=True,
        )
        print(f"Output dir    : {self.output_dir}", flush=True)
        print(f"ROS topic     : {self.cfg.control.ros_topic}", flush=True)
        print("Hotkeys:", flush=True)
        print("  Enter or Space : Toggle episode recording START / STOP", flush=True)
        print("  w/s, a/d, i/k, j/l : Teleoperate 4-DOF arm", flush=True)
        print(
            "  r              : Return to home_pose (disabled while recording)",
            flush=True,
        )
        print("  q              : Quit collector cleanly", flush=True)
        print(
            "=====================================================================\n",
            flush=True,
        )

        next_tick = time.perf_counter()
        self._returning_home = False

        try:
            while rclpy.ok():
                now = time.perf_counter()
                if now < next_tick:
                    time.sleep(next_tick - now)
                    now = time.perf_counter()

                if now - next_tick > period_s:
                    missed = int((now - next_tick) // period_s)
                    if self._recording:
                        self._dropped_frames += missed
                    next_tick = now + period_s
                else:
                    next_tick += period_s

                tick_ts = now
                keys = self.teleop.poll_keys()

                toggle_requested = False
                quit_requested = False
                motion_keys: list[str] = []

                for ch in keys:
                    if ch in RECORD_TOGGLE_KEYS:
                        toggle_requested = True
                    elif ch == "q":
                        quit_requested = True
                    elif ch == "r":
                        if not self._recording:
                            self._returning_home = True
                    else:
                        motion_keys.append(ch)

                if quit_requested:
                    print("\n[EXIT] Quit requested by operator.", flush=True)
                    break

                if (
                    toggle_requested
                    and (tick_ts - self._last_toggle_ts) >= RECORD_DEBOUNCE_S
                ):
                    self._last_toggle_ts = tick_ts
                    if not self._recording:
                        self._start_recording(tick_ts)
                    else:
                        self._stop_and_prompt_commit(tick_ts)
                        next_tick = time.perf_counter() + period_s
                        self._last_toggle_ts = time.perf_counter()
                        continue

                obs_state = self.controller.get_state()

                if motion_keys:
                    self._returning_home = False
                    action = self.controller.step_from_keys("".join(motion_keys))
                elif self._returning_home and not self._recording:
                    home_target = np.asarray(self.cfg.arm.home_pose, dtype=np.int32)
                    action = self.controller.step_to_target(home_target)
                    if np.array_equal(action, home_target):
                        self._returning_home = False
                else:
                    action = obs_state.copy()

                self._publish_angles(action)

                if self._recording and self._active_writer is not None:
                    cam_ok, frame, frame_ts = self.camera_buffer.get_latest()
                    if not cam_ok or frame is None:
                        self._dropped_frames += 1
                        if tick_ts - self._last_cam_warn_ts >= 1.0:
                            self.get_logger().warn(
                                "IP camera offline/reconnecting during recording; dropping tick."
                            )
                            self._last_cam_warn_ts = tick_ts
                    else:
                        within_half, skew_ms = evaluate_pair_skew(
                            tick_ts, frame_ts, half_period_s
                        )
                        if not within_half:
                            self._skew_warnings += 1
                        if (skew_ms / 1000.0) > max_stale_skew_s:
                            self._dropped_frames += 1
                            if tick_ts - self._last_skew_warn_ts >= 1.0:
                                self.get_logger().warn(
                                    f"Dropped stale frame-state pair (skew={skew_ms:.1f}ms > {max_stale_skew_s * 1000:.1f}ms)"
                                )
                                self._last_skew_warn_ts = tick_ts
                        else:
                            rec = FrameRecord(
                                frame_index=self._enqueued_frames,
                                bgr_frame=frame.copy(),
                                state=obs_state.copy(),
                                action=action.copy(),
                                tick_timestamp_s=tick_ts,
                                frame_timestamp_s=frame_ts,
                                skew_ms=skew_ms,
                            )
                            if self._active_writer.enqueue(rec):
                                self._enqueued_frames += 1
                            else:
                                self._dropped_frames += 1

                if tick_ts - self._last_status_ts >= 0.25:
                    cam_ok, _, _ = self.camera_buffer.get_latest()
                    mode_tag = (
                        f"REC ● frames={self._enqueued_frames} drop={self._dropped_frames}"
                        if self._recording
                        else "IDLE (Enter/Space=Rec)"
                    )
                    cam_tag = "CAM:OK" if cam_ok else "CAM:RECONNECTING"
                    sys.stdout.write(
                        f"\r[{mode_tag}] [{cam_tag}] state={obs_state.tolist()} action={action.tolist()}   "
                    )
                    sys.stdout.flush()
                    self._last_status_ts = tick_ts

        except KeyboardInterrupt:
            print("\n[EXIT] KeyboardInterrupt received.", flush=True)
        finally:
            print(flush=True)
            self._discard_active_recording()
            self.camera_buffer.stop()
            self.teleop.close()


def main(args: list[str] | None = None) -> None:
    """ROS 2 entrypoint for data_collector_node."""
    rclpy.init(args=args)
    node = DataCollectorNode()
    try:
        node.run_collection_loop()
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
