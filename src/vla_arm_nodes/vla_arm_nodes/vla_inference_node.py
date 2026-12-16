# File: src/vla_arm_nodes/vla_arm_nodes/vla_inference_node.py
"""Autonomous 25 Hz 3-thread ROS 2 deployment node with delay compensation & watchdogs."""

from __future__ import annotations

from pathlib import Path
import queue
import threading
import time
from typing import Any, Callable, Generic, Optional, TypeVar

import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from std_msgs.msg import Int32MultiArray

from vla_arm_nodes.adapters import OpenCVCameraAdapter
from vla_arm_nodes.arm_controller import ArmController
from vla_arm_nodes.config_schema import RobotConfig, load_config
from vla_arm_nodes.policy_runner import ACTPolicyRunner, InferenceResult
from vla_arm_nodes.ports import CameraPort

T = TypeVar("T")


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
    """Asynchronous 3-thread 25 Hz VLA inference & dual-side watchdog controller node."""

    def __init__(
        self,
        camera: CameraPort | None = None,
        runner: Any | None = None,
        clock: Callable[[], float] = time.perf_counter,
        config: RobotConfig | None = None,
        start_workers: bool = True,
    ) -> None:
        super().__init__("vla_inference_node")

        # Declare exact ROS 2 parameters passed by deploy.launch.py
        self.declare_parameter("config_path", "")
        self.declare_parameter("camera_source", "")
        self.declare_parameter("model_path", "")
        self.declare_parameter("device", "")
        self.declare_parameter("topic_name", "")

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

        self._controller = ArmController(self._config.arm)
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

        # Shared concurrency & watchdog state
        self._stop_event = threading.Event()
        self._shutdown_lock = threading.Lock()
        self._is_shut_down: bool = False

        self._camera_lock = threading.Lock()
        self._latest_frame: Optional[np.ndarray] = None
        self._latest_frame_ts: float = 0.0
        self._last_submitted_frame_ts: float = 0.0

        self._obs_slot: _LatestSlot[tuple[np.ndarray, np.ndarray, float]] = (
            _LatestSlot()
        )
        self._result_slot: _LatestSlot[InferenceResult] = _LatestSlot()

        self._start_time: float = float(self._mono_clock())
        self._mode: str = "WARMUP_GRACE"
        self._active_result: Optional[InferenceResult] = None
        self._last_valid_ai_time: float = 0.0
        self._nan_fault_active: bool = False
        self._request_runner_reset: bool = False
        self._last_infer_error: str = ""

        self._camera_thread: Optional[threading.Thread] = None
        self._inference_thread: Optional[threading.Thread] = None
        self._control_thread: Optional[threading.Thread] = None

        # Periodic 10 Hz poll timer so rclpy.spin() exits cleanly if stop is requested
        self._lifecycle_timer = self.create_timer(0.1, self._on_lifecycle_poll)

        self.get_logger().info(
            f"Initialized VLAInferenceNode | topic={self._config.control.ros_topic} "
            f"| fps={self._config.arm.fps} | grace={self._grace_period_s:.1f}s "
            f"| cam_wdt={self._camera_timeout_s:.1f}s | ai_wdt={self._ai_timeout_s:.1f}s"
        )

        if start_workers:
            self.start()

    @property
    def mode(self) -> str:
        """Current safety state ('WARMUP_GRACE', 'ACTIVE', or 'HOLD')."""
        return self._mode

    @property
    def controller(self) -> ArmController:
        """Expose ArmController for inspection in tests."""
        return self._controller

    def _on_lifecycle_poll(self) -> None:
        """Trigger clean ROS context shutdown if background stop was requested."""
        if self._stop_event.is_set() and rclpy.ok():
            rclpy.try_shutdown()

    def request_stop(self) -> None:
        """Signal all background worker loops to exit immediately."""
        self._stop_event.set()
        self._obs_slot.wake()
        self._result_slot.wake()

    def start(self) -> None:
        """Start CameraWorker, InferenceWorker, and monotonic 25 Hz ControlLoop threads."""
        if self._camera_thread is not None:
            return
        self._start_time = float(self._mono_clock())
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
        """Transition operational state and log exactly once per state change."""
        if new_mode == self._mode:
            return
        prev_mode = self._mode
        self._mode = new_mode
        if new_mode == "HOLD":
            self.get_logger().warn(f"Watchdog transition {prev_mode} -> HOLD: {reason}")
        else:
            self.get_logger().info(
                f"Control state transition {prev_mode} -> {new_mode}: {reason}"
            )

    def _publish_angles(self, angles: np.ndarray) -> None:
        """Publish 4 integer joint angles (degrees) onto servo_angles."""
        if self._stop_event.is_set() or self._is_shut_down:
            return
        msg = Int32MultiArray()
        msg.data = [int(v) for v in angles.tolist()]
        try:
            self._publisher.publish(msg)
        except Exception:
            pass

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

            if self._request_runner_reset:
                self._request_runner_reset = False
                if hasattr(self._runner, "reset"):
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
        """Execute one deterministic 25 Hz control & watchdog evaluation step."""
        current_now = float(self._mono_clock()) if now is None else float(now)

        with self._camera_lock:
            frame = self._latest_frame
            frame_ts = self._latest_frame_ts

        # Consume freshest valid inference result if available
        latest_res = self._result_slot.get_nowait()
        if (
            latest_res is not None
            and bool(latest_res.valid)
            and bool(np.all(np.isfinite(latest_res.action_chunk)))
        ):
            self._active_result = latest_res
            self._last_valid_ai_time = current_now
            self._nan_fault_active = False

        # Submit latest observation pair (frame, state, obs_ts) to InferenceWorker
        if frame is not None and frame_ts > self._last_submitted_frame_ts:
            self._last_submitted_frame_ts = frame_ts
            self._obs_slot.put_latest((frame, self._controller.get_state(), frame_ts))

        elapsed_startup = current_now - self._start_time
        in_grace = (self._mode == "WARMUP_GRACE") and (
            elapsed_startup < self._grace_period_s
        )

        has_frame = frame is not None and frame_ts > 0.0
        camera_age = (current_now - frame_ts) if has_frame else float("inf")
        camera_ok = has_frame and (camera_age <= self._camera_timeout_s)

        has_result = self._active_result is not None and bool(self._active_result.valid)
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
        else:
            chunk_exhausted = True
            has_unconsumed_obs = False

        nan_fault = self._nan_fault_active
        ai_stalled = (
            has_unconsumed_obs and (ai_age > self._ai_timeout_s) and chunk_exhausted
        )

        if nan_fault:
            self._set_mode("HOLD", "Non-finite (NaN/Inf) model prediction rejected")
            cmd_angles = self._controller.hold_position()
        elif in_grace and (not camera_ok or not has_result):
            # Initial startup grace period: hold safely without false watchdog warnings
            cmd_angles = self._controller.hold_position()
        elif not camera_ok:
            self._request_runner_reset = True
            self._set_mode(
                "HOLD",
                f"Camera stream timeout (age={camera_age:.3f}s > {self._camera_timeout_s:.2f}s)",
            )
            cmd_angles = self._controller.hold_position()
        elif not has_result or ai_stalled:
            self._set_mode(
                "HOLD",
                f"Inference stale and chunk exhausted (ai_age={ai_age:.3f}s > {self._ai_timeout_s:.2f}s)",
            )
            cmd_angles = self._controller.hold_position()
        else:
            assert self._active_result is not None
            self._set_mode("ACTIVE", "Camera stream and ONNX policy healthy")
            idx = self._active_result.select_action_index(current_now, self._period_s)
            target_deg = self._active_result.action_chunk[idx]
            try:
                cmd_angles = self._controller.step_to_target(target_deg)
            except ValueError as exc:
                self._set_mode("HOLD", f"Rejected target command: {exc}")
                cmd_angles = self._controller.hold_position()

        self._publish_angles(cmd_angles)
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
        """Stop worker threads, publish final hold_position(), and release CameraPort."""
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
            for worker in (self._control_thread, self._inference_thread):
                if (
                    worker is not None
                    and worker is not current_thread
                    and worker.is_alive()
                ):
                    worker.join(timeout=0.5)

            try:
                self._camera.release()
            except Exception:
                pass

            if (
                self._camera_thread is not None
                and self._camera_thread is not current_thread
                and self._camera_thread.is_alive()
            ):
                self._camera_thread.join(timeout=0.5)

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
