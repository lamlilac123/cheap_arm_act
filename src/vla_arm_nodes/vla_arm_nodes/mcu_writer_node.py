# File: src/vla_arm_nodes/vla_arm_nodes/mcu_writer_node.py
"""Thin ROS 2 node bridging /servo_angles to the ESP32 via latest-only Queue(maxsize=1)."""

from __future__ import annotations

import queue
import signal
import threading
import time
from typing import Optional

import rclpy
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import Int32MultiArray

from vla_arm_nodes.adapters import SerialActuatorTransport
from vla_arm_nodes.config_schema import RobotConfig, load_config
from vla_arm_nodes.ports import ActuatorTransportPort


class MCUWriterNode(Node):
    """Subscribes to servo_angles (Int32MultiArray) and writes CRC-8 frames to ESP32."""

    def __init__(
        self,
        config: Optional[RobotConfig] = None,
        transport: Optional[ActuatorTransportPort] = None,
    ) -> None:
        super().__init__("mcu_writer_node")

        self.declare_parameter("config_path", "")
        self.declare_parameter("serial_port", "")
        self.declare_parameter("baudrate", 0)
        self.declare_parameter("topic_name", "")

        if config is None:
            cfg_path_param = str(self.get_parameter("config_path").value).strip()
            overrides: dict[str, object] = {}
            port_param = str(self.get_parameter("serial_port").value).strip()
            baud_param = int(self.get_parameter("baudrate").value)
            topic_param = str(self.get_parameter("topic_name").value).strip()
            if port_param:
                overrides["serial_port"] = port_param
            if baud_param > 0:
                overrides["baudrate"] = baud_param
            if topic_param:
                overrides["ros_topic"] = topic_param
            config = load_config(path=cfg_path_param or None, overrides=overrides)

        self._config: RobotConfig = config
        self._num_joints: int = self._config.arm.num_joints
        self._last_angles: list[int] = list(self._config.arm.home_pose)
        self._angles_lock = threading.Lock()

        if transport is None:
            transport = SerialActuatorTransport(
                port=self._config.serial.port,
                baudrate=self._config.serial.baudrate,
                timeout_s=self._config.serial.timeout_s,
                write_timeout_s=self._config.serial.write_timeout_s,
                num_joints=self._num_joints,
            )
        self._transport: ActuatorTransportPort = transport

        self._tx_queue: queue.Queue[list[int]] = queue.Queue(maxsize=1)
        self._stop_event = threading.Event()
        self._link_healthy: Optional[bool] = None
        self._packets_sent: int = 0
        self._packets_dropped: int = 0
        self._serial_errors: int = 0

        qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )
        self._sub = self.create_subscription(
            Int32MultiArray,
            self._config.control.ros_topic,
            self._on_servo_angles,
            qos,
        )

        self._writer_thread = threading.Thread(
            target=self._writer_loop,
            name="mcu-serial-writer",
            daemon=True,
        )
        self._writer_thread.start()

        self.get_logger().info(
            f"MCUWriterNode started | topic={self._config.control.ros_topic} "
            f"port={self._config.serial.port} baud={self._config.serial.baudrate}"
        )

    def _enqueue_latest(self, angles: list[int]) -> None:
        """Overwrite any stale queued command so only the freshest target is sent."""
        while True:
            try:
                self._tx_queue.put_nowait(angles)
                return
            except queue.Full:
                try:
                    self._tx_queue.get_nowait()
                    self._packets_dropped += 1
                except queue.Empty:
                    pass

    def _on_servo_angles(self, msg: Int32MultiArray) -> None:
        if len(msg.data) != self._num_joints:
            self.get_logger().warning(
                f"Ignoring servo_angles message with length {len(msg.data)} != {self._num_joints}"
            )
            return

        clamped: list[int] = []
        for idx, raw_val in enumerate(msg.data):
            lo = self._config.arm.joint_min[idx]
            hi = self._config.arm.joint_max[idx]
            clamped.append(max(lo, min(hi, int(raw_val))))

        with self._angles_lock:
            self._last_angles = clamped
        self._enqueue_latest(clamped)

    def _writer_loop(self) -> None:
        backoff_s = self._config.serial.reconnect_min_s
        max_backoff_s = self._config.serial.reconnect_max_s
        heartbeat_s = self._config.serial.heartbeat_interval_s
        last_tx_ts = 0.0

        while not self._stop_event.is_set():
            now = time.perf_counter()
            wait_s = max(0.005, min(0.05, heartbeat_s - (now - last_tx_ts)))
            try:
                angles = self._tx_queue.get(timeout=wait_s)
            except queue.Empty:
                if (time.perf_counter() - last_tx_ts) < heartbeat_s:
                    continue
                with self._angles_lock:
                    angles = list(self._last_angles)

            ok = self._transport.send_angles(angles)
            if ok:
                last_tx_ts = time.perf_counter()
                self._packets_sent += 1
                backoff_s = self._config.serial.reconnect_min_s
                if self._link_healthy is not True:
                    self._link_healthy = True
                    self.get_logger().info(
                        f"MCU serial link active on {self._config.serial.port}"
                    )
            else:
                self._serial_errors += 1
                if self._link_healthy is not False:
                    self._link_healthy = False
                    self.get_logger().warning(
                        f"MCU serial write failed on {self._config.serial.port}; "
                        f"retrying with backoff up to {max_backoff_s:.2f}s"
                    )
                if self._stop_event.wait(timeout=backoff_s):
                    break
                backoff_s = min(max_backoff_s, backoff_s * 2.0)

    def destroy_node(self) -> bool:
        """Stop background writer thread, hold last safe pose, and close serial transport."""
        if not self._stop_event.is_set():
            self._stop_event.set()
            if self._writer_thread.is_alive():
                self._writer_thread.join(timeout=1.0)
            with self._angles_lock:
                final_angles = list(self._last_angles)
            try:
                self._transport.send_angles(final_angles)
            except Exception:
                pass
            try:
                self._transport.close()
            except Exception:
                pass
        return super().destroy_node()


def main(args: Optional[list[str]] = None) -> None:
    """Entry point for mcu_writer_node."""
    rclpy.init(args=args)
    node = MCUWriterNode()

    def _handle_sigterm(signum: int, _frame: object) -> None:
        raise KeyboardInterrupt(f"Received signal {signum}")

    signal.signal(signal.SIGTERM, _handle_sigterm)

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
