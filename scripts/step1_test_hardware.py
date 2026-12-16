# File: scripts/step1_test_hardware.py
"""Automated hardware bring-up gate for serial CRC-8, 4x SG90 polarity, and IP camera FPS."""

from __future__ import annotations

import argparse
from pathlib import Path
import statistics
import sys
import time
from typing import Any

import numpy as np

# Prioritize live source package ahead of any pre-built colcon build/install paths
_REPO_ROOT = Path(__file__).resolve().parent.parent
_PKG_SRC = _REPO_ROOT / "src" / "vla_arm_nodes"
if _PKG_SRC.is_dir():
    if str(_PKG_SRC) in sys.path:
        sys.path.remove(str(_PKG_SRC))
    sys.path.insert(0, str(_PKG_SRC))

from vla_arm_nodes.adapters import OpenCVCameraAdapter, SerialActuatorTransport  # noqa: E402
from vla_arm_nodes.arm_controller import ArmController  # noqa: E402
from vla_arm_nodes.config_schema import (  # noqa: E402
    RobotConfig,
    load_config,
    resolve_default_config_path,
)
from vla_arm_nodes.protocol import (  # noqa: E402
    PACKET_HEADER,
    PACKET_SIZE,
    crc8,
    decode_packet,
    encode_packet,
)

_EXPECTED_POLARITY_NOTES: tuple[str, ...] = (
    "Joint 0 (base): +delta -> positive yaw / counter-clockwise base rotation",
    "Joint 1 (shoulder): +delta -> shoulder lift / forward pitch",
    "Joint 2 (elbow): +delta -> elbow extension / upward pitch",
    "Joint 3 (gripper): +delta -> gripper open toward max angle",
)


def verify_protocol_golden_vectors() -> tuple[bool, str]:
    """Verify binary CRC-8 framing and sliding 0xAA resync via protocol.py."""
    golden_cases: list[tuple[list[int], bytes]] = [
        ([90, 90, 90, 0], bytes.fromhex("AA5A5A5A0063")),
        ([0, 0, 0, 0], bytes.fromhex("AA000000002E")),
        ([180, 180, 180, 180], bytes.fromhex("AAB4B4B4B4B1")),
    ]

    for angles, expected_wire in golden_cases:
        encoded = encode_packet(angles, num_joints=4)
        if len(encoded) != PACKET_SIZE or encoded[0] != PACKET_HEADER:
            return (
                False,
                f"Invalid header/length for {angles}: {encoded.hex(' ').upper()}",
            )
        if encoded != expected_wire:
            return (
                False,
                f"Golden mismatch for {angles}: got {encoded.hex(' ').upper()}, "
                f"expected {expected_wire.hex(' ').upper()}",
            )
        expected_crc = crc8(encoded[:-1])
        if encoded[-1] != expected_crc:
            return (
                False,
                f"CRC mismatch for {angles}: {encoded[-1]:#04x} != {expected_crc:#04x}",
            )

    valid_pkt = encode_packet([90, 90, 90, 0], num_joints=4)
    corrupt_pkt = bytearray(valid_pkt)
    corrupt_pkt[-1] ^= 0xFF
    stream = bytearray(b"\x12\x34" + bytes(corrupt_pkt) + b"\x99" + valid_pkt)
    decoded, consumed = decode_packet(stream, num_joints=4)
    if (
        decoded != [90, 90, 90, 0]
        or len(stream) != 0
        or consumed != len(b"\x12\x34") + 6 + 1 + 6
    ):
        return (
            False,
            f"Resync decode failed: decoded={decoded}, remaining={len(stream)}",
        )

    return True, "All 3 golden CRC-8 vectors and sliding 0xAA resync passed"


def _step_until_target(
    controller: ArmController,
    transport: SerialActuatorTransport,
    target: np.ndarray,
    fps: int,
    max_steps: int = 120,
) -> bool:
    """Smoothly step ArmController to target at control cadence with bounded velocity."""
    period_s = 1.0 / float(fps)
    for _ in range(max_steps):
        t0 = time.perf_counter()
        current = controller.step_to_target(target)
        if not transport.send_angles(current.tolist()):
            return False
        if np.array_equal(current, target):
            return True
        elapsed = time.perf_counter() - t0
        if elapsed < period_s:
            time.sleep(period_s - elapsed)
    return np.array_equal(controller.get_state(), target)


def _hold_with_heartbeats(
    controller: ArmController,
    transport: SerialActuatorTransport,
    duration_s: float,
    heartbeat_interval_s: float,
) -> bool:
    """Maintain keepalive heartbeats (< 500 ms MCU WDT) while holding pose."""
    deadline = time.perf_counter() + duration_s
    pose = controller.get_state().tolist()
    while time.perf_counter() < deadline:
        if not transport.send_angles(pose):
            return False
        remaining = deadline - time.perf_counter()
        if remaining > 0.0:
            time.sleep(min(heartbeat_interval_s, remaining))
    return True


def verify_serial_and_servos(
    cfg: RobotConfig,
    non_interactive: bool = False,
) -> tuple[bool, str]:
    """Verify serial transport latency and safe 4-servo polarity/range motion."""
    transport = SerialActuatorTransport(
        port=cfg.serial.port,
        baudrate=cfg.serial.baudrate,
        timeout_s=cfg.serial.timeout_s,
        write_timeout_s=cfg.serial.write_timeout_s,
        num_joints=cfg.arm.num_joints,
    )

    if not transport.open():
        diag = (
            f"Failed to open serial port {cfg.serial.port!r} @ {cfg.serial.baudrate} baud.\n"
            "  Docker / Host Troubleshooting:\n"
            "  1. On Windows + WSL 2: run `usbipd attach --wsl --busid <BUSID>` on Windows host.\n"
            "  2. Verify `/dev/ttyUSB0` (or `/dev/ttyACM0`) exists on host: `ls -l /dev/ttyUSB* /dev/ttyACM*`.\n"
            "  3. Start hardware overlay: `make hw-prep`\n"
            "  4. Ensure external 5V >= 3A servo power supply shares common GND with ESP32."
        )
        return False, diag

    controller = ArmController(cfg.arm)
    try:
        time.sleep(1.5)

        home_angles = controller.reset().tolist()
        latencies_ms: list[float] = []
        for _ in range(20):
            t0 = time.perf_counter()
            ok = transport.send_angles(home_angles)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            if not ok:
                return (
                    False,
                    f"Serial write failed during latency probe on {cfg.serial.port}",
                )
            latencies_ms.append(dt_ms)
            time.sleep(0.02)

        p95_ms = sorted(latencies_ms)[int(0.95 * (len(latencies_ms) - 1))]
        mean_ms = statistics.mean(latencies_ms)
        print(
            f"[SERIAL] Latency over 20 frames: mean={mean_ms:.2f} ms, "
            f"p95={p95_ms:.2f} ms, max={max(latencies_ms):.2f} ms"
        )
        if p95_ms > 20.0:
            return (
                False,
                f"Serial write p95 latency too high ({p95_ms:.2f} ms > 20.0 ms)",
            )

        sweep_delta = 15
        for j_idx in range(cfg.arm.num_joints):
            j_name = cfg.arm.joint_names[j_idx]
            lo = cfg.arm.joint_min[j_idx]
            hi = cfg.arm.joint_max[j_idx]
            home_val = cfg.arm.home_pose[j_idx]

            pos_target = controller.get_state()
            pos_target[j_idx] = min(hi, home_val + sweep_delta)

            neg_target = controller.get_state()
            neg_target[j_idx] = max(lo, home_val - sweep_delta)

            home_target = np.asarray(cfg.arm.home_pose, dtype=np.int32)

            note = (
                _EXPECTED_POLARITY_NOTES[j_idx]
                if j_idx < len(_EXPECTED_POLARITY_NOTES)
                else f"Joint {j_idx} ({j_name}): +delta -> positive motion"
            )
            print(
                f"[SERVO {j_idx} - {j_name}] Sweeping home({home_val}) -> "
                f"+({pos_target[j_idx]}) -> -({neg_target[j_idx]}) -> home({home_val})"
            )
            print(f"  Expected polarity: {note}")

            if not _step_until_target(controller, transport, pos_target, cfg.arm.fps):
                return (
                    False,
                    f"Serial write error while moving joint {j_idx} ({j_name}) positive",
                )
            if not _hold_with_heartbeats(
                controller, transport, 0.35, cfg.serial.heartbeat_interval_s
            ):
                return False, f"Serial heartbeat error on joint {j_idx} ({j_name})"

            if not _step_until_target(controller, transport, neg_target, cfg.arm.fps):
                return (
                    False,
                    f"Serial write error while moving joint {j_idx} ({j_name}) negative",
                )
            if not _hold_with_heartbeats(
                controller, transport, 0.35, cfg.serial.heartbeat_interval_s
            ):
                return False, f"Serial heartbeat error on joint {j_idx} ({j_name})"

            if not _step_until_target(controller, transport, home_target, cfg.arm.fps):
                return (
                    False,
                    f"Serial write error returning joint {j_idx} ({j_name}) home",
                )

        if not non_interactive and sys.stdin.isatty():
            ans = (
                input(
                    "Confirm all 4 servos moved smoothly with matching +1/-1 polarity? [y/N]: "
                )
                .strip()
                .lower()
            )
            if ans not in {"y", "yes"}:
                return (
                    False,
                    "Operator rejected servo polarity/range check. Adjust wiring or robot_config.json.",
                )

        return (
            True,
            f"Serial ({cfg.serial.port} @ {cfg.serial.baudrate}) & 4-servo sweep verified "
            f"(p95={p95_ms:.2f} ms)",
        )
    finally:
        try:
            home_final = np.asarray(cfg.arm.home_pose, dtype=np.int32)
            _step_until_target(
                controller, transport, home_final, cfg.arm.fps, max_steps=40
            )
        except Exception:
            pass
        transport.close()


def _build_camera_diagnostic(source: str) -> str:
    """Return actionable Docker diagnostic for smartphone HTTP/RTSP IP camera URL."""
    return (
        f"Failed to open smartphone IP camera stream: {source!r}.\n"
        "  IP Camera Troubleshooting:\n"
        "  1. Confirm `docker-compose.hw.yml` is active (`make up-hw`) so `network_mode: host`\n"
        "     allows the container to reach your local LAN subnet.\n"
        "  2. Confirm your iPhone IP camera app is streaming and reachable from host:\n"
        f"       curl -I {source}\n"
        "  3. Update `camera.source` directly inside `src/vla_arm_nodes/config/robot_config.json`\n"
        "     whenever your iPhone IP address changes."
    )


def verify_camera_stream(cfg: RobotConfig, num_frames: int = 75) -> tuple[bool, str]:
    """Verify IP camera open, canonical 352x288 BGR frame shape, and FPS stability."""
    cam = OpenCVCameraAdapter(
        source=cfg.camera.source,
        width=cfg.camera.width,
        height=cfg.camera.height,
        fps=cfg.camera.fps,
        buffer_size=cfg.camera.buffer_size,
        open_timeout_ms=cfg.camera.open_timeout_ms,
        read_timeout_ms=cfg.camera.read_timeout_ms,
    )

    if not cam.open():
        return False, _build_camera_diagnostic(cfg.camera.source)

    try:
        for _ in range(5):
            ok, frame, _ = cam.read()
            if not ok or frame is None:
                return (
                    False,
                    f"IP camera stream stalled during warm-up on source={cfg.camera.source!r}",
                )

        timestamps: list[float] = []
        expected_shape = (cfg.camera.height, cfg.camera.width, 3)
        non_zero_frames = 0

        for idx in range(num_frames):
            ok, frame, ts = cam.read()
            if not ok or frame is None:
                return (
                    False,
                    f"IP camera dropped/failed read at frame {idx + 1}/{num_frames} "
                    f"(source={cfg.camera.source!r})",
                )
            if frame.shape != expected_shape:
                return (
                    False,
                    f"Unexpected frame shape {frame.shape}, expected {expected_shape}",
                )
            if float(np.std(frame)) > 0.5:
                non_zero_frames += 1
            timestamps.append(ts)

        if non_zero_frames == 0:
            return (
                False,
                "IP camera returned completely uniform/blank frames (lens covered or bad stream)",
            )

        elapsed_s = max(1e-6, timestamps[-1] - timestamps[0])
        measured_fps = (len(timestamps) - 1) / elapsed_s
        min_required_fps = 0.80 * float(cfg.camera.fps)

        intervals_ms = [
            (timestamps[i] - timestamps[i - 1]) * 1000.0
            for i in range(1, len(timestamps))
        ]
        p95_dt_ms = sorted(intervals_ms)[int(0.95 * (len(intervals_ms) - 1))]

        print(
            f"[CAMERA] IP URL={cfg.camera.source!r} | Shape={expected_shape} | "
            f"Measured FPS={measured_fps:.2f} (target={cfg.camera.fps}) | "
            f"p95 frame delta={p95_dt_ms:.1f} ms"
        )

        if measured_fps < min_required_fps:
            return (
                False,
                f"IP camera FPS too low: measured {measured_fps:.2f} fps < "
                f"{min_required_fps:.2f} fps (80% of target {cfg.camera.fps} fps)",
            )

        return (
            True,
            f"IP camera verified at {cfg.camera.width}x{cfg.camera.height} @ {measured_fps:.2f} fps "
            f"(p95 dt={p95_dt_ms:.1f} ms)",
        )
    finally:
        cam.release()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for hardware bring-up gate."""
    parser = argparse.ArgumentParser(
        description="Step 1: Verify CRC-8 wire protocol, serial latency, 4x SG90 servos, and IP camera."
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to robot_config.json (defaults to VLA_ARM_CONFIG_PATH or package config)",
    )
    parser.add_argument(
        "--serial-port",
        type=str,
        default=None,
        help="Override serial port (e.g. /dev/ttyUSB0)",
    )
    parser.add_argument(
        "--baudrate",
        type=int,
        default=None,
        help="Override serial baudrate (default 115200)",
    )
    parser.add_argument(
        "--camera-source",
        type=str,
        default=None,
        help="Optional IP camera URL override (defaults to camera.source in robot_config.json)",
    )
    parser.add_argument(
        "--camera-frames",
        type=int,
        default=75,
        help="Number of frames to capture for FPS/stability check (default: 75)",
    )
    parser.add_argument(
        "--skip-serial",
        action="store_true",
        help="Skip physical serial and servo sweep checks",
    )
    parser.add_argument(
        "--skip-camera",
        action="store_true",
        help="Skip physical IP camera stream check",
    )
    parser.add_argument(
        "--non-interactive",
        action="store_true",
        help="Skip interactive [y/N] polarity prompt after servo sweep",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Execute hardware bring-up verification checks and return 0 on PASS, 1 on FAIL."""
    args = parse_args(argv)

    overrides: dict[str, Any] = {}
    if args.serial_port is not None:
        overrides["serial_port"] = args.serial_port
    if args.baudrate is not None:
        overrides["baudrate"] = args.baudrate
    if args.camera_source is not None:
        overrides["camera_source"] = args.camera_source.strip()

    cfg_path = Path(args.config) if args.config else resolve_default_config_path()
    cfg = load_config(
        path=cfg_path if cfg_path.is_file() else None, overrides=overrides
    )

    print("=== cheap_arm_act Hardware Bring-Up Gate (Step 1) ===")
    print(f"Config path   : {cfg_path}")
    print(f"Serial target : {cfg.serial.port} @ {cfg.serial.baudrate} baud")
    print(
        f"IP Camera URL : {cfg.camera.source!r} ({cfg.camera.width}x{cfg.camera.height} @ {cfg.camera.fps} fps)"
    )
    print("-" * 64)

    results: list[tuple[str, bool, str]] = []

    proto_ok, proto_msg = verify_protocol_golden_vectors()
    results.append(("CRC-8 Wire Protocol", proto_ok, proto_msg))

    if not args.skip_serial:
        serial_ok, serial_msg = verify_serial_and_servos(
            cfg, non_interactive=args.non_interactive
        )
        results.append(("Serial & 4x SG90 Servos", serial_ok, serial_msg))
    else:
        results.append(("Serial & 4x SG90 Servos", True, "Skipped (--skip-serial)"))

    if not args.skip_camera:
        cam_ok, cam_msg = verify_camera_stream(
            cfg, num_frames=max(10, args.camera_frames)
        )
        results.append(("IP Camera Stream & FPS", cam_ok, cam_msg))
    else:
        results.append(("IP Camera Stream & FPS", True, "Skipped (--skip-camera)"))

    print("\n=== Bring-Up Summary ===")
    all_passed = True
    for name, passed, detail in results:
        tag = "PASS" if passed else "FAIL"
        print(f"[{tag}] {name}: {detail}")
        if not passed:
            all_passed = False

    if not all_passed:
        print(
            "\nHardware bring-up gate FAILED. Resolve diagnostics above before calibration."
        )
        return 1

    print(
        "\nHardware bring-up gate PASSED. Ready for Step 2 calibration (`make calib`)."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
