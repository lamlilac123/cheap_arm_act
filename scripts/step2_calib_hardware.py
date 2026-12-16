# File: scripts/step2_calib_hardware.py
"""Interactive 25 Hz live joint limit, home pose, and IP camera FPS calibration tool."""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time
from typing import Any

import numpy as np
from pydantic import ValidationError

# Prioritize live source package ahead of any pre-built colcon build/install paths
_REPO_ROOT = Path(__file__).resolve().parent.parent
_PKG_SRC = _REPO_ROOT / "src" / "vla_arm_nodes"
if _PKG_SRC.is_dir():
    if str(_PKG_SRC) in sys.path:
        sys.path.remove(str(_PKG_SRC))
    sys.path.insert(0, str(_PKG_SRC))

from vla_arm_nodes.adapters import (  # noqa: E402
    KeyboardTeleopAdapter,
    OpenCVCameraAdapter,
    SerialActuatorTransport,
)
from vla_arm_nodes.arm_controller import ArmController  # noqa: E402
from vla_arm_nodes.config_schema import (  # noqa: E402
    RobotConfig,
    load_config,
    resolve_default_config_path,
)


def _config_to_dict(cfg: RobotConfig) -> dict[str, Any]:
    """Serialize RobotConfig into clean, human-readable JSON dictionary."""
    return cfg.model_dump(mode="json")


def _atomic_write_json(target_path: Path, payload: dict[str, Any]) -> None:
    """Atomically write formatted JSON with backup of any existing target file."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    if target_path.is_file():
        backup_path = target_path.with_suffix(target_path.suffix + ".bak")
        shutil.copy2(target_path, backup_path)

    serialized = json.dumps(payload, indent=2) + "\n"
    fd, tmp_name = tempfile.mkstemp(
        prefix=".calib_", suffix=".json.tmp", dir=str(target_path.parent)
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(serialized)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, target_path)
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


def validate_and_save_config(
    draft_dict: dict[str, Any],
    target_path: Path,
) -> tuple[bool, RobotConfig | None, str]:
    """Validate draft config through load_config (Pydantic v2) before atomic save."""
    fd, temp_cfg_name = tempfile.mkstemp(prefix=".validate_", suffix=".json")
    temp_cfg_path = Path(temp_cfg_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(draft_dict, handle, indent=2)

        validated_cfg = load_config(path=temp_cfg_path)
        _atomic_write_json(target_path, _config_to_dict(validated_cfg))
        return True, validated_cfg, f"Validated and saved config to {target_path}"
    except (ValidationError, ValueError) as exc:
        return False, None, f"Schema validation rejected config:\n{exc}"
    finally:
        if temp_cfg_path.exists():
            try:
                temp_cfg_path.unlink()
            except OSError:
                pass


def benchmark_camera_with_heartbeats(
    cfg: RobotConfig,
    transport: SerialActuatorTransport,
    controller: ArmController,
    duration_s: float = 3.0,
) -> str:
    """Measure live IP camera FPS and resolution while maintaining MCU keepalive heartbeats."""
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
        return f"[CAM BENCH] Could not open IP camera URL={cfg.camera.source!r}"

    try:
        frames = 0
        dropped = 0
        expected_shape = (cfg.camera.height, cfg.camera.width, 3)
        shape_seen: tuple[int, ...] | None = None
        t_start = time.perf_counter()
        last_hb = t_start

        while True:
            now = time.perf_counter()
            if now - t_start >= duration_s:
                break
            if now - last_hb >= cfg.serial.heartbeat_interval_s:
                transport.send_angles(controller.get_state().tolist())
                last_hb = now

            ok, frame, _ = cam.read()
            if ok and frame is not None:
                frames += 1
                shape_seen = tuple(frame.shape)
            else:
                dropped += 1
                time.sleep(0.01)

        elapsed = max(1e-6, time.perf_counter() - t_start)
        actual_fps = frames / elapsed
        return (
            f"[CAM BENCH] {frames} frames in {elapsed:.2f}s -> {actual_fps:.2f} FPS "
            f"(target={cfg.camera.fps} FPS, dropped={dropped}, shape={shape_seen}, "
            f"expected={expected_shape})"
        )
    finally:
        cam.release()


def _print_banner(cfg: RobotConfig, target_path: Path) -> None:
    """Display interactive calibration hotkeys and current joint parameters."""
    print("\n=====================================================================")
    print("  cheap_arm_act Live 25 Hz Hardware Calibration (Step 2)")
    print("=====================================================================")
    print(f"Target config file : {target_path}")
    print(f"Serial link        : {cfg.serial.port} @ {cfg.serial.baudrate} baud")
    print(
        f"IP Camera URL      : {cfg.camera.source!r} ({cfg.camera.width}x{cfg.camera.height} @ {cfg.camera.fps} fps)"
    )
    print("Controls:")
    print(
        "  1 / 2 / 3 / 4 : Select active joint (0=base, 1=shoulder, 2=elbow, 3=gripper)"
    )
    print("  w/s, a/d, i/k, j/l : Jog joints smoothly (uses config key_map)")
    print(
        "  + or = / -    : Increase / decrease active joint max_step_per_tick (+/- 1 deg)"
    )
    print("  [             : Set active joint_min = current angle")
    print("  ]             : Set active joint_max = current angle")
    print("  H             : Set active joint home_pose = current angle")
    print("  h             : Set ALL joints home_pose = current angles")
    print("  r             : Smoothly return arm to home_pose")
    print("  c             : Run 3.0s live IP camera FPS & resolution benchmark")
    print("  p             : Preview full JSON config & run dry schema validation")
    print(
        "  v or S        : Validate via Pydantic schema & atomically save robot_config.json"
    )
    print("  ?             : Reprint this controls guide")
    print("  q             : Quit calibration safely")
    print("=====================================================================\n")


def _format_status_line(
    draft: dict[str, Any],
    current_angles: np.ndarray,
    selected_joint: int,
    loop_hz: float,
    max_cols: int | None = None,
) -> str:
    """Format a guaranteed single-line live telemetry readout that never wraps."""
    if max_cols is None:
        cols = shutil.get_terminal_size(fallback=(120, 24)).columns
        budget = max(40, cols - 1)
    else:
        budget = max(40, int(max_cols))

    arm = draft["arm"]
    names = arm["joint_names"]

    # Tier 1: Full readout (fits wide terminals >= ~140 cols)
    full_parts: list[str] = []
    for idx, name in enumerate(names):
        marker = "*" if idx == selected_joint else " "
        full_parts.append(
            f"{marker}{idx}:{name}={int(current_angles[idx]):3d}"
            f"[{arm['joint_min'][idx]}..{arm['home_pose'][idx]}..{arm['joint_max'][idx]}]"
            f"(step={arm['max_step_per_tick'][idx]})"
        )
    full_line = f"[{loop_hz:4.1f}Hz] " + " | ".join(full_parts)
    if len(full_line) <= budget:
        return full_line

    # Tier 2: Compact readout (fits standard 115-139 col terminals with full [min..home..max] & step)
    compact_parts: list[str] = []
    for idx, name in enumerate(names):
        marker = "*" if idx == selected_joint else ""
        short_name = str(name)[:4]
        compact_parts.append(
            f"{marker}{idx}:{short_name}={int(current_angles[idx]):3d}"
            f"[{arm['joint_min'][idx]}..{arm['home_pose'][idx]}..{arm['joint_max'][idx]}]"
            f"s{arm['max_step_per_tick'][idx]}"
        )
    compact_line = f"[{loop_hz:4.1f}Hz] " + " | ".join(compact_parts)
    if len(compact_line) <= budget:
        return compact_line

    # Tier 3: Ultra-compact readout (fits narrow 80-col terminals)
    ultra_parts: list[str] = []
    for idx in range(len(names)):
        marker = "*" if idx == selected_joint else ""
        ultra_parts.append(
            f"{marker}J{idx}:{int(current_angles[idx])}"
            f"[{arm['joint_min'][idx]}..{arm['joint_max'][idx]}]s{arm['max_step_per_tick'][idx]}"
        )
    ultra_line = f"[{loop_hz:4.1f}Hz] " + " ".join(ultra_parts)
    if len(ultra_line) <= budget:
        return ultra_line

    return ultra_line[: budget - 3] + "..."


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for live hardware calibration."""
    parser = argparse.ArgumentParser(
        description="Step 2: Interactive 25 Hz calibration of home_pose, joint bounds, and step limits."
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to robot_config.json to load and save",
    )
    parser.add_argument(
        "--serial-port",
        type=str,
        default=None,
        help="Override serial port (e.g. /dev/ttyUSB0)",
    )
    parser.add_argument(
        "--camera-source",
        type=str,
        default=None,
        help="Optional IP camera URL override (defaults to camera.source in robot_config.json)",
    )
    parser.add_argument(
        "--benchmark-seconds",
        type=float,
        default=3.0,
        help="Duration in seconds for 'c' camera FPS benchmark (default: 3.0)",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Run live 25 Hz interactive calibration loop."""
    args = parse_args(argv)

    target_path = (
        Path(args.config).expanduser() if args.config else resolve_default_config_path()
    )
    overrides: dict[str, Any] = {}
    if args.serial_port is not None:
        overrides["serial_port"] = args.serial_port
    if args.camera_source is not None:
        overrides["camera_source"] = args.camera_source.strip()

    cfg = load_config(
        path=target_path if target_path.is_file() else None, overrides=overrides
    )
    draft: dict[str, Any] = _config_to_dict(cfg)

    transport = SerialActuatorTransport(
        port=cfg.serial.port,
        baudrate=cfg.serial.baudrate,
        timeout_s=cfg.serial.timeout_s,
        write_timeout_s=cfg.serial.write_timeout_s,
        num_joints=cfg.arm.num_joints,
    )
    serial_connected = transport.open()
    if not serial_connected:
        print(
            f"[WARN] Could not open serial port {cfg.serial.port!r}. "
            "Running in dry-run calibration mode (angles will still be simulated & validated)."
        )
    else:
        time.sleep(1.5)

    controller = ArmController(cfg.arm)
    teleop = KeyboardTeleopAdapter()

    selected_joint = 0
    returning_home = False
    period_s = 1.0 / float(cfg.arm.fps)
    next_tick = time.perf_counter()
    last_heartbeat = 0.0
    last_print = 0.0
    measured_hz = float(cfg.arm.fps)
    prev_tick_ts = next_tick

    max_phys_step = max(
        1, math.floor(cfg.arm.servo_speed_deg_per_s / float(cfg.arm.fps))
    )

    _print_banner(cfg, target_path)

    try:
        while True:
            now = time.perf_counter()
            if now < next_tick:
                time.sleep(next_tick - now)
                now = time.perf_counter()

            dt = max(1e-6, now - prev_tick_ts)
            prev_tick_ts = now
            measured_hz = 0.9 * measured_hz + 0.1 * (1.0 / dt)

            if now - next_tick > period_s:
                next_tick = now + period_s
            else:
                next_tick += period_s

            keys = teleop.poll_keys()
            teleop_motion_keys: list[str] = []

            for ch in keys:
                if ch == "q":
                    print("\nExiting calibration...")
                    return 0
                if ch == "?":
                    _print_banner(RobotConfig.model_validate(draft), target_path)
                elif ch in {"1", "2", "3", "4"}:
                    idx = int(ch) - 1
                    if idx < cfg.arm.num_joints:
                        selected_joint = idx
                        print(
                            f"\n[SELECT] Active joint -> {selected_joint} "
                            f"({draft['arm']['joint_names'][selected_joint]})"
                        )
                elif ch in {"+", "="}:
                    cur_step = int(draft["arm"]["max_step_per_tick"][selected_joint])
                    new_step = min(max_phys_step, cur_step + 1)
                    draft["arm"]["max_step_per_tick"][selected_joint] = new_step
                    updated_cfg = RobotConfig.model_validate(draft)
                    controller.update_config(updated_cfg.arm)
                    print(
                        f"\n[STEP] Joint {selected_joint} max_step_per_tick = {new_step} "
                        f"(physical limit={max_phys_step})"
                    )
                elif ch == "-":
                    cur_step = int(draft["arm"]["max_step_per_tick"][selected_joint])
                    new_step = max(1, cur_step - 1)
                    draft["arm"]["max_step_per_tick"][selected_joint] = new_step
                    updated_cfg = RobotConfig.model_validate(draft)
                    controller.update_config(updated_cfg.arm)
                    print(
                        f"\n[STEP] Joint {selected_joint} max_step_per_tick = {new_step}"
                    )
                elif ch == "[":
                    cur_angle = int(controller.get_state()[selected_joint])
                    candidate = copy.deepcopy(draft)
                    candidate["arm"]["joint_min"][selected_joint] = cur_angle
                    if candidate["arm"]["home_pose"][selected_joint] < cur_angle:
                        candidate["arm"]["home_pose"][selected_joint] = cur_angle
                    try:
                        updated_cfg = RobotConfig.model_validate(candidate)
                        draft = _config_to_dict(updated_cfg)
                        controller.update_config(updated_cfg.arm)
                        print(
                            f"\n[BOUNDS] Joint {selected_joint} joint_min set to {cur_angle} deg"
                        )
                    except ValidationError as exc:
                        print(f"\n[REJECTED] Invalid joint_min={cur_angle}: {exc}")
                elif ch == "]":
                    cur_angle = int(controller.get_state()[selected_joint])
                    candidate = copy.deepcopy(draft)
                    candidate["arm"]["joint_max"][selected_joint] = cur_angle
                    if candidate["arm"]["home_pose"][selected_joint] > cur_angle:
                        candidate["arm"]["home_pose"][selected_joint] = cur_angle
                    try:
                        updated_cfg = RobotConfig.model_validate(candidate)
                        draft = _config_to_dict(updated_cfg)
                        controller.update_config(updated_cfg.arm)
                        print(
                            f"\n[BOUNDS] Joint {selected_joint} joint_max set to {cur_angle} deg"
                        )
                    except ValidationError as exc:
                        print(f"\n[REJECTED] Invalid joint_max={cur_angle}: {exc}")
                elif ch == "H":
                    cur_angle = int(controller.get_state()[selected_joint])
                    candidate = copy.deepcopy(draft)
                    candidate["arm"]["home_pose"][selected_joint] = cur_angle
                    try:
                        updated_cfg = RobotConfig.model_validate(candidate)
                        draft = _config_to_dict(updated_cfg)
                        controller.update_config(updated_cfg.arm)
                        print(
                            f"\n[HOME] Joint {selected_joint} home_pose set to {cur_angle} deg"
                        )
                    except ValidationError as exc:
                        print(f"\n[REJECTED] Invalid home_pose={cur_angle}: {exc}")
                elif ch == "h":
                    cur_angles = [int(x) for x in controller.get_state().tolist()]
                    candidate = copy.deepcopy(draft)
                    candidate["arm"]["home_pose"] = cur_angles
                    try:
                        updated_cfg = RobotConfig.model_validate(candidate)
                        draft = _config_to_dict(updated_cfg)
                        controller.update_config(updated_cfg.arm)
                        print(f"\n[HOME] All joints home_pose set to {cur_angles}")
                    except ValidationError as exc:
                        print(f"\n[REJECTED] Invalid home_pose={cur_angles}: {exc}")
                elif ch == "r":
                    returning_home = True
                    print(
                        f"\n[HOMING] Moving smoothly to {draft['arm']['home_pose']}..."
                    )
                elif ch == "c":
                    print("\n[CAM BENCH] Running live IP camera FPS benchmark...")
                    bench_msg = benchmark_camera_with_heartbeats(
                        cfg=RobotConfig.model_validate(draft),
                        transport=transport,
                        controller=controller,
                        duration_s=max(1.0, args.benchmark_seconds),
                    )
                    print(bench_msg)
                    next_tick = time.perf_counter() + period_s
                elif ch == "p":
                    print("\n--- Current Validated Config Preview ---")
                    try:
                        preview_cfg = RobotConfig.model_validate(draft)
                        print(json.dumps(_config_to_dict(preview_cfg), indent=2))
                    except ValidationError as exc:
                        print(f"[INVALID] {exc}")
                elif ch in {"v", "S"}:
                    ok, saved_cfg, msg = validate_and_save_config(draft, target_path)
                    print(f"\n[{'SAVED' if ok else 'ERROR'}] {msg}")
                    if ok and saved_cfg is not None:
                        cfg = saved_cfg
                        draft = _config_to_dict(saved_cfg)
                        controller.update_config(saved_cfg.arm)
                else:
                    teleop_motion_keys.append(ch)

            if teleop_motion_keys:
                returning_home = False
                angles = controller.step_from_keys("".join(teleop_motion_keys))
            elif returning_home:
                home_target = np.asarray(draft["arm"]["home_pose"], dtype=np.int32)
                angles = controller.step_to_target(home_target)
                if np.array_equal(angles, home_target):
                    returning_home = False
            else:
                angles = controller.get_state()

            if serial_connected and (
                teleop_motion_keys
                or returning_home
                or (now - last_heartbeat >= cfg.serial.heartbeat_interval_s)
            ):
                transport.send_angles(angles.tolist())
                last_heartbeat = now

            if now - last_print >= 0.20:
                status = _format_status_line(draft, angles, selected_joint, measured_hz)
                sys.stdout.write(f"\r\x1b[2K{status}")
                sys.stdout.flush()
                last_print = now

    finally:
        print()
        if serial_connected:
            try:
                home_target = np.asarray(draft["arm"]["home_pose"], dtype=np.int32)
                for _ in range(40):
                    cur = controller.step_to_target(home_target)
                    transport.send_angles(cur.tolist())
                    if np.array_equal(cur, home_target):
                        break
                    time.sleep(period_s)
            except Exception:
                pass
            transport.close()
        teleop.close()


if __name__ == "__main__":
    sys.exit(main())
