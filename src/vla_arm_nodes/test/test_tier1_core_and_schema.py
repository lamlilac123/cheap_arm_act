# File: src/vla_arm_nodes/test/test_tier1_core_and_schema.py
"""Tier 1: Pydantic v2 schema validation, hexagonal decoupling, ArmController & adapters."""

from __future__ import annotations

import ast
import io
import json
import math
import os
from pathlib import Path
import select
import threading
from types import SimpleNamespace
from typing import Any

import numpy as np
from pydantic import ValidationError
import pytest

from vla_arm_nodes.adapters import (
    KeyboardTeleopAdapter,
    OpenCVCameraAdapter,
    SerialActuatorTransport,
)
from vla_arm_nodes.arm_controller import ArmController
from vla_arm_nodes.config_schema import (
    RESERVED_CONTROL_KEYS,
    ArmConfig,
    CameraConfig,
    RobotConfig,
    SerialConfig,
    load_config,
    resolve_default_config_path,
)
from vla_arm_nodes.ports import ActuatorTransportPort, CameraPort, TeleopPort
from vla_arm_nodes.protocol import encode_packet

PKG_ROOT = Path(__file__).resolve().parent.parent
CORE_DIR = PKG_ROOT / "vla_arm_nodes"
REPO_CONFIG_PATH = PKG_ROOT / "config" / "robot_config.json"


@pytest.fixture(autouse=True)
def clean_vla_arm_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Isolate every test from host or container VLA_ARM_* environment variables."""
    for key in list(os.environ.keys()):
        if key.startswith("VLA_ARM_"):
            monkeypatch.delenv(key, raising=False)


@pytest.fixture()
def repo_config() -> RobotConfig:
    """Dynamically load the canonical repository robot_config.json."""
    assert REPO_CONFIG_PATH.is_file(), f"Missing SSOT config: {REPO_CONFIG_PATH}"
    return load_config(path=REPO_CONFIG_PATH)


def test_hexagonal_core_modules_have_zero_forbidden_imports() -> None:
    """Pure core modules must never import rclpy, serial, torch, or call cv2.imshow."""
    forbidden_roots = {"rclpy", "serial", "torch"}
    core_files = [
        "config_schema.py",
        "ports.py",
        "protocol.py",
        "arm_controller.py",
        "policy_runner.py",
    ]
    for filename in core_files:
        source = (CORE_DIR / filename).read_text(encoding="utf-8")
        tree = ast.parse(source, filename=filename)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root = alias.name.split(".", 1)[0]
                    assert (
                        root not in forbidden_roots
                    ), f"{filename} imports forbidden module {alias.name!r}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                root = node.module.split(".", 1)[0]
                assert (
                    root not in forbidden_roots
                ), f"{filename} imports from forbidden module {node.module!r}"
            elif isinstance(node, ast.Attribute):
                assert (
                    node.attr != "imshow"
                ), f"{filename} must not reference cv2.imshow"
            elif isinstance(node, ast.Name):
                assert node.id != "imshow", f"{filename} must not reference cv2.imshow"


def test_load_repo_robot_config_satisfies_all_invariants(
    repo_config: RobotConfig,
) -> None:
    """Validate real robot_config.json against kinematic, velocity, and timing rules."""
    arm = repo_config.arm
    assert arm.max_step_per_tick is not None
    assert len(arm.joint_names) == arm.num_joints
    assert len(arm.home_pose) == arm.num_joints
    assert len(arm.joint_min) == arm.num_joints
    assert len(arm.joint_max) == arm.num_joints
    assert len(arm.max_step_per_tick) == arm.num_joints

    max_phys_step = math.floor(arm.servo_speed_deg_per_s / float(arm.fps))
    for idx in range(arm.num_joints):
        assert (
            0 <= arm.joint_min[idx] <= arm.home_pose[idx] <= arm.joint_max[idx] <= 180
        )
        assert 1 <= arm.max_step_per_tick[idx] <= max_phys_step

    assert 400 <= arm.pwm_min_us < arm.pwm_max_us <= 2600
    assert (
        repo_config.serial.heartbeat_interval_s * 1000.0
        < repo_config.serial.mcu_watchdog_timeout_ms
    )
    assert repo_config.camera.source.startswith(
        ("http://", "https://", "rtsp://", "rtmp://")
    )


def test_arm_config_auto_derives_sg90_max_step_per_tick() -> None:
    """Omitting max_step_per_tick auto-derives floor(floor(speed / fps) * safety_factor)."""
    cfg = ArmConfig(
        fps=25,
        servo_speed_deg_per_s=600.0,
        velocity_safety_factor=0.5,
        max_step_per_tick=None,
    )
    expected_step = max(1, math.floor(math.floor(600.0 / 25.0) * 0.5))
    assert cfg.max_step_per_tick == [expected_step] * cfg.num_joints

    slow_cfg = ArmConfig(
        fps=50,
        servo_speed_deg_per_s=300.0,
        velocity_safety_factor=0.5,
        max_step_per_tick=None,
    )
    assert slow_cfg.max_step_per_tick == [3] * slow_cfg.num_joints


def test_arm_config_rejects_sg90_velocity_and_angle_violations() -> None:
    """Reject speeds exceeding physical servo rate, inverted bounds, and invalid PWM."""
    with pytest.raises(ValidationError):
        ArmConfig(
            fps=25, servo_speed_deg_per_s=600.0, max_step_per_tick=[25, 12, 12, 12]
        )

    with pytest.raises(ValidationError):
        ArmConfig(
            fps=25, servo_speed_deg_per_s=600.0, max_step_per_tick=[0, 12, 12, 12]
        )

    with pytest.raises(ValidationError):
        ArmConfig(fps=200, servo_speed_deg_per_s=100.0)

    with pytest.raises(ValidationError):
        ArmConfig(joint_min=[0, 95, 10, 0], home_pose=[90, 90, 90, 0])

    with pytest.raises(ValidationError):
        ArmConfig(joint_max=[180, 80, 170, 90], home_pose=[90, 90, 90, 0])

    with pytest.raises(ValidationError):
        ArmConfig(joint_min=[-1, 15, 10, 0])

    with pytest.raises(ValidationError):
        ArmConfig(joint_max=[181, 165, 170, 90])

    with pytest.raises(ValidationError):
        ArmConfig(pwm_min_us=2000, pwm_max_us=1500)

    with pytest.raises(ValidationError):
        ArmConfig(pwm_min_us=300, pwm_max_us=2000)


def test_arm_config_rejects_length_mismatches_and_extra_fields() -> None:
    """Pydantic extra='forbid' and per-joint length checks fail loudly."""
    with pytest.raises(ValidationError):
        ArmConfig.model_validate({"unknown_field": 123})

    with pytest.raises(ValidationError):
        ArmConfig(joint_names=["base", "shoulder", "elbow"])

    with pytest.raises(ValidationError):
        ArmConfig(joint_names=["base", "base", "elbow", "gripper"])

    with pytest.raises(ValidationError):
        ArmConfig(joint_names=["base", " ", "elbow", "gripper"])

    with pytest.raises(ValidationError):
        ArmConfig(home_pose=[90, 90, 90])

    with pytest.raises(ValidationError):
        ArmConfig(joint_min=[0, 15, 10])

    with pytest.raises(ValidationError):
        ArmConfig(joint_max=[180, 165, 170])

    with pytest.raises(ValidationError):
        ArmConfig(max_step_per_tick=[10, 10, 10])


@pytest.mark.parametrize("reserved_key", sorted(RESERVED_CONTROL_KEYS) + ["Q", "R"])
def test_arm_config_rejects_key_map_reserved_collisions(reserved_key: str) -> None:
    """No key_map binding may collide with reserved teleop/control keys."""
    bad_map = {"w": [1, 10], reserved_key: [0, 5]}
    with pytest.raises(ValidationError):
        ArmConfig(key_map=bad_map)


def test_arm_config_rejects_malformed_key_map_entries() -> None:
    """Reject multi-character keys, wrong binding tuple lengths, bad joint index, zero delta."""
    with pytest.raises(ValidationError):
        ArmConfig(key_map={"ww": [0, 5]})

    with pytest.raises(ValidationError):
        ArmConfig(key_map={"w": [0]})

    with pytest.raises(ValidationError):
        ArmConfig(key_map={"w": [4, 5]})

    with pytest.raises(ValidationError):
        ArmConfig(key_map={"w": [0, 0]})


@pytest.mark.parametrize(
    "bad_source",
    [
        0,
        "0",
        "",
        "ftp://192.168.3.105:8081",
        "http://",
        "[http://192.168.3.105:8081](http://192.168.3.105:8081)",
    ],
)
def test_camera_config_rejects_invalid_sources(bad_source: Any) -> None:
    """Camera source must be a plain HTTP/HTTPS/RTSP/RTMP URL string (no USB index 0)."""
    with pytest.raises(ValidationError):
        CameraConfig(source=bad_source)


def test_camera_and_serial_timing_invariants() -> None:
    """Validate backoff ordering and serial heartbeat < MCU watchdog timeout."""
    rtsp_cam = CameraConfig(source="rtsp://192.168.3.105:554/live")
    assert rtsp_cam.source == "rtsp://192.168.3.105:554/live"

    with pytest.raises(ValidationError):
        CameraConfig(reconnect_min_s=2.0, reconnect_max_s=1.0)

    with pytest.raises(ValidationError):
        SerialConfig(reconnect_min_s=2.0, reconnect_max_s=0.5)

    with pytest.raises(ValidationError):
        SerialConfig(heartbeat_interval_s=0.5, mcu_watchdog_timeout_ms=500)


def test_vla_arm_config_path_env_isolation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    repo_config: RobotConfig,
) -> None:
    """VLA_ARM_CONFIG_PATH and VLA_ARM_CONFIG locate JSON without leaking into Pydantic fields."""
    custom_data = repo_config.model_dump()
    custom_data["camera"]["source"] = "http://10.0.0.42:8081"
    custom_data["serial"]["port"] = "/dev/ttyACM9"
    cfg_file = tmp_path / "isolated_robot_config.json"
    cfg_file.write_text(json.dumps(custom_data), encoding="utf-8")

    monkeypatch.setenv("VLA_ARM_CONFIG_PATH", str(cfg_file))
    monkeypatch.setenv("VLA_ARM_CONFIG", str(cfg_file))

    assert resolve_default_config_path() == cfg_file
    loaded = load_config()
    assert loaded.camera.source == "http://10.0.0.42:8081"
    assert loaded.serial.port == "/dev/ttyACM9"


def test_config_precedence_json_env_then_overrides(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    repo_config: RobotConfig,
) -> None:
    """Precedence strictly follows: JSON -> VLA_ARM_* env vars -> explicit overrides."""
    raw = repo_config.model_dump()
    raw["serial"]["port"] = "/dev/ttyUSB0"
    raw["arm"]["fps"] = 25
    cfg_file = tmp_path / "precedence.json"
    cfg_file.write_text(json.dumps(raw), encoding="utf-8")

    monkeypatch.setenv("VLA_ARM_SERIAL_PORT", "/dev/ttyUSB7")
    monkeypatch.setenv("VLA_ARM_ARM__FPS", "20")
    monkeypatch.setenv("VLA_ARM_CAMERA_SOURCE", "http://192.168.1.99:8081")

    env_loaded = load_config(path=cfg_file)
    assert env_loaded.serial.port == "/dev/ttyUSB7"
    assert env_loaded.arm.fps == 20
    assert env_loaded.camera.source == "http://192.168.1.99:8081"

    override_loaded = load_config(
        path=cfg_file,
        overrides={
            "serial_port": "/dev/ttyUSB9",
            "camera": {"source": "rtsp://192.168.1.50:554/stream"},
            "topic_name": "custom_servo_angles",
        },
    )
    assert override_loaded.serial.port == "/dev/ttyUSB9"
    assert override_loaded.camera.source == "rtsp://192.168.1.50:554/stream"
    assert override_loaded.control.ros_topic == "custom_servo_angles"

    with pytest.raises(FileNotFoundError):
        load_config(path=tmp_path / "does_not_exist.json")


def test_arm_controller_reset_and_defensive_copies(repo_config: RobotConfig) -> None:
    """reset() and get_state() return defensive int32 copies matching home_pose."""
    ctrl = ArmController(repo_config.arm)
    expected_home = np.asarray(repo_config.arm.home_pose, dtype=np.int32)

    state = ctrl.get_state()
    assert state.dtype == np.int32
    assert np.array_equal(state, expected_home)

    state[0] = -999
    assert np.array_equal(ctrl.get_state(), expected_home)

    moved = ctrl.step_to_target(expected_home + np.array([10, 5, -5, 10]))
    assert not np.array_equal(moved, expected_home)
    reset_state = ctrl.reset()
    assert np.array_equal(reset_state, expected_home)


def test_arm_controller_step_to_target_velocity_bounds_and_finite_guard(
    repo_config: RobotConfig,
) -> None:
    """step_to_target enforces per-tick step limits, workspace bounds, and rejects NaN/Inf."""
    arm = repo_config.arm
    assert arm.max_step_per_tick is not None
    ctrl = ArmController(arm)
    home = np.asarray(arm.home_pose, dtype=np.int32)
    max_step = np.asarray(arm.max_step_per_tick, dtype=np.int32)
    j_min = np.asarray(arm.joint_min, dtype=np.int32)
    j_max = np.asarray(arm.joint_max, dtype=np.int32)

    # Large positive jump must be clamped by max_step_per_tick on tick 1
    out1 = ctrl.step_to_target(np.array([500.0, 500.0, 500.0, 500.0]))
    expected1 = np.clip(home + max_step, j_min, j_max)
    assert np.array_equal(out1, expected1)

    # Repeated ticks converge cleanly to joint_max without overshooting
    for _ in range(30):
        out = ctrl.step_to_target(np.array([999.0, 999.0, 999.0, 999.0]))
    assert np.array_equal(out, j_max)

    # Reject wrong shape and non-finite targets without mutating state
    snapshot = ctrl.get_state()
    with pytest.raises(ValueError):
        ctrl.step_to_target(np.array([90.0, 90.0]))
    for bad_val in (np.nan, np.inf, -np.inf):
        bad_vec = snapshot.astype(np.float64)
        bad_vec[1] = bad_val
        with pytest.raises(ValueError):
            ctrl.step_to_target(bad_vec)
    assert np.array_equal(ctrl.get_state(), snapshot)


def test_arm_controller_step_from_keys_and_hold_position(
    repo_config: RobotConfig,
) -> None:
    """step_from_keys accumulates & clamps per tick; hold_position never snaps to 0."""
    arm = repo_config.arm
    assert arm.max_step_per_tick is not None
    ctrl = ArmController(arm)
    start = ctrl.reset()

    assert np.array_equal(ctrl.step_from_keys(""), start)
    assert np.array_equal(ctrl.step_from_keys("xyz"), start)

    # Pick first key dynamically from config key_map
    first_key = next(iter(arm.key_map.keys()))
    joint_idx, delta_deg = arm.key_map[first_key]
    stepped = ctrl.step_from_keys(first_key)
    expected_delta = max(
        -arm.max_step_per_tick[joint_idx],
        min(arm.max_step_per_tick[joint_idx], delta_deg),
    )
    expected_val = max(
        arm.joint_min[joint_idx],
        min(arm.joint_max[joint_idx], int(start[joint_idx]) + expected_delta),
    )
    assert int(stepped[joint_idx]) == expected_val

    # Spamming the same key in a single tick cannot exceed max_step_per_tick
    before_spam = ctrl.get_state()
    after_spam = ctrl.step_from_keys(first_key * 20)
    assert (
        abs(int(after_spam[joint_idx]) - int(before_spam[joint_idx]))
        <= (arm.max_step_per_tick[joint_idx])
    )

    # hold_position preserves current non-zero pose idempotently
    held_1 = ctrl.hold_position()
    held_2 = ctrl.hold_position()
    assert np.array_equal(held_1, after_spam)
    assert np.array_equal(held_2, held_1)
    assert not np.all(held_1 == 0)


def test_arm_controller_update_config_clamps_state_and_guards_dof(
    repo_config: RobotConfig,
) -> None:
    """update_config tightens limits live and rejects num_joints changes."""
    ctrl = ArmController(repo_config.arm)
    for _ in range(20):
        ctrl.step_to_target(np.asarray(repo_config.arm.joint_max, dtype=np.float64))

    tight_data = repo_config.arm.model_dump()
    tight_data["joint_min"] = [30, 40, 40, 0]
    tight_data["joint_max"] = [120, 120, 120, 50]
    tight_data["home_pose"] = [90, 90, 90, 10]
    tight_data["max_step_per_tick"] = [5, 5, 5, 5]
    tight_cfg = ArmConfig.model_validate(tight_data)

    ctrl.update_config(tight_cfg)
    assert ctrl.config == tight_cfg
    clamped = ctrl.get_state()
    assert np.all(clamped >= np.asarray(tight_cfg.joint_min, dtype=np.int32))
    assert np.all(clamped <= np.asarray(tight_cfg.joint_max, dtype=np.int32))

    # New max_step_per_tick takes effect immediately
    stepped = ctrl.step_to_target(np.array([30.0, 40.0, 40.0, 0.0]))
    assert np.all(np.abs(stepped - clamped) <= 5)

    three_dof = ArmConfig(
        num_joints=3,
        joint_names=["base", "shoulder", "elbow"],
        home_pose=[90, 90, 90],
        joint_min=[0, 15, 10],
        joint_max=[180, 165, 170],
        max_step_per_tick=[10, 10, 10],
        key_map={"w": [1, 10]},
    )
    with pytest.raises(ValueError):
        ctrl.update_config(three_dof)


def test_opencv_camera_adapter_validation_and_mocked_read() -> None:
    """OpenCVCameraAdapter validates URLs, resizes frames, handles errors & satisfies CameraPort."""
    with pytest.raises(ValueError):
        OpenCVCameraAdapter(source="0")
    with pytest.raises(ValueError):
        OpenCVCameraAdapter(
            source="[http://192.168.3.105:8081](http://192.168.3.105:8081)"
        )
    with pytest.raises(ValueError):
        OpenCVCameraAdapter(source="ftp://192.168.3.105:8081")

    state: dict[str, Any] = {
        "open_ok": True,
        "return_none": False,
        "read_mode": "small",
    }

    class FakeCapture:
        def __init__(self, _url: str) -> None:
            self.opened = bool(state["open_ok"])
            self.released = False
            self.props: dict[int, float] = {}

        def set(self, prop: int, val: float) -> bool:
            self.props[prop] = val
            return True

        def isOpened(self) -> bool:  # noqa: N802
            return self.opened

        def read(self) -> tuple[bool, np.ndarray | None]:
            mode = state["read_mode"]
            if mode == "small":
                return True, np.full((240, 320, 3), 127, dtype=np.uint8)
            if mode == "exact":
                return True, np.full((288, 352, 3), 64, dtype=np.uint8)
            if mode == "fail":
                return False, None
            raise RuntimeError("socket timeout")

        def release(self) -> None:
            self.opened = False
            self.released = True

    def _make_capture(url: str) -> Any:
        if state["return_none"]:
            return None
        return FakeCapture(url)

    fake_cv2 = SimpleNamespace(
        CAP_PROP_BUFFERSIZE=1,
        CAP_PROP_FRAME_WIDTH=2,
        CAP_PROP_FRAME_HEIGHT=3,
        CAP_PROP_FPS=4,
        INTER_AREA=3,
        VideoCapture=_make_capture,
        resize=lambda frame, dsize, interpolation: np.zeros(
            (dsize[1], dsize[0], 3), dtype=frame.dtype
        ),
    )

    cam = OpenCVCameraAdapter(source="http://192.168.3.105:8081", width=352, height=288)
    assert isinstance(cam, CameraPort)
    cam._cv2 = fake_cv2

    # Unopened read returns (False, None, ts)
    ok0, frame0, _ = cam.read()
    assert ok0 is False and frame0 is None

    # Failed open paths
    state["return_none"] = True
    assert cam.open() is False
    state["return_none"] = False
    state["open_ok"] = False
    assert cam.open() is False

    # Healthy open -> small frame auto-resized -> exact frame direct pass
    state["open_ok"] = True
    assert cam.open() is True
    ok, frame, ts = cam.read()
    assert ok is True
    assert frame is not None and frame.shape == (288, 352, 3)
    assert ts > 0.0

    state["read_mode"] = "exact"
    ok_exact, frame_exact, _ = cam.read()
    assert ok_exact is True and frame_exact is not None
    assert frame_exact.shape == (288, 352, 3)

    # Read failure & exception paths
    state["read_mode"] = "fail"
    assert cam.read()[0] is False
    state["read_mode"] = "raise"
    assert cam.read()[0] is False

    # Re-opening releases previous capture cleanly
    state["read_mode"] = "exact"
    assert cam.open() is True

    # Lock contention fallback during release() does not deadlock
    assert cam._io_lock.acquire(timeout=0.1) is True
    try:
        cam.release()
        assert cam._cap is None
    finally:
        cam._io_lock.release()

    ok_after, frame_after, _ = cam.read()
    assert ok_after is False
    assert frame_after is None


def test_serial_and_keyboard_adapters_offline() -> None:
    """SerialActuatorTransport and KeyboardTeleopAdapter satisfy ports cleanly offline."""
    written_frames: list[bytes] = []
    serial_cfg: dict[str, Any] = {"fail_open": False, "fail_write": False}

    class FakeSerial:
        def __init__(self, **_kwargs: Any) -> None:
            if serial_cfg["fail_open"]:
                raise OSError("port busy")
            self.is_open = True
            self.flushed = False

        def write(self, data: bytes) -> int:
            if serial_cfg["fail_write"]:
                raise OSError("write error")
            written_frames.append(bytes(data))
            return len(data)

        def flush(self) -> None:
            self.flushed = True

        def close(self) -> None:
            self.is_open = False

    transport = SerialActuatorTransport(port="/dev/ttyFAKE0", baudrate=115200)
    assert isinstance(transport, ActuatorTransportPort)
    transport._serial_mod = SimpleNamespace(Serial=FakeSerial)

    serial_cfg["fail_open"] = True
    assert transport.send_angles([90, 90, 90, 0]) is False

    serial_cfg["fail_open"] = False
    assert transport.send_angles([90, 90, 90, 0]) is True
    assert transport.open() is True
    assert written_frames == [encode_packet([90, 90, 90, 0])]

    serial_cfg["fail_write"] = True
    assert transport.send_angles([90, 90, 90, 0]) is False
    assert transport._ser is None

    # Non-TTY fallback stream
    teleop = KeyboardTeleopAdapter(stream=io.StringIO(""))
    assert isinstance(teleop, TeleopPort)
    assert teleop.poll_keys() == ""
    teleop.pause()
    teleop.resume()
    teleop.close()
    assert teleop.poll_keys() == ""
    assert teleop.prompt_line("ignored: ") == ""

    # POSIX PTY test exercising termios cbreak/cooked toggling, ANSI filtering & prompt_line
    master_fd, slave_fd = os.openpty()
    slave_file = os.fdopen(slave_fd, "r", encoding="utf-8", closefd=False)
    pty_teleop: KeyboardTeleopAdapter | None = None
    try:
        pty_teleop = KeyboardTeleopAdapter(stream=slave_file)
        assert pty_teleop._fd == slave_fd
        assert pty_teleop._raw_active is True

        # Escape sequence + normal motion keys
        os.write(master_fd, b"\x1b[Aw\x1ba")
        assert pty_teleop.poll_keys() == "wa"

        # Respond only AFTER prompt_line() flushes input and writes the prompt to master_fd
        def _respond_after_prompt() -> None:
            readable, _, _ = select.select([master_fd], [], [], 2.0)
            if readable:
                _ = os.read(master_fd, 64)
                os.write(master_fd, b"yes\n")

        responder = threading.Thread(target=_respond_after_prompt, daemon=True)
        responder.start()
        ans = pty_teleop.prompt_line("Save? ")
        responder.join(timeout=2.0)
        assert ans == "yes"
        assert pty_teleop._raw_active is True

        pty_teleop.close()
        assert pty_teleop.poll_keys() == ""
    finally:
        if pty_teleop is not None:
            pty_teleop.close()
        slave_file.close()
        os.close(slave_fd)
        os.close(master_fd)
