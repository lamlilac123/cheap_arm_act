# File: src/vla_arm_nodes/vla_arm_nodes/config_schema.py
"""Validated Pydantic v2 configuration schema and layered loader (JSON -> ENV -> CLI/ROS).

Pure hexagonal core module: zero imports of rclpy, serial, cv2, or torch, and zero
import-time file I/O.
"""

from __future__ import annotations

import copy
import json
import math
import os
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

NUM_JOINTS: int = 4
DEFAULT_JOINT_NAMES: tuple[str, ...] = ("base", "shoulder", "elbow", "gripper")
DEFAULT_HOME_POSE: list[int] = [90, 90, 90, 0]
DEFAULT_JOINT_MIN: list[int] = [0, 15, 10, 0]
DEFAULT_JOINT_MAX: list[int] = [180, 165, 170, 90]
DEFAULT_FPS: int = 25
SERVO_SPEED_DEG_PER_S: float = 600.0
VELOCITY_SAFETY_FACTOR: float = 0.5
DEFAULT_MAX_STEP_PER_TICK: list[int] = [12, 12, 12, 15]
PWM_FREQ_HZ: int = 50
PWM_MIN_US: int = 500
PWM_MAX_US: int = 2500

DEFAULT_CAMERA_URL: str = "http://192.168.3.105:8081"
ALLOWED_CAMERA_SCHEMES: tuple[str, ...] = ("http", "https", "rtsp", "rtmp")
IMG_WIDTH: int = 352
IMG_HEIGHT: int = 288
IMG_CHANNELS: int = 3

STARTUP_GRACE_PERIOD_S: float = 3.0
CAMERA_TIMEOUT_S: float = 1.2
AI_TIMEOUT_S: float = 1.0
HEARTBEAT_INTERVAL_S: float = 0.15
MCU_WATCHDOG_TIMEOUT_MS: int = 500

RESERVED_CONTROL_KEYS: frozenset[str] = frozenset(
    {"\n", "\r", " ", "q", "r", "1", "2", "3", "4", "+", "-", "="}
)

_CONFIG_PATH_ENV_VARS: frozenset[str] = frozenset(
    {"VLA_ARM_CONFIG_PATH", "VLA_ARM_CONFIG"}
)

DEFAULT_KEY_MAP: dict[str, list[int]] = {
    "w": [1, 10],
    "s": [1, -10],
    "a": [0, 10],
    "d": [0, -10],
    "i": [2, 10],
    "k": [2, -10],
    "j": [3, 15],
    "l": [3, -15],
}


def _default_key_map() -> dict[str, list[int]]:
    return {k: list(v) for k, v in DEFAULT_KEY_MAP.items()}


class ArmConfig(BaseModel):
    """Kinematic, velocity, PWM, and teleop key-binding configuration for the 4-DOF arm."""

    model_config = ConfigDict(extra="forbid", validate_assignment=True)

    num_joints: int = Field(default=NUM_JOINTS, ge=1, le=16)
    joint_names: list[str] = Field(default_factory=lambda: list(DEFAULT_JOINT_NAMES))
    home_pose: list[int] = Field(default_factory=lambda: list(DEFAULT_HOME_POSE))
    joint_min: list[int] = Field(default_factory=lambda: list(DEFAULT_JOINT_MIN))
    joint_max: list[int] = Field(default_factory=lambda: list(DEFAULT_JOINT_MAX))
    fps: int = Field(default=DEFAULT_FPS, ge=1, le=200)
    servo_speed_deg_per_s: float = Field(
        default=SERVO_SPEED_DEG_PER_S, gt=0.0, le=5000.0
    )
    velocity_safety_factor: float = Field(
        default=VELOCITY_SAFETY_FACTOR, gt=0.0, le=1.0
    )
    max_step_per_tick: list[int] | None = Field(default=None)
    pwm_min_us: int = Field(default=PWM_MIN_US, ge=400, le=2600)
    pwm_max_us: int = Field(default=PWM_MAX_US, ge=400, le=2600)
    pwm_freq_hz: int = Field(default=PWM_FREQ_HZ, ge=40, le=400)
    key_map: dict[str, list[int]] = Field(default_factory=_default_key_map)

    @field_validator("joint_names")
    @classmethod
    def _validate_joint_names(cls, value: list[str]) -> list[str]:
        cleaned = [name.strip() for name in value]
        if any(not name for name in cleaned):
            raise ValueError("joint_names entries must be non-empty strings")
        if len(set(cleaned)) != len(cleaned):
            raise ValueError("joint_names must be unique")
        return cleaned

    @model_validator(mode="after")
    def _validate_invariants(self) -> ArmConfig:
        n = self.num_joints
        if len(self.joint_names) != n:
            raise ValueError(
                f"len(joint_names)={len(self.joint_names)} != num_joints={n}"
            )
        if len(self.home_pose) != n:
            raise ValueError(f"len(home_pose)={len(self.home_pose)} != num_joints={n}")
        if len(self.joint_min) != n:
            raise ValueError(f"len(joint_min)={len(self.joint_min)} != num_joints={n}")
        if len(self.joint_max) != n:
            raise ValueError(f"len(joint_max)={len(self.joint_max)} != num_joints={n}")

        for i in range(n):
            lo = self.joint_min[i]
            hi = self.joint_max[i]
            home = self.home_pose[i]
            if lo < 0 or hi > 180:
                raise ValueError(
                    f"Joint {i} ({self.joint_names[i]}) bounds [{lo}, {hi}] must lie in [0, 180]"
                )
            if not (lo <= home <= hi):
                raise ValueError(
                    f"Joint {i} ({self.joint_names[i]}) violates joint_min <= home_pose <= joint_max: "
                    f"{lo} <= {home} <= {hi}"
                )

        max_physical_step = math.floor(self.servo_speed_deg_per_s / float(self.fps))
        if max_physical_step < 1:
            raise ValueError(
                f"servo_speed_deg_per_s ({self.servo_speed_deg_per_s}) / fps ({self.fps}) < 1 deg/tick"
            )

        if self.max_step_per_tick is None:
            safe_step = max(
                1, math.floor(max_physical_step * self.velocity_safety_factor)
            )
            object.__setattr__(self, "max_step_per_tick", [safe_step] * n)

        assert self.max_step_per_tick is not None
        if len(self.max_step_per_tick) != n:
            raise ValueError(
                f"len(max_step_per_tick)={len(self.max_step_per_tick)} != num_joints={n}"
            )
        for i, step in enumerate(self.max_step_per_tick):
            if not (1 <= step <= max_physical_step):
                raise ValueError(
                    f"Joint {i} max_step_per_tick={step} outside [1, {max_physical_step}] "
                    f"(floor({self.servo_speed_deg_per_s} / {self.fps}))"
                )

        if not (400 <= self.pwm_min_us < self.pwm_max_us <= 2600):
            raise ValueError(
                f"PWM pulse bounds must satisfy 400 <= pwm_min_us ({self.pwm_min_us}) < "
                f"pwm_max_us ({self.pwm_max_us}) <= 2600"
            )

        for key, binding in self.key_map.items():
            if len(key) != 1:
                raise ValueError(f"key_map key {key!r} must be a single character")
            if key in RESERVED_CONTROL_KEYS or key.lower() in RESERVED_CONTROL_KEYS:
                raise ValueError(
                    f"key_map key {key!r} collides with reserved control keys {sorted(RESERVED_CONTROL_KEYS)}"
                )
            if len(binding) != 2:
                raise ValueError(
                    f"key_map[{key!r}]={binding!r} must be [joint_index, delta_deg]"
                )
            joint_idx, delta_deg = binding
            if not (0 <= joint_idx < n):
                raise ValueError(
                    f"key_map[{key!r}] joint_index={joint_idx} out of range [0, {n - 1}]"
                )
            if delta_deg == 0:
                raise ValueError(f"key_map[{key!r}] delta_deg must be non-zero")

        return self


class SerialConfig(BaseModel):
    """UART/USB-Serial transport and MCU watchdog timing configuration."""

    model_config = ConfigDict(extra="forbid", validate_assignment=True)

    port: str = Field(default="/dev/ttyUSB0", min_length=1)
    baudrate: int = Field(default=115200, ge=9600, le=2000000)
    timeout_s: float = Field(default=0.05, gt=0.0, le=5.0)
    write_timeout_s: float = Field(default=0.05, gt=0.0, le=5.0)
    reconnect_min_s: float = Field(default=0.1, gt=0.0, le=5.0)
    reconnect_max_s: float = Field(default=1.0, gt=0.0, le=30.0)
    heartbeat_interval_s: float = Field(default=HEARTBEAT_INTERVAL_S, gt=0.0, le=2.0)
    mcu_watchdog_timeout_ms: int = Field(
        default=MCU_WATCHDOG_TIMEOUT_MS, ge=100, le=10000
    )

    @model_validator(mode="after")
    def _validate_serial_timing(self) -> SerialConfig:
        if self.reconnect_min_s > self.reconnect_max_s:
            raise ValueError(
                f"reconnect_min_s ({self.reconnect_min_s}) > reconnect_max_s ({self.reconnect_max_s})"
            )
        if self.heartbeat_interval_s * 1000.0 >= float(self.mcu_watchdog_timeout_ms):
            raise ValueError(
                f"heartbeat_interval_s ({self.heartbeat_interval_s}s) must be shorter than "
                f"mcu_watchdog_timeout_ms ({self.mcu_watchdog_timeout_ms}ms)"
            )
        return self


class CameraConfig(BaseModel):
    """Smartphone HTTP/RTSP IP camera capture configuration (configured in robot_config.json)."""

    model_config = ConfigDict(extra="forbid", validate_assignment=True)

    source: str = Field(default=DEFAULT_CAMERA_URL, min_length=1)
    width: int = Field(default=IMG_WIDTH, ge=32, le=3840)
    height: int = Field(default=IMG_HEIGHT, ge=32, le=2160)
    fps: int = Field(default=DEFAULT_FPS, ge=1, le=120)
    buffer_size: int = Field(default=1, ge=1, le=16)
    open_timeout_ms: int = Field(default=2000, ge=100, le=30000)
    read_timeout_ms: int = Field(default=1000, ge=50, le=10000)
    max_frame_age_s: float = Field(default=0.35, gt=0.02, le=2.0)
    reconnect_min_s: float = Field(default=0.1, gt=0.0, le=5.0)
    reconnect_max_s: float = Field(default=1.0, gt=0.0, le=30.0)

    @field_validator("source")
    @classmethod
    def _validate_ip_camera_url(cls, value: Any) -> str:
        if not isinstance(value, str):
            raise ValueError(
                "camera.source must be an IP camera URL string in robot_config.json "
                "(e.g. 'http://192.168.3.105:8081'); local USB camera indices (e.g. 0) are not supported."
            )
        cleaned = value.strip()
        if "[" in cleaned or "](" in cleaned:
            raise ValueError(
                f"camera.source={value!r} contains Markdown link syntax; "
                "use a plain URL string such as 'http://192.168.3.105:8081'."
            )
        parsed = urlparse(cleaned)
        if parsed.scheme.lower() not in ALLOWED_CAMERA_SCHEMES or not parsed.hostname:
            raise ValueError(
                f"camera.source={value!r} must be a valid HTTP/RTSP IP camera URL "
                "(e.g. 'http://192.168.3.105:8081')."
            )
        return cleaned

    @model_validator(mode="after")
    def _validate_camera_timing(self) -> CameraConfig:
        if self.reconnect_min_s > self.reconnect_max_s:
            raise ValueError(
                f"reconnect_min_s ({self.reconnect_min_s}) > reconnect_max_s ({self.reconnect_max_s})"
            )
        return self


class ControlConfig(BaseModel):
    """Runtime orchestration, watchdog timeouts, dataset paths, and ONNX settings."""

    model_config = ConfigDict(
        extra="forbid", validate_assignment=True, protected_namespaces=()
    )

    ros_topic: str = Field(default="servo_angles", min_length=1)
    startup_grace_period_s: float = Field(
        default=STARTUP_GRACE_PERIOD_S, ge=0.0, le=30.0
    )
    camera_timeout_s: float = Field(default=CAMERA_TIMEOUT_S, gt=0.0, le=10.0)
    ai_timeout_s: float = Field(default=AI_TIMEOUT_S, gt=0.0, le=10.0)
    n_obs_steps: int = Field(default=1, ge=1, le=8)
    chunk_size: int = Field(default=15, ge=1, le=100)
    exec_chunk_steps: int | None = Field(default=None, ge=1, le=100)
    max_idle_run: int = Field(default=3, ge=1, le=100)
    model_path: str = Field(
        default="src/vla_arm_nodes/models/cheap_arm_act.onnx", min_length=1
    )
    dataset_raw_dir: str = Field(default="dataset_raw", min_length=1)
    lerobot_dataset_dir: str = Field(default="lerobot_dataset", min_length=1)
    device: str = Field(default="auto", min_length=1)
    intra_op_num_threads: int = Field(default=4, ge=1, le=64)

    @model_validator(mode="after")
    def _validate_exec_chunk_steps(self) -> ControlConfig:
        if self.exec_chunk_steps is None:
            object.__setattr__(self, "exec_chunk_steps", self.chunk_size)
        assert self.exec_chunk_steps is not None
        if not (self.max_idle_run < self.exec_chunk_steps < self.chunk_size):
            raise ValueError(
                f"Must satisfy max_idle_run ({self.max_idle_run}) < "
                f"exec_chunk_steps ({self.exec_chunk_steps}) < "
                f"chunk_size ({self.chunk_size})"
            )
        return self


class RobotConfig(BaseModel):
    """Root validated system configuration (Single Source of Truth)."""

    model_config = ConfigDict(extra="forbid", validate_assignment=True)

    arm: ArmConfig = Field(default_factory=ArmConfig)
    serial: SerialConfig = Field(default_factory=SerialConfig)
    camera: CameraConfig = Field(default_factory=CameraConfig)
    control: ControlConfig = Field(default_factory=ControlConfig)


_FLAT_OVERRIDE_ROUTES: dict[str, tuple[str, str]] = {
    "num_joints": ("arm", "num_joints"),
    "joint_names": ("arm", "joint_names"),
    "home_pose": ("arm", "home_pose"),
    "joint_min": ("arm", "joint_min"),
    "joint_max": ("arm", "joint_max"),
    "fps": ("arm", "fps"),
    "servo_speed_deg_per_s": ("arm", "servo_speed_deg_per_s"),
    "velocity_safety_factor": ("arm", "velocity_safety_factor"),
    "max_step_per_tick": ("arm", "max_step_per_tick"),
    "pwm_min_us": ("arm", "pwm_min_us"),
    "pwm_max_us": ("arm", "pwm_max_us"),
    "pwm_freq_hz": ("arm", "pwm_freq_hz"),
    "key_map": ("arm", "key_map"),
    "serial_port": ("serial", "port"),
    "port": ("serial", "port"),
    "baudrate": ("serial", "baudrate"),
    "heartbeat_interval_s": ("serial", "heartbeat_interval_s"),
    "mcu_watchdog_timeout_ms": ("serial", "mcu_watchdog_timeout_ms"),
    "camera_source": ("camera", "source"),
    "camera_url": ("camera", "source"),
    "width": ("camera", "width"),
    "height": ("camera", "height"),
    "max_frame_age_s": ("camera", "max_frame_age_s"),
    "ros_topic": ("control", "ros_topic"),
    "topic_name": ("control", "ros_topic"),
    "startup_grace_period_s": ("control", "startup_grace_period_s"),
    "camera_timeout_s": ("control", "camera_timeout_s"),
    "ai_timeout_s": ("control", "ai_timeout_s"),
    "n_obs_steps": ("control", "n_obs_steps"),
    "chunk_size": ("control", "chunk_size"),
    "exec_chunk_steps": ("control", "exec_chunk_steps"),
    "max_idle_run": ("control", "max_idle_run"),
    "model_path": ("control", "model_path"),
    "dataset_raw_dir": ("control", "dataset_raw_dir"),
    "lerobot_dataset_dir": ("control", "lerobot_dataset_dir"),
    "device": ("control", "device"),
    "intra_op_num_threads": ("control", "intra_op_num_threads"),
}


def _parse_env_scalar(raw: str) -> Any:
    trimmed = raw.strip()
    if trimmed == "":
        return ""
    try:
        return json.loads(trimmed)
    except json.JSONDecodeError:
        return trimmed


def _deep_merge(
    base: dict[str, Any],
    updates: dict[str, Any],
    *,
    _is_root: bool = True,
) -> dict[str, Any]:
    merged = copy.deepcopy(base)
    for key, val in updates.items():
        if val is None:
            continue
        if _is_root and key in _FLAT_OVERRIDE_ROUTES and not isinstance(val, dict):
            section, field = _FLAT_OVERRIDE_ROUTES[key]
            merged.setdefault(section, {})
            if isinstance(merged[section], dict):
                merged[section][field] = copy.deepcopy(val)
            continue
        if isinstance(val, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], val, _is_root=False)
        else:
            merged[key] = copy.deepcopy(val)
    return merged


def _collect_env_overrides() -> dict[str, Any]:
    env_data: dict[str, Any] = {}
    prefix = "VLA_ARM_"
    for env_key, raw_val in os.environ.items():
        if not env_key.startswith(prefix) or env_key in _CONFIG_PATH_ENV_VARS:
            continue
        suffix = env_key[len(prefix) :].lower()
        if not suffix:
            continue
        parsed_val = _parse_env_scalar(raw_val)
        if "__" in suffix:
            section, field = suffix.split("__", 1)
            env_data.setdefault(section, {})[field] = parsed_val
        elif suffix in _FLAT_OVERRIDE_ROUTES and not isinstance(parsed_val, dict):
            section, field = _FLAT_OVERRIDE_ROUTES[suffix]
            env_data.setdefault(section, {})[field] = parsed_val
        else:
            env_data[suffix] = parsed_val
    return env_data


def resolve_default_config_path() -> Path:
    """Resolve the default path to robot_config.json without performing import-time I/O."""
    for env_name in ("VLA_ARM_CONFIG_PATH", "VLA_ARM_CONFIG"):
        env_cfg = os.environ.get(env_name, "").strip()
        if env_cfg:
            return Path(env_cfg).expanduser()

    here = Path(__file__).resolve()
    candidates = [
        here.parent.parent / "config" / "robot_config.json",
        Path.cwd() / "src" / "vla_arm_nodes" / "config" / "robot_config.json",
        Path.cwd() / "config" / "robot_config.json",
    ]
    for parent in here.parents:
        share_candidate = (
            parent / "share" / "vla_arm_nodes" / "config" / "robot_config.json"
        )
        candidates.append(share_candidate)

    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return candidates[0]


def load_config(
    path: str | Path | None = None,
    overrides: dict[str, Any] | None = None,
) -> RobotConfig:
    """Load and validate RobotConfig with precedence: JSON -> VLA_ARM_* env -> overrides."""
    raw_config: dict[str, Any] = {}

    if path is not None:
        cfg_path = Path(path).expanduser()
        if not cfg_path.is_file():
            raise FileNotFoundError(f"Configuration file not found: {cfg_path}")
        raw_config = json.loads(cfg_path.read_text(encoding="utf-8"))
    else:
        default_path = resolve_default_config_path()
        if default_path.is_file():
            raw_config = json.loads(default_path.read_text(encoding="utf-8"))

    env_overrides = _collect_env_overrides()
    if env_overrides:
        raw_config = _deep_merge(raw_config, env_overrides, _is_root=True)

    if overrides:
        raw_config = _deep_merge(raw_config, overrides, _is_root=True)

    return RobotConfig.model_validate(raw_config)
