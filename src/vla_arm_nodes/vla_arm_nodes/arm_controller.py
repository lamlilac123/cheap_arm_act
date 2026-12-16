"""Pure open-loop robotic arm state, velocity-clamping, and bounds controller.

Pure hexagonal core module: zero imports of rclpy, serial, cv2, or torch, and zero
import-time file I/O.
"""

from __future__ import annotations

import numpy as np

from vla_arm_nodes.config_schema import ArmConfig


class ArmController:
    """Deterministic open-loop joint state controller enforcing velocity & workspace limits."""

    def __init__(self, config: ArmConfig) -> None:
        self._config: ArmConfig = config
        self._joint_min: np.ndarray = np.asarray(config.joint_min, dtype=np.int32)
        self._joint_max: np.ndarray = np.asarray(config.joint_max, dtype=np.int32)
        self._home_pose: np.ndarray = np.asarray(config.home_pose, dtype=np.int32)
        assert config.max_step_per_tick is not None
        self._max_step: np.ndarray = np.asarray(
            config.max_step_per_tick, dtype=np.int32
        )
        self._state: np.ndarray = self._home_pose.copy()

    @property
    def config(self) -> ArmConfig:
        """Return the active ArmConfig."""
        return self._config

    def reset(self) -> np.ndarray:
        """Reset internal joint state directly to the configured home_pose."""
        self._state = self._home_pose.copy()
        return self._state.copy()

    def get_state(self) -> np.ndarray:
        """Return a defensive copy of the current integer joint angles (degrees)."""
        return self._state.copy()

    def hold_position(self) -> np.ndarray:
        """Hold current safe joint angles within workspace bounds (never snaps to 0 deg)."""
        self._state = np.clip(self._state, self._joint_min, self._joint_max).astype(
            np.int32
        )
        return self._state.copy()

    def step_from_keys(self, key_str: str) -> np.ndarray:
        """Apply teleop key deltas for one control tick with per-tick velocity & bounds clamping."""
        if not key_str:
            return self._state.copy()

        net_delta = np.zeros(self._config.num_joints, dtype=np.int32)
        has_motion = False
        for ch in key_str:
            binding = self._config.key_map.get(ch)
            if binding is not None:
                joint_idx, delta_deg = binding
                net_delta[joint_idx] += int(delta_deg)
                has_motion = True

        if not has_motion:
            return self._state.copy()

        clamped_delta = np.clip(net_delta, -self._max_step, self._max_step)
        next_state = np.clip(
            self._state + clamped_delta, self._joint_min, self._joint_max
        )
        self._state = next_state.astype(np.int32)
        return self._state.copy()

    def step_to_target(self, target_angles: np.ndarray) -> np.ndarray:
        """Step smoothly toward target_angles while enforcing velocity & mechanical limits."""
        target_f = np.asarray(target_angles, dtype=np.float64)
        if target_f.shape != (self._config.num_joints,):
            raise ValueError(
                f"Expected target_angles shape ({self._config.num_joints},), got {target_f.shape}"
            )
        if not np.all(np.isfinite(target_f)):
            raise ValueError("Rejected non-finite (NaN/Inf) target_angles")

        target_int = np.rint(target_f).astype(np.int32)
        target_bounded = np.clip(target_int, self._joint_min, self._joint_max)
        delta = np.clip(target_bounded - self._state, -self._max_step, self._max_step)
        next_state = np.clip(self._state + delta, self._joint_min, self._joint_max)
        self._state = next_state.astype(np.int32)
        return self._state.copy()

    def update_config(self, config: ArmConfig) -> None:
        """Hot-update ArmConfig (e.g. during live calibration) and clamp current state."""
        if config.num_joints != self._config.num_joints:
            raise ValueError(
                f"Cannot change num_joints from {self._config.num_joints} to {config.num_joints}"
            )
        assert config.max_step_per_tick is not None
        self._config = config
        self._joint_min = np.asarray(config.joint_min, dtype=np.int32)
        self._joint_max = np.asarray(config.joint_max, dtype=np.int32)
        self._home_pose = np.asarray(config.home_pose, dtype=np.int32)
        self._max_step = np.asarray(config.max_step_per_tick, dtype=np.int32)
        self._state = np.clip(self._state, self._joint_min, self._joint_max).astype(
            np.int32
        )
