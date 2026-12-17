# File: src/vla_arm_nodes/vla_arm_nodes/policy_runner.py
"""Zero-allocation ONNX Runtime inference engine for ACT edge deployment.

Pure hexagonal runtime module: ZERO imports of torch, rclpy, serial, or cv2.imshow,
and ZERO import-time file I/O.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import json
from pathlib import Path
import time
from typing import Any

import numpy as np
import onnxruntime as ort

IMAGENET_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)

REQUIRED_METADATA_KEYS: tuple[str, ...] = (
    "schema_version",
    "backbone",
    "img_width",
    "img_height",
    "color_order",
    "num_joints",
    "n_obs_steps",
    "chunk_size",
    "state_mean",
    "state_std",
    "action_mean",
    "action_std",
    "dataset_fingerprint",
)

PROVIDER_PRIORITY: tuple[str, ...] = (
    "TensorrtExecutionProvider",
    "CUDAExecutionProvider",
    "CPUExecutionProvider",
)

IMAGE_INPUT_NAME: str = "observation.images.main"
STATE_INPUT_NAME: str = "observation.state"
ACTION_OUTPUT_NAME: str = "action"


@dataclass(frozen=True, slots=True)
class InferenceResult:
    """Immutable output snapshot produced by a single ACT ONNX forward pass."""

    action_chunk: np.ndarray
    obs_timestamp: float
    latency_ms: float
    valid: bool

    def __post_init__(self) -> None:
        arr = self.action_chunk
        if not isinstance(arr, np.ndarray) or arr.dtype != np.float32:
            arr = np.asarray(arr, dtype=np.float32)
        if arr.flags.writeable:
            arr = arr.copy()
            arr.setflags(write=False)
        object.__setattr__(self, "action_chunk", arr)

    def select_action_index(self, now: float, period_s: float = 0.04) -> int:
        """Compute delay-compensated action step index within [0, chunk_size - 1]."""
        if period_s <= 0.0:
            raise ValueError(f"period_s must be positive, got {period_s}")
        chunk_size = int(self.action_chunk.shape[0])
        if chunk_size <= 0:
            return 0
        elapsed_s = float(now) - float(self.obs_timestamp)
        cursor = int(elapsed_s // float(period_s))
        return min(max(0, cursor), chunk_size - 1)


def _resolve_execution_providers(device: str) -> list[str]:
    """Select ONNX Runtime execution providers in priority order."""
    available = ort.get_available_providers()
    normalized = device.strip().lower()

    if normalized == "auto":
        selected = [p for p in PROVIDER_PRIORITY if p in available]
        return selected if selected else ["CPUExecutionProvider"]

    if normalized in ("cpu", "cpuexecutionprovider"):
        if "CPUExecutionProvider" not in available:
            raise RuntimeError(
                f"CPUExecutionProvider unavailable in ONNX Runtime: {available}"
            )
        return ["CPUExecutionProvider"]

    if normalized in ("cuda", "gpu", "cudaexecutionprovider"):
        if "CUDAExecutionProvider" not in available:
            raise RuntimeError(
                f"CUDAExecutionProvider requested (device={device!r}) but unavailable: {available}"
            )
        return ["CUDAExecutionProvider", "CPUExecutionProvider"]

    if normalized in ("tensorrt", "trt", "tensorrtexecutionprovider"):
        if "TensorrtExecutionProvider" not in available:
            raise RuntimeError(
                f"TensorrtExecutionProvider requested (device={device!r}) but unavailable: {available}"
            )
        providers = ["TensorrtExecutionProvider"]
        if "CUDAExecutionProvider" in available:
            providers.append("CUDAExecutionProvider")
        providers.append("CPUExecutionProvider")
        return providers

    raise ValueError(
        f"Unsupported device={device!r}; expected one of 'auto', 'cpu', 'cuda', 'tensorrt'"
    )


def _parse_1d_float_array(raw: Any, name: str, expected_len: int) -> np.ndarray:
    """Parse JSON string or sequence into a finite 1D float32 NumPy vector."""
    parsed = json.loads(raw) if isinstance(raw, str) else raw
    arr = np.asarray(parsed, dtype=np.float32)
    if arr.shape != (expected_len,):
        raise ValueError(
            f"Normalization stat '{name}' must have shape ({expected_len},), got {arr.shape}"
        )
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"Normalization stat '{name}' contains non-finite values")
    return arr


def _extract_stats_from_dict(
    stats: dict[str, Any], num_joints: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Extract (state_mean, state_std, action_mean, action_std) from flat or nested stats."""
    if all(
        k in stats for k in ("state_mean", "state_std", "action_mean", "action_std")
    ):
        state_mean = _parse_1d_float_array(
            stats["state_mean"], "state_mean", num_joints
        )
        state_std = _parse_1d_float_array(stats["state_std"], "state_std", num_joints)
        action_mean = _parse_1d_float_array(
            stats["action_mean"], "action_mean", num_joints
        )
        action_std = _parse_1d_float_array(
            stats["action_std"], "action_std", num_joints
        )
        return state_mean, state_std, action_mean, action_std

    if "observation.state" in stats and "action" in stats:
        obs_entry = stats["observation.state"]
        act_entry = stats["action"]
        if isinstance(obs_entry, dict) and isinstance(act_entry, dict):
            state_mean = _parse_1d_float_array(
                obs_entry["mean"], "observation.state.mean", num_joints
            )
            state_std = _parse_1d_float_array(
                obs_entry["std"], "observation.state.std", num_joints
            )
            action_mean = _parse_1d_float_array(
                act_entry["mean"], "action.mean", num_joints
            )
            action_std = _parse_1d_float_array(
                act_entry["std"], "action.std", num_joints
            )
            return state_mean, state_std, action_mean, action_std

    raise ValueError(
        "stats dictionary must contain either flat keys "
        "('state_mean', 'state_std', 'action_mean', 'action_std') or nested LeRobot keys "
        "('observation.state', 'action')."
    )


class ACTPolicyRunner:
    """Zero-allocation ONNX Runtime inference engine for 4-DOF ACT manipulation."""

    def __init__(
        self,
        model_path: str | Path,
        img_size: tuple[int, int] = (352, 288),
        num_joints: int = 4,
        n_obs_steps: int = 1,
        stats: dict[str, Any] | None = None,
        device: str = "auto",
        intra_op_num_threads: int = 4,
        strict_stats: bool = True,
    ) -> None:
        resolved_model = Path(model_path).expanduser()
        if not resolved_model.is_file():
            raise FileNotFoundError(f"ONNX model file not found: {resolved_model}")

        if len(img_size) != 2:
            raise ValueError(
                f"img_size must be a 2-tuple (width, height), got {img_size!r}"
            )
        self.img_width: int = int(img_size[0])
        self.img_height: int = int(img_size[1])
        self.num_joints: int = int(num_joints)
        self.n_obs_steps: int = int(n_obs_steps)
        self.strict_stats: bool = bool(strict_stats)
        self._cv2: Any = None

        if self.img_width <= 0 or self.img_height <= 0:
            raise ValueError(
                f"Invalid img_size=({self.img_width}, {self.img_height}); dimensions must be > 0"
            )
        if self.num_joints <= 0:
            raise ValueError(f"num_joints must be > 0, got {self.num_joints}")
        if self.n_obs_steps <= 0:
            raise ValueError(f"n_obs_steps must be > 0, got {self.n_obs_steps}")
        if intra_op_num_threads <= 0:
            raise ValueError(
                f"intra_op_num_threads must be > 0, got {intra_op_num_threads}"
            )

        sess_opts = ort.SessionOptions()
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        sess_opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        sess_opts.enable_cpu_mem_arena = True
        sess_opts.enable_mem_pattern = True
        sess_opts.intra_op_num_threads = int(intra_op_num_threads)
        sess_opts.inter_op_num_threads = 1

        providers = _resolve_execution_providers(device)
        self._session: ort.InferenceSession = ort.InferenceSession(
            str(resolved_model),
            sess_options=sess_opts,
            providers=providers,
        )
        self.active_providers: list[str] = list(self._session.get_providers())
        self.metadata: dict[str, str] = dict(
            self._session.get_modelmeta().custom_metadata_map
        )

        self.chunk_size: int = self._validate_and_load_contract(stats=stats)

        # Pre-compute scalar ImageNet normalization constants per channel: chw[c] * alpha + beta
        self._alpha_scalars: tuple[np.float32, np.float32, np.float32] = (
            np.float32(1.0 / (255.0 * IMAGENET_STD[0])),
            np.float32(1.0 / (255.0 * IMAGENET_STD[1])),
            np.float32(1.0 / (255.0 * IMAGENET_STD[2])),
        )
        self._beta_scalars: tuple[np.float32, np.float32, np.float32] = (
            np.float32(-IMAGENET_MEAN[0] / IMAGENET_STD[0]),
            np.float32(-IMAGENET_MEAN[1] / IMAGENET_STD[1]),
            np.float32(-IMAGENET_MEAN[2] / IMAGENET_STD[2]),
        )
        self._inv_state_std: np.ndarray = (np.float32(1.0) / self._state_std).astype(
            np.float32
        )

        # Pre-allocate all static buffers once in __init__ for zero-allocation hot path
        self._img_buffer: np.ndarray = np.zeros(
            (1, self.n_obs_steps, 3, self.img_height, self.img_width),
            dtype=np.float32,
        )
        self._state_buffer: np.ndarray = np.zeros(
            (1, self.n_obs_steps, self.num_joints),
            dtype=np.float32,
        )
        self._raw_action_buffer: np.ndarray = np.zeros(
            (1, self.chunk_size, self.num_joints),
            dtype=np.float32,
        )
        self._rgb_scratch: np.ndarray = np.empty(
            (self.img_height, self.img_width, 3),
            dtype=np.uint8,
        )
        self._chw_u8_scratch: np.ndarray = np.empty(
            (3, self.img_height, self.img_width),
            dtype=np.uint8,
        )
        self._chw_scratch: np.ndarray = np.empty(
            (3, self.img_height, self.img_width),
            dtype=np.float32,
        )
        self._denorm_action: np.ndarray = np.empty(
            (self.chunk_size, self.num_joints),
            dtype=np.float32,
        )
        self._finite_scratch: np.ndarray = np.empty(
            (self.chunk_size, self.num_joints),
            dtype=np.bool_,
        )
        self._state_vec_scratch: np.ndarray = np.empty(
            (self.num_joints,),
            dtype=np.float32,
        )

        # Pre-allocate static views to eliminate per-tick ndarray view allocations
        self._chw_u8_views: tuple[np.ndarray, np.ndarray, np.ndarray] = (
            self._chw_u8_scratch[0],
            self._chw_u8_scratch[1],
            self._chw_u8_scratch[2],
        )
        self._chw_views: tuple[np.ndarray, np.ndarray, np.ndarray] = (
            self._chw_scratch[0],
            self._chw_scratch[1],
            self._chw_scratch[2],
        )
        self._img_buf_views: tuple[np.ndarray, ...] = tuple(
            self._img_buffer[0, i] for i in range(self.n_obs_steps)
        )
        self._state_buf_views: tuple[np.ndarray, ...] = tuple(
            self._state_buffer[0, i] for i in range(self.n_obs_steps)
        )
        self._raw_action_view: np.ndarray = self._raw_action_buffer[0]

        # Fixed ring-buffer slots for n_obs_steps temporal history without heap churn
        self._obs_img_slots: list[np.ndarray] = [
            np.zeros((3, self.img_height, self.img_width), dtype=np.float32)
            for _ in range(self.n_obs_steps)
        ]
        self._obs_state_slots: list[np.ndarray] = [
            np.zeros((self.num_joints,), dtype=np.float32)
            for _ in range(self.n_obs_steps)
        ]
        self._slot_cursor: int = 0
        self._obs_img_deque: deque[np.ndarray] = deque(maxlen=self.n_obs_steps)
        self._obs_state_deque: deque[np.ndarray] = deque(maxlen=self.n_obs_steps)

        # Bind persistent OrtValue wrappers to static buffers so run_with_iobinding allocates 0 bytes
        self._img_ortvalue: Any = ort.OrtValue.ortvalue_from_numpy(
            self._img_buffer, "cpu", 0
        )
        self._state_ortvalue: Any = ort.OrtValue.ortvalue_from_numpy(
            self._state_buffer, "cpu", 0
        )
        self._action_ortvalue: Any = ort.OrtValue.ortvalue_from_numpy(
            self._raw_action_buffer, "cpu", 0
        )
        self._io_binding: Any = self._session.io_binding()
        self._io_binding.bind_ortvalue_input(IMAGE_INPUT_NAME, self._img_ortvalue)
        self._io_binding.bind_ortvalue_input(STATE_INPUT_NAME, self._state_ortvalue)
        self._io_binding.bind_ortvalue_output(ACTION_OUTPUT_NAME, self._action_ortvalue)

        # Run 6 warm-up passes to trigger JIT/arena initialization, then reset state
        for _ in range(6):
            self._session.run_with_iobinding(self._io_binding)
        self.reset()

    def _validate_and_load_contract(self, stats: dict[str, Any] | None) -> int:
        """Validate ONNX input/output tensors and embedded 13-key metadata."""
        inputs_by_name = {inp.name: inp for inp in self._session.get_inputs()}
        outputs_by_name = {out.name: out for out in self._session.get_outputs()}

        if IMAGE_INPUT_NAME not in inputs_by_name:
            raise ValueError(
                f"ONNX model missing required input '{IMAGE_INPUT_NAME}'; found {list(inputs_by_name)}"
            )
        if STATE_INPUT_NAME not in inputs_by_name:
            raise ValueError(
                f"ONNX model missing required input '{STATE_INPUT_NAME}'; found {list(inputs_by_name)}"
            )
        if ACTION_OUTPUT_NAME not in outputs_by_name:
            raise ValueError(
                f"ONNX model missing required output '{ACTION_OUTPUT_NAME}'; found {list(outputs_by_name)}"
            )

        img_shape = inputs_by_name[IMAGE_INPUT_NAME].shape
        expected_img_tail = (self.n_obs_steps, 3, self.img_height, self.img_width)
        if len(img_shape) != 5:
            raise ValueError(
                f"Expected 5D image tensor [B, n_obs_steps, 3, H, W], got {img_shape}"
            )
        for dim_idx, expected_dim in enumerate(expected_img_tail, start=1):
            actual_dim = img_shape[dim_idx]
            if isinstance(actual_dim, int) and actual_dim != expected_dim:
                raise ValueError(
                    f"Image input shape mismatch at axis {dim_idx}: expected {expected_dim}, got {actual_dim}"
                )

        state_shape = inputs_by_name[STATE_INPUT_NAME].shape
        expected_state_tail = (self.n_obs_steps, self.num_joints)
        if len(state_shape) != 3:
            raise ValueError(
                f"Expected 3D state tensor [B, n_obs_steps, num_joints], got {state_shape}"
            )
        for dim_idx, expected_dim in enumerate(expected_state_tail, start=1):
            actual_dim = state_shape[dim_idx]
            if isinstance(actual_dim, int) and actual_dim != expected_dim:
                raise ValueError(
                    f"State input shape mismatch at axis {dim_idx}: expected {expected_dim}, got {actual_dim}"
                )

        action_shape = outputs_by_name[ACTION_OUTPUT_NAME].shape
        if len(action_shape) != 3:
            raise ValueError(
                f"Expected 3D action tensor [B, chunk_size, num_joints], got {action_shape}"
            )
        if isinstance(action_shape[2], int) and action_shape[2] != self.num_joints:
            raise ValueError(
                f"Action output num_joints mismatch: expected {self.num_joints}, got {action_shape[2]}"
            )

        inferred_chunk_size = (
            int(action_shape[1]) if isinstance(action_shape[1], int) else 15
        )

        if self.strict_stats:
            missing_keys = [k for k in REQUIRED_METADATA_KEYS if k not in self.metadata]
            if missing_keys:
                raise ValueError(
                    f"ONNX model missing required custom_metadata_map keys: {missing_keys}"
                )

            meta_width = int(self.metadata["img_width"])
            meta_height = int(self.metadata["img_height"])
            if meta_width != self.img_width or meta_height != self.img_height:
                raise ValueError(
                    f"Metadata image size ({meta_width}, {meta_height}) != runner img_size ({self.img_width}, {self.img_height})"
                )

            meta_color = str(self.metadata["color_order"]).strip().upper()
            if meta_color != "RGB":
                raise ValueError(
                    f"Metadata color_order must be 'RGB', got {self.metadata['color_order']!r}"
                )

            meta_joints = int(self.metadata["num_joints"])
            if meta_joints != self.num_joints:
                raise ValueError(
                    f"Metadata num_joints={meta_joints} != runner num_joints={self.num_joints}"
                )

            meta_obs_steps = int(self.metadata["n_obs_steps"])
            if meta_obs_steps != self.n_obs_steps:
                raise ValueError(
                    f"Metadata n_obs_steps={meta_obs_steps} != runner n_obs_steps={self.n_obs_steps}"
                )

            meta_chunk = int(self.metadata["chunk_size"])
            if meta_chunk <= 0:
                raise ValueError(
                    f"Metadata chunk_size must be positive, got {meta_chunk}"
                )
            if isinstance(action_shape[1], int) and meta_chunk != action_shape[1]:
                raise ValueError(
                    f"Metadata chunk_size={meta_chunk} != ONNX output chunk_size={action_shape[1]}"
                )
            inferred_chunk_size = meta_chunk

            for text_key in ("schema_version", "backbone", "dataset_fingerprint"):
                if not str(self.metadata[text_key]).strip():
                    raise ValueError(
                        f"Metadata key '{text_key}' must be a non-empty string"
                    )

            meta_stats = _extract_stats_from_dict(self.metadata, self.num_joints)
            if stats is not None:
                ext_stats = _extract_stats_from_dict(stats, self.num_joints)
                for label, meta_vec, ext_vec in zip(
                    ("state_mean", "state_std", "action_mean", "action_std"),
                    meta_stats,
                    ext_stats,
                    strict=True,
                ):
                    if not np.allclose(meta_vec, ext_vec, atol=1e-5):
                        raise ValueError(
                            f"External stats '{label}' disagrees with embedded ONNX metadata (train-serve skew)"
                        )
            state_mean, state_std, action_mean, action_std = meta_stats
        else:
            if stats is not None:
                state_mean, state_std, action_mean, action_std = (
                    _extract_stats_from_dict(stats, self.num_joints)
                )
            elif all(
                k in self.metadata
                for k in ("state_mean", "state_std", "action_mean", "action_std")
            ):
                state_mean, state_std, action_mean, action_std = (
                    _extract_stats_from_dict(self.metadata, self.num_joints)
                )
            else:
                state_mean = np.zeros((self.num_joints,), dtype=np.float32)
                state_std = np.ones((self.num_joints,), dtype=np.float32)
                action_mean = np.zeros((self.num_joints,), dtype=np.float32)
                action_std = np.ones((self.num_joints,), dtype=np.float32)

        self._state_mean: np.ndarray = state_mean.astype(np.float32)
        self._state_std: np.ndarray = np.maximum(
            state_std.astype(np.float32), np.float32(1e-6)
        )
        self._action_mean: np.ndarray = action_mean.astype(np.float32)
        self._action_std: np.ndarray = np.maximum(
            action_std.astype(np.float32), np.float32(1e-6)
        )
        return inferred_chunk_size

    def _ensure_cv2(self) -> Any:
        if self._cv2 is None:
            import cv2  # noqa: PLC0415

            self._cv2 = cv2
        return self._cv2

    def reset(self) -> None:
        """Clear temporal observation history so the next frame pads from t_0."""
        self._obs_img_deque.clear()
        self._obs_state_deque.clear()
        self._slot_cursor = 0
        self._img_buffer.fill(0.0)
        self._state_buffer.fill(0.0)
        self._raw_action_buffer.fill(0.0)

    def predict(
        self,
        raw_bgr: np.ndarray,
        joint_state: np.ndarray,
        obs_timestamp: float = 0.0,
    ) -> InferenceResult:
        """Run zero-allocation preprocessing, ONNX inference, and action denormalization."""
        t0 = time.perf_counter()

        if raw_bgr.ndim != 3 or raw_bgr.shape[2] != 3:
            raise ValueError(f"Expected raw_bgr shape (H, W, 3), got {raw_bgr.shape}")

        if raw_bgr.shape[0] != self.img_height or raw_bgr.shape[1] != self.img_width:
            cv2 = self._ensure_cv2()
            frame_bgr = cv2.resize(
                raw_bgr,
                (self.img_width, self.img_height),
                interpolation=cv2.INTER_AREA,
            )
        else:
            frame_bgr = raw_bgr

        # 1. BGR uint8 (H, W, 3) -> RGB uint8 (3, H, W) into pre-allocated _chw_u8_views
        np.copyto(self._chw_u8_views[0], frame_bgr[:, :, 2])
        np.copyto(self._chw_u8_views[1], frame_bgr[:, :, 1])
        np.copyto(self._chw_u8_views[2], frame_bgr[:, :, 0])

        # 2. Contiguous uint8 -> float32 cast into _chw_scratch (avoids NpyIter 32 KB buffer)
        np.copyto(self._chw_scratch, self._chw_u8_scratch)

        # 3. Fused per-channel scalar ImageNet normalization in-place: chw * alpha + beta
        p0, p1, p2 = self._chw_views
        a0, a1, a2 = self._alpha_scalars
        b0, b1, b2 = self._beta_scalars
        np.multiply(p0, a0, out=p0)
        np.add(p0, b0, out=p0)
        np.multiply(p1, a1, out=p1)
        np.add(p1, b1, out=p1)
        np.multiply(p2, a2, out=p2)
        np.add(p2, b2, out=p2)

        # 4. Normalize joint_state into pre-allocated slot without heap allocation
        if isinstance(joint_state, np.ndarray):
            if joint_state.shape == (self.num_joints,):
                np.copyto(self._state_vec_scratch, joint_state)
            else:
                flat_state = joint_state.ravel()
                if flat_state.shape != (self.num_joints,):
                    raise ValueError(
                        f"Expected joint_state shape ({self.num_joints},), got {joint_state.shape}"
                    )
                np.copyto(self._state_vec_scratch, flat_state)
        else:
            if len(joint_state) != self.num_joints:
                raise ValueError(
                    f"Expected joint_state length {self.num_joints}, got {len(joint_state)}"
                )
            for j_idx, val in enumerate(joint_state):
                self._state_vec_scratch[j_idx] = float(val)

        img_slot = self._obs_img_slots[self._slot_cursor]
        state_slot = self._obs_state_slots[self._slot_cursor]
        self._slot_cursor = (self._slot_cursor + 1) % self.n_obs_steps

        np.copyto(img_slot, self._chw_scratch)
        np.subtract(self._state_vec_scratch, self._state_mean, out=state_slot)
        np.multiply(state_slot, self._inv_state_std, out=state_slot)

        # 5. Update n_obs_steps ring buffer (pad with t_0 on initial frame after reset)
        if len(self._obs_img_deque) == 0:
            for _ in range(self.n_obs_steps):
                self._obs_img_deque.append(img_slot)
                self._obs_state_deque.append(state_slot)
        else:
            self._obs_img_deque.append(img_slot)
            self._obs_state_deque.append(state_slot)

        if self.n_obs_steps == 1:
            np.copyto(self._img_buf_views[0], img_slot)
            np.copyto(self._state_buf_views[0], state_slot)
        else:
            for step_idx, (hist_img, hist_state) in enumerate(
                zip(self._obs_img_deque, self._obs_state_deque, strict=True)
            ):
                np.copyto(self._img_buf_views[step_idx], hist_img)
                np.copyto(self._state_buf_views[step_idx], hist_state)

        # 6. Execute ONNX Runtime forward pass via pre-bound OrtValues and denormalize in-place
        self._session.run_with_iobinding(self._io_binding)

        np.multiply(self._raw_action_view, self._action_std, out=self._denorm_action)
        np.add(self._denorm_action, self._action_mean, out=self._denorm_action)

        np.isfinite(self._denorm_action, out=self._finite_scratch)
        is_valid = bool(self._finite_scratch.all())
        chunk_snapshot = self._denorm_action.copy()
        chunk_snapshot.setflags(write=False)

        latency_ms = (time.perf_counter() - t0) * 1000.0
        return InferenceResult(
            action_chunk=chunk_snapshot,
            obs_timestamp=float(obs_timestamp),
            latency_ms=float(latency_ms),
            valid=is_valid,
        )
