# File: scripts/step4_train_act.py
"""Step 4: Physics-safe augmentation, --overfit-n gate, GPU AMP/EMA ACT training & ONNX export.

lệnh train overfit(kaggle notebooks) để test trước khi thu đầy đủ:
!python3 /kaggle/working/step4_train_act.py \
  --dataset-dir /kaggle/input/cheap-arm-dataset/lerobot_dataset \
  --output-dir /kaggle/working/overfit_out \
  --onnx-out /kaggle/working/cheap_arm_act_overfit.onnx \
  --overfit-n 3 \
  --cache-in-ram


lệnh train đầy đủ cả dataset:
!python3 /kaggle/working/step4_train_act.py \
  --dataset-dir /kaggle/input/cheap-arm-dataset/lerobot_dataset \
  --output-dir /kaggle/working/act_outputs \
  --onnx-out /kaggle/working/cheap_arm_act.onnx \
  --cache-in-ram
"""

from __future__ import annotations

import argparse
from collections import OrderedDict
import copy
import inspect
import json
import math
import os
from pathlib import Path
import random
import sys
import time
from typing import Any

import cv2

cv2.setNumThreads(0)

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import onnx  # type: ignore[import-untyped]  # noqa: E402
import onnxruntime as ort  # type: ignore[import-untyped]  # noqa: E402
import pyarrow.parquet as pq  # type: ignore[import-untyped]  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from torch.utils.data import DataLoader, Dataset  # noqa: E402
from torchvision.models import (  # type: ignore[import-untyped]  # noqa: E402
    MobileNet_V3_Small_Weights,
    mobilenet_v3_small,
)

_REPO_ROOT = Path(__file__).resolve().parent.parent
_PKG_SRC = _REPO_ROOT / "src" / "vla_arm_nodes"
if _PKG_SRC.is_dir():
    if str(_PKG_SRC) in sys.path:
        sys.path.remove(str(_PKG_SRC))
    sys.path.insert(0, str(_PKG_SRC))

try:
    from vla_arm_nodes.config_schema import (  # noqa: E402
        load_config,
        resolve_default_config_path,
    )

    _HAS_CONFIG_SCHEMA = True
except ImportError:
    _HAS_CONFIG_SCHEMA = False

CHUNKS_SIZE: int = 1000
VIDEO_KEY: str = "observation.images.main"
IMAGENET_MEAN: np.ndarray = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD: np.ndarray = np.array([0.229, 0.224, 0.225], dtype=np.float32)
MIN_DEV_SHM_MB: float = 256.0
MAX_RAM_CACHE_FRACTION: float = 0.65


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch RNGs deterministically."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _worker_init_fn(worker_id: int) -> None:
    """Initialize per-worker RNGs and enforce zero OpenCV worker threads."""
    cv2.setNumThreads(0)
    worker_seed = torch.initial_seed() % (2**32)
    random.seed(worker_seed + worker_id)
    np.random.seed(worker_seed + worker_id)


def check_dev_shm_mb() -> float | None:
    """Return available /dev/shm size in MB on Linux, or None if unavailable."""
    if not sys.platform.startswith("linux"):
        return None
    shm_path = Path("/dev/shm")
    if not shm_path.exists():
        return None
    try:
        st = os.statvfs(str(shm_path))
        return float(st.f_bavail * st.f_frsize) / (1024.0 * 1024.0)
    except OSError:
        return None


def resolve_safe_num_workers(
    requested_workers: int | None,
    cache_in_ram: bool,
    allow_workers_with_ram_cache: bool = False,
) -> int:
    """Select safe DataLoader worker count with Linux /dev/shm guard (< 256 MB -> 0)."""
    if cache_in_ram and not allow_workers_with_ram_cache:
        return 0
    if requested_workers is None:
        cpu_count = os.cpu_count() or 2
        if cache_in_ram and allow_workers_with_ram_cache:
            if cpu_count >= 4:
                workers = min(4, cpu_count - 1)
            elif cpu_count >= 2:
                workers = cpu_count
            else:
                workers = 0
        else:
            workers = min(4, max(0, cpu_count // 2))
    else:
        workers = max(0, int(requested_workers))

    if workers > 0:
        shm_mb = check_dev_shm_mb()
        if shm_mb is not None and shm_mb < MIN_DEV_SHM_MB:
            print(
                f"[SHM GUARD] /dev/shm available={shm_mb:.1f} MB < {MIN_DEV_SHM_MB:.0f} MB "
                f"-> falling back to num_workers=0 to prevent Docker Bus error."
            )
            return 0
    return workers


def get_available_ram_bytes() -> int | None:
    """Read MemAvailable in bytes from /proc/meminfo on Linux."""
    meminfo = Path("/proc/meminfo")
    if meminfo.is_file():
        try:
            for line in meminfo.read_text(encoding="utf-8").splitlines():
                if line.startswith("MemAvailable:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        return int(parts[1]) * 1024
        except (OSError, ValueError):
            pass
    try:
        pages = os.sysconf("SC_AVPHYS_PAGES")
        page_size = os.sysconf("SC_PAGE_SIZE")
        if isinstance(pages, int) and isinstance(page_size, int) and pages > 0:
            return pages * page_size
    except (ValueError, OSError, AttributeError):
        pass
    return None


def check_ram_cache_safety(
    total_frames: int,
    img_height: int,
    img_width: int,
    max_fraction: float = MAX_RAM_CACHE_FRACTION,
) -> tuple[bool, float, float]:
    """Check whether caching all RGB frames fits within <= 65% of available RAM."""
    est_bytes = int(total_frames * img_height * img_width * 3 * 1.15)
    avail_bytes = get_available_ram_bytes()
    est_mb = est_bytes / (1024.0 * 1024.0)
    if avail_bytes is None or avail_bytes <= 0:
        return False, est_mb, 0.0
    avail_mb = avail_bytes / (1024.0 * 1024.0)
    is_safe = est_bytes <= int(avail_bytes * max_fraction)
    return is_safe, est_mb, avail_mb


def _prepare_images_on_device(
    imgs: torch.Tensor,
    img_scale: torch.Tensor,
    img_bias: torch.Tensor,
) -> torch.Tensor:
    """Convert uint8 [B, T, H, W, 3] batches to ImageNet-normalized float32 [B, T, 3, H, W]."""
    if imgs.dtype == torch.uint8:
        x = imgs.permute(0, 1, 4, 2, 3).to(dtype=torch.float32)
        return x.mul_(img_scale).add_(img_bias)
    return imgs


def resolve_runtime_settings(
    config_arg: str | None,
    dataset_dir_arg: str | None,
    onnx_out_arg: str | None,
) -> dict[str, Any]:
    """Resolve config parameters from robot_config.json with standalone dataset fallback."""
    cfg = None
    if _HAS_CONFIG_SCHEMA:
        cfg_path = (
            Path(config_arg).expanduser()
            if config_arg is not None
            else resolve_default_config_path()
        )
        if cfg_path.is_file():
            cfg = load_config(path=cfg_path)

    if cfg is not None:
        dataset_dir = Path(
            dataset_dir_arg if dataset_dir_arg else cfg.control.lerobot_dataset_dir
        ).expanduser()
        onnx_out = Path(
            onnx_out_arg if onnx_out_arg else cfg.control.model_path
        ).expanduser()
        return {
            "dataset_dir": dataset_dir,
            "onnx_out": onnx_out,
            "img_width": int(cfg.camera.width),
            "img_height": int(cfg.camera.height),
            "num_joints": int(cfg.arm.num_joints),
            "joint_names": list(cfg.arm.joint_names),
            "joint_min": [float(x) for x in cfg.arm.joint_min],
            "joint_max": [float(x) for x in cfg.arm.joint_max],
            "n_obs_steps": int(cfg.control.n_obs_steps),
            "chunk_size": int(cfg.control.chunk_size),
            "fps": int(cfg.arm.fps),
        }

    # Standalone fallback (e.g., Kaggle/Colab with only lerobot_dataset/ attached)
    dataset_dir = Path(
        dataset_dir_arg if dataset_dir_arg else "lerobot_dataset"
    ).expanduser()
    onnx_out = Path(
        onnx_out_arg if onnx_out_arg else "src/vla_arm_nodes/models/cheap_arm_act.onnx"
    ).expanduser()

    img_width = 352
    img_height = 288
    num_joints = 4
    joint_names = ["base", "shoulder", "elbow", "gripper"]
    fps = 25
    n_obs_steps = 1
    chunk_size = 15

    info_path = dataset_dir / "meta" / "info.json"
    if info_path.is_file():
        info = json.loads(info_path.read_text(encoding="utf-8"))
        fps = int(info.get("fps", fps))
        n_obs_steps = int(info.get("n_obs_steps", n_obs_steps))
        chunk_size = int(info.get("chunk_size", chunk_size))
        features = info.get("features", {})
        vid_shape = features.get(VIDEO_KEY, {}).get("shape")
        if isinstance(vid_shape, list) and len(vid_shape) >= 2:
            img_height = int(vid_shape[0])
            img_width = int(vid_shape[1])
        state_feat = features.get("observation.state", {})
        if isinstance(state_feat.get("shape"), list) and state_feat["shape"]:
            num_joints = int(state_feat["shape"][0])
        if (
            isinstance(state_feat.get("names"), list)
            and len(state_feat["names"]) == num_joints
        ):
            joint_names = [str(n) for n in state_feat["names"]]

    return {
        "dataset_dir": dataset_dir,
        "onnx_out": onnx_out,
        "img_width": img_width,
        "img_height": img_height,
        "num_joints": num_joints,
        "joint_names": joint_names,
        "joint_min": [0.0, 15.0, 10.0, 0.0][:num_joints],
        "joint_max": [180.0, 165.0, 170.0, 90.0][:num_joints],
        "n_obs_steps": n_obs_steps,
        "chunk_size": chunk_size,
        "fps": fps,
    }


class RobotArmAugmenter:
    """Physics-safe indoor tabletop augmentation with shared n_obs_steps parameters.

    Strictly forbids horizontal flips or large rotations that invert 4-DOF joint kinematics.
    Supports `only="<step_name>"` for isolated pre-training visual sanity grids.
    """

    STEP_NAMES: tuple[str, ...] = (
        "soft_shadow",
        "lighting_wb",
        "blur_jpeg",
        "mount_jitter",
    )

    def __init__(self, img_height: int = 288, img_width: int = 352) -> None:
        self.img_height = int(img_height)
        self.img_width = int(img_width)
        # Precompute 1/4-res grid for smooth directional shadows & 256-entry LUT base
        sh_h = max(2, self.img_height // 4)
        sh_w = max(2, self.img_width // 4)
        yy, xx = np.mgrid[0:sh_h, 0:sh_w].astype(np.float32)
        self._shadow_yy: np.ndarray = yy * (float(self.img_height) / float(sh_h))
        self._shadow_xx: np.ndarray = xx * (float(self.img_width) / float(sh_w))
        self._lut_base: np.ndarray = np.arange(256, dtype=np.float32) / 255.0

    def sample_params(
        self,
        rng: np.random.Generator,
        only: str | None = None,
    ) -> dict[str, Any]:
        """Sample one coherent parameter set applied across the entire n_obs_steps window."""
        if only is not None and only not in self.STEP_NAMES:
            raise ValueError(
                f"Unknown augmentation step {only!r}; expected one of {self.STEP_NAMES}"
            )

        h, w = self.img_height, self.img_width
        apply_shadow = bool(
            only == "soft_shadow" or (only is None and rng.random() < 0.70)
        )
        apply_lighting = bool(
            only == "lighting_wb" or (only is None and rng.random() < 0.80)
        )
        apply_blur_jpeg = bool(
            only == "blur_jpeg" or (only is None and rng.random() < 0.70)
        )
        apply_jitter = bool(
            only == "mount_jitter" or (only is None and rng.random() < 0.75)
        )

        # 1. Soft directional indoor shadow mask (coarse sigmoid upsampled via INTER_LINEAR)
        shadow_rgb: np.ndarray | None = None
        if apply_shadow:
            angle_rad = float(rng.uniform(0.0, 2.0 * math.pi))
            nx, ny = math.cos(angle_rad), math.sin(angle_rad)
            cx = float(rng.uniform(0.2 * w, 0.8 * w))
            cy = float(rng.uniform(0.2 * h, 0.8 * h))
            signed_dist = (self._shadow_xx - cx) * nx + (self._shadow_yy - cy) * ny
            softness = float(rng.uniform(28.0, 65.0))
            shadow_weight = 1.0 / (
                1.0 + np.exp(-np.clip(signed_dist / softness, -12.0, 12.0))
            )
            shadow_gain = float(rng.uniform(0.58, 0.84))
            shadow_small_u8 = np.clip(
                (1.0 - (1.0 - shadow_gain) * shadow_weight) * 255.0 + 0.5,
                0.0,
                255.0,
            ).astype(np.uint8)
            shadow_u8 = cv2.resize(
                shadow_small_u8,
                (w, h),
                interpolation=cv2.INTER_LINEAR,
            )
            shadow_rgb = cv2.cvtColor(shadow_u8, cv2.COLOR_GRAY2RGB)

        # 2. Indoor uneven lighting, gamma & white balance fused into one 256-entry uint8 LUT
        brightness = 0.0
        contrast = 1.0
        gamma = 1.0
        wb_gains: np.ndarray | None = None
        lighting_lut: np.ndarray | None = None
        if apply_lighting:
            brightness = float(rng.uniform(-22.0, 22.0))
            contrast = float(rng.uniform(0.84, 1.16))
            gamma = float(rng.uniform(0.82, 1.22))
            wb_gains = rng.uniform(0.91, 1.09, size=(1, 1, 3)).astype(np.float32)
            base_lit = (
                (np.power(self._lut_base, gamma) * 255.0 - 127.5) * contrast
                + 127.5
                + brightness
            )
            lut = np.clip(
                base_lit[:, None] * wb_gains.reshape(1, 3),
                0.0,
                255.0,
            ).astype(np.uint8)
            lighting_lut = np.ascontiguousarray(lut.reshape(256, 1, 3))

        # 3. Mild lens defocus + Wi-Fi MJPEG stream compression artifacts
        do_blur = False
        blur_sigma = 0.0
        jpeg_quality = 95
        if apply_blur_jpeg:
            do_blur = bool(only == "blur_jpeg" or rng.random() < 0.65)
            blur_sigma = float(rng.uniform(0.35, 1.05))
            jpeg_quality = int(rng.integers(50, 88))

        # 4. Small camera mount jitter (<= 3% translation/scale, <= 1.5 deg roll)
        affine_mat: np.ndarray | None = None
        if apply_jitter:
            tx = float(rng.uniform(-0.03 * w, 0.03 * w))
            ty = float(rng.uniform(-0.03 * h, 0.03 * h))
            scale = float(rng.uniform(0.97, 1.03))
            rot_deg = float(rng.uniform(-1.5, 1.5))
            mat = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), rot_deg, scale)
            mat[0, 2] += tx
            mat[1, 2] += ty
            affine_mat = mat.astype(np.float32)

        return {
            "apply_shadow": apply_shadow,
            "shadow_rgb": shadow_rgb,
            "apply_lighting": apply_lighting,
            "brightness": brightness,
            "contrast": contrast,
            "gamma": gamma,
            "wb_gains": wb_gains,
            "lighting_lut": lighting_lut,
            "apply_blur_jpeg": apply_blur_jpeg,
            "do_blur": do_blur,
            "blur_sigma": blur_sigma,
            "jpeg_quality": jpeg_quality,
            "apply_jitter": apply_jitter,
            "affine_mat": affine_mat,
        }

    def _transform_single_frame(
        self,
        rgb: np.ndarray,
        params: dict[str, Any],
    ) -> np.ndarray:
        """Apply pre-sampled physics-safe transforms to one RGB uint8 frame."""
        out_u8: np.ndarray = rgb

        if params["apply_shadow"] and params["shadow_rgb"] is not None:
            shadow_rgb: np.ndarray = params["shadow_rgb"]
            if shadow_rgb.shape[:2] != out_u8.shape[:2]:
                shadow_rgb = cv2.resize(
                    shadow_rgb,
                    (out_u8.shape[1], out_u8.shape[0]),
                    interpolation=cv2.INTER_LINEAR,
                )
            out_u8 = cv2.multiply(out_u8, shadow_rgb, scale=1.0 / 255.0)

        if params["apply_lighting"] and params["lighting_lut"] is not None:
            out_u8 = cv2.LUT(out_u8, params["lighting_lut"])

        if params["apply_blur_jpeg"]:
            if params["do_blur"]:
                out_u8 = cv2.GaussianBlur(
                    out_u8,
                    ksize=(3, 3),
                    sigmaX=params["blur_sigma"],
                    sigmaY=params["blur_sigma"],
                )
            bgr_tmp = cv2.cvtColor(out_u8, cv2.COLOR_RGB2BGR)
            ok, enc = cv2.imencode(
                ".jpg",
                bgr_tmp,
                [int(cv2.IMWRITE_JPEG_QUALITY), int(params["jpeg_quality"])],
            )
            if ok:
                dec = cv2.imdecode(enc, cv2.IMREAD_COLOR)
                if dec is not None:
                    out_u8 = cv2.cvtColor(dec, cv2.COLOR_BGR2RGB)

        if params["apply_jitter"] and params["affine_mat"] is not None:
            h, w = out_u8.shape[:2]
            out_u8 = cv2.warpAffine(
                out_u8,
                params["affine_mat"],
                (w, h),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REFLECT_101,
            )

        return out_u8

    def apply(
        self,
        frames: np.ndarray,
        only: str | None = None,
        rng: np.random.Generator | None = None,
    ) -> np.ndarray:
        """Apply temporally consistent augmentation across [T_obs, H, W, 3] RGB frames."""
        local_rng = rng if rng is not None else np.random.default_rng()
        squeeze_batch = False
        if frames.ndim == 3:
            frames = frames[None, ...]
            squeeze_batch = True

        params = self.sample_params(local_rng, only=only)
        out = np.empty_like(frames)
        for t in range(frames.shape[0]):
            out[t] = self._transform_single_frame(frames[t], params)

        return out[0] if squeeze_batch else out


class EpisodeVideoStore:
    """Worker-safe lazy LRU video frame decoder with optional RAM frame cache."""

    def __init__(
        self,
        video_paths: dict[int, Path],
        img_height: int,
        img_width: int,
        cache_in_ram: bool = False,
        max_open_caps: int = 8,
        max_cached_frames: int = 256,
    ) -> None:
        self.video_paths = dict(video_paths)
        self.img_height = int(img_height)
        self.img_width = int(img_width)
        self.cache_in_ram = bool(cache_in_ram)
        self.max_open_caps = int(max_open_caps)
        self.max_cached_frames = int(max_cached_frames)

        self._ram_episodes: dict[int, np.ndarray] = {}
        self._owner_pid: int = os.getpid()
        self._cap_cache: OrderedDict[int, tuple[cv2.VideoCapture, int]] = OrderedDict()
        self._frame_cache: OrderedDict[tuple[int, int], np.ndarray] = OrderedDict()

        if self.cache_in_ram:
            self._preload_all_to_ram()

    def _preload_all_to_ram(self) -> None:
        """Decode all selected episodes into contiguous uint8 RGB arrays in RAM."""
        for ep_idx, vid_path in sorted(self.video_paths.items()):
            cap = cv2.VideoCapture(str(vid_path))
            frames: list[np.ndarray] = []
            try:
                if not cap.isOpened():
                    raise RuntimeError(f"Failed to open video {vid_path}")
                while True:
                    ok, bgr = cap.read()
                    if not ok or bgr is None:
                        break
                    if (
                        bgr.shape[1] != self.img_width
                        or bgr.shape[0] != self.img_height
                    ):
                        bgr = cv2.resize(
                            bgr,
                            (self.img_width, self.img_height),
                            interpolation=cv2.INTER_AREA,
                        )
                    frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            finally:
                cap.release()
            if not frames:
                raise RuntimeError(f"Decoded 0 frames from {vid_path}")
            self._ram_episodes[ep_idx] = np.stack(frames, axis=0)

    def _ensure_process_local_state(self) -> None:
        """Reset VideoCapture handles after DataLoader worker fork/spawn."""
        pid = os.getpid()
        if pid != self._owner_pid:
            self._cap_cache.clear()
            self._frame_cache.clear()
            self._owner_pid = pid

    def get_frame(self, ep_idx: int, frame_idx: int) -> np.ndarray:
        """Retrieve one RGB uint8 frame [H, W, 3] by (episode_index, frame_index)."""
        if self.cache_in_ram:
            ep_arr = self._ram_episodes[ep_idx]
            clamped_idx = min(max(0, frame_idx), ep_arr.shape[0] - 1)
            return ep_arr[clamped_idx]

        self._ensure_process_local_state()
        cache_key = (ep_idx, frame_idx)
        cached = self._frame_cache.get(cache_key)
        if cached is not None:
            self._frame_cache.move_to_end(cache_key)
            return cached

        if ep_idx in self._cap_cache:
            cap, next_pos = self._cap_cache[ep_idx]
            self._cap_cache.move_to_end(ep_idx)
        else:
            vid_path = self.video_paths[ep_idx]
            cap = cv2.VideoCapture(str(vid_path))
            if not cap.isOpened():
                raise RuntimeError(f"Failed to open video {vid_path}")
            next_pos = 0
            if len(self._cap_cache) >= self.max_open_caps:
                _, (old_cap, _) = self._cap_cache.popitem(last=False)
                old_cap.release()
            self._cap_cache[ep_idx] = (cap, next_pos)

        if next_pos != frame_idx:
            cap.set(cv2.CAP_PROP_POS_FRAMES, float(frame_idx))

        ok, bgr = cap.read()
        if not ok or bgr is None:
            # Re-open once in case of seek drift on mp4v keyframes
            cap.release()
            cap = cv2.VideoCapture(str(self.video_paths[ep_idx]))
            cap.set(cv2.CAP_PROP_POS_FRAMES, float(frame_idx))
            ok, bgr = cap.read()
            if not ok or bgr is None:
                raise RuntimeError(
                    f"Failed to decode episode {ep_idx} frame {frame_idx} from {self.video_paths[ep_idx]}"
                )

        self._cap_cache[ep_idx] = (cap, frame_idx + 1)

        if bgr.shape[1] != self.img_width or bgr.shape[0] != self.img_height:
            bgr = cv2.resize(
                bgr,
                (self.img_width, self.img_height),
                interpolation=cv2.INTER_AREA,
            )
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

        self._frame_cache[cache_key] = rgb
        if len(self._frame_cache) > self.max_cached_frames:
            self._frame_cache.popitem(last=False)
        return rgb

    def close(self) -> None:
        """Release all cached OpenCV VideoCapture handles."""
        for cap, _ in self._cap_cache.values():
            cap.release()
        self._cap_cache.clear()
        self._frame_cache.clear()


class LeRobotACTDataset(Dataset):
    """Windowed LeRobot v2.1 dataset yielding normalized ACT observation/action chunks."""

    def __init__(
        self,
        dataset_dir: Path,
        episode_indices: list[int],
        stats: dict[str, Any],
        n_obs_steps: int,
        chunk_size: int,
        img_height: int,
        img_width: int,
        augmenter: RobotArmAugmenter | None = None,
        cache_in_ram: bool = False,
        return_uint8_hwc: bool = False,
    ) -> None:
        self.dataset_dir = dataset_dir
        self.episode_indices = sorted(int(e) for e in episode_indices)
        self.n_obs_steps = int(n_obs_steps)
        self.chunk_size = int(chunk_size)
        self.img_height = int(img_height)
        self.img_width = int(img_width)
        self.augmenter = augmenter
        self.return_uint8_hwc = bool(return_uint8_hwc)
        self._rng_pid: int = -1
        self._rng: np.random.Generator | None = None

        self.state_mean = np.asarray(stats["state_mean"], dtype=np.float32)
        self.state_std = np.maximum(
            np.asarray(stats["state_std"], dtype=np.float32), 1e-6
        )
        self.action_mean = np.asarray(stats["action_mean"], dtype=np.float32)
        self.action_std = np.maximum(
            np.asarray(stats["action_std"], dtype=np.float32), 1e-6
        )

        self.states_by_ep: dict[int, np.ndarray] = {}
        self.actions_by_ep: dict[int, np.ndarray] = {}
        self.sample_index: list[tuple[int, int]] = []
        video_paths: dict[int, Path] = {}

        for ep_idx in self.episode_indices:
            chunk_id = ep_idx // CHUNKS_SIZE
            pq_path = (
                dataset_dir
                / "data"
                / f"chunk-{chunk_id:03d}"
                / f"episode_{ep_idx:06d}.parquet"
            )
            vid_path = (
                dataset_dir
                / "videos"
                / f"chunk-{chunk_id:03d}"
                / VIDEO_KEY
                / f"episode_{ep_idx:06d}.mp4"
            )
            if not pq_path.is_file() or not vid_path.is_file():
                raise FileNotFoundError(
                    f"Missing episode {ep_idx} files: {pq_path} or {vid_path}"
                )

            table = pq.read_table(pq_path, columns=["observation.state", "action"])
            states = np.asarray(
                table["observation.state"].to_pylist(), dtype=np.float32
            )
            actions = np.asarray(table["action"].to_pylist(), dtype=np.float32)
            n_frames = int(states.shape[0])

            self.states_by_ep[ep_idx] = states
            self.actions_by_ep[ep_idx] = actions
            video_paths[ep_idx] = vid_path

            for t in range(n_frames):
                self.sample_index.append((ep_idx, t))

        self.video_store = EpisodeVideoStore(
            video_paths=video_paths,
            img_height=self.img_height,
            img_width=self.img_width,
            cache_in_ram=cache_in_ram,
        )

    def _get_worker_rng(self) -> np.random.Generator:
        """Lazily initialize one reusable NumPy Generator per worker PID."""
        pid = os.getpid()
        if self._rng is None or self._rng_pid != pid:
            self._rng = np.random.default_rng(int(np.random.randint(0, 2**31 - 1)))
            self._rng_pid = pid
        return self._rng

    def __len__(self) -> int:
        return len(self.sample_index)

    def get_raw_obs_window(self, idx: int) -> np.ndarray:
        """Return unaugmented uint8 RGB observation frames [n_obs_steps, H, W, 3]."""
        ep_idx, t = self.sample_index[idx]
        obs_indices = [
            max(0, t - (self.n_obs_steps - 1 - k)) for k in range(self.n_obs_steps)
        ]
        frames = [self.video_store.get_frame(ep_idx, f_i) for f_i in obs_indices]
        return np.stack(frames, axis=0)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        ep_idx, t = self.sample_index[idx]
        states = self.states_by_ep[ep_idx]
        actions = self.actions_by_ep[ep_idx]
        ep_len = int(states.shape[0])

        obs_indices = [
            max(0, t - (self.n_obs_steps - 1 - k)) for k in range(self.n_obs_steps)
        ]
        act_indices = [min(ep_len - 1, t + h) for h in range(self.chunk_size)]

        rgb_stack = np.stack(
            [self.video_store.get_frame(ep_idx, f_i) for f_i in obs_indices],
            axis=0,
        )
        if self.augmenter is not None:
            rgb_stack = self.augmenter.apply(rgb_stack, rng=self._get_worker_rng())

        if self.return_uint8_hwc:
            img_tensor = torch.from_numpy(rgb_stack)
        else:
            # Normalize RGB [T_obs, H, W, 3] -> [T_obs, 3, H, W] float32 ImageNet
            imgs_f32 = (
                rgb_stack.astype(np.float32) / 255.0 - IMAGENET_MEAN
            ) / IMAGENET_STD
            imgs_chw = np.ascontiguousarray(np.transpose(imgs_f32, (0, 3, 1, 2)))
            img_tensor = torch.from_numpy(imgs_chw)

        state_win = (states[obs_indices] - self.state_mean) / self.state_std
        action_win = (actions[act_indices] - self.action_mean) / self.action_std

        return {
            "observation.images.main": img_tensor,
            "observation.state": torch.from_numpy(
                np.ascontiguousarray(state_win, dtype=np.float32)
            ),
            "action": torch.from_numpy(
                np.ascontiguousarray(action_win, dtype=np.float32)
            ),
        }


def save_aug_sanity_grid(
    dataset: LeRobotACTDataset,
    augmenter: RobotArmAugmenter,
    out_png: Path,
    seed: int = 42,
) -> None:
    """Render Original | Isolated Steps | Full Pipeline grid before Epoch 1."""
    if len(dataset) == 0:
        return

    rng = np.random.default_rng(seed)
    n_samples = min(3, len(dataset))
    sample_indices = np.linspace(0, len(dataset) - 1, num=n_samples, dtype=int).tolist()
    col_titles = [
        "Original",
        "Isolated: soft_shadow",
        "Isolated: lighting_wb",
        "Isolated: blur_jpeg",
        "Isolated: mount_jitter",
        "Full Pipeline",
    ]

    fig, axes = plt.subplots(
        n_samples,
        len(col_titles),
        figsize=(3.4 * len(col_titles), 3.0 * n_samples),
        squeeze=False,
    )

    for row_idx, ds_idx in enumerate(sample_indices):
        raw_win = dataset.get_raw_obs_window(ds_idx)
        orig_rgb = raw_win[-1]
        panels: list[np.ndarray] = [orig_rgb]
        for step_name in augmenter.STEP_NAMES:
            aug_step = augmenter.apply(raw_win, only=step_name, rng=rng)[-1]
            panels.append(aug_step)
        aug_full = augmenter.apply(raw_win, only=None, rng=rng)[-1]
        panels.append(aug_full)

        for col_idx, (title, panel_rgb) in enumerate(zip(col_titles, panels)):
            ax = axes[row_idx, col_idx]
            ax.imshow(panel_rgb)
            if row_idx == 0:
                ax.set_title(title, fontsize=9, fontweight="bold")
            ax.axis("off")

    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=130, bbox_inches="tight")
    plt.close(fig)


def build_2d_sincos_pos_embed(
    d_model: int,
    grid_h: int,
    grid_w: int,
) -> torch.Tensor:
    """Generate fixed 2D sinusoidal positional embedding [1, d_model, grid_h, grid_w]."""
    if d_model % 4 != 0:
        raise ValueError(f"d_model must be divisible by 4, got {d_model}")
    quarter_d = d_model // 4

    omega = torch.arange(quarter_d, dtype=torch.float32) / float(quarter_d)
    omega = 1.0 / (10000.0**omega)

    grid_y = torch.arange(grid_h, dtype=torch.float32)
    grid_x = torch.arange(grid_w, dtype=torch.float32)
    yy, xx = torch.meshgrid(grid_y, grid_x, indexing="ij")

    out_y = yy.reshape(-1, 1) * omega.reshape(1, -1)
    out_x = xx.reshape(-1, 1) * omega.reshape(1, -1)

    emb_y = torch.cat([torch.sin(out_y), torch.cos(out_y)], dim=1)
    emb_x = torch.cat([torch.sin(out_x), torch.cos(out_x)], dim=1)
    emb = torch.cat([emb_y, emb_x], dim=1)  # [grid_h * grid_w, d_model]
    emb = emb.transpose(0, 1).reshape(1, d_model, grid_h, grid_w)
    return emb


class PreNormTransformerEncoderLayer(nn.Module):
    """ONNX-safe Pre-Norm Transformer Encoder block using standard MHA."""

    def __init__(
        self,
        d_model: int = 256,
        nhead: int = 8,
        dim_feedforward: int = 1024,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.self_attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=nhead,
            dropout=dropout,
            batch_first=True,
        )
        self.drop1 = nn.Dropout(dropout)

        self.norm2 = nn.LayerNorm(d_model)
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.act = nn.GELU()
        self.drop_ff = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        self.drop2 = nn.Dropout(dropout)

    def forward(self, src: torch.Tensor) -> torch.Tensor:
        x = self.norm1(src)
        attn_out, _ = self.self_attn(x, x, x, need_weights=False)
        src = src + self.drop1(attn_out)

        y = self.norm2(src)
        y = self.linear2(self.drop_ff(self.act(self.linear1(y))))
        return src + self.drop2(y)


class PreNormTransformerDecoderLayer(nn.Module):
    """ONNX-safe Pre-Norm Transformer Decoder block with self + cross attention."""

    def __init__(
        self,
        d_model: int = 256,
        nhead: int = 8,
        dim_feedforward: int = 1024,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.self_attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=nhead,
            dropout=dropout,
            batch_first=True,
        )
        self.drop1 = nn.Dropout(dropout)

        self.norm2 = nn.LayerNorm(d_model)
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=nhead,
            dropout=dropout,
            batch_first=True,
        )
        self.drop2 = nn.Dropout(dropout)

        self.norm3 = nn.LayerNorm(d_model)
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.act = nn.GELU()
        self.drop_ff = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        self.drop3 = nn.Dropout(dropout)

    def forward(self, tgt: torch.Tensor, memory: torch.Tensor) -> torch.Tensor:
        q1 = self.norm1(tgt)
        sa_out, _ = self.self_attn(q1, q1, q1, need_weights=False)
        tgt = tgt + self.drop1(sa_out)

        q2 = self.norm2(tgt)
        ca_out, _ = self.cross_attn(q2, memory, memory, need_weights=False)
        tgt = tgt + self.drop2(ca_out)

        y = self.norm3(tgt)
        y = self.linear2(self.drop_ff(self.act(self.linear1(y))))
        return tgt + self.drop3(y)


class ACTPolicy(nn.Module):
    """Action Chunking with Transformers (ACT) for 4-DOF Vision-Action Control."""

    def __init__(
        self,
        num_joints: int = 4,
        n_obs_steps: int = 1,
        chunk_size: int = 15,
        img_height: int = 288,
        img_width: int = 352,
        d_model: int = 256,
        nhead: int = 8,
        num_encoder_layers: int = 4,
        num_decoder_layers: int = 4,
        dim_feedforward: int = 1024,
        latent_dim: int = 32,
        dropout: float = 0.1,
        pretrained_backbone: bool = True,
    ) -> None:
        super().__init__()
        self.num_joints = int(num_joints)
        self.n_obs_steps = int(n_obs_steps)
        self.chunk_size = int(chunk_size)
        self.img_height = int(img_height)
        self.img_width = int(img_width)
        self.d_model = int(d_model)
        self.latent_dim = int(latent_dim)

        weights = MobileNet_V3_Small_Weights.DEFAULT if pretrained_backbone else None
        try:
            backbone_full = mobilenet_v3_small(weights=weights)
        except Exception as exc:
            print(
                f"[WARN] Could not load pretrained MobileNetV3-Small weights ({exc}); "
                f"falling back to random initialization."
            )
            backbone_full = mobilenet_v3_small(weights=None)

        self.backbone = backbone_full.features
        with torch.no_grad():
            dummy = torch.zeros(1, 3, self.img_height, self.img_width)
            feat = self.backbone(dummy)
            _, feat_c, feat_h, feat_w = feat.shape

        self.feat_h = int(feat_h)
        self.feat_w = int(feat_w)
        self.visual_proj = nn.Conv2d(int(feat_c), self.d_model, kernel_size=1)

        pos_2d = build_2d_sincos_pos_embed(self.d_model, self.feat_h, self.feat_w)
        self.register_buffer("visual_pos_2d", pos_2d, persistent=True)

        self.obs_step_embed = nn.Parameter(
            torch.zeros(1, self.n_obs_steps, 1, self.d_model)
        )
        nn.init.normal_(self.obs_step_embed, std=0.02)

        self.state_proj = nn.Linear(self.num_joints, self.d_model)
        self.state_pos_embed = nn.Parameter(
            torch.zeros(1, self.n_obs_steps, self.d_model)
        )
        nn.init.normal_(self.state_pos_embed, std=0.02)

        # CVAE Style Encoder (active only during training)
        self.cvae_cls_token = nn.Parameter(torch.zeros(1, 1, self.d_model))
        nn.init.normal_(self.cvae_cls_token, std=0.02)
        self.cvae_action_proj = nn.Linear(self.num_joints, self.d_model)
        self.cvae_action_pos = nn.Parameter(
            torch.zeros(1, self.chunk_size, self.d_model)
        )
        nn.init.normal_(self.cvae_action_pos, std=0.02)
        self.cvae_encoder_layers = nn.ModuleList(
            [
                PreNormTransformerEncoderLayer(
                    d_model=self.d_model,
                    nhead=nhead,
                    dim_feedforward=dim_feedforward,
                    dropout=dropout,
                )
                for _ in range(2)
            ]
        )
        self.cvae_norm = nn.LayerNorm(self.d_model)
        self.cvae_latent_out = nn.Linear(self.d_model, self.latent_dim * 2)

        self.latent_proj = nn.Linear(self.latent_dim, self.d_model)
        self.latent_pos_embed = nn.Parameter(torch.zeros(1, 1, self.d_model))
        nn.init.normal_(self.latent_pos_embed, std=0.02)

        # 4-layer Transformer Encoder & Decoder
        self.encoder_layers = nn.ModuleList(
            [
                PreNormTransformerEncoderLayer(
                    d_model=self.d_model,
                    nhead=nhead,
                    dim_feedforward=dim_feedforward,
                    dropout=dropout,
                )
                for _ in range(num_encoder_layers)
            ]
        )
        self.encoder_norm = nn.LayerNorm(self.d_model)

        self.query_pos_embed = nn.Parameter(
            torch.zeros(1, self.chunk_size, self.d_model)
        )
        nn.init.normal_(self.query_pos_embed, std=0.02)
        self.decoder_layers = nn.ModuleList(
            [
                PreNormTransformerDecoderLayer(
                    d_model=self.d_model,
                    nhead=nhead,
                    dim_feedforward=dim_feedforward,
                    dropout=dropout,
                )
                for _ in range(num_decoder_layers)
            ]
        )
        self.decoder_norm = nn.LayerNorm(self.d_model)
        self.action_head = nn.Linear(self.d_model, self.num_joints)

    def encode_cvae(
        self,
        state_tokens: torch.Tensor,
        actions: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Encode ground-truth action chunk + state into latent style z ~ N(mu, sigma^2)."""
        bsz = actions.shape[0]
        cls_tok = self.cvae_cls_token.expand(bsz, -1, -1)
        act_tok = self.cvae_action_proj(actions) + self.cvae_action_pos
        seq = torch.cat([cls_tok, state_tokens, act_tok], dim=1)
        for layer in self.cvae_encoder_layers:
            seq = layer(seq)
        cls_out = self.cvae_norm(seq[:, 0, :])
        stats_param = self.cvae_latent_out(cls_out)
        mu, logvar = torch.chunk(stats_param, 2, dim=-1)
        logvar = torch.clamp(logvar, min=-10.0, max=10.0)
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        z = mu + std * eps
        return z, mu, logvar

    def forward(
        self,
        images: torch.Tensor,
        state: torch.Tensor,
        actions: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Forward pass returning (pred_actions, mu, logvar)."""
        bsz, t_obs, channels, height, width = images.shape
        flat_imgs = images.reshape(bsz * t_obs, channels, height, width)
        if flat_imgs.is_cuda:
            flat_imgs = flat_imgs.contiguous(memory_format=torch.channels_last)

        vis_feat = self.backbone(flat_imgs)
        vis_feat = self.visual_proj(vis_feat) + self.visual_pos_2d
        # [B * T_obs, D, H', W'] -> [B, T_obs, H' * W', D]
        vis_tokens = (
            vis_feat.flatten(2)
            .transpose(1, 2)
            .reshape(bsz, t_obs, self.feat_h * self.feat_w, self.d_model)
        )
        vis_tokens = (vis_tokens + self.obs_step_embed[:, :t_obs, :, :]).reshape(
            bsz, t_obs * self.feat_h * self.feat_w, self.d_model
        )

        state_tokens = self.state_proj(state) + self.state_pos_embed[:, :t_obs, :]

        if self.training and actions is not None:
            z, mu, logvar = self.encode_cvae(state_tokens, actions)
        else:
            z = torch.zeros(
                (bsz, self.latent_dim),
                dtype=state.dtype,
                device=state.device,
            )
            mu = z
            logvar = z

        latent_token = self.latent_proj(z).unsqueeze(1) + self.latent_pos_embed
        enc_seq = torch.cat([latent_token, state_tokens, vis_tokens], dim=1)
        for enc_layer in self.encoder_layers:
            enc_seq = enc_layer(enc_seq)
        memory = self.encoder_norm(enc_seq)

        tgt = self.query_pos_embed.expand(bsz, -1, -1)
        for dec_layer in self.decoder_layers:
            tgt = dec_layer(tgt, memory)
        dec_out = self.decoder_norm(tgt)
        pred_actions = self.action_head(dec_out)
        return pred_actions, mu, logvar


class ACTExportWrapper(nn.Module):
    """Inference-only ONNX export wrapper fixing latent z=0 and stripping CVAE encoder."""

    def __init__(self, policy: ACTPolicy) -> None:
        super().__init__()
        self.policy = copy.deepcopy(policy).cpu().to(dtype=torch.float32).eval()

    def forward(
        self,
        images: torch.Tensor,
        state: torch.Tensor,
    ) -> torch.Tensor:
        pred_actions, _, _ = self.policy(images, state, actions=None)
        return pred_actions


class ModelEMA:
    """Exponential Moving Average (EMA) shadow weights with warmup schedule."""

    def __init__(self, model: nn.Module, decay: float = 0.999) -> None:
        self.decay = float(decay)
        self.updates = 0
        self.ema_model = copy.deepcopy(model).eval()
        for param in self.ema_model.parameters():
            param.requires_grad_(False)
        self._cached_model_id: int | None = None
        self._use_foreach: bool = False
        self._ema_fp: list[torch.Tensor] = []
        self._src_fp: list[torch.Tensor] = []
        self._non_fp_pairs: list[tuple[torch.Tensor, torch.Tensor]] = []

    def _refresh_cache(self, model: nn.Module) -> None:
        ema_named: dict[str, torch.Tensor] = {
            **dict(self.ema_model.named_parameters()),
            **dict(self.ema_model.named_buffers()),
        }
        src_named: dict[str, torch.Tensor] = {
            **dict(model.named_parameters()),
            **dict(model.named_buffers()),
        }
        ema_fp: list[torch.Tensor] = []
        src_fp: list[torch.Tensor] = []
        non_fp_pairs: list[tuple[torch.Tensor, torch.Tensor]] = []
        for k, ema_v in ema_named.items():
            src_v = src_named[k].detach()
            if ema_v.dtype.is_floating_point:
                ema_fp.append(ema_v)
                src_fp.append(src_v)
            else:
                non_fp_pairs.append((ema_v, src_v))

        self._ema_fp = ema_fp
        self._src_fp = src_fp
        self._non_fp_pairs = non_fp_pairs
        self._use_foreach = len(ema_fp) > 0 and all(
            e.is_cuda and s.is_cuda and e.dtype == s.dtype and e.device == s.device
            for e, s in zip(ema_fp, src_fp)
        )
        self._cached_model_id = id(model)

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self.updates += 1
        d = min(self.decay, (1.0 + self.updates) / (10.0 + self.updates))
        if self._cached_model_id != id(model):
            self._refresh_cache(model)
        if self._use_foreach:
            torch._foreach_mul_(self._ema_fp, d)
            torch._foreach_add_(self._ema_fp, self._src_fp, alpha=1.0 - d)
            for ema_v, src_v in self._non_fp_pairs:
                ema_v.copy_(src_v)
        else:
            for ema_v, src_v in zip(self._ema_fp, self._src_fp):
                ema_v.mul_(d).add_(src_v.to(dtype=ema_v.dtype), alpha=1.0 - d)
            for ema_v, src_v in self._non_fp_pairs:
                ema_v.copy_(src_v)


def build_optimizer(
    model: ACTPolicy,
    lr: float,
    weight_decay: float,
) -> torch.optim.AdamW:
    """Create AdamW with 0.2x backbone LR and zero weight decay on bias/norm/embed."""
    backbone_decay: list[torch.nn.Parameter] = []
    backbone_no_decay: list[torch.nn.Parameter] = []
    head_decay: list[torch.nn.Parameter] = []
    head_no_decay: list[torch.nn.Parameter] = []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        is_no_decay = (
            param.ndim < 2
            or name.endswith(".bias")
            or "norm" in name.lower()
            or "embed" in name.lower()
            or "cls_token" in name.lower()
        )
        is_backbone = name.startswith("backbone.")
        if is_backbone and is_no_decay:
            backbone_no_decay.append(param)
        elif is_backbone:
            backbone_decay.append(param)
        elif is_no_decay:
            head_no_decay.append(param)
        else:
            head_decay.append(param)

    param_groups: list[dict[str, Any]] = [
        {"params": backbone_decay, "lr": lr * 0.2, "weight_decay": weight_decay},
        {"params": backbone_no_decay, "lr": lr * 0.2, "weight_decay": 0.0},
        {"params": head_decay, "lr": lr, "weight_decay": weight_decay},
        {"params": head_no_decay, "lr": lr, "weight_decay": 0.0},
    ]
    active_groups = [g for g in param_groups if len(g["params"]) > 0]
    all_cuda = bool(active_groups) and all(
        p.is_cuda for g in active_groups for p in g["params"]
    )
    adamw_kwargs: dict[str, Any] = {"betas": (0.9, 0.999), "eps": 1e-8}
    if all_cuda and "fused" in inspect.signature(torch.optim.AdamW.__init__).parameters:
        adamw_kwargs["fused"] = True
    return torch.optim.AdamW(active_groups, **adamw_kwargs)


def compute_step_lr(
    base_lr: float,
    step: int,
    total_steps: int,
    warmup_steps: int,
) -> float:
    """Compute per-iteration warmup + cosine decay learning rate."""
    if step < warmup_steps:
        return base_lr * float(step + 1) / float(max(1, warmup_steps))
    progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    progress = min(max(progress, 0.0), 1.0)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return base_lr * (0.01 + 0.99 * cosine)


def compute_act_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    mu: torch.Tensor,
    logvar: torch.Tensor,
    kl_beta: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute FP32 L1 + 0.25 * VelocityL1 + KL_annealing loss."""
    pred_f32 = pred.float()
    target_f32 = target.float()
    mu_f32 = mu.float()
    logvar_f32 = logvar.float()

    l1_loss = F.l1_loss(pred_f32, target_f32)
    if pred_f32.shape[1] > 1:
        pred_vel = pred_f32[:, 1:, :] - pred_f32[:, :-1, :]
        target_vel = target_f32[:, 1:, :] - target_f32[:, :-1, :]
        vel_loss = F.l1_loss(pred_vel, target_vel)
    else:
        vel_loss = torch.zeros((), dtype=torch.float32, device=pred_f32.device)

    kl_div = (
        -0.5
        * torch.sum(
            1.0 + logvar_f32 - mu_f32.pow(2) - logvar_f32.exp(),
            dim=-1,
        ).mean()
    )

    total_loss = l1_loss + 0.25 * vel_loss + float(kl_beta) * kl_div
    return total_loss, l1_loss, vel_loss, kl_div


@torch.no_grad()
def evaluate_global(
    model: ACTPolicy,
    val_loader: DataLoader,
    device: torch.device,
    action_mean: np.ndarray,
    action_std: np.ndarray,
    joint_names: list[str],
    use_amp: bool = False,
    amp_dtype: torch.dtype = torch.float32,
    img_scale_t: torch.Tensor | None = None,
    img_bias_t: torch.Tensor | None = None,
) -> dict[str, Any]:
    """Accumulate full validation predictions before computing global degree metrics."""
    model.eval()
    all_preds: list[np.ndarray] = []
    all_targets: list[np.ndarray] = []
    total_val_loss = torch.zeros((), dtype=torch.float32, device=device)
    total_samples = 0

    for batch in val_loader:
        imgs = batch["observation.images.main"].to(device, non_blocking=True)
        if imgs.dtype == torch.uint8:
            if img_scale_t is None or img_bias_t is None:
                mean_t = torch.tensor(
                    IMAGENET_MEAN, dtype=torch.float32, device=device
                ).view(1, 1, 3, 1, 1)
                std_t = torch.tensor(
                    IMAGENET_STD, dtype=torch.float32, device=device
                ).view(1, 1, 3, 1, 1)
                img_scale_t = 1.0 / (255.0 * std_t)
                img_bias_t = -mean_t / std_t
            imgs = _prepare_images_on_device(imgs, img_scale_t, img_bias_t)
        state = batch["observation.state"].to(device, non_blocking=True)
        target = batch["action"].to(device, non_blocking=True)

        with torch.amp.autocast(
            device_type=device.type,
            dtype=amp_dtype,
            enabled=use_amp,
        ):
            pred, mu, logvar = model(imgs, state, actions=None)
            loss, _, _, _ = compute_act_loss(pred, target, mu, logvar, kl_beta=0.0)

        bsz = int(imgs.shape[0])
        total_val_loss += loss.detach() * bsz
        total_samples += bsz

        all_preds.append(pred.float().cpu().numpy())
        all_targets.append(target.float().cpu().numpy())

    preds_norm = np.concatenate(all_preds, axis=0)
    targets_norm = np.concatenate(all_targets, axis=0)

    mean_b = action_mean.reshape(1, 1, -1)
    std_b = action_std.reshape(1, 1, -1)
    preds_deg = preds_norm * std_b + mean_b
    targets_deg = targets_norm * std_b + mean_b

    abs_err = np.abs(preds_deg - targets_deg)
    sq_err = (preds_deg - targets_deg) ** 2

    val_mae = float(np.mean(abs_err))
    val_mae_step0 = float(np.mean(abs_err[:, 0, :]))
    val_rmse = float(np.sqrt(np.mean(sq_err)))
    per_joint_vals = np.mean(abs_err, axis=(0, 1))
    per_joint_mae = {
        joint_names[j]: round(float(per_joint_vals[j]), 4)
        for j in range(len(joint_names))
    }

    if preds_deg.shape[1] >= 4:
        jerk = np.diff(preds_deg, n=3, axis=1)
        pred_jerk = float(np.mean(np.abs(jerk)))
    else:
        pred_jerk = 0.0

    return {
        "val_loss": round(float(total_val_loss.item()) / max(1, total_samples), 6),
        "val_mae": round(val_mae, 4),
        "val_mae_step0": round(val_mae_step0, 4),
        "val_rmse": round(val_rmse, 4),
        "per_joint_mae": per_joint_mae,
        "pred_jerk": round(pred_jerk, 4),
        "preds_deg": preds_deg,
        "targets_deg": targets_deg,
    }


def save_training_curves(
    history: list[dict[str, Any]],
    joint_names: list[str],
    out_png: Path,
) -> None:
    """Render training_curves.png tracking loss, global ValMAE/ValRMSE, PerJointMAE & PredJerk."""
    if not history:
        return

    epochs = [int(h["epoch"]) for h in history]
    train_loss = [float(h["train_loss"]) for h in history]
    val_loss = [float(h["val_loss"]) for h in history]
    val_mae = [float(h["val_mae"]) for h in history]
    val_rmse = [float(h["val_rmse"]) for h in history]
    pred_jerk = [float(h["pred_jerk"]) for h in history]

    fig, axes = plt.subplots(2, 2, figsize=(13, 9), squeeze=False)

    ax0 = axes[0, 0]
    ax0.plot(epochs, train_loss, label="Train Total Loss", linewidth=1.8)
    ax0.plot(epochs, val_loss, label="Val L1+Vel Loss", linewidth=1.8)
    ax0.set_title("Training & Validation Loss")
    ax0.set_xlabel("Epoch")
    ax0.set_ylabel("Loss")
    ax0.grid(True, alpha=0.3)
    ax0.legend()

    ax1 = axes[0, 1]
    ax1.plot(epochs, val_mae, label="Global ValMAE (deg)", linewidth=1.8)
    ax1.plot(
        epochs, val_rmse, label="Global ValRMSE (deg)", linewidth=1.8, linestyle="--"
    )
    ax1.axhline(1.5, color="tab:red", linestyle=":", label="1.5 deg Gate")
    ax1.set_title("Global Validation Accuracy (Degrees)")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Degrees")
    ax1.grid(True, alpha=0.3)
    ax1.legend()

    ax2 = axes[1, 0]
    for j_name in joint_names:
        j_series = [float(h["per_joint_mae"][j_name]) for h in history]
        ax2.plot(epochs, j_series, label=f"{j_name} MAE", linewidth=1.6)
    ax2.set_title("Per-Joint Validation MAE (Degrees)")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("MAE (deg)")
    ax2.grid(True, alpha=0.3)
    ax2.legend()

    ax3 = axes[1, 1]
    ax3.plot(
        epochs,
        pred_jerk,
        color="tab:purple",
        label="PredJerk (deg/tick^3)",
        linewidth=1.8,
    )
    ax3.set_title("Action Chunk Smoothness (PredJerk)")
    ax3.set_xlabel("Epoch")
    ax3.set_ylabel("Mean |d^3 a / dt^3|")
    ax3.grid(True, alpha=0.3)
    ax3.legend()

    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=130, bbox_inches="tight")
    plt.close(fig)


def save_val_trajectories(
    preds_deg: np.ndarray,
    targets_deg: np.ndarray,
    joint_names: list[str],
    out_png: Path,
) -> None:
    """Render val_trajectories.png comparing predicted vs ground-truth chunks."""
    n_val = int(preds_deg.shape[0])
    if n_val == 0:
        return

    sample_ids = sorted(list({0, n_val // 2, n_val - 1}))[:3]
    num_rows = len(sample_ids)
    num_joints = len(joint_names)
    horizon = np.arange(preds_deg.shape[1])

    fig, axes = plt.subplots(
        num_rows,
        num_joints,
        figsize=(3.8 * num_joints, 3.0 * num_rows),
        squeeze=False,
    )

    for r_idx, s_idx in enumerate(sample_ids):
        for j_idx, j_name in enumerate(joint_names):
            ax = axes[r_idx, j_idx]
            ax.plot(
                horizon,
                targets_deg[s_idx, :, j_idx],
                label="Ground Truth",
                linewidth=2.0,
                color="tab:blue",
            )
            ax.plot(
                horizon,
                preds_deg[s_idx, :, j_idx],
                label="EMA Pred (z=0)",
                linewidth=1.8,
                linestyle="--",
                color="tab:orange",
            )
            ax.set_title(f"Val Sample {s_idx} | {j_name}", fontsize=9)
            ax.set_xlabel("Chunk Step")
            ax.set_ylabel("Angle (deg)")
            ax.grid(True, alpha=0.3)
            if r_idx == 0 and j_idx == 0:
                ax.legend(fontsize=8)

    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=130, bbox_inches="tight")
    plt.close(fig)


def export_and_verify_onnx(
    policy: ACTPolicy,
    onnx_path: Path,
    val_dataset: LeRobotACTDataset,
    stats: dict[str, Any],
    dataset_fingerprint: str,
    img_width: int,
    img_height: int,
    num_joints: int,
    n_obs_steps: int,
    chunk_size: int,
    train_mode: str = "full",
    overfit_episodes: list[int] | None = None,
    stats_source: str = "train_only",
) -> float:
    """Export self-contained FP32 CPU ONNX (dynamo=False) with embedded metadata & parity check."""
    torch.backends.mha.set_fastpath_enabled(False)
    wrapper = ACTExportWrapper(policy)
    wrapper.eval()

    dummy_images = torch.zeros(
        (1, n_obs_steps, 3, img_height, img_width),
        dtype=torch.float32,
        device="cpu",
    )
    dummy_state = torch.zeros(
        (1, n_obs_steps, num_joints),
        dtype=torch.float32,
        device="cpu",
    )

    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    sidecar_path = Path(f"{onnx_path}.data")
    if sidecar_path.exists():
        sidecar_path.unlink()

    with torch.no_grad():
        torch.onnx.export(
            wrapper,
            (dummy_images, dummy_state),
            str(onnx_path),
            export_params=True,
            opset_version=17,
            do_constant_folding=True,
            input_names=["observation.images.main", "observation.state"],
            output_names=["action"],
            dynamic_axes={
                "observation.images.main": {0: "batch_size"},
                "observation.state": {0: "batch_size"},
                "action": {0: "batch_size"},
            },
            dynamo=False,
        )

    # Embed required metadata_props and serialize strictly self-contained (no .onnx.data)
    onnx_model = onnx.load(str(onnx_path), load_external_data=True)
    metadata_map: dict[str, str] = {
        "schema_version": "1.0",
        "backbone": "mobilenet_v3_small",
        "img_width": str(img_width),
        "img_height": str(img_height),
        "color_order": "RGB",
        "num_joints": str(num_joints),
        "n_obs_steps": str(n_obs_steps),
        "chunk_size": str(chunk_size),
        "state_mean": json.dumps(stats["state_mean"]),
        "state_std": json.dumps(stats["state_std"]),
        "action_mean": json.dumps(stats["action_mean"]),
        "action_std": json.dumps(stats["action_std"]),
        "dataset_fingerprint": str(dataset_fingerprint),
        "train_mode": str(train_mode),
        "overfit_episodes": json.dumps(
            [int(e) for e in overfit_episodes] if overfit_episodes else []
        ),
        "stats_source": str(stats_source),
    }

    del onnx_model.metadata_props[:]
    for key, val in metadata_map.items():
        prop = onnx_model.metadata_props.add()
        prop.key = key
        prop.value = val

    onnx.save_model(onnx_model, str(onnx_path), save_as_external_data=False)

    if sidecar_path.exists():
        raise RuntimeError(
            f"Unexpected external data sidecar generated at {sidecar_path}; "
            f"ONNX model must be strictly self-contained."
        )

    onnx.checker.check_model(str(onnx_path))

    # Parity verification on real validation samples
    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = 2
    session = ort.InferenceSession(
        str(onnx_path),
        sess_options=sess_opts,
        providers=["CPUExecutionProvider"],
    )

    in_names = [inp.name for inp in session.get_inputs()]
    out_names = [out.name for out in session.get_outputs()]
    if in_names != ["observation.images.main", "observation.state"]:
        raise RuntimeError(f"ONNX input contract mismatch: {in_names}")
    if out_names != ["action"]:
        raise RuntimeError(f"ONNX output contract mismatch: {out_names}")

    n_check = min(8, len(val_dataset))
    check_indices = np.linspace(
        0, len(val_dataset) - 1, num=n_check, dtype=int
    ).tolist()
    prev_uint8 = bool(val_dataset.return_uint8_hwc)
    val_dataset.return_uint8_hwc = False
    try:
        batch_imgs = torch.stack(
            [val_dataset[i]["observation.images.main"] for i in check_indices], dim=0
        )
        batch_state = torch.stack(
            [val_dataset[i]["observation.state"] for i in check_indices], dim=0
        )
    finally:
        val_dataset.return_uint8_hwc = prev_uint8

    with torch.no_grad():
        pt_out = wrapper(batch_imgs, batch_state).numpy()

    ort_out = session.run(
        ["action"],
        {
            "observation.images.main": batch_imgs.numpy(),
            "observation.state": batch_state.numpy(),
        },
    )[0]

    if ort_out.shape != (n_check, chunk_size, num_joints):
        raise RuntimeError(
            f"ONNX output shape mismatch: {ort_out.shape} != {(n_check, chunk_size, num_joints)}"
        )
    if not np.all(np.isfinite(ort_out)):
        raise RuntimeError("ONNX Runtime produced non-finite (NaN/Inf) outputs!")

    max_abs_diff = float(np.max(np.abs(pt_out - ort_out)))
    if max_abs_diff >= 1e-4:
        raise RuntimeError(
            f"ONNX parity gate failed: max_abs_diff={max_abs_diff:.6e} >= 1e-4"
        )

    size_mb = onnx_path.stat().st_size / (1024.0 * 1024.0)
    print(
        f"[ONNX VERIFIED] Exported self-contained {onnx_path} ({size_mb:.2f} MB) | "
        f"opset=17, dynamo=False, train_mode={train_mode}, metadata_props={len(metadata_map)} keys | "
        f"PyTorch vs ORT max_abs_diff={max_abs_diff:.6e} (< 1e-4)"
    )
    return max_abs_diff


def _recompute_stats_for_episodes(
    dataset_dir: Path,
    episode_indices: list[int],
) -> dict[str, Any]:
    """Compute normalization statistics over a specific subset of episodes (used in --overfit-n)."""
    state_list: list[np.ndarray] = []
    action_list: list[np.ndarray] = []
    for ep_idx in episode_indices:
        chunk_id = ep_idx // CHUNKS_SIZE
        pq_path = (
            dataset_dir
            / "data"
            / f"chunk-{chunk_id:03d}"
            / f"episode_{ep_idx:06d}.parquet"
        )
        table = pq.read_table(pq_path, columns=["observation.state", "action"])
        state_list.append(
            np.asarray(table["observation.state"].to_pylist(), dtype=np.float64)
        )
        action_list.append(np.asarray(table["action"].to_pylist(), dtype=np.float64))

    all_states = np.concatenate(state_list, axis=0)
    all_actions = np.concatenate(action_list, axis=0)
    s_mean = np.mean(all_states, axis=0).tolist()
    s_std = np.maximum(np.std(all_states, axis=0), 1e-6).tolist()
    a_mean = np.mean(all_actions, axis=0).tolist()
    a_std = np.maximum(np.std(all_actions, axis=0), 1e-6).tolist()

    return {
        "computed_on": "overfit_subset",
        "state_mean": [round(float(x), 6) for x in s_mean],
        "state_std": [round(float(x), 6) for x in s_std],
        "action_mean": [round(float(x), 6) for x in a_mean],
        "action_std": [round(float(x), 6) for x in a_std],
    }


def _save_last_checkpoint(
    path: Path,
    epoch: int,
    model: nn.Module,
    ema: ModelEMA,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    best_val_mae: float,
    stats: dict[str, Any],
    dataset_fingerprint: str,
    args: argparse.Namespace,
) -> None:
    """Persist full resumable training state to last.pt."""
    torch.save(
        {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "ema_state_dict": ema.ema_model.state_dict(),
            "ema_updates": ema.updates,
            "optimizer_state_dict": optimizer.state_dict(),
            "scaler_state_dict": scaler.state_dict(),
            "best_val_mae": best_val_mae,
            "stats": stats,
            "dataset_fingerprint": dataset_fingerprint,
            "args": vars(args),
        },
        path,
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for ACT training and ONNX export."""
    parser = argparse.ArgumentParser(
        description="Step 4: Train ACT policy (AMP + EMA) and export self-contained ONNX."
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to robot_config.json (optional on standalone Kaggle/Colab)",
    )
    parser.add_argument(
        "--dataset-dir",
        type=str,
        default=None,
        help="Path to LeRobot v2.1 dataset directory (default: lerobot_dataset)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="act_outputs",
        help="Directory for checkpoints, logs, and sanity plots (default: act_outputs)",
    )
    parser.add_argument(
        "--onnx-out",
        type=str,
        default=None,
        help="Output path for self-contained ONNX model (default: src/vla_arm_nodes/models/cheap_arm_act.onnx)",
    )
    parser.add_argument(
        "--overfit-n",
        type=int,
        default=0,
        help="Sanity gate mode: restrict train/val to first K episodes with aug OFF (e.g., 3)",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Number of training epochs (default: 240 for --overfit-n, 120 for full train)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Mini-batch size (default: 16 for --overfit-n, 32 for full train)",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=3e-4,
        help="Base learning rate for Transformer/head; backbone uses 0.2x (default: 3e-4)",
    )
    parser.add_argument(
        "--weight-decay",
        type=float,
        default=1e-4,
        help="Decoupled AdamW weight decay on 2D+ weight matrices (default: 1e-4)",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=None,
        help="DataLoader worker processes (auto-clamped to 0 if /dev/shm < 256 MB)",
    )
    parser.add_argument(
        "--save-every",
        type=int,
        default=10,
        help="Save resumable last.pt every N epochs, plus first/last epoch (default: 10)",
    )
    parser.add_argument(
        "--cache-in-ram",
        action="store_true",
        help="Pre-decode RGB frames into RAM if footprint <= 65%% of /proc/meminfo MemAvailable",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility (default: 42)",
    )
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Path to last.pt checkpoint to resume training",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Execute training, global validation, visualization, and ONNX export."""
    args = parse_args(argv)
    seed_everything(args.seed)

    settings = resolve_runtime_settings(
        config_arg=args.config,
        dataset_dir_arg=args.dataset_dir,
        onnx_out_arg=args.onnx_out,
    )
    dataset_dir: Path = settings["dataset_dir"]
    onnx_out: Path = settings["onnx_out"]
    output_dir = Path(args.output_dir).expanduser()
    output_dir.mkdir(parents=True, exist_ok=True)

    meta_dir = dataset_dir / "meta"
    for req_file in ("info.json", "splits.json", "stats.json", "manifest.json"):
        if not (meta_dir / req_file).is_file():
            print(
                f"[ERROR] Missing {meta_dir / req_file}. Run step3_convert_lerobot.py --verify first."
            )
            return 1

    info = json.loads((meta_dir / "info.json").read_text(encoding="utf-8"))
    splits = json.loads((meta_dir / "splits.json").read_text(encoding="utf-8"))
    stats = json.loads((meta_dir / "stats.json").read_text(encoding="utf-8"))
    manifest = json.loads((meta_dir / "manifest.json").read_text(encoding="utf-8"))
    dataset_fingerprint = str(manifest.get("dataset_fingerprint", "unknown"))

    img_width: int = settings["img_width"]
    img_height: int = settings["img_height"]
    num_joints: int = settings["num_joints"]
    joint_names: list[str] = settings["joint_names"]
    n_obs_steps: int = settings["n_obs_steps"]
    chunk_size: int = settings["chunk_size"]

    overfit_k = max(0, int(args.overfit_n))
    is_overfit = overfit_k > 0
    epochs = (
        int(args.epochs) if args.epochs is not None else (240 if is_overfit else 120)
    )
    batch_size = (
        int(args.batch_size)
        if args.batch_size is not None
        else (16 if is_overfit else 32)
    )

    train_episodes: list[int] = [int(e) for e in splits.get("train", [])]
    val_episodes: list[int] = [int(e) for e in splits.get("val", [])]
    selected_overfit_eps: list[int] = []

    if is_overfit:
        candidate_eps = train_episodes + [
            e for e in val_episodes if e not in set(train_episodes)
        ]
        selected_eps = candidate_eps[:overfit_k]
        if not selected_eps:
            print("[ERROR] Dataset contains 0 episodes for --overfit-n.")
            return 1
        selected_overfit_eps = list(selected_eps)
        train_episodes = list(selected_eps)
        val_episodes = list(selected_eps)
        # Ensure stats cover selected episodes cleanly if any came from val
        if not set(selected_eps).issubset(set(splits.get("train", []))):
            stats = _recompute_stats_for_episodes(dataset_dir, selected_eps)
        print(
            f"[OVERFIT-N GATE MODE] K={len(selected_eps)} episodes={selected_eps} | "
            f"Augmentation=OFF | Target ValMAE < 1.5 deg"
        )
    else:
        if not train_episodes or not val_episodes:
            print(
                f"[ERROR] Empty train ({len(train_episodes)}) or val ({len(val_episodes)}) split in splits.json."
            )
            return 1
        assert set(train_episodes).isdisjoint(
            set(val_episodes)
        ), "Data leakage detected: train and val episodes overlap!"

    # Estimate frames across active episodes for RAM safety check
    episodes_meta: dict[int, int] = {}
    episodes_jsonl = meta_dir / "episodes.jsonl"
    if episodes_jsonl.is_file():
        for line in episodes_jsonl.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                episodes_meta[int(rec["episode_index"])] = int(rec["length"])

    active_ep_set = sorted(set(train_episodes) | set(val_episodes))
    est_active_frames = sum(
        episodes_meta.get(
            ep,
            int(info.get("total_frames", 500))
            // max(1, int(info.get("total_episodes", 1))),
        )
        for ep in active_ep_set
    )

    use_ram_cache = False
    est_mb = 0.0
    avail_mb = 0.0
    if args.cache_in_ram:
        safe_ram, est_mb, avail_mb = check_ram_cache_safety(
            total_frames=est_active_frames,
            img_height=img_height,
            img_width=img_width,
        )
        if safe_ram:
            use_ram_cache = True
            print(
                f"[RAM CACHE ENABLED] Estimated RGB footprint={est_mb:.1f} MB <= 65% of "
                f"{avail_mb:.1f} MB available RAM."
            )
        else:
            print(
                f"[RAM GUARD] --cache-in-ram requires ~{est_mb:.1f} MB (> 65% of "
                f"{avail_mb:.1f} MB available). Falling back to lazy LRU decoding."
            )

    augmenter = RobotArmAugmenter(img_height=img_height, img_width=img_width)
    train_augmenter = None if is_overfit else augmenter

    # On Linux fork, allow parallel CPU augmentation workers when RAM budget safely fits
    allow_ram_workers = bool(
        use_ram_cache
        and train_augmenter is not None
        and sys.platform.startswith("linux")
        and avail_mb > 0.0
    )
    train_num_workers = resolve_safe_num_workers(
        args.num_workers,
        cache_in_ram=use_ram_cache,
        allow_workers_with_ram_cache=allow_ram_workers,
    )
    if use_ram_cache and allow_ram_workers and train_num_workers > 0:
        max_safe_by_ram = max(
            0,
            int((avail_mb * MAX_RAM_CACHE_FRACTION) // max(1.0, est_mb)) - 1,
        )
        train_num_workers = min(train_num_workers, max_safe_by_ram)
    val_num_workers = 0 if use_ram_cache else train_num_workers

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_gpu_norm = device.type == "cuda"

    train_dataset = LeRobotACTDataset(
        dataset_dir=dataset_dir,
        episode_indices=train_episodes,
        stats=stats,
        n_obs_steps=n_obs_steps,
        chunk_size=chunk_size,
        img_height=img_height,
        img_width=img_width,
        augmenter=train_augmenter,
        cache_in_ram=use_ram_cache,
        return_uint8_hwc=use_gpu_norm,
    )
    val_dataset = LeRobotACTDataset(
        dataset_dir=dataset_dir,
        episode_indices=val_episodes,
        stats=stats,
        n_obs_steps=n_obs_steps,
        chunk_size=chunk_size,
        img_height=img_height,
        img_width=img_width,
        augmenter=None,
        cache_in_ram=use_ram_cache,
        return_uint8_hwc=use_gpu_norm,
    )

    # Mandatory pre-Epoch 1 visual augmentation sanity check
    aug_grid_path = output_dir / "aug_sanity_grid.png"
    save_aug_sanity_grid(
        dataset=train_dataset,
        augmenter=augmenter,
        out_png=aug_grid_path,
        seed=args.seed,
    )
    print(f"[PRE-TRAIN AUDIT] Saved augmentation sanity grid -> {aug_grid_path}")

    # Guarantee BatchNorm2d never receives a 1-sample batch
    eff_batch_size = min(batch_size, max(2, len(train_dataset)))
    drop_last = (len(train_dataset) > eff_batch_size) and (
        len(train_dataset) % eff_batch_size == 1
    )

    use_amp = device.type == "cuda"
    amp_dtype = torch.float32
    use_scaler = False

    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        major, minor = torch.cuda.get_device_capability(device)
        if major >= 8:
            amp_dtype = torch.bfloat16
            use_scaler = False
        else:
            amp_dtype = torch.float16
            use_scaler = True
        gpu_name = torch.cuda.get_device_name(device)
        print(
            f"[DEVICE] CUDA ({gpu_name}, sm_{major}{minor}) | AMP={amp_dtype} | "
            f"GradScaler={use_scaler} | TF32=ON | channels_last=ON | "
            f"train_workers={train_num_workers} | val_workers={val_num_workers} | "
            f"gpu_norm={use_gpu_norm}"
        )
    else:
        print(
            f"[DEVICE] CPU FP32 | train_workers={train_num_workers} | "
            f"val_workers={val_num_workers}"
        )

    img_mean_t = torch.tensor(IMAGENET_MEAN, dtype=torch.float32, device=device).view(
        1, 1, 3, 1, 1
    )
    img_std_t = torch.tensor(IMAGENET_STD, dtype=torch.float32, device=device).view(
        1, 1, 3, 1, 1
    )
    img_scale_t = 1.0 / (255.0 * img_std_t)
    img_bias_t = -img_mean_t / img_std_t

    train_loader_kwargs: dict[str, Any] = {
        "batch_size": eff_batch_size,
        "shuffle": True,
        "num_workers": train_num_workers,
        "pin_memory": (device.type == "cuda"),
        "drop_last": drop_last,
        "worker_init_fn": _worker_init_fn if train_num_workers > 0 else None,
        "persistent_workers": (train_num_workers > 0),
    }
    if train_num_workers > 0:
        train_loader_kwargs["prefetch_factor"] = 2
    train_loader = DataLoader(train_dataset, **train_loader_kwargs)

    val_batch_size = min(
        max(1, batch_size * 2 if device.type == "cuda" else batch_size),
        len(val_dataset),
    )
    val_loader_kwargs: dict[str, Any] = {
        "batch_size": val_batch_size,
        "shuffle": False,
        "num_workers": val_num_workers,
        "pin_memory": (device.type == "cuda"),
        "drop_last": False,
        "worker_init_fn": _worker_init_fn if val_num_workers > 0 else None,
        "persistent_workers": (val_num_workers > 0),
    }
    if val_num_workers > 0:
        val_loader_kwargs["prefetch_factor"] = 2
    val_loader = DataLoader(val_dataset, **val_loader_kwargs)

    model = ACTPolicy(
        num_joints=num_joints,
        n_obs_steps=n_obs_steps,
        chunk_size=chunk_size,
        img_height=img_height,
        img_width=img_width,
        d_model=256,
        nhead=8,
        num_encoder_layers=4,
        num_decoder_layers=4,
        dim_feedforward=1024,
        latent_dim=32,
        dropout=0.0 if is_overfit else 0.1,
        pretrained_backbone=True,
    ).to(device)

    if device.type == "cuda":
        model.backbone.to(memory_format=torch.channels_last)
        model.visual_proj.to(memory_format=torch.channels_last)

    ema = ModelEMA(model, decay=0.999)
    optimizer = build_optimizer(model, lr=args.lr, weight_decay=args.weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    start_epoch = 0
    best_val_mae = float("inf")
    history: list[dict[str, Any]] = []

    if args.resume:
        resume_path = Path(args.resume).expanduser()
        if resume_path.is_file():
            ckpt = torch.load(resume_path, map_location="cpu", weights_only=False)
            model.load_state_dict(ckpt["model_state_dict"])
            ema.ema_model.load_state_dict(ckpt["ema_state_dict"])
            ema.updates = int(ckpt.get("ema_updates", 0))
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
            if use_scaler and "scaler_state_dict" in ckpt:
                scaler.load_state_dict(ckpt["scaler_state_dict"])
            start_epoch = int(ckpt.get("epoch", -1)) + 1
            best_val_mae = float(ckpt.get("best_val_mae", float("inf")))
            print(f"[RESUME] Resumed from {resume_path} at epoch {start_epoch}")

    steps_per_epoch = max(1, len(train_loader))
    total_steps = epochs * steps_per_epoch
    warmup_steps = max(10, int(0.05 * total_steps))
    kl_weight = 1.0 if is_overfit else 10.0
    kl_warmup_epochs = 10 if is_overfit else max(1, min(25, epochs // 4))
    save_every = max(1, int(args.save_every))

    action_mean = np.asarray(stats["action_mean"], dtype=np.float32)
    action_std = np.maximum(np.asarray(stats["action_std"], dtype=np.float32), 1e-6)

    metrics_jsonl_path = output_dir / "metrics.jsonl"
    if start_epoch == 0 and metrics_jsonl_path.exists():
        metrics_jsonl_path.unlink()

    best_pt_path = output_dir / "best.pt"
    last_pt_path = output_dir / "last.pt"
    latest_val_metrics: dict[str, Any] = {}

    print(
        f"\n=== Starting ACT Training ({epochs} epochs | train_samples={len(train_dataset)} "
        f"| val_samples={len(val_dataset)} | batch={eff_batch_size} | save_every={save_every}) ==="
    )

    global_step = start_epoch * steps_per_epoch
    last_completed_epoch = start_epoch - 1
    try:
        for epoch in range(start_epoch, epochs):
            t0 = time.perf_counter()
            model.train()

            kl_beta = kl_weight * min(1.0, float(epoch + 1) / float(kl_warmup_epochs))
            ep_loss_sum = torch.zeros((), dtype=torch.float32, device=device)
            ep_l1_sum = torch.zeros((), dtype=torch.float32, device=device)
            ep_vel_sum = torch.zeros((), dtype=torch.float32, device=device)
            ep_kl_sum = torch.zeros((), dtype=torch.float32, device=device)
            ep_samples = 0

            for batch in train_loader:
                curr_lr = compute_step_lr(
                    base_lr=args.lr,
                    step=global_step,
                    total_steps=total_steps,
                    warmup_steps=warmup_steps,
                )
                optimizer.param_groups[0]["lr"] = curr_lr * 0.2
                if len(optimizer.param_groups) > 1:
                    optimizer.param_groups[1]["lr"] = curr_lr * 0.2
                for pg in optimizer.param_groups[2:]:
                    pg["lr"] = curr_lr

                imgs = _prepare_images_on_device(
                    batch["observation.images.main"].to(device, non_blocking=True),
                    img_scale_t,
                    img_bias_t,
                )
                state = batch["observation.state"].to(device, non_blocking=True)
                target = batch["action"].to(device, non_blocking=True)

                optimizer.zero_grad(set_to_none=True)

                with torch.amp.autocast(
                    device_type=device.type,
                    dtype=amp_dtype,
                    enabled=use_amp,
                ):
                    pred, mu, logvar = model(imgs, state, actions=target)
                    total_loss, l1_loss, vel_loss, kl_div = compute_act_loss(
                        pred=pred,
                        target=target,
                        mu=mu,
                        logvar=logvar,
                        kl_beta=kl_beta,
                    )

                if use_scaler:
                    scaler.scale(total_loss).backward()
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    total_loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    optimizer.step()

                ema.update(model)
                global_step += 1

                bsz = int(imgs.shape[0])
                ep_loss_sum += total_loss.detach() * bsz
                ep_l1_sum += l1_loss.detach() * bsz
                ep_vel_sum += vel_loss.detach() * bsz
                ep_kl_sum += kl_div.detach() * bsz
                ep_samples += bsz

            # Global dataset-wide validation using EMA weights
            val_res = evaluate_global(
                model=ema.ema_model,
                val_loader=val_loader,
                device=device,
                action_mean=action_mean,
                action_std=action_std,
                joint_names=joint_names,
                use_amp=use_amp,
                amp_dtype=amp_dtype,
                img_scale_t=img_scale_t,
                img_bias_t=img_bias_t,
            )
            latest_val_metrics = val_res
            val_mae = float(val_res["val_mae"])
            is_best = val_mae < best_val_mae
            if is_best:
                best_val_mae = val_mae
                clean_best_sd = {
                    k: v.detach().cpu().contiguous()
                    for k, v in ema.ema_model.state_dict().items()
                }
                torch.save(clean_best_sd, best_pt_path)

            denom = float(max(1, ep_samples))
            epoch_dt = time.perf_counter() - t0
            record = {
                "epoch": epoch + 1,
                "lr": round(float(optimizer.param_groups[-1]["lr"]), 8),
                "train_loss": round(float(ep_loss_sum.item()) / denom, 6),
                "train_l1": round(float(ep_l1_sum.item()) / denom, 6),
                "train_vel_l1": round(float(ep_vel_sum.item()) / denom, 6),
                "train_kl": round(float(ep_kl_sum.item()) / denom, 6),
                "val_loss": val_res["val_loss"],
                "val_mae": val_res["val_mae"],
                "val_mae_step0": val_res["val_mae_step0"],
                "val_rmse": val_res["val_rmse"],
                "per_joint_mae": val_res["per_joint_mae"],
                "pred_jerk": val_res["pred_jerk"],
                "best_val_mae": round(best_val_mae, 4),
                "epoch_time_s": round(epoch_dt, 3),
            }
            history.append(record)
            with metrics_jsonl_path.open("a", encoding="utf-8") as mf:
                mf.write(json.dumps(record) + "\n")

            last_completed_epoch = epoch
            if (
                epoch == start_epoch
                or (epoch + 1) % save_every == 0
                or (epoch + 1) == epochs
            ):
                _save_last_checkpoint(
                    path=last_pt_path,
                    epoch=epoch,
                    model=model,
                    ema=ema,
                    optimizer=optimizer,
                    scaler=scaler,
                    best_val_mae=best_val_mae,
                    stats=stats,
                    dataset_fingerprint=dataset_fingerprint,
                    args=args,
                )

            if (epoch + 1) % 10 == 0 or epoch == 0 or (epoch + 1) == epochs or is_best:
                star = " *" if is_best else ""
                print(
                    f"Epoch {epoch + 1:03d}/{epochs:03d} ({epoch_dt:.2f}s) | "
                    f"TrainLoss={record['train_loss']:.4f} (L1={record['train_l1']:.4f}) | "
                    f"ValMAE={record['val_mae']:.3f} deg (step0={record['val_mae_step0']:.3f}) | "
                    f"ValRMSE={record['val_rmse']:.3f} deg | Jerk={record['pred_jerk']:.3f} | "
                    f"PerJoint={record['per_joint_mae']}{star}"
                )

        # Render training curves & validation trajectory comparison plots
        save_training_curves(
            history=history,
            joint_names=joint_names,
            out_png=output_dir / "training_curves.png",
        )
        if best_pt_path.is_file():
            best_sd = torch.load(best_pt_path, map_location=device, weights_only=True)
            ema.ema_model.load_state_dict(best_sd)
            best_eval = evaluate_global(
                model=ema.ema_model,
                val_loader=val_loader,
                device=device,
                action_mean=action_mean,
                action_std=action_std,
                joint_names=joint_names,
                use_amp=use_amp,
                amp_dtype=amp_dtype,
                img_scale_t=img_scale_t,
                img_bias_t=img_bias_t,
            )
            save_val_trajectories(
                preds_deg=best_eval["preds_deg"],
                targets_deg=best_eval["targets_deg"],
                joint_names=joint_names,
                out_png=output_dir / "val_trajectories.png",
            )
        elif latest_val_metrics:
            save_val_trajectories(
                preds_deg=latest_val_metrics["preds_deg"],
                targets_deg=latest_val_metrics["targets_deg"],
                joint_names=joint_names,
                out_png=output_dir / "val_trajectories.png",
            )

        # Export & verify self-contained CPU FP32 ONNX artifact
        export_and_verify_onnx(
            policy=ema.ema_model,
            onnx_path=onnx_out,
            val_dataset=val_dataset,
            stats=stats,
            dataset_fingerprint=dataset_fingerprint,
            img_width=img_width,
            img_height=img_height,
            num_joints=num_joints,
            n_obs_steps=n_obs_steps,
            chunk_size=chunk_size,
            train_mode="overfit" if is_overfit else "full",
            overfit_episodes=selected_overfit_eps,
            stats_source=str(stats.get("computed_on", "train_only")),
        )

        if is_overfit:
            if best_val_mae < 1.5:
                print(
                    f"\n[OVERFIT-N GATE PASSED] Best ValMAE = {best_val_mae:.4f} deg < 1.5 deg. "
                    f"Pipeline verified for full dataset collection!"
                )
            else:
                print(
                    f"\n[OVERFIT-N GATE FAILED] Best ValMAE = {best_val_mae:.4f} deg >= 1.5 deg. "
                    f"Inspect {output_dir / 'training_curves.png'} and dataset quality before scaling up."
                )
                return 1

        print(
            f"\n[DONE] Best ValMAE={best_val_mae:.4f} deg | "
            f"Artifacts saved in {output_dir} & ONNX exported to {onnx_out}"
        )
        return 0
    except KeyboardInterrupt:
        if last_completed_epoch >= start_epoch:
            _save_last_checkpoint(
                path=last_pt_path,
                epoch=last_completed_epoch,
                model=model,
                ema=ema,
                optimizer=optimizer,
                scaler=scaler,
                best_val_mae=best_val_mae,
                stats=stats,
                dataset_fingerprint=dataset_fingerprint,
                args=args,
            )
            print(f"\n[INTERRUPTED] Saved resumable checkpoint -> {last_pt_path}")
        return 130
    finally:
        train_dataset.video_store.close()
        val_dataset.video_store.close()


if __name__ == "__main__":
    sys.exit(main())
