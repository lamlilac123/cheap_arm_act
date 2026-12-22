# File: scripts/step4_train_act.py
"""Step 4 (v2): Fast GPU-augmented, anti-overfit ACT training & self-contained ONNX export.

v2 upgrades (100% state_dict & ONNX contract compatible with v1 / legacy):
- Safe, fail-fast --resume (auto-detects last.pt 0-idx vs best.pt 1-idx, syncs best.pt
  & deduplicated metrics.jsonl, persists global_step/batch_size/horizon_decay/near_k,
  adds --extra-epochs, --reset-optimizer, --reset-lr, --warmup-frac, --reset-patience,
  re-applies weight_decay & lr_scale after optimizer.load_state_dict).
- Removes 7 per-batch .any() CUDA sync stalls in GPURobotArmAugmenter.forward,
  drops redundant contiguous() copy before channels_last, and defers torch.isfinite
  host syncs under FP16 GradScaler while guarding accumulators with torch.where.
- Honest metrics: adds compute_act_loss_detailed (unweighted train_l1 for true gap +
  unclamped train_kl_raw), adds val_mae_near (--near-k, default 5) to evaluate_global
  and --best-metric, and writes epoch_time_s into metrics.jsonl BEFORE flushing.

Drop-in replacement for the existing Step 4 pipeline (100% compatible with
robot_config.json, LeRobot v2.1 meta/info.json, old best.pt/last.pt state_dict keys,
and cheap_arm_act.onnx input/output/metadata contracts).

Key upgrades over the legacy script:
1. Root-cause speed fixes (90s -> ~5-12s/epoch on Kaggle T4/P100 for 20k frames):
   - Single contiguous pre-allocated uint8 RAM cache (zero np.stack 2x spike,
     zero fragmentation, shared store in --overfit-n).
   - Eliminates the max_safe_by_ram worker-collapse bug (old script crushed
     num_workers to 0 whenever dataset > ~50% of 65% RAM, starving the GPU on
     single-threaded CPU JPEG encode/decode + float64 np.random.normal).
   - Vectorized GPU-batched physics-safe augmentation (GPURobotArmAugmenter):
     soft_shadow, lighting_wb, color_sat, blur_jpeg (GPU low-res/quant sim),
     sensor_noise, mount_jitter, and optional micro_cutout (< 0.5 ms/batch on GPU).
   - Double-buffered pinned host staging for zero-copy, race-free async H2D DMA.
   - Disk fallback safety (if dataset truly exceeds RAM): EpisodePoolBatchSampler
     + max_open_caps=32 prevents catastrophic H.264 random-seek thrashing.
   - Timing breakdown logged per epoch (data/gpu/val/io) to expose any bottleneck.
2. Root-cause anti-overfit fixes (fixing Epoch-6 overfitting on correlated 25 fps demos):
   - Stateless functional DropPath (stochastic depth) & spatial visual token dropout
     (zero new parameters/buffers -> 100% backward-compatible state_dict & ONNX graph).
   - Optional backbone stage freezing & warmup freeze (--freeze-backbone-epochs)
     to stop random Transformer head gradients from wrecking pretrained MobileNetV3.
   - Stronger default regularization (AdamW wd=0.05 excluding 1D/bias/norm/embed/pos,
     dropout=0.25, token_dropout=0.10, drop_path=0.10, micro_cutout=0.25).
   - Optional --horizon-decay (focus L1 on near-term steps t..t+3), --kl-weight /
     --kl-warmup-epochs / --kl-free-bits, and --train-stride (temporal redundancy).
   - Dual EMA/Raw evaluation (--eval-source both) + responsive default ema_decay=0.995.
   - Safe post-training BatchNorm recalibration (kept ONLY if ValMAE strictly improves).
   - Early stopping (--patience), wall-clock budget (--max-minutes), NaN/Inf step guard,
     and strict legacy TorchScript ONNX export (dynamo=False when supported, opset=17).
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
import shutil
import sys
import time
import unicodedata
from typing import Any, Iterator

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
from torch.utils.data import DataLoader, Dataset, Sampler  # noqa: E402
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
MAX_RAM_CACHE_FRACTION: float = 0.72
MIN_RAM_HEADROOM_MB: float = 2048.0
DEFAULT_DROPOUT_FULL: float = 0.25
DEFAULT_WEIGHT_DECAY_FULL: float = 0.05
DEFAULT_TOKEN_DROPOUT_FULL: float = 0.10
DEFAULT_DROP_PATH_FULL: float = 0.10
DEFAULT_EMA_DECAY: float = 0.995
MAX_CONSECUTIVE_NONFINITE: int = 20

# ────────────────────── console formatting (log layout) ──────────────────────
# Total layout budget is 79 columns: fits an 80-col non-TTY `docker compose exec`
# (where shutil.get_terminal_size falls back to 80), an 80-col SSH shell and the
# wide Kaggle notebook console alike. Widening it would wrap in `make train`.
PANEL_W: int = 79
# ep, time, trL1, KL clamped/raw, val°, near<k>, best -> sum 57 + 3*7 + 1 = 79
EP_COLS: tuple[int, ...] = (7, 6, 7, 11, 7, 7, 12)
# total = sum(cols) + 3*n + 1 (two border chars + n-1 separators + n*2 padding)
assert sum(EP_COLS) + 3 * len(EP_COLS) + 1 == PANEL_W, "EP_COLS/PANEL_W out of sync"


def _human_int(value: float) -> str:
    """Compact count for logs: 28634 -> '28.6k', 10304 -> '10.3k'."""
    v = float(value)
    if abs(v) < 1000.0:
        return f"{int(round(v))}"
    if abs(v) < 1_000_000.0:
        return f"{v / 1000.0:.1f}k"
    return f"{v / 1_000_000.0:.2f}M"


def _human_dur(seconds: float) -> str:
    """Compact duration: 43 -> '43s', 431 -> '7m11s', 4200 -> '1h10m'."""
    s = max(0.0, float(seconds))
    if s < 60.0:
        return f"{s:.0f}s"
    if s < 3600.0:
        return f"{int(s // 60)}m{int(s % 60):02d}s"
    return f"{int(s // 3600)}h{int((s % 3600) // 60):02d}m"


def _num(value: float, fmt: str = "g") -> str:
    """Format a numeric flag/metric compactly (0.2 stays '0.2', 1.0 -> '1')."""
    return f"{float(value):{fmt}}"


def _dw(text: str) -> int:
    """Terminal display width: wide/fullwidth glyphs and emoji count as 2."""
    width = 0
    for ch in text:
        if ch in "\ufe0e\ufe0f\u200d" or unicodedata.combining(ch):
            continue
        width += 2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1
    return width


def _pad(text: str, width: int, align: str = "l") -> str:
    """Pad to a display width (not a codepoint count)."""
    gap = max(0, width - _dw(text))
    return (" " * gap + text) if align == "r" else (text + " " * gap)


def _clip(text: str, width: int) -> str:
    """Truncate to a display width, adding an ellipsis only when cut."""
    if _dw(text) <= width:
        return text
    out = ""
    for ch in text:
        if _dw(out + ch) > width - 1:
            break
        out += ch
    return out + "…"


def _panel(title: str, rows: list[tuple[str, str, str]]) -> str:
    """Rounded panel; rows are (icon, label, value) tuples."""
    head = f"╭─ {title} "
    top = head + "─" * max(1, PANEL_W - 1 - _dw(head)) + "╮"
    inner = PANEL_W - 4
    body: list[str] = []
    for icon, label, value in rows:
        lead = _pad(_clip(f"{icon} {label}", 12), 13)
        body.append("│ " + _pad(_clip(lead + value, inner), inner) + " │")
    return "\n".join([top, *body, "╰" + "─" * (PANEL_W - 2) + "╯"])


def _ep_border(part: str) -> str:
    """Border of the per-epoch table: 'top' | 'mid' | 'bot'."""
    chunks = ["─" * (w + 2) for w in EP_COLS]
    if part == "top":
        return "╭" + "┬".join(chunks) + "╮"
    if part == "mid":
        return "├" + "┼".join(chunks) + "┤"
    return "╰" + "┴".join(chunks) + "╯"


def _ep_row(cells: list[tuple[str, str]]) -> str:
    """One row of the per-epoch table; cells are (text, 'l'|'r')."""
    parts: list[str] = []
    for (text, align), width in zip(cells, EP_COLS):
        parts.append(" " + _pad(_clip(text, width), width, align) + " ")
    return "│" + "│".join(parts) + "│"


def _ep_header(near_k: int) -> str:
    """Column header of the per-epoch table."""
    return _ep_row(
        [
            ("ep", "l"),
            ("time", "r"),
            ("trL1", "r"),
            ("KL c/r", "r"),
            ("val°", "r"),
            (f"near{near_k}", "r"),
            ("best@ep src", "l"),
        ]
    )


def _wrap_tokens(tokens: list[str], width: int, indent: str = "") -> str:
    """Wrap a token list on spaces only (never split a flag in half)."""
    lines: list[str] = []
    line = ""
    for tok in tokens:
        if len(tok) > width:
            tok = _clip(tok, width)
        candidate = f"{line} {tok}" if line else tok
        if line and len(candidate) > width:
            lines.append(line)
            line = tok
        else:
            line = candidate
    if line:
        lines.append(line)
    return ("\n" + indent).join(lines)


def _non_default_flags(args: Any, skip: tuple[str, ...]) -> list[str]:
    """Flags that differ from their argparse default (drops log noise)."""
    defaults = vars(parse_args([]))
    out: list[str] = []
    for key in sorted(vars(args)):
        if key in skip:
            continue
        cur = getattr(args, key)
        ref = defaults.get(key, cur)
        if isinstance(cur, float) and isinstance(ref, (int, float)):
            if abs(float(cur) - float(ref)) < 1e-12:
                continue
        elif cur == ref:
            continue
        flag = f"--{key.replace('_', '-')}"
        if isinstance(cur, bool) and cur:
            out.append(flag)
        elif isinstance(cur, float):
            out.append(f"{flag}={_num(cur)}")
        else:
            out.append(f"{flag}={cur}")
    return out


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


def _atomic_torch_save(payload: Any, target_path: Path) -> None:
    """Write a PyTorch checkpoint atomically via temp file + os.replace."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.with_name(f".{target_path.name}.tmp")
    torch.save(payload, tmp_path)
    os.replace(tmp_path, target_path)


def _atomic_savefig(fig: plt.Figure, out_png: Path, dpi: int = 115) -> None:
    """Save a Matplotlib figure atomically as PNG and always close it."""
    out_png.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_png.with_name(f".{out_png.name}.tmp")
    try:
        fig.savefig(tmp_path, format="png", dpi=dpi, bbox_inches="tight")
        os.replace(tmp_path, out_png)
    finally:
        plt.close(fig)


def _strip_compile_prefix(
    state_dict: dict[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    """Strip torch.compile '_orig_mod.' prefix if present in saved state_dict keys."""
    prefix = "_orig_mod."
    if any(k.startswith(prefix) for k in state_dict):
        return {
            (k[len(prefix) :] if k.startswith(prefix) else k): v
            for k, v in state_dict.items()
        }
    return state_dict


def extract_model_state_dict(ckpt: dict[str, Any]) -> dict[str, torch.Tensor]:
    """Accept either a metadata-wrapped best.pt checkpoint or a legacy raw state_dict."""
    if (
        isinstance(ckpt, dict)
        and "model_state_dict" in ckpt
        and isinstance(ckpt["model_state_dict"], dict)
    ):
        return _strip_compile_prefix(ckpt["model_state_dict"])
    if (
        isinstance(ckpt, dict)
        and "ema_state_dict" in ckpt
        and isinstance(ckpt["ema_state_dict"], dict)
    ):
        return _strip_compile_prefix(ckpt["ema_state_dict"])
    return _strip_compile_prefix(ckpt)


def _make_grad_scaler(enabled: bool) -> Any:
    """Construct GradScaler compatible with PyTorch 2.0-2.6+."""
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        try:
            sig = inspect.signature(torch.amp.GradScaler.__init__)
            if "device" in sig.parameters:
                return torch.amp.GradScaler("cuda", enabled=enabled)
        except (ValueError, TypeError):
            pass
    return torch.cuda.amp.GradScaler(enabled=enabled)


def _make_autocast(device_type: str, dtype: torch.dtype, enabled: bool) -> Any:
    """Construct autocast context compatible with PyTorch 2.0-2.6+."""
    return torch.amp.autocast(device_type=device_type, dtype=dtype, enabled=enabled)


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
    gpu_aug: bool = True,
) -> int:
    """Select safe DataLoader worker count with Linux /dev/shm guard (< 256 MB -> 0)."""
    if cache_in_ram and gpu_aug:
        return 0

    if requested_workers is None:
        cpu_count = os.cpu_count() or 2
        if cpu_count >= 4:
            workers = min(4, cpu_count - 1)
        elif cpu_count >= 2:
            workers = max(1, cpu_count // 2)
        else:
            workers = 0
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
    min_headroom_mb: float = MIN_RAM_HEADROOM_MB,
) -> tuple[bool, float, float]:
    """Check whether a contiguous uint8 RGB buffer fits safely in available RAM."""
    est_bytes = int(total_frames * img_height * img_width * 3 * 1.03)
    avail_bytes = get_available_ram_bytes()
    est_mb = est_bytes / (1024.0 * 1024.0)
    if avail_bytes is None or avail_bytes <= 0:
        return False, est_mb, 0.0
    avail_mb = avail_bytes / (1024.0 * 1024.0)
    fits_fraction = est_bytes <= int(avail_bytes * max_fraction)
    fits_headroom = (avail_mb - est_mb) >= min_headroom_mb
    return bool(fits_fraction and fits_headroom), est_mb, avail_mb


def _prepare_images_on_device(
    imgs: torch.Tensor,
    img_scale: torch.Tensor,
    img_bias: torch.Tensor,
) -> torch.Tensor:
    """Convert uint8 [B, T, H, W, 3] batches to ImageNet-normalized float32 [B, T, 3, H, W]."""
    if imgs.dtype == torch.uint8:
        x = imgs.permute(0, 1, 4, 2, 3).contiguous().to(dtype=torch.float32)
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
            "config_source": str(cfg_path),
        }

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
        "config_source": str(info_path) if info_path.is_file() else "defaults",
    }


def _drop_path(x: torch.Tensor, drop_prob: float, training: bool) -> torch.Tensor:
    """Stateless per-sample stochastic depth (zero params/buffers, ONNX-invisible)."""
    if drop_prob <= 0.0 or not training:
        return x
    keep_prob = 1.0 - drop_prob
    shape = (x.shape[0],) + (1,) * (x.ndim - 1)
    mask = x.new_empty(shape).bernoulli_(keep_prob)
    if keep_prob > 0.0:
        mask.div_(keep_prob)
    return x * mask


def _token_dropout(
    tokens: torch.Tensor, drop_prob: float, training: bool
) -> torch.Tensor:
    """Stateless spatial visual token dropout during training only (ONNX-invisible)."""
    if drop_prob <= 0.0 or not training:
        return tokens
    keep_prob = 1.0 - drop_prob
    bsz, n_tok, _ = tokens.shape
    mask = tokens.new_empty((bsz, n_tok, 1)).bernoulli_(keep_prob)
    if keep_prob > 0.0:
        mask.div_(keep_prob)
    return tokens * mask


class GPURobotArmAugmenter(nn.Module):
    """Vectorized, temporally consistent, physics-safe augmentation on GPU/CPU batches.

    Applies the exact same random parameters across all n_obs_steps frames within each
    sample in a batch [B, T, 3, H, W] (float32 in [0, 1]). Replaces slow single-threaded
    OpenCV JPEG encode/decode & float64 CPU noise (~80s/epoch) with <0.5 ms/batch GPU ops.
    """

    STEP_NAMES: tuple[str, ...] = (
        "soft_shadow",
        "lighting_wb",
        "color_sat",
        "blur_jpeg",
        "sensor_noise",
        "mount_jitter",
        "micro_cutout",
    )

    def __init__(
        self,
        img_height: int = 288,
        img_width: int = 352,
        jitter_frac: float = 0.02,
        cutout_prob: float = 0.25,
    ) -> None:
        super().__init__()
        self.img_height = int(img_height)
        self.img_width = int(img_width)
        self.jitter_frac = max(0.0, float(jitter_frac))
        self.cutout_prob = min(max(0.0, float(cutout_prob)), 1.0)

        sh_h = max(2, self.img_height // 4)
        sh_w = max(2, self.img_width // 4)
        yy = torch.arange(sh_h, dtype=torch.float32) * (
            float(self.img_height) / float(sh_h)
        )
        xx = torch.arange(sh_w, dtype=torch.float32) * (
            float(self.img_width) / float(sh_w)
        )
        grid_y, grid_x = torch.meshgrid(yy, xx, indexing="ij")
        self.register_buffer("_shadow_yy", grid_y.unsqueeze(0), persistent=False)
        self.register_buffer("_shadow_xx", grid_x.unsqueeze(0), persistent=False)

        # Separable 3x3 Gaussian blur kernel (sigma ~= 0.85) for fast depthwise conv2d.
        k1d = torch.tensor([0.23, 0.54, 0.23], dtype=torch.float32)
        k2d = (k1d[:, None] * k1d[None, :]).view(1, 1, 3, 3)
        self.register_buffer("_blur_kernel", k2d.repeat(3, 1, 1, 1), persistent=False)

        # Normalized pixel coordinate grids for vectorized micro-cutout.
        cy = torch.linspace(0.0, 1.0, self.img_height, dtype=torch.float32).view(
            1, self.img_height, 1
        )
        cx = torch.linspace(0.0, 1.0, self.img_width, dtype=torch.float32).view(
            1, 1, self.img_width
        )
        self.register_buffer("_coord_y", cy, persistent=False)
        self.register_buffer("_coord_x", cx, persistent=False)

    def _rand_u(
        self,
        shape: tuple[int, ...],
        low: float,
        high: float,
        device: torch.device,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        return (
            torch.rand(shape, device=device, dtype=torch.float32, generator=generator)
            * (high - low)
            + low
        )

    @torch.no_grad()
    def forward(
        self,
        x: torch.Tensor,
        only: str | None = None,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Apply physics-safe augmentations to x: [B, T, 3, H, W] float32 in [0, 1]."""
        if only is not None and only not in self.STEP_NAMES:
            raise ValueError(
                f"Unknown augmentation step {only!r}; expected one of {self.STEP_NAMES}"
            )

        out = x.float()
        bsz, t_obs, channels, height, width = out.shape
        device = out.device
        aspect = float(width) / float(max(1, height))

        def step_mask(prob: float, step_name: str) -> torch.Tensor:
            if only is not None:
                val = 1.0 if only == step_name else 0.0
                return torch.full((bsz,), val, device=device, dtype=torch.bool)
            if prob <= 0.0:
                return torch.zeros((bsz,), device=device, dtype=torch.bool)
            return (
                torch.rand(
                    (bsz,), device=device, dtype=torch.float32, generator=generator
                )
                < prob
            )

        # 1. Soft directional / double-edge arm shadow (temporally consistent).
        if only is None or only == "soft_shadow":
            m_sh = step_mask(0.70, "soft_shadow")
            sx = self._shadow_xx
            sy = self._shadow_yy
            angle = self._rand_u((bsz, 1, 1), 0.0, 2.0 * math.pi, device, generator)
            nx = torch.cos(angle)
            ny = torch.sin(angle)
            cx = self._rand_u(
                (bsz, 1, 1), 0.15 * width, 0.85 * width, device, generator
            )
            cy = self._rand_u(
                (bsz, 1, 1), 0.15 * height, 0.85 * height, device, generator
            )
            soft = self._rand_u((bsz, 1, 1), 24.0, 68.0, device, generator)
            dist = (sx - cx) * nx + (sy - cy) * ny
            w_sh = torch.sigmoid(torch.clamp(dist / soft, -12.0, 12.0))
            gain = self._rand_u((bsz, 1, 1), 0.55, 0.86, device, generator)
            sh_small = 1.0 - (1.0 - gain) * w_sh
            sh_small = torch.where(
                m_sh.view(bsz, 1, 1), sh_small, torch.ones_like(sh_small)
            )
            sh_full = F.interpolate(
                sh_small.unsqueeze(1),
                size=(height, width),
                mode="bilinear",
                align_corners=False,
            )
            out = out * sh_full.unsqueeze(1)

        # 2. Lighting + Gamma + White Balance (fused FP32 ops).
        if only is None or only == "lighting_wb":
            m_lt = step_mask(0.80, "lighting_wb")
            brightness = self._rand_u((bsz, 1, 1, 1, 1), -0.10, 0.10, device, generator)
            contrast = self._rand_u((bsz, 1, 1, 1, 1), 0.80, 1.20, device, generator)
            gamma = self._rand_u((bsz, 1, 1, 1, 1), 0.78, 1.28, device, generator)
            wb = self._rand_u((bsz, 1, 3, 1, 1), 0.88, 1.12, device, generator)
            lit = (
                (out.clamp(min=1e-5, max=1.0).pow(gamma) - 0.5) * contrast
                + 0.5
                + brightness
            ) * wb
            lit = lit.clamp_(0.0, 1.0)
            out = torch.where(m_lt.view(bsz, 1, 1, 1, 1), lit, out)

        # 3. Color saturation jitter (ITU-R BT.601 luminance weights).
        if only is None or only == "color_sat":
            m_sat = step_mask(0.65, "color_sat")
            sat = self._rand_u((bsz, 1, 1, 1, 1), 0.75, 1.25, device, generator)
            gray = (
                out[:, :, 0:1] * 0.299 + out[:, :, 1:2] * 0.587 + out[:, :, 2:3] * 0.114
            )
            sat_out = (gray + sat * (out - gray)).clamp_(0.0, 1.0)
            out = torch.where(m_sat.view(bsz, 1, 1, 1, 1), sat_out, out)

        # 4. Defocus blur + low-res/quantization compression artifact sim (replaces slow CPU JPEG).
        if only is None or only == "blur_jpeg":
            m_bj = step_mask(0.60, "blur_jpeg")
            flat = out.reshape(bsz * t_obs, channels, height, width)
            # Soft variable-strength Gaussian blur blend.
            blurred = F.conv2d(
                F.pad(flat, (1, 1, 1, 1), mode="reflect"),
                self._blur_kernel,
                groups=channels,
            )
            if only == "blur_jpeg":
                b_alpha = torch.full((bsz, 1, 1, 1, 1), 0.85, device=device)
            else:
                do_b = (
                    torch.rand((bsz,), device=device, generator=generator) < 0.65
                ).float()
                b_alpha = (
                    do_b * self._rand_u((bsz,), 0.25, 1.0, device, generator)
                ).view(bsz, 1, 1, 1, 1)
            bl_5d = blurred.reshape(bsz, t_obs, channels, height, width)
            mixed = out + b_alpha * (bl_5d - out)

            # Fast webcam/MJPEG downscale-upscale + mild luma quantization.
            down_h = max(16, int(round(height * 0.65)))
            down_w = max(16, int(round(width * 0.65)))
            flat_m = mixed.reshape(bsz * t_obs, channels, height, width)
            low = F.interpolate(
                flat_m, size=(down_h, down_w), mode="bilinear", align_corners=False
            )
            up = F.interpolate(
                low, size=(height, width), mode="bilinear", align_corners=False
            ).reshape(bsz, t_obs, channels, height, width)
            levels = self._rand_u((bsz, 1, 1, 1, 1), 32.0, 96.0, device, generator)
            q_up = torch.round(up * levels) / levels
            c_alpha = self._rand_u((bsz, 1, 1, 1, 1), 0.35, 0.90, device, generator)
            bj_out = (mixed + c_alpha * (q_up - mixed)).clamp_(0.0, 1.0)
            out = torch.where(m_bj.view(bsz, 1, 1, 1, 1), bj_out, out)

        # 5. Sensor Gaussian noise (shared sigma & spatial map per sample across T).
        if only is None or only == "sensor_noise":
            m_ns = step_mask(0.45, "sensor_noise")
            sigma = self._rand_u(
                (bsz, 1, 1, 1, 1), 1.5 / 255.0, 6.0 / 255.0, device, generator
            )
            noise = torch.randn(
                (bsz, 1, channels, height, width),
                device=device,
                dtype=torch.float32,
                generator=generator,
            )
            noisy = (out + noise * sigma).clamp_(0.0, 1.0)
            out = torch.where(m_ns.view(bsz, 1, 1, 1, 1), noisy, out)

        # 6. Camera mount affine jitter (aspect-corrected rotation, reflect padding).
        if self.jitter_frac > 0.0 and (only is None or only == "mount_jitter"):
            m_jit = step_mask(0.75, "mount_jitter")
            jf = self.jitter_frac
            tx_norm = self._rand_u((bsz,), -2.0 * jf, 2.0 * jf, device, generator)
            ty_norm = self._rand_u((bsz,), -2.0 * jf, 2.0 * jf, device, generator)
            scale_jit = min(0.05, jf * 1.0)
            scale = self._rand_u(
                (bsz,), 1.0 - scale_jit, 1.0 + scale_jit, device, generator
            )
            rot_max_deg = min(2.5, max(0.3, jf * 60.0))
            rot_rad = self._rand_u(
                (bsz,),
                -rot_max_deg * math.pi / 180.0,
                rot_max_deg * math.pi / 180.0,
                device,
                generator,
            )
            # Active mask: identity transform for unselected samples in batch.
            tx_norm = torch.where(m_jit, tx_norm, torch.zeros_like(tx_norm))
            ty_norm = torch.where(m_jit, ty_norm, torch.zeros_like(ty_norm))
            scale = torch.where(m_jit, scale, torch.ones_like(scale))
            rot_rad = torch.where(m_jit, rot_rad, torch.zeros_like(rot_rad))

            inv_s = 1.0 / scale
            cos_r = torch.cos(rot_rad) * inv_s
            sin_r = torch.sin(rot_rad) * inv_s

            theta = torch.zeros((bsz, 2, 3), device=device, dtype=torch.float32)
            theta[:, 0, 0] = cos_r
            theta[:, 0, 1] = sin_r / aspect
            theta[:, 0, 2] = -tx_norm
            theta[:, 1, 0] = -sin_r * aspect
            theta[:, 1, 1] = cos_r
            theta[:, 1, 2] = -ty_norm

            grid = F.affine_grid(
                theta,
                size=(bsz, t_obs * channels, height, width),
                align_corners=False,
            )
            warped = F.grid_sample(
                out.reshape(bsz, t_obs * channels, height, width),
                grid,
                mode="bilinear",
                padding_mode="reflection",
                align_corners=False,
            )
            out = warped.reshape(bsz, t_obs, channels, height, width)

        # 7. Small micro-cutout (1-2 tiny mean-filled patches, prevents background memorization).
        if only == "micro_cutout" or (only is None and self.cutout_prob > 0.0):
            m_cut = step_mask(self.cutout_prob, "micro_cutout")
            mean_col = out.mean(dim=(1, 3, 4), keepdim=True)
            keep_mask = torch.ones(
                (bsz, height, width), device=device, dtype=torch.bool
            )
            for _ in range(2):
                ph = self._rand_u((bsz, 1, 1), 0.04, 0.10, device, generator)
                pw = self._rand_u((bsz, 1, 1), 0.04, 0.10, device, generator)
                cy = self._rand_u((bsz, 1, 1), 0.05, 0.95, device, generator)
                cx = self._rand_u((bsz, 1, 1), 0.05, 0.95, device, generator)
                in_box = ((self._coord_y - cy).abs() <= (ph * 0.5)) & (
                    (self._coord_x - cx).abs() <= (pw * 0.5)
                )
                in_box = in_box & m_cut.view(bsz, 1, 1)
                keep_mask = keep_mask & (~in_box)
            out = torch.where(keep_mask.view(bsz, 1, 1, height, width), out, mean_col)

        return out


class RobotArmAugmenter:
    """Legacy CPU physics-safe augmentation (used only when --cpu-aug is explicitly passed)."""

    STEP_NAMES: tuple[str, ...] = (
        "soft_shadow",
        "lighting_wb",
        "color_sat",
        "blur_jpeg",
        "sensor_noise",
        "mount_jitter",
    )

    def __init__(
        self,
        img_height: int = 288,
        img_width: int = 352,
        jitter_frac: float = 0.02,
    ) -> None:
        self.img_height = int(img_height)
        self.img_width = int(img_width)
        self.jitter_frac = max(0.0, float(jitter_frac))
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
        apply_sat = bool(only == "color_sat" or (only is None and rng.random() < 0.65))
        apply_blur_jpeg = bool(
            only == "blur_jpeg" or (only is None and rng.random() < 0.40)
        )
        apply_noise = bool(
            only == "sensor_noise" or (only is None and rng.random() < 0.45)
        )
        apply_jitter = bool(
            only == "mount_jitter"
            or (only is None and self.jitter_frac > 0.0 and rng.random() < 0.75)
        )

        shadow_rgb: np.ndarray | None = None
        if apply_shadow:
            angle_rad = float(rng.uniform(0.0, 2.0 * math.pi))
            nx, ny = math.cos(angle_rad), math.sin(angle_rad)
            cx = float(rng.uniform(0.15 * w, 0.85 * w))
            cy = float(rng.uniform(0.15 * h, 0.85 * h))
            signed_dist = (self._shadow_xx - cx) * nx + (self._shadow_yy - cy) * ny
            softness = float(rng.uniform(24.0, 68.0))
            shadow_weight = 1.0 / (
                1.0 + np.exp(-np.clip(signed_dist / softness, -12.0, 12.0))
            )
            shadow_gain = float(rng.uniform(0.55, 0.86))
            shadow_small_u8 = np.clip(
                (1.0 - (1.0 - shadow_gain) * shadow_weight) * 255.0 + 0.5, 0.0, 255.0
            ).astype(np.uint8)
            shadow_u8 = cv2.resize(
                shadow_small_u8, (w, h), interpolation=cv2.INTER_LINEAR
            )
            shadow_rgb = cv2.cvtColor(shadow_u8, cv2.COLOR_GRAY2RGB)

        lighting_lut: np.ndarray | None = None
        if apply_lighting:
            brightness = float(rng.uniform(-25.0, 25.0))
            contrast = float(rng.uniform(0.80, 1.20))
            gamma = float(rng.uniform(0.78, 1.28))
            wb_gains = rng.uniform(0.88, 1.12, size=(1, 1, 3)).astype(np.float32)
            base_lit = (
                (np.power(self._lut_base, gamma) * 255.0 - 127.5) * contrast
                + 127.5
                + brightness
            )
            lut = np.clip(
                base_lit[:, None] * wb_gains.reshape(1, 3), 0.0, 255.0
            ).astype(np.uint8)
            lighting_lut = np.ascontiguousarray(lut.reshape(256, 1, 3))

        sat_factor = float(rng.uniform(0.75, 1.25)) if apply_sat else 1.0
        do_blur = False
        blur_sigma = 0.0
        jpeg_quality = 90
        if apply_blur_jpeg:
            do_blur = bool(only == "blur_jpeg" or rng.random() < 0.65)
            blur_sigma = float(rng.uniform(0.35, 1.05))
            jpeg_quality = int(rng.integers(55, 88))

        noise_map: np.ndarray | None = None
        if apply_noise:
            noise_sigma = float(rng.uniform(1.5, 6.0))
            noise_f32 = rng.standard_normal(size=(h, w, 3), dtype=np.float32)
            noise_map = np.rint(noise_f32 * noise_sigma).astype(np.int16)

        affine_mat: np.ndarray | None = None
        if apply_jitter and self.jitter_frac > 0.0:
            jf = self.jitter_frac
            tx = float(rng.uniform(-jf * w, jf * w))
            ty = float(rng.uniform(-jf * h, jf * h))
            sc_j = min(0.05, jf)
            scale = float(rng.uniform(1.0 - sc_j, 1.0 + sc_j))
            rot_deg_max = min(2.5, max(0.3, jf * 60.0))
            rot_deg = float(rng.uniform(-rot_deg_max, rot_deg_max))
            mat = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), rot_deg, scale)
            mat[0, 2] += tx
            mat[1, 2] += ty
            affine_mat = mat.astype(np.float32)

        return {
            "apply_shadow": apply_shadow,
            "shadow_rgb": shadow_rgb,
            "apply_lighting": apply_lighting,
            "lighting_lut": lighting_lut,
            "apply_sat": apply_sat,
            "sat_factor": sat_factor,
            "apply_blur_jpeg": apply_blur_jpeg,
            "do_blur": do_blur,
            "blur_sigma": blur_sigma,
            "jpeg_quality": jpeg_quality,
            "apply_noise": apply_noise,
            "noise_map": noise_map,
            "apply_jitter": apply_jitter,
            "affine_mat": affine_mat,
        }

    def _transform_single_frame(
        self, rgb: np.ndarray, params: dict[str, Any]
    ) -> np.ndarray:
        out_u8 = rgb
        if params["apply_shadow"] and params["shadow_rgb"] is not None:
            shadow_rgb = params["shadow_rgb"]
            if shadow_rgb.shape[:2] != out_u8.shape[:2]:
                shadow_rgb = cv2.resize(
                    shadow_rgb,
                    (out_u8.shape[1], out_u8.shape[0]),
                    interpolation=cv2.INTER_LINEAR,
                )
            out_u8 = cv2.multiply(out_u8, shadow_rgb, scale=1.0 / 255.0)
        if params["apply_lighting"] and params["lighting_lut"] is not None:
            out_u8 = cv2.LUT(out_u8, params["lighting_lut"])
        if params["apply_sat"]:
            sat = float(params["sat_factor"])
            gray = cv2.cvtColor(out_u8, cv2.COLOR_RGB2GRAY)
            gray_rgb = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
            out_u8 = cv2.addWeighted(out_u8, sat, gray_rgb, 1.0 - sat, 0.0)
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
        if params["apply_noise"] and params["noise_map"] is not None:
            noise_map = params["noise_map"]
            if noise_map.shape[:2] != out_u8.shape[:2]:
                noise_map = cv2.resize(
                    noise_map,
                    (out_u8.shape[1], out_u8.shape[0]),
                    interpolation=cv2.INTER_LINEAR,
                )
            out_u8 = np.clip(out_u8.astype(np.int16) + noise_map, 0, 255).astype(
                np.uint8
            )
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
    """Contiguous zero-fragmentation RAM buffer or LRU disk video decoder."""

    def __init__(
        self,
        video_paths: dict[int, Path],
        episode_lengths: dict[int, int],
        img_height: int,
        img_width: int,
        cache_in_ram: bool = False,
        max_open_caps: int = 32,
        max_cached_frames: int = 512,
    ) -> None:
        self.video_paths = dict(video_paths)
        self.episode_lengths = {int(k): int(v) for k, v in episode_lengths.items()}
        self.img_height = int(img_height)
        self.img_width = int(img_width)
        self.cache_in_ram = bool(cache_in_ram)
        self.max_open_caps = int(max_open_caps)
        self.max_cached_frames = int(max_cached_frames)

        self._ram_buf: np.ndarray | None = None
        self._ep_offsets: dict[int, tuple[int, int]] = {}
        self._owner_pid: int = os.getpid()
        self._cap_cache: OrderedDict[int, tuple[cv2.VideoCapture, int]] = OrderedDict()
        self._frame_cache: OrderedDict[tuple[int, int], np.ndarray] = OrderedDict()

        if self.cache_in_ram:
            self._preload_all_to_contiguous_ram()

    def _preload_all_to_contiguous_ram(self) -> None:
        """Decode all episodes straight into ONE pre-allocated uint8 array (no 2x np.stack spike)."""
        sorted_eps = sorted(self.video_paths.keys())
        total_expected = sum(self.episode_lengths[ep] for ep in sorted_eps)
        t_start = time.perf_counter()
        print(
            f"[RAM CACHE] Preloading {len(sorted_eps)} episodes ({total_expected} frames, "
            f"{self.img_width}x{self.img_height}) into single contiguous buffer..."
        )
        ram_buf = np.empty(
            (total_expected, self.img_height, self.img_width, 3), dtype=np.uint8
        )
        cursor = 0
        short_warnings = 0
        for ep_idx in sorted_eps:
            vid_path = self.video_paths[ep_idx]
            exp_len = self.episode_lengths[ep_idx]
            cap = cv2.VideoCapture(str(vid_path))
            decoded = 0
            try:
                if not cap.isOpened():
                    raise RuntimeError(f"Failed to open video {vid_path}")
                while decoded < exp_len:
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
                    cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB, dst=ram_buf[cursor + decoded])
                    decoded += 1
            finally:
                cap.release()

            if decoded == 0:
                raise RuntimeError(f"Decoded 0 frames from {vid_path}")
            if decoded < exp_len:
                short_warnings += 1
                ram_buf[cursor + decoded : cursor + exp_len] = ram_buf[
                    cursor + decoded - 1
                ]
                if short_warnings <= 5:
                    print(
                        f"[WARN] Episode {ep_idx}: video decoded {decoded} < parquet {exp_len} frames; "
                        f"padded tail with last valid frame."
                    )
            self._ep_offsets[ep_idx] = (cursor, exp_len)
            cursor += exp_len

        ram_buf.setflags(write=False)
        self._ram_buf = ram_buf
        dt = time.perf_counter() - t_start
        mb = ram_buf.nbytes / (1024.0 * 1024.0)
        print(
            f"[RAM CACHE READY] Loaded {total_expected} frames ({mb:.1f} MB) in {dt:.1f}s "
            f"(short_videos_padded={short_warnings})."
        )

    def get_ram_row_index(self, ep_idx: int, frame_idx: int) -> int:
        """Map (episode_index, frame_index) to its contiguous row in _ram_buf."""
        start, length = self._ep_offsets[ep_idx]
        clamped = min(max(0, int(frame_idx)), length - 1)
        return start + clamped

    def _ensure_process_local_state(self) -> None:
        pid = os.getpid()
        if pid != self._owner_pid:
            self._cap_cache.clear()
            self._frame_cache.clear()
            self._owner_pid = pid

    def get_frame(self, ep_idx: int, frame_idx: int) -> np.ndarray:
        """Retrieve one RGB uint8 frame [H, W, 3] by (episode_index, frame_index)."""
        if self.cache_in_ram and self._ram_buf is not None:
            return self._ram_buf[self.get_ram_row_index(ep_idx, frame_idx)]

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


class EpisodePoolBatchSampler(Sampler[list[int]]):
    """Disk-friendly sampler grouping batches from rotating pools of shuffled episodes.

    Prevents catastrophic H.264 random-seek thrashing when RAM cache is unavailable,
    while preserving strong cross-episode diversity inside every mini-batch.
    """

    def __init__(
        self,
        ep_to_indices: dict[int, list[int]],
        batch_size: int,
        pool_episodes: int = 16,
        drop_last_singleton: bool = True,
        seed: int = 42,
    ) -> None:
        self.ep_to_indices = {int(k): list(v) for k, v in ep_to_indices.items()}
        self.ep_keys = sorted(self.ep_to_indices.keys())
        self.batch_size = max(1, int(batch_size))
        self.pool_episodes = max(1, min(int(pool_episodes), max(1, len(self.ep_keys))))
        self.drop_last_singleton = bool(drop_last_singleton)
        self.base_seed = int(seed)
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def _build_batches(self) -> list[list[int]]:
        rng = random.Random(self.base_seed + self.epoch * 1009)
        eps = list(self.ep_keys)
        rng.shuffle(eps)
        batches: list[list[int]] = []
        for start in range(0, len(eps), self.pool_episodes):
            pool = eps[start : start + self.pool_episodes]
            indices: list[int] = []
            for ep in pool:
                indices.extend(self.ep_to_indices[ep])
            rng.shuffle(indices)
            for b_start in range(0, len(indices), self.batch_size):
                batch = indices[b_start : b_start + self.batch_size]
                if self.drop_last_singleton and len(batch) == 1:
                    continue
                batches.append(batch)
        return batches

    def __iter__(self) -> Iterator[list[int]]:
        yield from self._build_batches()

    def __len__(self) -> int:
        total = 0
        for start in range(0, len(self.ep_keys), self.pool_episodes):
            pool_len = sum(
                len(self.ep_to_indices[ep])
                for ep in self.ep_keys[start : start + self.pool_episodes]
            )
            q, r = divmod(pool_len, self.batch_size)
            total += q + (
                1 if (r > 1 or (r == 1 and not self.drop_last_singleton)) else 0
            )
        return max(1, total)


class LeRobotACTDataset(Dataset):
    """Windowed LeRobot v2.1 dataset supporting fast contiguous RAM & lazy disk paths."""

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
        state_noise_std: float = 0.0,
        shared_video_store: EpisodeVideoStore | None = None,
    ) -> None:
        self.dataset_dir = dataset_dir
        self.episode_indices = sorted(int(e) for e in episode_indices)
        self.n_obs_steps = int(n_obs_steps)
        self.chunk_size = int(chunk_size)
        self.img_height = int(img_height)
        self.img_width = int(img_width)
        self.augmenter = augmenter
        self.return_uint8_hwc = bool(return_uint8_hwc)
        self.state_noise_std = max(0.0, float(state_noise_std))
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
        self.ep_to_sample_indices: dict[int, list[int]] = {}
        episode_lengths: dict[int, int] = {}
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

            # Pre-normalize once per episode (eliminates per-sample subtraction/division).
            self.states_by_ep[ep_idx] = (states - self.state_mean) / self.state_std
            self.actions_by_ep[ep_idx] = (actions - self.action_mean) / self.action_std
            episode_lengths[ep_idx] = n_frames
            video_paths[ep_idx] = vid_path

            ep_indices: list[int] = []
            base_idx = len(self.sample_index)
            for t in range(n_frames):
                self.sample_index.append((ep_idx, t))
                ep_indices.append(base_idx + t)
            self.ep_to_sample_indices[ep_idx] = ep_indices

        self._owns_video_store = shared_video_store is None
        if shared_video_store is not None:
            self.video_store = shared_video_store
        else:
            self.video_store = EpisodeVideoStore(
                video_paths=video_paths,
                episode_lengths=episode_lengths,
                img_height=self.img_height,
                img_width=self.img_width,
                cache_in_ram=cache_in_ram,
            )

        # Precompute flat lookup tables when contiguous RAM buffer is active.
        self._fast_ram_ready: bool = False
        self._sample_ram_rows: np.ndarray | None = None
        self._sample_states_norm: np.ndarray | None = None
        self._sample_actions_norm: np.ndarray | None = None
        if self.video_store.cache_in_ram and self.video_store._ram_buf is not None:
            n_samples = len(self.sample_index)
            num_j = int(self.state_mean.shape[0])
            ram_rows = np.empty((n_samples, self.n_obs_steps), dtype=np.int64)
            s_norm = np.empty((n_samples, self.n_obs_steps, num_j), dtype=np.float32)
            a_norm = np.empty((n_samples, self.chunk_size, num_j), dtype=np.float32)
            for i, (ep_idx, t) in enumerate(self.sample_index):
                st_ep = self.states_by_ep[ep_idx]
                ac_ep = self.actions_by_ep[ep_idx]
                ep_len = int(st_ep.shape[0])
                obs_idx = [
                    max(0, t - (self.n_obs_steps - 1 - k))
                    for k in range(self.n_obs_steps)
                ]
                act_idx = [min(ep_len - 1, t + h) for h in range(self.chunk_size)]
                for k, fi in enumerate(obs_idx):
                    ram_rows[i, k] = self.video_store.get_ram_row_index(ep_idx, fi)
                s_norm[i] = st_ep[obs_idx]
                a_norm[i] = ac_ep[act_idx]
            self._sample_ram_rows = ram_rows
            self._sample_states_norm = s_norm
            self._sample_actions_norm = a_norm
            self._fast_ram_ready = True

    def _get_worker_rng(self) -> np.random.Generator:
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
        if self._fast_ram_ready and self.video_store._ram_buf is not None:
            rows = self._sample_ram_rows[idx]  # type: ignore[index]
            rgb_stack = np.array(self.video_store._ram_buf[rows], copy=True)
            state_win = np.array(self._sample_states_norm[idx], copy=True)  # type: ignore[index]
            action_win = np.array(self._sample_actions_norm[idx], copy=True)  # type: ignore[index]
        else:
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
            state_win = np.array(states[obs_indices], copy=True)
            action_win = np.array(actions[act_indices], copy=True)

        rng = self._get_worker_rng()
        if self.augmenter is not None:
            rgb_stack = self.augmenter.apply(rgb_stack, rng=rng)

        if self.return_uint8_hwc:
            img_tensor = torch.from_numpy(np.ascontiguousarray(rgb_stack))
        else:
            imgs_f32 = (
                rgb_stack.astype(np.float32) / 255.0 - IMAGENET_MEAN
            ) / IMAGENET_STD
            imgs_chw = np.ascontiguousarray(np.transpose(imgs_f32, (0, 3, 1, 2)))
            img_tensor = torch.from_numpy(imgs_chw)

        if self.state_noise_std > 0.0:
            jitter = rng.standard_normal(
                size=(1, state_win.shape[-1]), dtype=np.float32
            )
            state_win = state_win + jitter * self.state_noise_std

        return {
            "observation.images.main": img_tensor,
            "observation.state": torch.from_numpy(
                np.ascontiguousarray(state_win, dtype=np.float32)
            ),
            "action": torch.from_numpy(
                np.ascontiguousarray(action_win, dtype=np.float32)
            ),
        }

    def close(self) -> None:
        if self._owns_video_store:
            self.video_store.close()


class FastRAMBatchPrefetcher:
    """Zero-dict, double-buffered pinned host staging iterator for contiguous RAM datasets.

    Eliminates Python per-sample collate overhead, mmap/munmap churn, and /dev/shm IPC
    while safely overlapping PCIe DMA transfers with GPU compute via CUDA events.
    """

    def __init__(
        self,
        dataset: LeRobotACTDataset,
        batch_size: int,
        device: torch.device,
        shuffle: bool = True,
        drop_last_singleton: bool = True,
        stride: int = 1,
        seed: int = 42,
    ) -> None:
        assert dataset._fast_ram_ready and dataset.video_store._ram_buf is not None
        self.dataset = dataset
        self.ram_buf: np.ndarray = dataset.video_store._ram_buf
        self.ram_rows: np.ndarray = dataset._sample_ram_rows  # type: ignore[assignment]
        self.states_norm: np.ndarray = dataset._sample_states_norm  # type: ignore[assignment]
        self.actions_norm: np.ndarray = dataset._sample_actions_norm  # type: ignore[assignment]
        self.batch_size = max(1, int(batch_size))
        self.device = device
        self.is_cuda = device.type == "cuda"
        self.shuffle = bool(shuffle)
        self.drop_last_singleton = bool(drop_last_singleton)
        self.stride = max(1, int(stride))
        self.seed = int(seed)
        self.epoch = 0

        t_obs = int(self.ram_rows.shape[1])
        h, w = int(self.ram_buf.shape[1]), int(self.ram_buf.shape[2])
        j_dim = int(self.states_norm.shape[2])
        chunk = int(self.actions_norm.shape[1])

        self._img_bufs: list[torch.Tensor] = [
            torch.empty(
                (self.batch_size, t_obs, h, w, 3),
                dtype=torch.uint8,
                pin_memory=self.is_cuda,
            )
            for _ in range(2)
        ]
        self._state_bufs: list[torch.Tensor] = [
            torch.empty(
                (self.batch_size, t_obs, j_dim),
                dtype=torch.float32,
                pin_memory=self.is_cuda,
            )
            for _ in range(2)
        ]
        self._action_bufs: list[torch.Tensor] = [
            torch.empty(
                (self.batch_size, chunk, j_dim),
                dtype=torch.float32,
                pin_memory=self.is_cuda,
            )
            for _ in range(2)
        ]
        self._events: list[Any] = [
            torch.cuda.Event() if self.is_cuda else None for _ in range(2)
        ]
        self._img_nps: list[np.ndarray] = [b.numpy() for b in self._img_bufs]
        self._state_nps: list[np.ndarray] = [b.numpy() for b in self._state_bufs]
        self._action_nps: list[np.ndarray] = [b.numpy() for b in self._action_bufs]

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def _epoch_order(self) -> np.ndarray:
        n_total = int(self.ram_rows.shape[0])
        if self.stride > 1:
            offset = self.epoch % self.stride
            idx = np.arange(offset, n_total, self.stride, dtype=np.int64)
            if idx.size == 0:
                idx = np.arange(n_total, dtype=np.int64)
        else:
            idx = np.arange(n_total, dtype=np.int64)
        if self.shuffle:
            rng = np.random.default_rng(self.seed + self.epoch * 7919)
            rng.shuffle(idx)
        return idx

    def __len__(self) -> int:
        n = len(
            range(self.epoch % self.stride, int(self.ram_rows.shape[0]), self.stride)
        )
        if n == 0:
            n = int(self.ram_rows.shape[0])
        q, r = divmod(n, self.batch_size)
        return max(
            1, q + (1 if (r > 1 or (r == 1 and not self.drop_last_singleton)) else 0)
        )

    def iter_batches(
        self, max_samples: int | None = None
    ) -> Iterator[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        """Yield (imgs_u8_bthwc, state_f32, action_f32) already transferred to self.device."""
        order = self._epoch_order()
        if max_samples is not None and max_samples > 0 and order.size > max_samples:
            order = order[: int(max_samples)]
        n_total = int(order.size)
        slot = 0
        for start in range(0, n_total, self.batch_size):
            b_idx = order[start : start + self.batch_size]
            bsz = int(b_idx.size)
            if self.drop_last_singleton and bsz == 1 and n_total > 1:
                continue

            if self.is_cuda and self._events[slot] is not None:
                self._events[slot].synchronize()

            rows = self.ram_rows[b_idx]  # [bsz, T_obs]
            img_np = self._img_nps[slot][:bsz]
            np.take(self.ram_buf, rows, axis=0, out=img_np)
            np.take(self.states_norm, b_idx, axis=0, out=self._state_nps[slot][:bsz])
            np.take(self.actions_norm, b_idx, axis=0, out=self._action_nps[slot][:bsz])

            imgs_gpu = self._img_bufs[slot][:bsz].to(
                self.device, non_blocking=self.is_cuda
            )
            state_gpu = self._state_bufs[slot][:bsz].to(
                self.device, non_blocking=self.is_cuda
            )
            action_gpu = self._action_bufs[slot][:bsz].to(
                self.device, non_blocking=self.is_cuda
            )
            if self.is_cuda and self._events[slot] is not None:
                self._events[slot].record()
            slot = 1 - slot
            yield imgs_gpu, state_gpu, action_gpu


def save_aug_sanity_grid(
    dataset: LeRobotACTDataset,
    augmenter: GPURobotArmAugmenter | RobotArmAugmenter,
    out_png: Path,
    seed: int = 42,
) -> None:
    """Render Original | Isolated Steps | Full Pipeline grid before Epoch 1."""
    if len(dataset) == 0:
        return

    n_samples = min(3, len(dataset))
    sample_indices = np.linspace(0, len(dataset) - 1, num=n_samples, dtype=int).tolist()
    col_titles = (
        ["Original"]
        + [f"Isolated: {step}" for step in augmenter.STEP_NAMES]
        + ["Full Pipeline"]
    )

    fig, axes = plt.subplots(
        n_samples,
        len(col_titles),
        figsize=(3.0 * len(col_titles), 2.7 * n_samples),
        squeeze=False,
    )

    if isinstance(augmenter, GPURobotArmAugmenter):
        cpu_aug = copy.deepcopy(augmenter).cpu().eval()
        gen = torch.Generator(device="cpu")
        gen.manual_seed(seed)
        for row_idx, ds_idx in enumerate(sample_indices):
            raw_win = dataset.get_raw_obs_window(ds_idx)  # [T, H, W, 3] uint8
            orig_rgb = raw_win[-1]
            t_in = (
                torch.from_numpy(raw_win)
                .permute(0, 3, 1, 2)
                .unsqueeze(0)
                .float()
                .div(255.0)
            )
            panels: list[np.ndarray] = [orig_rgb]
            for step_name in cpu_aug.STEP_NAMES:
                aug_t = cpu_aug(t_in, only=step_name, generator=gen)[0, -1]
                panels.append(
                    (
                        aug_t.permute(1, 2, 0).clamp(0.0, 1.0).numpy() * 255.0 + 0.5
                    ).astype(np.uint8)
                )
            full_t = cpu_aug(t_in, only=None, generator=gen)[0, -1]
            panels.append(
                (full_t.permute(1, 2, 0).clamp(0.0, 1.0).numpy() * 255.0 + 0.5).astype(
                    np.uint8
                )
            )
            for col_idx, (title, panel_rgb) in enumerate(zip(col_titles, panels)):
                ax = axes[row_idx, col_idx]
                ax.imshow(panel_rgb)
                if row_idx == 0:
                    ax.set_title(title, fontsize=8.5, fontweight="bold")
                ax.axis("off")
    else:
        rng = np.random.default_rng(seed)
        for row_idx, ds_idx in enumerate(sample_indices):
            raw_win = dataset.get_raw_obs_window(ds_idx)
            orig_rgb = raw_win[-1]
            panels = [orig_rgb]
            for step_name in augmenter.STEP_NAMES:
                panels.append(augmenter.apply(raw_win, only=step_name, rng=rng)[-1])
            panels.append(augmenter.apply(raw_win, only=None, rng=rng)[-1])
            for col_idx, (title, panel_rgb) in enumerate(zip(col_titles, panels)):
                ax = axes[row_idx, col_idx]
                ax.imshow(panel_rgb)
                if row_idx == 0:
                    ax.set_title(title, fontsize=8.5, fontweight="bold")
                ax.axis("off")

    fig.tight_layout()
    _atomic_savefig(fig, out_png, dpi=115)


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
    emb = torch.cat([emb_y, emb_x], dim=1)
    return emb.transpose(0, 1).reshape(1, d_model, grid_h, grid_w)


class PreNormTransformerEncoderLayer(nn.Module):
    """ONNX-safe Pre-Norm Transformer Encoder block with stateless DropPath."""

    def __init__(
        self,
        d_model: int = 256,
        nhead: int = 8,
        dim_feedforward: int = 1024,
        dropout: float = DEFAULT_DROPOUT_FULL,
        drop_path: float = 0.0,
    ) -> None:
        super().__init__()
        self.drop_path_prob = float(drop_path)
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
        src = src + _drop_path(self.drop1(attn_out), self.drop_path_prob, self.training)

        y = self.norm2(src)
        y = self.linear2(self.drop_ff(self.act(self.linear1(y))))
        return src + _drop_path(self.drop2(y), self.drop_path_prob, self.training)


class PreNormTransformerDecoderLayer(nn.Module):
    """ONNX-safe Pre-Norm Transformer Decoder block with stateless DropPath."""

    def __init__(
        self,
        d_model: int = 256,
        nhead: int = 8,
        dim_feedforward: int = 1024,
        dropout: float = DEFAULT_DROPOUT_FULL,
        drop_path: float = 0.0,
    ) -> None:
        super().__init__()
        self.drop_path_prob = float(drop_path)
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
        tgt = tgt + _drop_path(self.drop1(sa_out), self.drop_path_prob, self.training)

        q2 = self.norm2(tgt)
        ca_out, _ = self.cross_attn(q2, memory, memory, need_weights=False)
        tgt = tgt + _drop_path(self.drop2(ca_out), self.drop_path_prob, self.training)

        y = self.norm3(tgt)
        y = self.linear2(self.drop_ff(self.act(self.linear1(y))))
        return tgt + _drop_path(self.drop3(y), self.drop_path_prob, self.training)


class ACTPolicy(nn.Module):
    """Action Chunking with Transformers (100% state_dict compatible with legacy checkpoints)."""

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
        dropout: float = DEFAULT_DROPOUT_FULL,
        token_dropout: float = 0.0,
        drop_path: float = 0.0,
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
        self.dropout = float(dropout)
        self.token_dropout = float(token_dropout)
        self.drop_path = float(drop_path)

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
                    dropout=self.dropout,
                    drop_path=0.0,
                )
                for _ in range(2)
            ]
        )
        self.cvae_norm = nn.LayerNorm(self.d_model)
        self.cvae_latent_out = nn.Linear(self.d_model, self.latent_dim * 2)

        self.latent_proj = nn.Linear(self.latent_dim, self.d_model)
        self.latent_pos_embed = nn.Parameter(torch.zeros(1, 1, self.d_model))
        nn.init.normal_(self.latent_pos_embed, std=0.02)

        self.encoder_layers = nn.ModuleList(
            [
                PreNormTransformerEncoderLayer(
                    d_model=self.d_model,
                    nhead=nhead,
                    dim_feedforward=dim_feedforward,
                    dropout=self.dropout,
                    drop_path=self.drop_path * (i + 1) / max(1, num_encoder_layers),
                )
                for i in range(num_encoder_layers)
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
                    dropout=self.dropout,
                    drop_path=self.drop_path * (i + 1) / max(1, num_decoder_layers),
                )
                for i in range(num_decoder_layers)
            ]
        )
        self.decoder_norm = nn.LayerNorm(self.d_model)
        self.action_head = nn.Linear(self.d_model, self.num_joints)

    def encode_cvae(
        self,
        state_tokens: torch.Tensor,
        actions: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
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
        bsz, t_obs, channels, height, width = images.shape
        flat_imgs = images.reshape(bsz * t_obs, channels, height, width)
        if flat_imgs.is_cuda:
            flat_imgs = flat_imgs.contiguous(memory_format=torch.channels_last)

        vis_feat = self.backbone(flat_imgs)
        vis_feat = self.visual_proj(vis_feat) + self.visual_pos_2d
        vis_tokens = (
            vis_feat.flatten(2)
            .transpose(1, 2)
            .reshape(bsz, t_obs, self.feat_h * self.feat_w, self.d_model)
        )
        vis_tokens = (vis_tokens + self.obs_step_embed[:, :t_obs, :, :]).reshape(
            bsz, t_obs * self.feat_h * self.feat_w, self.d_model
        )
        vis_tokens = _token_dropout(vis_tokens, self.token_dropout, self.training)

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
        raw = getattr(policy, "_orig_mod", policy)
        raw_mod = raw if isinstance(raw, ACTPolicy) else policy
        self.policy = copy.deepcopy(raw_mod).cpu().to(dtype=torch.float32).eval()

    def forward(self, images: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        pred_actions, _, _ = self.policy(images, state, actions=None)
        return pred_actions


class ModelEMA:
    """Exponential Moving Average (EMA) shadow weights with warmup schedule."""

    def __init__(self, model: nn.Module, decay: float = DEFAULT_EMA_DECAY) -> None:
        self.decay = float(decay)
        self.updates = 0
        raw_src = getattr(model, "_orig_mod", model)
        self.ema_model = copy.deepcopy(raw_src).eval()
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


def _set_backbone_freeze_state(
    model: nn.Module,
    freeze_all_backbone: bool,
    freeze_stages: int,
) -> None:
    """Apply backbone parameter requires_grad & BatchNorm eval policy cleanly."""
    raw = getattr(model, "_orig_mod", model)
    backbone = raw.backbone
    n_blocks = len(backbone)
    k_freeze = (
        n_blocks if freeze_all_backbone else min(max(0, int(freeze_stages)), n_blocks)
    )
    for idx, block in enumerate(backbone):
        is_frozen = idx < k_freeze
        for p in block.parameters():
            p.requires_grad_(not is_frozen)
        if is_frozen:
            block.eval()


def build_optimizer(
    model: ACTPolicy,
    lr: float,
    weight_decay: float,
    backbone_lr_scale: float = 0.1,
) -> torch.optim.AdamW:
    """Create AdamW with scaled backbone LR and zero weight decay on bias/norm/embed/pos."""
    backbone_decay: list[torch.nn.Parameter] = []
    backbone_no_decay: list[torch.nn.Parameter] = []
    head_decay: list[torch.nn.Parameter] = []
    head_no_decay: list[torch.nn.Parameter] = []

    for name, param in model.named_parameters():
        name_l = name.lower()
        is_no_decay = (
            param.ndim < 2
            or name_l.endswith(".bias")
            or "norm" in name_l
            or "embed" in name_l
            or "cls_token" in name_l
            or name_l.endswith("_pos")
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
        {
            "params": backbone_decay,
            "lr": lr * backbone_lr_scale,
            "lr_scale": float(backbone_lr_scale),
            "weight_decay": weight_decay,
        },
        {
            "params": backbone_no_decay,
            "lr": lr * backbone_lr_scale,
            "lr_scale": float(backbone_lr_scale),
            "weight_decay": 0.0,
        },
        {
            "params": head_decay,
            "lr": lr,
            "lr_scale": 1.0,
            "weight_decay": weight_decay,
        },
        {
            "params": head_no_decay,
            "lr": lr,
            "lr_scale": 1.0,
            "weight_decay": 0.0,
        },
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
    """Compute per-iteration linear warmup + cosine decay learning rate."""
    if step < warmup_steps:
        return base_lr * float(step + 1) / float(max(1, warmup_steps))
    progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    progress = min(max(progress, 0.0), 1.0)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return base_lr * (0.01 + 0.99 * cosine)


def compute_act_loss_detailed(
    pred: torch.Tensor,
    target: torch.Tensor,
    mu: torch.Tensor,
    logvar: torch.Tensor,
    kl_beta: float,
    horizon_weights: torch.Tensor | None = None,
    kl_free_bits: float = 0.0,
    vel_weight: float = 0.25,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    """Compute FP32 loss returning weighted/unweighted L1 and clamped/raw KL terms.

    Returns:
        (total_loss, l1_weighted, l1_unweighted, vel_loss, kl_clamped, kl_raw)
    """
    pred_f32 = pred.float()
    target_f32 = target.float()
    mu_f32 = mu.float()
    logvar_f32 = logvar.float()

    abs_err = torch.abs(pred_f32 - target_f32)
    l1_unweighted = abs_err.mean()
    if horizon_weights is not None:
        l1_weighted = (abs_err * horizon_weights).mean()
    else:
        l1_weighted = l1_unweighted

    if pred_f32.shape[1] > 1:
        pred_vel = pred_f32[:, 1:, :] - pred_f32[:, :-1, :]
        target_vel = target_f32[:, 1:, :] - target_f32[:, :-1, :]
        vel_abs = torch.abs(pred_vel - target_vel)
        if horizon_weights is not None:
            vel_hw = horizon_weights[:, :-1, :]
            vel_loss = (vel_abs * vel_hw).mean()
        else:
            vel_loss = vel_abs.mean()
    else:
        vel_loss = torch.zeros((), dtype=torch.float32, device=pred_f32.device)

    kl_raw_per_dim = -0.5 * (1.0 + logvar_f32 - mu_f32.pow(2) - logvar_f32.exp())
    kl_raw = kl_raw_per_dim.sum(dim=-1).mean()
    if kl_free_bits > 0.0:
        kl_clamped = (
            torch.clamp(kl_raw_per_dim, min=float(kl_free_bits)).sum(dim=-1).mean()
        )
    else:
        kl_clamped = kl_raw

    total_loss = (
        l1_weighted + float(vel_weight) * vel_loss + float(kl_beta) * kl_clamped
    )
    return total_loss, l1_weighted, l1_unweighted, vel_loss, kl_clamped, kl_raw


def compute_act_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    mu: torch.Tensor,
    logvar: torch.Tensor,
    kl_beta: float,
    horizon_weights: torch.Tensor | None = None,
    kl_free_bits: float = 0.0,
    vel_weight: float = 0.25,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute FP32 (horizon-weighted) L1 + vel_weight * VelocityL1 + KL_annealing loss."""
    total_loss, l1_weighted, _, vel_loss, kl_clamped, _ = compute_act_loss_detailed(
        pred=pred,
        target=target,
        mu=mu,
        logvar=logvar,
        kl_beta=kl_beta,
        horizon_weights=horizon_weights,
        kl_free_bits=kl_free_bits,
        vel_weight=vel_weight,
    )
    return total_loss, l1_weighted, vel_loss, kl_clamped


@torch.no_grad()
def evaluate_global(
    model: nn.Module,
    val_source: Any,
    device: torch.device,
    action_mean: np.ndarray,
    action_std: np.ndarray,
    joint_names: list[str],
    use_amp: bool = False,
    amp_dtype: torch.dtype = torch.float32,
    img_scale_t: torch.Tensor | None = None,
    img_bias_t: torch.Tensor | None = None,
    near_k: int = 12,
) -> dict[str, Any]:
    """Accumulate full validation predictions before computing global degree metrics."""
    model.eval()
    all_preds: list[np.ndarray] = []
    all_targets: list[np.ndarray] = []
    total_val_loss = torch.zeros((), dtype=torch.float32, device=device)
    total_val_l1 = torch.zeros((), dtype=torch.float32, device=device)
    total_samples = 0

    if img_scale_t is None or img_bias_t is None:
        mean_t = torch.tensor(IMAGENET_MEAN, dtype=torch.float32, device=device).view(
            1, 1, 3, 1, 1
        )
        std_t = torch.tensor(IMAGENET_STD, dtype=torch.float32, device=device).view(
            1, 1, 3, 1, 1
        )
        img_scale_t = 1.0 / (255.0 * std_t)
        img_bias_t = -mean_t / std_t

    batch_iter = (
        val_source.iter_batches()
        if isinstance(val_source, FastRAMBatchPrefetcher)
        else val_source
    )
    for item in batch_iter:
        if isinstance(item, dict):
            imgs = item["observation.images.main"].to(device, non_blocking=True)
            state = item["observation.state"].to(device, non_blocking=True)
            target = item["action"].to(device, non_blocking=True)
        else:
            imgs, state, target = item

        if imgs.dtype == torch.uint8:
            imgs = _prepare_images_on_device(imgs, img_scale_t, img_bias_t)

        with _make_autocast(device.type, amp_dtype, use_amp):
            pred, mu, logvar = model(imgs, state, actions=None)
            loss, l1_loss, _, _ = compute_act_loss(
                pred, target, mu, logvar, kl_beta=0.0
            )

        bsz = int(imgs.shape[0])
        total_val_loss += loss.detach() * bsz
        total_val_l1 += l1_loss.detach() * bsz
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
    eff_near_k = max(1, min(int(near_k), int(abs_err.shape[1])))
    val_mae_near = float(np.mean(abs_err[:, :eff_near_k, :]))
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

    denom = float(max(1, total_samples))
    return {
        "val_loss": round(float(total_val_loss.item()) / denom, 6),
        "val_l1": round(float(total_val_l1.item()) / denom, 6),
        "val_mae": round(val_mae, 4),
        "val_mae_step0": round(val_mae_step0, 4),
        "val_mae_near": round(val_mae_near, 4),
        "near_k": int(eff_near_k),
        "val_rmse": round(val_rmse, 4),
        "per_joint_mae": per_joint_mae,
        "pred_jerk": round(pred_jerk, 4),
        "preds_deg": preds_deg,
        "targets_deg": targets_deg,
    }


@torch.no_grad()
def safe_recalibrate_bn(
    model: nn.Module,
    train_source: Any,
    val_source: Any,
    device: torch.device,
    action_mean: np.ndarray,
    action_std: np.ndarray,
    joint_names: list[str],
    best_metric_name: str,
    before_metric: float,
    use_amp: bool,
    amp_dtype: torch.dtype,
    img_scale_t: torch.Tensor,
    img_bias_t: torch.Tensor,
    freeze_backbone_stages: int = 0,
    max_samples: int = 2048,
    near_k: int = 5,
) -> tuple[bool, dict[str, Any] | None]:
    """Recalibrate unfrozen BatchNorm2d stats on clean train frames; keep ONLY if improved."""
    raw = getattr(model, "_orig_mod", model)
    bn_modules: list[nn.BatchNorm2d] = []
    frozen_ids: set[int] = set()
    for idx, block in enumerate(raw.backbone):
        if idx < freeze_backbone_stages:
            for m in block.modules():
                frozen_ids.add(id(m))
    for m in raw.modules():
        if isinstance(m, nn.BatchNorm2d) and id(m) not in frozen_ids:
            bn_modules.append(m)
    if not bn_modules:
        return False, None

    saved_buffers = [
        (
            m.running_mean.clone() if m.running_mean is not None else None,
            m.running_var.clone() if m.running_var is not None else None,
            m.num_batches_tracked.clone()
            if m.num_batches_tracked is not None
            else None,
            m.momentum,
        )
        for m in bn_modules
    ]

    try:
        raw.eval()
        for m in bn_modules:
            m.reset_running_stats()
            m.momentum = None
            m.train()

        seen = 0
        if isinstance(train_source, FastRAMBatchPrefetcher):
            batch_iter = train_source.iter_batches(max_samples=max_samples)
        else:
            batch_iter = train_source

        for item in batch_iter:
            if isinstance(item, dict):
                imgs = item["observation.images.main"].to(device, non_blocking=True)
                state = item["observation.state"].to(device, non_blocking=True)
            else:
                imgs, state, _ = item
            if imgs.dtype == torch.uint8:
                imgs = _prepare_images_on_device(imgs, img_scale_t, img_bias_t)
            with _make_autocast(device.type, amp_dtype, use_amp):
                raw(imgs, state, actions=None)
            seen += int(imgs.shape[0])
            if seen >= max_samples:
                break

        for m, (_, _, _, orig_mom) in zip(bn_modules, saved_buffers):
            m.momentum = orig_mom
        raw.eval()

        after_eval = evaluate_global(
            model=raw,
            val_source=val_source,
            device=device,
            action_mean=action_mean,
            action_std=action_std,
            joint_names=joint_names,
            use_amp=use_amp,
            amp_dtype=amp_dtype,
            img_scale_t=img_scale_t,
            img_bias_t=img_bias_t,
            near_k=near_k,
        )
        after_metric = float(after_eval[best_metric_name])
        if math.isfinite(after_metric) and after_metric < before_metric:
            print(
                f"[BN RECALIB KEPT] {best_metric_name}: {before_metric:.4f} -> {after_metric:.4f} deg "
                f"(on {seen} clean train frames)"
            )
            return True, after_eval

        for m, (rm, rv, nb, orig_mom) in zip(bn_modules, saved_buffers):
            if rm is not None and m.running_mean is not None:
                m.running_mean.copy_(rm)
            if rv is not None and m.running_var is not None:
                m.running_var.copy_(rv)
            if nb is not None and m.num_batches_tracked is not None:
                m.num_batches_tracked.copy_(nb)
            m.momentum = orig_mom
        raw.eval()
        print(
            f"[BN RECALIB REVERTED] {best_metric_name}: {before_metric:.4f} -> {after_metric:.4f} deg "
            f"(no improvement, kept original BN stats)"
        )
        return False, None
    except Exception as exc:
        for m, (rm, rv, nb, orig_mom) in zip(bn_modules, saved_buffers):
            if rm is not None and m.running_mean is not None:
                m.running_mean.copy_(rm)
            if rv is not None and m.running_var is not None:
                m.running_var.copy_(rv)
            if nb is not None and m.num_batches_tracked is not None:
                m.num_batches_tracked.copy_(nb)
            m.momentum = orig_mom
        raw.eval()
        print(f"[WARN] BN recalibration skipped ({exc}); kept original BN stats.")
        return False, None


def select_representative_val_samples(
    targets_deg: np.ndarray, num_samples: int = 2
) -> list[int]:
    n_val = int(targets_deg.shape[0])
    if n_val == 0:
        return []
    k = min(max(1, int(num_samples)), n_val)
    if k == n_val:
        return list(range(n_val))
    motion = np.sum(np.std(targets_deg, axis=1), axis=1)
    order = np.argsort(motion)
    if k == 1:
        quantiles = [0.75]
    elif k == 2:
        quantiles = [0.50, 0.85]
    else:
        quantiles = np.linspace(0.35, 0.90, k).tolist()
    chosen: list[int] = []
    for q in quantiles:
        idx = int(order[int(round(q * (n_val - 1)))])
        if idx not in chosen:
            chosen.append(idx)
    for candidate in reversed(order.tolist()):
        if len(chosen) >= k:
            break
        if candidate not in chosen:
            chosen.append(int(candidate))
    return sorted(chosen)


def save_training_curves(
    history: list[dict[str, Any]],
    joint_names: list[str],
    out_png: Path,
    best_epoch: int | None = None,
    best_metric_name: str = "val_mae",
    dropout: float | None = None,
    weight_decay: float | None = None,
) -> None:
    if not history:
        return

    epochs = [int(h["epoch"]) for h in history]
    train_loss = [float(h["train_loss"]) for h in history]
    train_l1 = [float(h.get("train_l1", h["train_loss"])) for h in history]
    val_epochs = [int(h["epoch"]) for h in history if h.get("val_mae") is not None]
    val_loss = [float(h["val_loss"]) for h in history if h.get("val_loss") is not None]
    val_l1 = [
        float(h.get("val_l1", h["val_loss"]))
        for h in history
        if h.get("val_loss") is not None
    ]
    val_mae = [float(h["val_mae"]) for h in history if h.get("val_mae") is not None]
    val_rmse = [float(h["val_rmse"]) for h in history if h.get("val_rmse") is not None]
    pred_jerk = [
        float(h["pred_jerk"]) for h in history if h.get("pred_jerk") is not None
    ]

    fig, axes = plt.subplots(2, 2, figsize=(13, 8.8), squeeze=False)

    ax0 = axes[0, 0]
    ax0.plot(
        epochs,
        train_loss,
        label="Train Total Loss",
        linewidth=1.6,
        color="tab:blue",
        alpha=0.8,
    )
    ax0.plot(
        epochs,
        train_l1,
        label="Train L1 (norm)",
        linewidth=1.5,
        linestyle="--",
        color="tab:cyan",
    )
    if val_epochs:
        ax0.plot(
            val_epochs,
            val_loss,
            label="Val Loss (L1+0.25*Vel)",
            linewidth=1.9,
            color="tab:orange",
        )
        ax0.plot(
            val_epochs,
            val_l1,
            label="Val L1 (norm)",
            linewidth=1.5,
            linestyle=":",
            color="tab:red",
        )
    if best_epoch is not None and best_epoch in epochs:
        ax0.axvline(
            best_epoch, color="tab:green", linestyle="--", alpha=0.5, linewidth=1.2
        )
    ax0.set_title("Training & Validation Loss (Watch L1 Gap)")
    ax0.set_xlabel("Epoch")
    ax0.set_ylabel("Loss")
    ax0.grid(True, alpha=0.3)
    ax0.legend(fontsize=8)

    ax1 = axes[0, 1]
    if val_epochs:
        ax1.plot(
            val_epochs,
            val_mae,
            label="Selected ValMAE (deg)",
            linewidth=2.0,
            color="tab:blue",
        )
        ema_pts = [
            (int(h["epoch"]), float(h["ema_val_mae"]))
            for h in history
            if h.get("ema_val_mae") is not None
        ]
        raw_pts = [
            (int(h["epoch"]), float(h["raw_val_mae"]))
            for h in history
            if h.get("raw_val_mae") is not None
        ]
        if ema_pts and raw_pts:
            ax1.plot(
                [p[0] for p in ema_pts],
                [p[1] for p in ema_pts],
                label="EMA ValMAE",
                linewidth=1.0,
                alpha=0.55,
                color="tab:purple",
            )
            ax1.plot(
                [p[0] for p in raw_pts],
                [p[1] for p in raw_pts],
                label="Raw ValMAE",
                linewidth=1.0,
                alpha=0.55,
                color="tab:brown",
            )
        near_pts = [
            (int(h["epoch"]), float(h["val_mae_near"]))
            for h in history
            if h.get("val_mae_near") is not None
        ]
        if near_pts:
            near_label_k = next(
                (
                    int(h["near_k"])
                    for h in reversed(history)
                    if h.get("near_k") is not None
                ),
                None,
            )
            lbl = f"Near ValMAE (k={near_label_k})" if near_label_k else "Near ValMAE"
            ax1.plot(
                [p[0] for p in near_pts],
                [p[1] for p in near_pts],
                label=lbl,
                linewidth=1.3,
                linestyle="-.",
                color="tab:olive",
            )
        ax1.plot(
            val_epochs,
            val_rmse,
            label="Global ValRMSE (deg)",
            linewidth=1.5,
            linestyle="--",
            color="tab:gray",
        )
        if best_epoch is not None and best_epoch in val_epochs:
            b_idx = val_epochs.index(best_epoch)
            ax1.axvline(
                best_epoch,
                color="tab:green",
                linestyle="--",
                alpha=0.55,
                linewidth=1.2,
                label=f"Best Ep {best_epoch}",
            )
            ax1.scatter(
                [best_epoch],
                [
                    dict(near_pts).get(best_epoch, val_mae[b_idx])
                    if best_metric_name == "val_mae_near"
                    else val_mae[b_idx]
                ],
                color="tab:green",
                s=65,
                zorder=5,
            )
    ax1.axhline(
        1.5, color="tab:red", linestyle=":", linewidth=1.4, label="1.5 deg Gate"
    )
    ax1.set_title("Global Validation Control Accuracy (Degrees)")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Degrees")
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=7.5)

    ax2 = axes[1, 0]
    if val_epochs:
        for j_name in joint_names:
            j_series = [
                float(h["per_joint_mae"][j_name])
                for h in history
                if h.get("per_joint_mae") is not None
            ]
            ax2.plot(val_epochs, j_series, label=f"{j_name} MAE", linewidth=1.6)
    ax2.set_title("Per-Joint Validation MAE (Degrees)")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("MAE (deg)")
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=8)

    ax3 = axes[1, 1]
    if val_epochs:
        ax3.plot(
            val_epochs,
            pred_jerk,
            color="tab:purple",
            label="PredJerk (deg/tick^3)",
            linewidth=1.8,
        )
    ax3.set_title("Action Chunk Smoothness (PredJerk)")
    ax3.set_xlabel("Epoch")
    ax3.set_ylabel("Mean |d^3 a / dt^3|")
    ax3.grid(True, alpha=0.3)
    ax3.legend(fontsize=8)

    latest = history[-1]
    title_parts = [f"ACT Learning Curves | Epoch {latest['epoch']}"]
    if latest.get("val_mae") is not None:
        title_parts.append(f"ValMAE={float(latest['val_mae']):.3f}°")
    if best_epoch is not None:
        title_parts.append(f"BestEp={best_epoch} ({best_metric_name})")
    if dropout is not None:
        title_parts.append(f"dropout={dropout:g}")
    if weight_decay is not None:
        title_parts.append(f"wd={weight_decay:g}")
    fig.suptitle(" | ".join(title_parts), fontsize=11, fontweight="bold")
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.96))
    _atomic_savefig(fig, out_png, dpi=115)


def save_val_trajectories(
    preds_deg: np.ndarray,
    targets_deg: np.ndarray,
    joint_names: list[str],
    out_png: Path,
    sample_ids: list[int] | None = None,
    epoch: int | None = None,
    val_mae: float | None = None,
    tag: str = "",
) -> None:
    n_val = int(preds_deg.shape[0])
    if n_val == 0:
        return
    if sample_ids is None:
        chosen_ids = select_representative_val_samples(targets_deg, num_samples=2)
    else:
        chosen_ids = [int(i) for i in sample_ids if 0 <= int(i) < n_val]
        if not chosen_ids:
            chosen_ids = select_representative_val_samples(targets_deg, num_samples=2)

    num_rows = len(chosen_ids)
    num_joints = len(joint_names)
    chunk_size = int(preds_deg.shape[1])
    horizon = np.arange(chunk_size)

    fig, axes = plt.subplots(
        num_rows,
        num_joints,
        figsize=(3.8 * num_joints, 3.1 * num_rows),
        squeeze=False,
    )

    for r_idx, s_idx in enumerate(chosen_ids):
        for j_idx, j_name in enumerate(joint_names):
            ax = axes[r_idx, j_idx]
            gt_curve = targets_deg[s_idx, :, j_idx]
            pred_curve = preds_deg[s_idx, :, j_idx]
            cell_mae = float(np.mean(np.abs(pred_curve - gt_curve)))
            err_band = np.abs(pred_curve - gt_curve)

            ax.plot(
                horizon,
                gt_curve,
                label="Ground Truth",
                linewidth=2.0,
                marker="o",
                markersize=2.5,
                color="tab:blue",
            )
            ax.plot(
                horizon,
                pred_curve,
                label="Predicted Chunk (z=0)",
                linewidth=1.8,
                linestyle="--",
                marker="x",
                markersize=3.2,
                color="tab:orange",
            )
            ax.fill_between(
                horizon,
                np.minimum(gt_curve, pred_curve),
                np.maximum(gt_curve, pred_curve),
                color="tab:orange",
                alpha=0.14,
                label="|Error|" if (r_idx == 0 and j_idx == 0) else None,
            )
            ax.set_title(
                f"Val #{s_idx} | {j_name} (MAE={cell_mae:.2f}°, max={float(np.max(err_band)):.2f}°)",
                fontsize=8.5,
                fontweight="bold",
            )
            ax.set_xlabel("Step Offset k (t + k)")
            ax.set_ylabel("Angle (deg)")
            ax.grid(True, alpha=0.3)
            if r_idx == 0 and j_idx == 0:
                ax.legend(fontsize=7.5, loc="best")

    title_parts = ["Action Chunk Trajectory"]
    if tag:
        title_parts[0] += f" [{tag}]"
    if epoch is not None:
        title_parts.append(f"Epoch {epoch}")
    if val_mae is not None:
        title_parts.append(f"Global ValMAE={val_mae:.3f}°")
    title_parts.append(f"Horizon={chunk_size} steps (t..t+{chunk_size - 1})")
    fig.suptitle(" | ".join(title_parts), fontsize=11, fontweight="bold")
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
    _atomic_savefig(fig, out_png, dpi=115)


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
    """Export self-contained FP32 CPU ONNX (dynamo=False when supported) with parity check."""
    if hasattr(torch.backends, "mha"):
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

    export_kwargs: dict[str, Any] = {
        "export_params": True,
        "opset_version": 17,
        "do_constant_folding": True,
        "input_names": ["observation.images.main", "observation.state"],
        "output_names": ["action"],
        "dynamic_axes": {
            "observation.images.main": {0: "batch_size"},
            "observation.state": {0: "batch_size"},
            "action": {0: "batch_size"},
        },
    }
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        export_kwargs["dynamo"] = False

    with torch.no_grad():
        torch.onnx.export(
            wrapper,
            (dummy_images, dummy_state),
            str(onnx_path),
            **export_kwargs,
        )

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


def _save_best_checkpoint(
    path: Path,
    epoch_1idx: int,
    best_model: nn.Module,
    weights_source: str,
    val_res: dict[str, Any],
    best_metric_name: str,
    best_metric_value: float,
    joint_names: list[str],
    chunk_size: int,
    n_obs_steps: int,
    dataset_fingerprint: str,
    dropout: float,
    weight_decay: float,
    bn_recalibrated: bool = False,
) -> None:
    """Save best.pt atomically with pure-primitive metadata (weights_only=True safe)."""
    src = getattr(best_model, "_orig_mod", best_model)
    clean_best_sd = {
        k: v.detach().cpu().contiguous() for k, v in src.state_dict().items()
    }
    payload: dict[str, Any] = {
        "epoch": int(epoch_1idx),
        "best_metric_name": str(best_metric_name),
        "best_metric_value": float(best_metric_value),
        "val_mae": float(val_res["val_mae"]),
        "val_loss": float(val_res["val_loss"]),
        "val_l1": float(val_res["val_l1"]),
        "val_mae_step0": float(val_res["val_mae_step0"]),
        "val_mae_near": float(val_res.get("val_mae_near", val_res["val_mae"])),
        "near_k": int(val_res.get("near_k", 5)),
        "val_rmse": float(val_res["val_rmse"]),
        "per_joint_mae": {
            str(k): float(v) for k, v in val_res["per_joint_mae"].items()
        },
        "pred_jerk": float(val_res["pred_jerk"]),
        "weights_source": str(weights_source),
        "bn_recalibrated": bool(bn_recalibrated),
        "joint_names": [str(n) for n in joint_names],
        "chunk_size": int(chunk_size),
        "n_obs_steps": int(n_obs_steps),
        "dataset_fingerprint": str(dataset_fingerprint),
        "dropout": float(dropout),
        "weight_decay": float(weight_decay),
        "model_state_dict": clean_best_sd,
    }
    _atomic_torch_save(payload, path)


def _save_last_checkpoint(
    path: Path,
    epoch: int,
    model: nn.Module,
    ema: ModelEMA,
    optimizer: torch.optim.Optimizer,
    scaler: Any,
    best_val_mae: float,
    best_metric_name: str,
    best_metric_value: float,
    best_epoch: int | None,
    stats: dict[str, Any],
    dataset_fingerprint: str,
    args: argparse.Namespace,
    global_step: int | None = None,
    batch_size: int | None = None,
    steps_per_epoch: int | None = None,
    horizon_decay: float | None = None,
    near_k: int | None = None,
    patience_anchor_epoch: int | None = None,
) -> None:
    """Persist full resumable training state atomically to last.pt."""
    src_model = getattr(model, "_orig_mod", model)
    _atomic_torch_save(
        {
            "epoch": epoch,
            "model_state_dict": src_model.state_dict(),
            "ema_state_dict": ema.ema_model.state_dict(),
            "ema_updates": ema.updates,
            "optimizer_state_dict": optimizer.state_dict(),
            "scaler_state_dict": scaler.state_dict(),
            "best_val_mae": best_val_mae,
            "best_metric_name": best_metric_name,
            "best_metric_value": best_metric_value,
            "best_epoch": best_epoch,
            "global_step": int(global_step) if global_step is not None else None,
            "batch_size": int(batch_size) if batch_size is not None else None,
            "steps_per_epoch": int(steps_per_epoch)
            if steps_per_epoch is not None
            else None,
            "horizon_decay": float(horizon_decay)
            if horizon_decay is not None
            else None,
            "near_k": int(near_k) if near_k is not None else None,
            "patience_anchor_epoch": (
                int(patience_anchor_epoch) if patience_anchor_epoch is not None else 0
            ),
            "stats": stats,
            "dataset_fingerprint": dataset_fingerprint,
            "args": vars(args),
        },
        path,
    )


def _load_metrics_history(
    metrics_jsonl_path: Path,
    max_epoch: int,
    fallback_path: Path | None = None,
) -> list[dict[str, Any]]:
    src_path: Path | None = None
    if metrics_jsonl_path.is_file():
        src_path = metrics_jsonl_path
    elif fallback_path is not None and fallback_path.is_file():
        src_path = fallback_path
    if src_path is None:
        return []

    by_epoch: dict[int, dict[str, Any]] = {}
    for line in src_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
            ep = int(rec.get("epoch", 0))
            if 1 <= ep <= max_epoch:
                by_epoch[ep] = rec
        except (ValueError, TypeError):
            continue
    return [by_epoch[ep] for ep in sorted(by_epoch)]


def _write_metrics_history_atomic(
    metrics_jsonl_path: Path, records: list[dict[str, Any]]
) -> None:
    metrics_jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = metrics_jsonl_path.with_name(f".{metrics_jsonl_path.name}.tmp")
    content = "".join(json.dumps(rec) + "\n" for rec in records)
    tmp_path.write_text(content, encoding="utf-8")
    os.replace(tmp_path, metrics_jsonl_path)


def _validate_stats(stats: dict[str, Any], num_joints: int) -> None:
    for key in ("state_mean", "state_std", "action_mean", "action_std"):
        arr = np.asarray(stats.get(key, []), dtype=np.float64)
        if arr.shape != (num_joints,) or not np.all(np.isfinite(arr)):
            raise ValueError(f"Invalid stats.json field {key!r}: {stats.get(key)}")
        if key.endswith("_std") and np.any(arr < 1e-4):
            print(
                f"[WARN] stats.json {key} has near-constant joint(s): {arr.tolist()} "
                f"(clamped to >= 1e-6)."
            )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Step 4: Fast GPU-aug, anti-overfit ACT training & ONNX export."
    )
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--dataset-dir", type=str, default=None)
    parser.add_argument("--output-dir", type=str, default="act_outputs")
    parser.add_argument("--visuals-dir", type=str, default="runs/visuals")
    parser.add_argument("--onnx-out", type=str, default=None)
    parser.add_argument("--overfit-n", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--backbone-lr-scale", type=float, default=0.1)
    parser.add_argument("--dropout", type=float, default=None)
    parser.add_argument("--weight-decay", type=float, default=None)
    parser.add_argument("--token-dropout", type=float, default=None)
    parser.add_argument("--drop-path", type=float, default=None)
    parser.add_argument("--state-noise-std", type=float, default=0.02)
    parser.add_argument("--jitter-frac", type=float, default=0.02)
    parser.add_argument("--cutout-prob", type=float, default=0.25)
    parser.add_argument("--kl-weight", type=float, default=None)
    parser.add_argument("--kl-warmup-epochs", type=int, default=None)
    parser.add_argument("--kl-free-bits", type=float, default=0.0)
    parser.add_argument("--horizon-decay", type=float, default=0.0)
    parser.add_argument("--vel-weight", type=float, default=0.25)
    parser.add_argument("--freeze-backbone-epochs", type=int, default=0)
    parser.add_argument("--freeze-backbone-stages", type=int, default=0)
    parser.add_argument("--train-stride", type=int, default=1)
    parser.add_argument("--ema-decay", type=float, default=DEFAULT_EMA_DECAY)
    parser.add_argument(
        "--eval-source",
        type=str,
        default="both",
        choices=("both", "ema", "raw"),
    )
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument(
        "--min-delta",
        type=float,
        default=0.0,
        help=(
            "Relative improvement a val metric must beat the incumbent best by to "
            "count as a new best (e.g. 0.005 = 0.5%%). Guards small val sets where "
            "val noise (~0.3-1%% of the metric) otherwise resets --patience and "
            "exports a lucky checkpoint. 0 = old strict-less-than behaviour."
        ),
    )
    parser.add_argument("--min-epochs", type=int, default=10)
    parser.add_argument("--max-minutes", type=float, default=0.0)
    parser.add_argument("--no-bn-recalib", action="store_true")
    parser.add_argument("--cpu-aug", action="store_true")
    parser.add_argument(
        "--best-metric",
        type=str,
        default="val_mae",
        choices=("val_mae", "val_mae_step0", "val_mae_near", "val_rmse"),
    )
    parser.add_argument("--near-k", type=int, default=5)
    parser.add_argument("--val-every", type=int, default=1)
    parser.add_argument("--log-every", type=int, default=5)
    parser.add_argument("--viz-every", type=int, default=10)
    parser.add_argument("--viz-samples", type=int, default=2)
    parser.add_argument("--viz-min-gap", type=int, default=3)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--save-every", type=int, default=10)
    parser.add_argument("--cache-in-ram", action="store_true")
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--extra-epochs", type=int, default=0)
    parser.add_argument("--reset-optimizer", action="store_true")
    parser.add_argument("--reset-lr", action="store_true")
    parser.add_argument("--warmup-frac", type=float, default=0.05)
    parser.add_argument("--reset-patience", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    run_start_wall = time.perf_counter()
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
    visuals_dir = Path(args.visuals_dir).expanduser()
    output_dir.mkdir(parents=True, exist_ok=True)
    visuals_dir.mkdir(parents=True, exist_ok=True)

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
    _validate_stats(stats, num_joints)

    overfit_k = max(0, int(args.overfit_n))
    is_overfit = overfit_k > 0
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.batch_size is not None:
        batch_size = max(2, int(args.batch_size))
    elif is_overfit:
        batch_size = 16
    elif device.type == "cuda":
        vram_gb = torch.cuda.get_device_properties(device).total_memory / (1024.0**3)
        batch_size = 64 if (vram_gb >= 7.5 and n_obs_steps <= 2) else 32
    else:
        batch_size = 32

    epochs = (
        int(args.epochs) if args.epochs is not None else (240 if is_overfit else 60)
    )
    effective_dropout = (
        float(args.dropout)
        if args.dropout is not None
        else (0.0 if is_overfit else DEFAULT_DROPOUT_FULL)
    )
    effective_weight_decay = (
        float(args.weight_decay)
        if args.weight_decay is not None
        else (0.0 if is_overfit else DEFAULT_WEIGHT_DECAY_FULL)
    )
    effective_token_dropout = (
        float(args.token_dropout)
        if args.token_dropout is not None
        else (0.0 if is_overfit else DEFAULT_TOKEN_DROPOUT_FULL)
    )
    effective_drop_path = (
        float(args.drop_path)
        if args.drop_path is not None
        else (0.0 if is_overfit else DEFAULT_DROP_PATH_FULL)
    )
    effective_state_noise = 0.0 if is_overfit else max(0.0, float(args.state_noise_std))
    kl_weight = (
        float(args.kl_weight)
        if args.kl_weight is not None
        else (1.0 if is_overfit else 10.0)
    )
    kl_warmup_epochs = (
        max(1, int(args.kl_warmup_epochs))
        if args.kl_warmup_epochs is not None
        else (10 if is_overfit else 5)
    )
    best_metric_name = str(args.best_metric)
    near_k = max(1, min(int(args.near_k), max(1, chunk_size)))
    vel_weight = max(0.0, float(args.vel_weight))
    warmup_frac = min(max(0.0, float(args.warmup_frac)), 0.5)
    val_every = max(1, int(args.val_every))
    log_every = max(1, int(args.log_every))
    viz_every = max(1, int(args.viz_every))
    viz_samples = max(1, int(args.viz_samples))
    viz_min_gap = max(1, int(args.viz_min_gap))
    train_stride = 1 if is_overfit else max(1, int(args.train_stride))
    freeze_ep = 0 if is_overfit else max(0, int(args.freeze_backbone_epochs))
    freeze_stages = 0 if is_overfit else max(0, int(args.freeze_backbone_stages))
    patience = 0 if is_overfit else max(0, int(args.patience))
    min_epochs = max(1, int(args.min_epochs))
    max_minutes = max(0.0, float(args.max_minutes))
    eval_source = str(args.eval_source)
    save_every = max(1, int(args.save_every))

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
        if not set(selected_eps).issubset(set(splits.get("train", []))):
            stats = _recompute_stats_for_episodes(dataset_dir, selected_eps)
    else:
        if not train_episodes or not val_episodes:
            print(
                f"[ERROR] Empty train ({len(train_episodes)}) or val ({len(val_episodes)}) split."
            )
            return 1
        assert set(train_episodes).isdisjoint(
            set(val_episodes)
        ), "Data leakage detected: train and val episodes overlap!"
        if len(train_episodes) < 20 or len(val_episodes) < 5:
            print(
                f"[WARN] Small episode count (train={len(train_episodes)}, val={len(val_episodes)}) "
                f"increases early overfitting risk; consider --freeze-backbone-epochs 3 --patience 15."
            )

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
                f"[RAM CACHE ENABLED] Estimated contiguous buffer={est_mb:.1f} MB | "
                f"Available RAM={avail_mb:.1f} MB (headroom={avail_mb - est_mb:.1f} MB)."
            )
        else:
            print(
                f"[RAM GUARD] --cache-in-ram requires ~{est_mb:.1f} MB vs "
                f"{avail_mb:.1f} MB available (rule: <=72% & >=2048 MB headroom). "
                f"Falling back to pool-shuffled LRU disk decode."
            )

    use_gpu_aug = (not args.cpu_aug) and (device.type == "cuda")
    gpu_aug_module: GPURobotArmAugmenter | None = None
    cpu_aug_module: RobotArmAugmenter | None = None
    if not args.cpu_aug:
        gpu_aug_module = GPURobotArmAugmenter(
            img_height=img_height,
            img_width=img_width,
            jitter_frac=args.jitter_frac,
            cutout_prob=args.cutout_prob,
        ).to(device)
        assert gpu_aug_module is not None
        viz_aug: GPURobotArmAugmenter | RobotArmAugmenter = gpu_aug_module
    else:
        cpu_aug_module = RobotArmAugmenter(
            img_height=img_height,
            img_width=img_width,
            jitter_frac=args.jitter_frac,
        )
        viz_aug = cpu_aug_module

    if (not is_overfit) and (not use_gpu_aug) and (cpu_aug_module is None):
        cpu_aug_module = RobotArmAugmenter(
            img_height=img_height, img_width=img_width, jitter_frac=args.jitter_frac
        )
        viz_aug = cpu_aug_module
    train_cpu_aug = None if (is_overfit or use_gpu_aug) else cpu_aug_module
    if (not is_overfit) and (not use_gpu_aug) and float(args.cutout_prob) > 0.0:
        print(
            "[AUG HINT] CPU augmentation (--cpu-aug or CPU-only host) uses "
            "RobotArmAugmenter, which implements no micro-cutout step: "
            "--cutout-prob has NO effect on this path (GPU-batch aug only)."
        )
    use_gpu_norm = device.type == "cuda"

    train_num_workers = resolve_safe_num_workers(
        args.num_workers,
        cache_in_ram=use_ram_cache,
        gpu_aug=use_gpu_aug,
    )
    val_num_workers = 0 if use_ram_cache else min(2, train_num_workers)

    # In --overfit-n mode share one VideoStore so identical videos aren't decoded twice.
    train_dataset = LeRobotACTDataset(
        dataset_dir=dataset_dir,
        episode_indices=train_episodes,
        stats=stats,
        n_obs_steps=n_obs_steps,
        chunk_size=chunk_size,
        img_height=img_height,
        img_width=img_width,
        augmenter=train_cpu_aug,
        cache_in_ram=use_ram_cache,
        return_uint8_hwc=use_gpu_norm,
        state_noise_std=0.0 if use_gpu_norm else effective_state_noise,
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
        state_noise_std=0.0,
        shared_video_store=train_dataset.video_store if is_overfit else None,
    )

    # Số liệu train/val nằm trong panel [ACT TRAIN] bên dưới; ở đây chỉ in phần
    # panel không chứa được: mode và tên khớp, tránh log bị lặp hai lần.
    print(
        f"[DATA] {'overfit' if is_overfit else 'full'} · "
        f"joints: {','.join(joint_names)}"
    )

    aug_grid_path = output_dir / "aug_sanity_grid.png"
    vis_aug_grid_path = visuals_dir / "aug_sanity_grid.png"
    save_aug_sanity_grid(
        dataset=train_dataset,
        augmenter=viz_aug,
        out_png=aug_grid_path,
        seed=args.seed,
    )
    if (
        aug_grid_path.is_file()
        and aug_grid_path.resolve() != vis_aug_grid_path.resolve()
    ):
        shutil.copy2(aug_grid_path, vis_aug_grid_path)

    eff_batch_size = min(batch_size, max(2, len(train_dataset)))
    val_batch_size = min(
        max(1, batch_size * 2 if device.type == "cuda" else batch_size),
        len(val_dataset),
    )

    use_amp = device.type == "cuda"
    amp_dtype = torch.float32
    use_scaler = False

    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        if hasattr(torch.backends.cuda.matmul, "allow_tf32"):
            torch.backends.cuda.matmul.allow_tf32 = True
        if hasattr(torch.backends.cudnn, "allow_tf32"):
            torch.backends.cudnn.allow_tf32 = True
        if hasattr(torch, "set_float32_matmul_precision"):
            torch.set_float32_matmul_precision("high")
        major, minor = torch.cuda.get_device_capability(device)
        if major >= 8:
            amp_dtype = torch.bfloat16
            use_scaler = False
        else:
            amp_dtype = torch.float16
            use_scaler = True
        gpu_name = torch.cuda.get_device_name(device)
        vram_gb = torch.cuda.get_device_properties(device).total_memory / (1024.0**3)
        device_desc = (
            f"{gpu_name[:18]} {vram_gb:.0f}GB sm_{major}{minor} · "
            f"{str(amp_dtype).replace('torch.', '')}"
            f"{'+scaler' if use_scaler else ''} · "
            f"aug {'GPU' if use_gpu_aug else 'CPU'}"
        )
    else:
        device_desc = "CPU · aug CPU"
    device_desc += (
        f" · nw {train_num_workers} ram {int(bool(train_dataset._fast_ram_ready))}"
    )

    action_mean = np.asarray(stats["action_mean"], dtype=np.float32)
    action_std = np.maximum(np.asarray(stats["action_std"], dtype=np.float32), 1e-6)
    img_mean_t = torch.tensor(IMAGENET_MEAN, dtype=torch.float32, device=device).view(
        1, 1, 3, 1, 1
    )
    img_std_t = torch.tensor(IMAGENET_STD, dtype=torch.float32, device=device).view(
        1, 1, 3, 1, 1
    )
    img_scale_t = 1.0 / (255.0 * img_std_t)
    img_bias_t = -img_mean_t / img_std_t

    # Build fast contiguous RAM prefetchers OR pool-shuffled disk DataLoaders.
    use_fast_train_ram = bool(
        train_dataset._fast_ram_ready
        and train_num_workers == 0
        and (use_gpu_aug or is_overfit or (not use_gpu_norm))
        and (not args.cpu_aug or is_overfit)
    )
    train_fast_iter: FastRAMBatchPrefetcher | None = None
    train_loader: DataLoader | None = None
    disk_sampler: EpisodePoolBatchSampler | None = None

    if use_fast_train_ram:
        train_fast_iter = FastRAMBatchPrefetcher(
            dataset=train_dataset,
            batch_size=eff_batch_size,
            device=device,
            shuffle=True,
            drop_last_singleton=True,
            stride=train_stride,
            seed=args.seed,
        )
        steps_per_epoch = len(train_fast_iter)
    else:
        if not use_ram_cache:
            disk_sampler = EpisodePoolBatchSampler(
                ep_to_indices=train_dataset.ep_to_sample_indices,
                batch_size=eff_batch_size,
                pool_episodes=16,
                drop_last_singleton=True,
                seed=args.seed,
            )
            dl_kwargs: dict[str, Any] = {
                "batch_sampler": disk_sampler,
                "num_workers": train_num_workers,
                "pin_memory": (device.type == "cuda"),
                "worker_init_fn": _worker_init_fn if train_num_workers > 0 else None,
                "persistent_workers": (train_num_workers > 0),
            }
        else:
            drop_last = (len(train_dataset) > eff_batch_size) and (
                len(train_dataset) % eff_batch_size == 1
            )
            dl_kwargs = {
                "batch_size": eff_batch_size,
                "shuffle": True,
                "num_workers": train_num_workers,
                "pin_memory": (device.type == "cuda"),
                "drop_last": drop_last,
                "worker_init_fn": _worker_init_fn if train_num_workers > 0 else None,
                "persistent_workers": (train_num_workers > 0),
            }
        if train_num_workers > 0:
            dl_kwargs["prefetch_factor"] = 2
        train_loader = DataLoader(train_dataset, **dl_kwargs)
        steps_per_epoch = max(1, len(train_loader))

    use_fast_val_ram = bool(val_dataset._fast_ram_ready and val_num_workers == 0)
    val_source: Any
    if use_fast_val_ram:
        val_source = FastRAMBatchPrefetcher(
            dataset=val_dataset,
            batch_size=val_batch_size,
            device=device,
            shuffle=False,
            drop_last_singleton=False,
            stride=1,
            seed=args.seed,
        )
    else:
        val_dl_kwargs: dict[str, Any] = {
            "batch_size": val_batch_size,
            "shuffle": False,
            "num_workers": val_num_workers,
            "pin_memory": (device.type == "cuda"),
            "drop_last": False,
            "worker_init_fn": _worker_init_fn if val_num_workers > 0 else None,
            "persistent_workers": (val_num_workers > 0),
        }
        if val_num_workers > 0:
            val_dl_kwargs["prefetch_factor"] = 2
        val_source = DataLoader(val_dataset, **val_dl_kwargs)

    # Precompute clean unaugmented source for optional BN recalibration.
    bn_recalib_source: Any = None
    if not is_overfit and not args.no_bn_recalib:
        if train_dataset._fast_ram_ready:
            bn_recalib_source = FastRAMBatchPrefetcher(
                dataset=train_dataset,
                batch_size=val_batch_size,
                device=device,
                shuffle=True,
                drop_last_singleton=False,
                stride=1,
                seed=args.seed + 313,
            )
        else:
            bn_recalib_source = (
                None if train_dataset.augmenter is not None else train_loader
            )

    if patience > 0:
        ema_window = 1.0 / max(1e-9, 1.0 - float(args.ema_decay))
        recommended_ema = min(0.999, max(0.995, 1.0 - 1.0 / max(1, steps_per_epoch)))
        if abs(float(args.ema_decay) - recommended_ema) > 2e-3:
            print(
                f"[EMA HINT] ema={args.ema_decay:g} -> window ~{ema_window:.0f} steps "
                f"({ema_window / max(1, steps_per_epoch):.2f} epoch); target is ~1 epoch "
                f"for steps/ep={steps_per_epoch} -> use --ema-decay {recommended_ema:.4f}"
            )

    model: nn.Module = ACTPolicy(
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
        dropout=effective_dropout,
        token_dropout=effective_token_dropout,
        drop_path=effective_drop_path,
        pretrained_backbone=True,
    ).to(device)

    if device.type == "cuda":
        model.backbone.to(memory_format=torch.channels_last)
        model.visual_proj.to(memory_format=torch.channels_last)

    ema = ModelEMA(model, decay=args.ema_decay)
    optimizer = build_optimizer(
        model,
        lr=args.lr,
        weight_decay=effective_weight_decay,
        backbone_lr_scale=args.backbone_lr_scale,
    )
    scaler = _make_grad_scaler(enabled=use_scaler)

    horizon_weights_t: torch.Tensor | None = None
    if args.horizon_decay > 0.0 and chunk_size > 1:
        k = torch.arange(chunk_size, dtype=torch.float32, device=device)
        hw = torch.exp(-float(args.horizon_decay) * k)
        hw = hw / hw.mean()
        horizon_weights_t = hw.view(1, chunk_size, 1)

    start_epoch = 0
    best_val_mae = float("inf")
    best_metric_value = float("inf")
    best_epoch: int | None = None
    best_weights_source = "ema"
    history: list[dict[str, Any]] = []
    metrics_jsonl_path = output_dir / "metrics.jsonl"
    best_pt_path = output_dir / "best.pt"
    last_pt_path = output_dir / "last.pt"

    resumed_from_ckpt = False
    is_last_ckpt = False
    saved_global_step: int | None = None
    saved_steps_per_epoch: int | None = None
    patience_anchor_epoch = 0

    if args.resume:
        resume_path = Path(args.resume).expanduser()
        if not resume_path.is_file():
            print(f"[ERROR] --resume file not found: {resume_path}")
            return 1

        resumed_from_ckpt = True
        ckpt = torch.load(resume_path, map_location="cpu", weights_only=False)
        if not isinstance(ckpt, dict):
            print(f"[ERROR] Unsupported checkpoint format at {resume_path}")
            return 1

        is_last_ckpt = ("optimizer_state_dict" in ckpt) or ("ema_updates" in ckpt)
        ckpt_kind = "last.pt" if is_last_ckpt else "best.pt"

        if is_last_ckpt:
            model_sd = _strip_compile_prefix(ckpt["model_state_dict"])
            ema_sd = (
                _strip_compile_prefix(ckpt["ema_state_dict"])
                if "ema_state_dict" in ckpt
                else model_sd
            )
            model.load_state_dict(model_sd)
            ema.ema_model.load_state_dict(ema_sd)
            ema.updates = int(ckpt.get("ema_updates", 0))
            start_epoch = int(ckpt.get("epoch", -1)) + 1
            best_val_mae = float(ckpt.get("best_val_mae", float("inf")))
            saved_metric_name = ckpt.get("best_metric_name")
            if saved_metric_name == best_metric_name:
                best_metric_value = float(ckpt.get("best_metric_value", best_val_mae))
            else:
                best_metric_value = (
                    best_val_mae if best_metric_name == "val_mae" else float("inf")
                )
            raw_best_ep = ckpt.get("best_epoch")
            best_epoch = int(raw_best_ep) if raw_best_ep is not None else None
            saved_global_step = (
                int(ckpt["global_step"])
                if ckpt.get("global_step") is not None
                else None
            )
            saved_steps_per_epoch = (
                int(ckpt["steps_per_epoch"])
                if ckpt.get("steps_per_epoch") is not None
                else None
            )
            patience_anchor_epoch = int(ckpt.get("patience_anchor_epoch") or 0)
        else:
            best_sd = extract_model_state_dict(ckpt)
            model.load_state_dict(best_sd)
            ema.ema_model.load_state_dict(best_sd)
            # Keep EMA smoothing responsive without resetting decay toward 0.1 on step 1.
            ema.updates = max(2000, int(ckpt.get("ema_updates", 0)))
            # best.pt stores 1-indexed epoch.
            start_epoch = max(0, int(ckpt.get("epoch", 0)))
            best_val_mae = float(ckpt.get("val_mae", float("inf")))
            saved_metric_name = ckpt.get("best_metric_name")
            if (
                saved_metric_name == best_metric_name
                and ckpt.get("best_metric_value") is not None
            ):
                best_metric_value = float(ckpt["best_metric_value"])
            elif best_metric_name in ckpt and ckpt[best_metric_name] is not None:
                best_metric_value = float(ckpt[best_metric_name])
            else:
                best_metric_value = (
                    best_val_mae if best_metric_name == "val_mae" else float("inf")
                )
            best_epoch = int(ckpt["epoch"]) if ckpt.get("epoch") is not None else None
            best_weights_source = str(ckpt.get("weights_source", "ema"))

        # Check dataset & hyperparameter drift against saved checkpoint.
        diffs: list[str] = []
        saved_fp = ckpt.get("dataset_fingerprint")
        if (
            saved_fp
            and saved_fp != "unknown"
            and dataset_fingerprint != "unknown"
            and str(saved_fp) != str(dataset_fingerprint)
        ):
            diffs.append(f"dataset_fingerprint ({saved_fp} -> {dataset_fingerprint})")
        raw_saved_args = ckpt.get("args")
        saved_args: dict[str, Any] = (
            raw_saved_args if isinstance(raw_saved_args, dict) else {}
        )
        saved_bs = ckpt.get("batch_size") or saved_args.get("batch_size")
        if saved_bs is not None and int(saved_bs) != int(eff_batch_size):
            diffs.append(f"batch_size ({int(saved_bs)} -> {eff_batch_size})")
        saved_hd = (
            ckpt.get("horizon_decay")
            if ckpt.get("horizon_decay") is not None
            else saved_args.get("horizon_decay")
        )
        if (
            saved_hd is not None
            and abs(float(saved_hd) - float(args.horizon_decay)) > 1e-9
        ):
            diffs.append(
                f"horizon_decay ({float(saved_hd):g} -> {args.horizon_decay:g})"
            )
        if saved_metric_name and saved_metric_name != best_metric_name:
            diffs.append(f"best_metric ({saved_metric_name} -> {best_metric_name})")
        if diffs:
            print(f"[RESUME DIFF] Changed settings vs checkpoint: {'; '.join(diffs)}")

        # Load optimizer / scaler only when resuming last.pt without --reset-optimizer.
        if (
            is_last_ckpt
            and (not args.reset_optimizer)
            and ("optimizer_state_dict" in ckpt)
        ):
            target_wds = [float(pg["weight_decay"]) for pg in optimizer.param_groups]
            target_scales = [
                float(pg.get("lr_scale", args.backbone_lr_scale if i < 2 else 1.0))
                for i, pg in enumerate(optimizer.param_groups)
            ]
            saved_opt = ckpt["optimizer_state_dict"]
            if len(saved_opt.get("param_groups", [])) == len(optimizer.param_groups):
                optimizer.load_state_dict(saved_opt)
                # Re-apply requested weight_decay and lr_scale after loading optimizer state.
                for pg, wd_new, sc_new in zip(
                    optimizer.param_groups, target_wds, target_scales
                ):
                    pg["weight_decay"] = wd_new
                    pg["lr_scale"] = sc_new
                if use_scaler and ("scaler_state_dict" in ckpt):
                    scaler.load_state_dict(ckpt["scaler_state_dict"])
            else:
                print(
                    "[WARN] Optimizer param_group count mismatch; starting with fresh optimizer state."
                )
        elif args.reset_optimizer:
            print(
                "[RESUME] --reset-optimizer active: using fresh AdamW & GradScaler state."
            )

        if args.extra_epochs > 0:
            epochs = start_epoch + int(args.extra_epochs)
            print(
                f"[RESUME] --extra-epochs={int(args.extra_epochs)} -> target epochs={epochs}"
            )

        if start_epoch >= epochs:
            print(
                f"[ERROR] Resume start_epoch={start_epoch} >= target epochs={epochs}. "
                f"Increase --epochs above {start_epoch} or pass --extra-epochs N."
            )
            return 1

        if args.reset_patience:
            patience_anchor_epoch = start_epoch
            print(
                f"[RESUME] --reset-patience active: counting patience from epoch {start_epoch} "
                f"(kept best threshold {best_metric_value:.4f}@{best_epoch})."
            )

        # Ensure output_dir/best.pt exists when resuming from a different directory (e.g. Kaggle Input).
        if not best_pt_path.is_file():
            if not is_last_ckpt and resume_path.resolve() != best_pt_path.resolve():
                shutil.copy2(resume_path, best_pt_path)
                print(f"[RESUME] Synced best.pt -> {best_pt_path}")
            elif (resume_path.parent / "best.pt").is_file() and (
                resume_path.parent / "best.pt"
            ).resolve() != best_pt_path.resolve():
                shutil.copy2(resume_path.parent / "best.pt", best_pt_path)
                print(
                    f"[RESUME] Synced {resume_path.parent / 'best.pt'} -> {best_pt_path}"
                )

        fallback_hist = (
            resume_path.parent / "metrics.jsonl"
            if resume_path.parent.resolve() != output_dir.resolve()
            else None
        )
        history = _load_metrics_history(
            metrics_jsonl_path,
            max_epoch=start_epoch,
            fallback_path=fallback_hist,
        )
        if history or metrics_jsonl_path.is_file():
            _write_metrics_history_atomic(metrics_jsonl_path, history)

        print(
            f"[RESUME] Loaded {ckpt_kind} {resume_path} -> start_epoch={start_epoch}/{epochs} | "
            f"best={best_metric_value:.4f}@{best_epoch} ({best_metric_name}) | "
            f"history={len(history)} eps"
        )

    if args.compile and device.type == "cuda":
        try:
            model = torch.compile(model, mode="reduce-overhead")
            print("[COMPILE] Enabled torch.compile(mode='reduce-overhead')")
        except Exception as exc:
            print(f"[WARN] torch.compile skipped: {exc}")

    if start_epoch == 0 and metrics_jsonl_path.exists():
        metrics_jsonl_path.unlink()

    sched_reset = bool(
        resumed_from_ckpt
        and (args.reset_lr or args.reset_optimizer or (not is_last_ckpt))
    )
    if (
        resumed_from_ckpt
        and (not sched_reset)
        and saved_global_step is not None
        and saved_steps_per_epoch == steps_per_epoch
    ):
        global_step = saved_global_step
    else:
        global_step = start_epoch * steps_per_epoch

    if sched_reset:
        sched_step = 0
        sched_total_steps = max(1, (epochs - start_epoch) * steps_per_epoch)
        warmup_steps = (
            max(1, int(round(warmup_frac * sched_total_steps)))
            if warmup_frac > 0.0
            else 0
        )
    else:
        sched_step = global_step
        sched_total_steps = max(1, epochs * steps_per_epoch)
        warmup_steps = (
            max(10, int(round(warmup_frac * sched_total_steps)))
            if warmup_frac > 0.0
            else 0
        )

    lr_start_preview = compute_step_lr(
        args.lr, sched_step, sched_total_steps, warmup_steps
    )
    lr_end_preview = compute_step_lr(
        args.lr, max(0, sched_total_steps - 1), sched_total_steps, warmup_steps
    )
    print(
        _panel(
            "🦾 ACT TRAIN",
            [
                (
                    "📦",
                    "Data",
                    f"{len(train_episodes)}ep/{_human_int(len(train_dataset))}fr → "
                    f"{len(val_episodes)}ep/{_human_int(len(val_dataset))}fr · "
                    f"{img_width}x{img_height} · chunk {chunk_size} · "
                    f"obs {n_obs_steps} · {num_joints}j",
                ),
                (
                    "⚙️",
                    "Optim",
                    f"bs {eff_batch_size} · {steps_per_epoch}/ep · {epochs} ep · "
                    f"{_human_int(epochs * steps_per_epoch)} steps · "
                    f"freeze {freeze_ep}",
                ),
                (
                    "📉",
                    "Schedule",
                    f"{'reset' if sched_reset else 'cosine'} · "
                    f"{lr_start_preview:.1e}→{lr_end_preview:.1e} · "
                    f"warm {warmup_steps} · bb×{_num(args.backbone_lr_scale)}",
                ),
                (
                    "🧪",
                    "Reg",
                    f"drop {_num(effective_dropout)} wd {_num(effective_weight_decay)} "
                    f"tok {_num(effective_token_dropout)} "
                    f"dp {_num(effective_drop_path)} jit {_num(args.jitter_frac)} "
                    f"cut {_num(args.cutout_prob)} sn {_num(effective_state_noise)}",
                ),
                (
                    "🎯",
                    "Best",
                    f"{best_metric_name}"
                    + (f"@{near_k}" if best_metric_name == "val_mae_near" else "")
                    + f" · ema {_num(args.ema_decay)} · minΔ {_num(args.min_delta)}"
                    f" · pat {patience} · eval {eval_source}",
                ),
                (
                    "⚖️",
                    "KL/loss",
                    f"kl_w {_num(kl_weight)} warm {kl_warmup_epochs}ep "
                    f"fb {_num(args.kl_free_bits)} · h_decay "
                    f"{_num(args.horizon_decay)} · vel_w {_num(vel_weight)}",
                ),
                (
                    "💻",
                    "Device",
                    device_desc,
                ),
            ],
        )
    )
    _non_default = _non_default_flags(
        args,
        skip=("config", "dataset_dir", "output_dir", "visuals_dir", "onnx_out"),
    )
    if _non_default:
        print(
            "[PARAMS] non-default: "
            + _wrap_tokens(_non_default, PANEL_W - 4, indent=" " * 22)
        )
    print(_ep_border("top"))
    print(_ep_header(near_k))
    print(_ep_border("mid"))

    curves_png_path = visuals_dir / "learning_curves.png"
    traj_latest_png_path = visuals_dir / "val_trajectories_latest.png"
    traj_best_png_path = visuals_dir / "val_trajectories_best.png"

    latest_val_metrics: dict[str, Any] = {}
    fixed_traj_sample_ids: list[int] | None = None
    last_best_viz_epoch: int = -(10**9)
    consecutive_nonfinite = 0

    aug_gen = torch.Generator(device=device)
    aug_gen.manual_seed(args.seed + 1337)

    last_completed_epoch = start_epoch - 1
    early_stopped_reason: str | None = None

    try:
        kl_inert_warned = False
        # chẩn đoán phát hiện giữa vòng lặp: giữ riêng để không chèn vào giữa bảng
        notes: list[str] = []
        for epoch in range(start_epoch, epochs):
            t_ep0 = time.perf_counter()
            model.train()
            freeze_all_bb = epoch < freeze_ep
            _set_backbone_freeze_state(
                model,
                freeze_all_backbone=freeze_all_bb,
                freeze_stages=freeze_stages,
            )

            kl_beta = kl_weight * min(1.0, float(epoch + 1) / float(kl_warmup_epochs))
            ep_loss_sum = torch.zeros((), dtype=torch.float32, device=device)
            ep_l1_w_sum = torch.zeros((), dtype=torch.float32, device=device)
            ep_l1_unw_sum = torch.zeros((), dtype=torch.float32, device=device)
            ep_vel_sum = torch.zeros((), dtype=torch.float32, device=device)
            ep_kl_sum = torch.zeros((), dtype=torch.float32, device=device)
            ep_kl_raw_sum = torch.zeros((), dtype=torch.float32, device=device)
            ep_finite_samples = torch.zeros((), dtype=torch.float32, device=device)
            ep_nonfinite_steps = torch.zeros((), dtype=torch.int64, device=device)
            ep_last_nf_checked = 0
            ep_step_idx = 0
            ep_samples = 0

            data_s = 0.0
            gpu_s = 0.0

            if train_fast_iter is not None:
                train_fast_iter.set_epoch(epoch)
                batch_stream: Iterator[Any] = train_fast_iter.iter_batches()
            else:
                if disk_sampler is not None:
                    disk_sampler.set_epoch(epoch)
                assert train_loader is not None
                batch_stream = iter(train_loader)

            t_fetch0 = time.perf_counter()
            for item in batch_stream:
                if isinstance(item, dict):
                    imgs = item["observation.images.main"].to(device, non_blocking=True)
                    state = item["observation.state"].to(device, non_blocking=True)
                    target = item["action"].to(device, non_blocking=True)
                else:
                    imgs, state, target = item
                t_fetch1 = time.perf_counter()
                data_s += t_fetch1 - t_fetch0

                if imgs.dtype == torch.uint8:
                    # Convert uint8 -> [0, 1] float32 -> GPU aug -> ImageNet normalize.
                    # Skip redundant .contiguous() copy so T=1 keeps NHWC/channels_last layout directly.
                    imgs_f = (
                        imgs.permute(0, 1, 4, 2, 3)
                        .to(dtype=torch.float32)
                        .mul_(1.0 / 255.0)
                    )
                    if (not is_overfit) and use_gpu_aug and gpu_aug_module is not None:
                        imgs_f = gpu_aug_module(imgs_f, generator=aug_gen)
                    imgs = imgs_f.sub_(img_mean_t).div_(img_std_t)

                if use_gpu_norm and effective_state_noise > 0.0:
                    s_jit = torch.randn(
                        (state.shape[0], 1, state.shape[-1]),
                        device=device,
                        dtype=state.dtype,
                    )
                    state = state + s_jit * effective_state_noise

                curr_lr = compute_step_lr(
                    base_lr=args.lr,
                    step=sched_step,
                    total_steps=sched_total_steps,
                    warmup_steps=warmup_steps,
                )
                for pg_idx, pg in enumerate(optimizer.param_groups):
                    scale = float(
                        pg.get(
                            "lr_scale", args.backbone_lr_scale if pg_idx < 2 else 1.0
                        )
                    )
                    pg["lr"] = curr_lr * scale

                optimizer.zero_grad(set_to_none=True)

                with _make_autocast(device.type, amp_dtype, use_amp):
                    pred, mu, logvar = model(imgs, state, actions=target)
                    (
                        total_loss,
                        l1_w_loss,
                        l1_unw_loss,
                        vel_loss,
                        kl_div,
                        kl_raw,
                    ) = compute_act_loss_detailed(
                        pred=pred,
                        target=target,
                        mu=mu,
                        logvar=logvar,
                        kl_beta=kl_beta,
                        horizon_weights=horizon_weights_t,
                        kl_free_bits=args.kl_free_bits,
                        vel_weight=vel_weight,
                    )

                bsz = int(imgs.shape[0])
                if use_scaler:
                    # GradScaler skips weight updates automatically on Inf/NaN gradients;
                    # avoid a blocking CPU-GPU sync on every step and check periodically.
                    loss_finite = torch.isfinite(total_loss.detach())
                    ep_nonfinite_steps += (~loss_finite).to(dtype=torch.int64)

                    scaler.scale(total_loss).backward()
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    scaler.step(optimizer)
                    scaler.update()

                    zero_f = total_loss.new_zeros((), dtype=torch.float32)
                    bsz_f = total_loss.new_tensor(float(bsz), dtype=torch.float32)
                    ep_loss_sum += (
                        torch.where(loss_finite, total_loss.detach(), zero_f) * bsz_f
                    )
                    ep_l1_w_sum += (
                        torch.where(loss_finite, l1_w_loss.detach(), zero_f) * bsz_f
                    )
                    ep_l1_unw_sum += (
                        torch.where(loss_finite, l1_unw_loss.detach(), zero_f) * bsz_f
                    )
                    ep_vel_sum += (
                        torch.where(loss_finite, vel_loss.detach(), zero_f) * bsz_f
                    )
                    ep_kl_sum += (
                        torch.where(loss_finite, kl_div.detach(), zero_f) * bsz_f
                    )
                    ep_kl_raw_sum += (
                        torch.where(loss_finite, kl_raw.detach(), zero_f) * bsz_f
                    )
                    ep_finite_samples += torch.where(loss_finite, bsz_f, zero_f)

                    if (ep_step_idx + 1) % 50 == 0:
                        nf_now = int(ep_nonfinite_steps.item())
                        nf_delta = nf_now - ep_last_nf_checked
                        if nf_delta > 0:
                            consecutive_nonfinite += nf_delta
                            notes.append(
                                f"[WARN] {nf_delta} non-finite loss step(s) detected by ep {epoch + 1}, "
                                f"step {global_step + 1} (total_ep={nf_now}, streak={consecutive_nonfinite}/{MAX_CONSECUTIVE_NONFINITE})."
                            )
                            if consecutive_nonfinite >= MAX_CONSECUTIVE_NONFINITE:
                                raise RuntimeError(
                                    "Aborting due to repeated non-finite (NaN/Inf) losses."
                                )
                        else:
                            consecutive_nonfinite = 0
                        ep_last_nf_checked = nf_now
                else:
                    if not torch.isfinite(total_loss):
                        consecutive_nonfinite += 1
                        notes.append(
                            f"[WARN] Non-finite loss detected at ep {epoch + 1}, step {global_step} "
                            f"({consecutive_nonfinite}/{MAX_CONSECUTIVE_NONFINITE}); skipping step."
                        )
                        optimizer.zero_grad(set_to_none=True)
                        if consecutive_nonfinite >= MAX_CONSECUTIVE_NONFINITE:
                            raise RuntimeError(
                                "Aborting due to repeated non-finite (NaN/Inf) losses."
                            )
                        ep_step_idx += 1
                        t_fetch0 = time.perf_counter()
                        continue
                    consecutive_nonfinite = 0

                    total_loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    optimizer.step()

                    ep_loss_sum += total_loss.detach() * bsz
                    ep_l1_w_sum += l1_w_loss.detach() * bsz
                    ep_l1_unw_sum += l1_unw_loss.detach() * bsz
                    ep_vel_sum += vel_loss.detach() * bsz
                    ep_kl_sum += kl_div.detach() * bsz
                    ep_kl_raw_sum += kl_raw.detach() * bsz
                    ep_finite_samples += float(bsz)

                src_for_ema = getattr(model, "_orig_mod", model)
                ema.update(src_for_ema)
                global_step += 1
                sched_step += 1
                ep_step_idx += 1
                ep_samples += bsz

                t_gpu1 = time.perf_counter()
                gpu_s += t_gpu1 - t_fetch1
                t_fetch0 = t_gpu1

            t_val0 = time.perf_counter()
            should_val = (
                epoch == start_epoch
                or (epoch + 1) % val_every == 0
                or (epoch + 1) == epochs
            )
            val_res: dict[str, Any] = {}
            ema_val_mae: float | None = None
            raw_val_mae: float | None = None
            picked_source = "ema"
            is_best = False
            if should_val:
                raw_ref = getattr(model, "_orig_mod", model)
                if eval_source in ("both", "ema"):
                    ema_res = evaluate_global(
                        model=ema.ema_model,
                        val_source=val_source,
                        device=device,
                        action_mean=action_mean,
                        action_std=action_std,
                        joint_names=joint_names,
                        use_amp=use_amp,
                        amp_dtype=amp_dtype,
                        img_scale_t=img_scale_t,
                        img_bias_t=img_bias_t,
                        near_k=near_k,
                    )
                    ema_val_mae = float(ema_res["val_mae"])
                else:
                    ema_res = None

                if eval_source in ("both", "raw"):
                    raw_res = evaluate_global(
                        model=raw_ref,
                        val_source=val_source,
                        device=device,
                        action_mean=action_mean,
                        action_std=action_std,
                        joint_names=joint_names,
                        use_amp=use_amp,
                        amp_dtype=amp_dtype,
                        img_scale_t=img_scale_t,
                        img_bias_t=img_bias_t,
                        near_k=near_k,
                    )
                    raw_val_mae = float(raw_res["val_mae"])
                else:
                    raw_res = None

                if ema_res is not None and raw_res is not None:
                    if float(raw_res[best_metric_name]) < float(
                        ema_res[best_metric_name]
                    ):
                        val_res = raw_res
                        picked_source = "raw"
                        picked_model: nn.Module = raw_ref
                    else:
                        val_res = ema_res
                        picked_source = "ema"
                        picked_model = ema.ema_model
                elif ema_res is not None:
                    val_res = ema_res
                    picked_source = "ema"
                    picked_model = ema.ema_model
                else:
                    assert raw_res is not None
                    val_res = raw_res
                    picked_source = "raw"
                    picked_model = raw_ref

                latest_val_metrics = val_res
                if fixed_traj_sample_ids is None:
                    fixed_traj_sample_ids = select_representative_val_samples(
                        val_res["targets_deg"], num_samples=viz_samples
                    )

                val_mae = float(val_res["val_mae"])
                curr_metric = float(val_res[best_metric_name])
                min_delta = max(0.0, float(args.min_delta))
                if math.isfinite(best_metric_value):
                    is_best = curr_metric < best_metric_value * (1.0 - min_delta)
                else:
                    is_best = True
                if val_mae < best_val_mae:
                    best_val_mae = val_mae
                if is_best:
                    best_metric_value = curr_metric
                    best_epoch = epoch + 1
                    best_weights_source = picked_source
                    _save_best_checkpoint(
                        path=best_pt_path,
                        epoch_1idx=best_epoch,
                        best_model=picked_model,
                        weights_source=picked_source,
                        val_res=val_res,
                        best_metric_name=best_metric_name,
                        best_metric_value=best_metric_value,
                        joint_names=joint_names,
                        chunk_size=chunk_size,
                        n_obs_steps=n_obs_steps,
                        dataset_fingerprint=dataset_fingerprint,
                        dropout=effective_dropout,
                        weight_decay=effective_weight_decay,
                        bn_recalibrated=False,
                    )
            val_s = time.perf_counter() - t_val0

            nf_ep = int(ep_nonfinite_steps.item()) if use_scaler else 0
            if use_scaler:
                nf_tail = nf_ep - ep_last_nf_checked
                if nf_tail > 0:
                    consecutive_nonfinite += nf_tail
                    notes.append(
                        f"[WARN] {nf_tail} non-finite loss step(s) detected at end of ep {epoch + 1} "
                        f"(total_ep={nf_ep}, streak={consecutive_nonfinite}/{MAX_CONSECUTIVE_NONFINITE})."
                    )
                    if consecutive_nonfinite >= MAX_CONSECUTIVE_NONFINITE:
                        raise RuntimeError(
                            "Aborting due to repeated non-finite (NaN/Inf) losses."
                        )
                elif nf_ep == 0:
                    consecutive_nonfinite = 0
            denom = max(1.0, float(ep_finite_samples.item()))
            train_l1_unw_val = float(ep_l1_unw_sum.item()) / denom
            train_l1_w_val = float(ep_l1_w_sum.item()) / denom
            train_kl_val = float(ep_kl_sum.item()) / denom
            train_kl_raw_val = float(ep_kl_raw_sum.item()) / denom
            if (not kl_inert_warned) and float(args.kl_free_bits) > 0.0:
                latent_dim_eff = int(
                    getattr(getattr(model, "_orig_mod", model), "latent_dim", 32)
                )
                kl_floor = float(args.kl_free_bits) * float(latent_dim_eff)
                if abs(train_kl_val - kl_floor) <= 1e-3 * max(1.0, kl_floor):
                    kl_inert_warned = True
                    notes.append(
                        f"[KL INERT] kl_clamped={train_kl_val:.4f} == latent_dim * "
                        f"kl_free_bits ({latent_dim_eff} x {args.kl_free_bits:g} = "
                        f"{kl_floor:.4f}). The free-bits clamp is binding, so "
                        f"d(KL)/d(theta) = 0: --kl-weight and --kl-warmup-epochs have "
                        f"NO effect in this regime and the CVAE latent is unused "
                        f"(inference hard-codes z=0). Lower --kl-free-bits "
                        f"(e.g. 0.005 or 0.0) if you want the KL term to matter."
                    )
            record = {
                "epoch": epoch + 1,
                "lr": round(float(optimizer.param_groups[-1]["lr"]), 8),
                "train_loss": round(float(ep_loss_sum.item()) / denom, 6),
                "train_l1": round(train_l1_unw_val, 6),
                "train_l1_weighted": round(train_l1_w_val, 6),
                "train_vel_l1": round(float(ep_vel_sum.item()) / denom, 6),
                "train_kl": round(train_kl_val, 6),
                "train_kl_raw": round(train_kl_raw_val, 6),
                "nonfinite_steps": nf_ep,
                "val_loss": val_res.get("val_loss"),
                "val_l1": val_res.get("val_l1"),
                "val_mae": val_res.get("val_mae"),
                "val_mae_near": val_res.get("val_mae_near"),
                "near_k": near_k if should_val else None,
                "ema_val_mae": ema_val_mae,
                "raw_val_mae": raw_val_mae,
                "weights_source": picked_source if should_val else None,
                "val_mae_step0": val_res.get("val_mae_step0"),
                "val_rmse": val_res.get("val_rmse"),
                "per_joint_mae": val_res.get("per_joint_mae"),
                "pred_jerk": val_res.get("pred_jerk"),
                "best_metric_name": best_metric_name,
                "best_metric_value": round(best_metric_value, 4)
                if math.isfinite(best_metric_value)
                else None,
                "best_val_mae": round(best_val_mae, 4)
                if math.isfinite(best_val_mae)
                else None,
                "data_s": round(data_s, 2),
                "gpu_s": round(gpu_s, 2),
                "val_s": round(val_s, 2),
            }
            history.append(record)

            last_completed_epoch = epoch

            # Check early stopping / wall-clock budget.
            elapsed_min = (time.perf_counter() - run_start_wall) / 60.0
            ref_best_epoch = (
                max(best_epoch, patience_anchor_epoch)
                if best_epoch is not None
                else patience_anchor_epoch
            )
            if (
                patience > 0
                and (epoch + 1) >= min_epochs
                and ((epoch + 1) - ref_best_epoch) >= patience
            ):
                early_stopped_reason = (
                    f"EarlyStopping (no {best_metric_name} gain for {patience} epochs)"
                )
                lr_now = float(optimizer.param_groups[-1]["lr"])
                lr_frac = lr_now / max(1e-12, float(args.lr))
                if lr_frac > 0.20:
                    notes.append(
                        f"[EARLY-STOP HINT] stopping at lr={lr_now:.2e} "
                        f"({lr_frac * 100:.0f}% of base LR): the cosine schedule has not "
                        f"annealed, so the exported weights are not fully polished. "
                        f"Prefer a smaller --epochs (so the cosine ends inside the run), "
                        f"or a larger --patience / --min-epochs."
                    )
            elif max_minutes > 0.0 and elapsed_min >= max_minutes:
                early_stopped_reason = (
                    f"TimeBudget reached ({elapsed_min:.1f} >= {max_minutes:.1f} min)"
                )

            if (
                epoch == start_epoch
                or (epoch + 1) % save_every == 0
                or (epoch + 1) == epochs
                or early_stopped_reason is not None
            ):
                _save_last_checkpoint(
                    path=last_pt_path,
                    epoch=epoch,
                    model=model,
                    ema=ema,
                    optimizer=optimizer,
                    scaler=scaler,
                    best_val_mae=best_val_mae,
                    best_metric_name=best_metric_name,
                    best_metric_value=best_metric_value,
                    best_epoch=best_epoch,
                    stats=stats,
                    dataset_fingerprint=dataset_fingerprint,
                    args=args,
                    global_step=global_step,
                    batch_size=eff_batch_size,
                    steps_per_epoch=steps_per_epoch,
                    horizon_decay=args.horizon_decay,
                    near_k=near_k,
                    patience_anchor_epoch=patience_anchor_epoch,
                )

            is_periodic_viz = (
                epoch == start_epoch
                or (epoch + 1) % viz_every == 0
                or (epoch + 1) == epochs
                or early_stopped_reason is not None
            )
            is_best_viz = is_best and (
                (epoch - last_best_viz_epoch) >= viz_min_gap
                or epoch == start_epoch
                or (epoch + 1) == epochs
                or early_stopped_reason is not None
            )
            if is_periodic_viz or is_best_viz:
                save_training_curves(
                    history=history,
                    joint_names=joint_names,
                    out_png=curves_png_path,
                    best_epoch=best_epoch,
                    best_metric_name=best_metric_name,
                    dropout=effective_dropout,
                    weight_decay=effective_weight_decay,
                )
            if should_val and is_periodic_viz:
                save_val_trajectories(
                    preds_deg=val_res["preds_deg"],
                    targets_deg=val_res["targets_deg"],
                    joint_names=joint_names,
                    out_png=traj_latest_png_path,
                    sample_ids=fixed_traj_sample_ids,
                    epoch=epoch + 1,
                    val_mae=float(val_res["val_mae"]),
                    tag="LATEST",
                )
            if should_val and is_best_viz:
                save_val_trajectories(
                    preds_deg=val_res["preds_deg"],
                    targets_deg=val_res["targets_deg"],
                    joint_names=joint_names,
                    out_png=traj_best_png_path,
                    sample_ids=fixed_traj_sample_ids,
                    epoch=best_epoch,
                    val_mae=float(val_res["val_mae"]),
                    tag=f"BEST-{picked_source.upper()}",
                )
                last_best_viz_epoch = epoch

            epoch_dt = time.perf_counter() - t_ep0
            record["epoch_time_s"] = round(epoch_dt, 3)
            with metrics_jsonl_path.open("a", encoding="utf-8") as mf:
                mf.write(json.dumps(record) + "\n")

            if (
                (epoch + 1) % log_every == 0
                or epoch == 0
                or (epoch + 1) == epochs
                or is_best
                or early_stopped_reason is not None
            ):
                if should_val:
                    near_val = val_res.get("val_mae_near")
                    val_cell = f"{float(val_res['val_mae']):.3f}"
                    near_cell = (
                        f"{float(near_val):.3f}" if near_val is not None else "–"
                    )
                    src = picked_source[0].upper()
                else:
                    val_cell = near_cell = "–"
                    src = ""
                kl_cell = (
                    f"{record['train_kl']:.3f}/{record['train_kl_raw']:.3f}"
                    if args.kl_free_bits > 0.0
                    else f"{record['train_kl']:.3f}"
                )
                print(
                    _ep_row(
                        [
                            (
                                f"{epoch + 1}/{epochs}"
                                + (" F" if freeze_all_bb else ""),
                                "l",
                            ),
                            (_human_dur(epoch_dt), "r"),
                            (f"{train_l1_unw_val:.4f}", "r"),
                            (kl_cell, "r"),
                            (val_cell, "r"),
                            (near_cell, "r"),
                            (
                                f"{best_metric_value:.3f}@{best_epoch} {src}"
                                + ("★" if is_best else ""),
                                "l",
                            ),
                        ]
                    )
                )

            # ghi chú chỉ in khi bảng còn tiếp (epoch giữa) — epoch cuối để flush sau
            # khi đã đóng bảng, nhờ vậy note không nằm lọt trong khung
            if notes and early_stopped_reason is None and (epoch + 1) < epochs:
                for _note in notes:
                    print(_note)
                notes.clear()
                print(_ep_border("mid"))

            if early_stopped_reason is not None:
                print(_ep_border("bot"))
                break

        if early_stopped_reason is None:
            print(_ep_border("bot"))
        for _note in notes:
            print(_note)
        notes.clear()
        if early_stopped_reason is not None:
            print(
                f"🏁 {early_stopped_reason} → stop at epoch "
                f"{last_completed_epoch + 1}/{epochs} "
                f"({_human_dur(time.perf_counter() - run_start_wall)})"
            )

        save_training_curves(
            history=history,
            joint_names=joint_names,
            out_png=curves_png_path,
            best_epoch=best_epoch,
            best_metric_name=best_metric_name,
            dropout=effective_dropout,
            weight_decay=effective_weight_decay,
        )
        out_curves_mirror = output_dir / "training_curves.png"
        if (
            curves_png_path.is_file()
            and curves_png_path.resolve() != out_curves_mirror.resolve()
        ):
            shutil.copy2(curves_png_path, out_curves_mirror)

        best_eval_mae = best_val_mae
        if best_pt_path.is_file():
            best_ckpt = torch.load(best_pt_path, map_location=device, weights_only=True)
            ema.ema_model.load_state_dict(extract_model_state_dict(best_ckpt))
            ckpt_ep = best_ckpt.get("epoch", best_epoch)
            ckpt_src = str(best_ckpt.get("weights_source", best_weights_source))
            best_eval = evaluate_global(
                model=ema.ema_model,
                val_source=val_source,
                device=device,
                action_mean=action_mean,
                action_std=action_std,
                joint_names=joint_names,
                use_amp=use_amp,
                amp_dtype=amp_dtype,
                img_scale_t=img_scale_t,
                img_bias_t=img_bias_t,
                near_k=near_k,
            )
            best_eval_mae = float(best_eval["val_mae"])
            before_metric = float(best_eval[best_metric_name])

            # Safe post-training BatchNorm recalibration on clean train frames.
            if (
                (not is_overfit)
                and (not args.no_bn_recalib)
                and bn_recalib_source is not None
            ):
                kept, recalib_eval = safe_recalibrate_bn(
                    model=ema.ema_model,
                    train_source=bn_recalib_source,
                    val_source=val_source,
                    device=device,
                    action_mean=action_mean,
                    action_std=action_std,
                    joint_names=joint_names,
                    best_metric_name=best_metric_name,
                    before_metric=before_metric,
                    use_amp=use_amp,
                    amp_dtype=amp_dtype,
                    img_scale_t=img_scale_t,
                    img_bias_t=img_bias_t,
                    freeze_backbone_stages=freeze_stages,
                    near_k=near_k,
                )
                if kept and recalib_eval is not None:
                    best_eval = recalib_eval
                    best_eval_mae = float(best_eval["val_mae"])
                    best_metric_value = float(best_eval[best_metric_name])
                    best_val_mae = min(best_val_mae, best_eval_mae)
                    _save_best_checkpoint(
                        path=best_pt_path,
                        epoch_1idx=int(ckpt_ep) if ckpt_ep is not None else 1,
                        best_model=ema.ema_model,
                        weights_source=ckpt_src,
                        val_res=best_eval,
                        best_metric_name=best_metric_name,
                        best_metric_value=best_metric_value,
                        joint_names=joint_names,
                        chunk_size=chunk_size,
                        n_obs_steps=n_obs_steps,
                        dataset_fingerprint=dataset_fingerprint,
                        dropout=effective_dropout,
                        weight_decay=effective_weight_decay,
                        bn_recalibrated=True,
                    )

            save_val_trajectories(
                preds_deg=best_eval["preds_deg"],
                targets_deg=best_eval["targets_deg"],
                joint_names=joint_names,
                out_png=traj_best_png_path,
                sample_ids=fixed_traj_sample_ids,
                epoch=int(ckpt_ep) if ckpt_ep is not None else best_epoch,
                val_mae=best_eval_mae,
                tag=f"BEST-{ckpt_src.upper()}",
            )
        elif latest_val_metrics:
            save_val_trajectories(
                preds_deg=latest_val_metrics["preds_deg"],
                targets_deg=latest_val_metrics["targets_deg"],
                joint_names=joint_names,
                out_png=traj_best_png_path,
                sample_ids=fixed_traj_sample_ids,
                epoch=last_completed_epoch + 1,
                val_mae=float(latest_val_metrics["val_mae"]),
                tag="FINAL",
            )

        out_traj_mirror = output_dir / "val_trajectories.png"
        if (
            traj_best_png_path.is_file()
            and traj_best_png_path.resolve() != out_traj_mirror.resolve()
        ):
            shutil.copy2(traj_best_png_path, out_traj_mirror)

        if device.type == "cuda":
            torch.cuda.empty_cache()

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

        if is_overfit and best_eval_mae >= 1.5:
            print(
                f"[OVERFIT-N GATE FAILED] Best ValMAE = {best_eval_mae:.4f} deg >= 1.5 deg."
            )
            return 1

        total_min = (time.perf_counter() - run_start_wall) / 60.0
        print(
            "\n"
            + _panel(
                "🏁 TRAIN DONE",
                [
                    (
                        "⏱",
                        "Time",
                        f"{total_min:.1f} min · "
                        f"{last_completed_epoch + 1}/{epochs} epochs · "
                        f"{_human_int(global_step)} steps",
                    ),
                    (
                        "🥇",
                        "Best",
                        f"{best_metric_value:.4f}° {best_metric_name} @ ep "
                        f"{best_epoch} ({best_weights_source})",
                    ),
                    (
                        "📉",
                        "val_mae",
                        f"{best_eval_mae:.4f}° full-chunk, re-eval of best.pt",
                    ),
                    ("📦", "ONNX", str(onnx_out)),
                    ("👁", "Visuals", str(visuals_dir)),
                ],
            )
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
                best_metric_name=best_metric_name,
                best_metric_value=best_metric_value,
                best_epoch=best_epoch,
                stats=stats,
                dataset_fingerprint=dataset_fingerprint,
                args=args,
                global_step=global_step,
                batch_size=eff_batch_size,
                steps_per_epoch=steps_per_epoch,
                horizon_decay=args.horizon_decay,
                near_k=near_k,
                patience_anchor_epoch=patience_anchor_epoch,
            )
        if history:
            save_training_curves(
                history=history,
                joint_names=joint_names,
                out_png=curves_png_path,
                best_epoch=best_epoch,
                best_metric_name=best_metric_name,
                dropout=effective_dropout,
                weight_decay=effective_weight_decay,
            )
        return 130
    finally:
        train_dataset.close()
        val_dataset.close()


if __name__ == "__main__":
    sys.exit(main())
