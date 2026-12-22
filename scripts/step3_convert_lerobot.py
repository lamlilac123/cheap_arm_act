# File: scripts/step3_convert_lerobot.py
"""Incremental, leakage-free raw takes -> LeRobot v2.1 dataset converter & --verify audit."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import random
import shutil
import sys
from typing import Any

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pyarrow as pa  # type: ignore[import-untyped]  # noqa: E402
import pyarrow.parquet as pq  # type: ignore[import-untyped]  # noqa: E402

_REPO_ROOT = Path(__file__).resolve().parent.parent
_PKG_SRC = _REPO_ROOT / "src" / "vla_arm_nodes"
if _PKG_SRC.is_dir():
    if str(_PKG_SRC) in sys.path:
        sys.path.remove(str(_PKG_SRC))
    sys.path.insert(0, str(_PKG_SRC))

from vla_arm_nodes.config_schema import (  # noqa: E402
    RobotConfig,
    load_config,
    resolve_default_config_path,
)

CHUNKS_SIZE: int = 1000
VIDEO_KEY: str = "observation.images.main"
TAKE_CATEGORIES: tuple[str, ...] = ("standard", "recover", "dagger")
REQUIRED_META_FILES: tuple[str, ...] = (
    "info.json",
    "splits.json",
    "stats.json",
    "manifest.json",
    "processed_takes.json",
    "episodes.jsonl",
    "tasks.jsonl",
)


def sha256_file(path: Path) -> str:
    """Compute hex SHA-256 digest of a file."""
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def trim_idle_boundaries(
    states: np.ndarray,
    actions: np.ndarray,
    eps: float = 0.5,
) -> tuple[int, int]:
    """Return [start_idx, end_idx) slice trimming stationary dead-zones at start/end."""
    num_frames = int(states.shape[0])
    if num_frames <= 1:
        return 0, num_frames

    delta_state = np.max(np.abs(np.diff(states, axis=0)), axis=1)
    delta_action = np.max(np.abs(np.diff(actions, axis=0)), axis=1)
    active_steps = np.where((delta_state >= eps) | (delta_action >= eps))[0]

    if active_steps.size == 0:
        return 0, 0

    # Keep 1 lead-in frame before first active delta and 1 settle frame after last active delta
    start_idx = max(0, int(active_steps[0]) - 1)
    end_idx = min(num_frames, int(active_steps[-1]) + 2)
    return start_idx, end_idx


def select_active_frame_indices(
    states: np.ndarray,
    actions: np.ndarray,
    eps: float = 0.5,
    max_idle_run: int = 0,
) -> list[int]:
    start_idx, end_idx = trim_idle_boundaries(states, actions, eps=eps)
    if end_idx <= start_idx:
        return []
    if max_idle_run <= 0 or (end_idx - start_idx) <= 1:
        return list(range(start_idx, end_idx))

    delta_action = np.max(np.abs(np.diff(actions[start_idx:end_idx], axis=0)), axis=1)
    is_moving = delta_action >= eps

    kept: list[int] = [start_idx]
    action_run = 1
    for offset in range(int(is_moving.shape[0])):
        frame_idx = start_idx + offset + 1
        if bool(is_moving[offset]):
            action_run = 1
            kept.append(frame_idx)
        else:
            action_run += 1
            if action_run <= max_idle_run:
                kept.append(frame_idx)
    return kept


def compute_stratified_episode_splits(
    episode_modes: list[str],
    seed: int = 42,
) -> dict[str, list[int]]:
    """Compute strictly disjoint, stratified episode-level train/val/test splits.

    Rules (Blueprint v3.0):
      - N >= 10: 80% train / 10% val / 10% test (guaranteeing >= 1 val and >= 1 test).
      - N < 10 : 80% train / 20% val (test = []) for small pilot / overfit runs.
    """
    n_total = len(episode_modes)
    if n_total == 0:
        return {"train": [], "val": [], "test": []}

    rng = random.Random(seed)
    by_mode: dict[str, list[int]] = {}
    for ep_idx, mode in enumerate(episode_modes):
        by_mode.setdefault(mode, []).append(ep_idx)

    for indices in by_mode.values():
        rng.shuffle(indices)

    use_test = n_total >= 10
    train: list[int] = []
    val: list[int] = []
    test: list[int] = []

    for mode in sorted(by_mode.keys()):
        group = by_mode[mode]
        g_len = len(group)
        if use_test:
            n_val = (
                max(1, int(round(0.10 * g_len)))
                if g_len >= 5
                else (1 if g_len >= 3 else 0)
            )
            n_test = (
                max(1, int(round(0.10 * g_len)))
                if g_len >= 5
                else (1 if g_len >= 4 else 0)
            )
            if n_val + n_test >= g_len:
                n_val = 1 if g_len >= 2 else 0
                n_test = 1 if g_len >= 3 else 0
            val.extend(group[:n_val])
            test.extend(group[n_val : n_val + n_test])
            train.extend(group[n_val + n_test :])
        else:
            n_val = max(1, int(round(0.20 * g_len))) if g_len >= 2 else 0
            if n_val >= g_len and g_len >= 2:
                n_val = 1
            val.extend(group[:n_val])
            train.extend(group[n_val:])

    # Global floor guarantees when total episodes allow
    if n_total >= 2 and len(val) == 0 and len(train) > 1:
        val.append(train.pop())
    if use_test and len(test) == 0 and len(train) > 1:
        test.append(train.pop())
    if len(train) == 0 and len(val) > 0:
        train.append(val.pop(0))

    train_sorted = sorted(train)
    val_sorted = sorted(val)
    test_sorted = sorted(test)

    assert set(train_sorted).isdisjoint(
        set(val_sorted)
    ), "Data leakage: train overlaps val!"
    assert set(train_sorted).isdisjoint(
        set(test_sorted)
    ), "Data leakage: train overlaps test!"
    assert set(val_sorted).isdisjoint(
        set(test_sorted)
    ), "Data leakage: val overlaps test!"
    assert sorted(train_sorted + val_sorted + test_sorted) == list(range(n_total))

    return {"train": train_sorted, "val": val_sorted, "test": test_sorted}


def _compute_array_stats(arr: np.ndarray) -> dict[str, list[float]]:
    """Compute per-channel mean, std (clamped >= 1e-6), min, max, q01, q99."""
    if arr.ndim != 2 or arr.shape[0] == 0:
        raise ValueError(
            f"Expected non-empty 2D array for stats, got shape {arr.shape}"
        )

    mean = np.mean(arr, axis=0)
    std = np.maximum(np.std(arr, axis=0), 1e-6)
    min_v = np.min(arr, axis=0)
    max_v = np.max(arr, axis=0)
    q01 = np.percentile(arr, 1, axis=0)
    q99 = np.percentile(arr, 99, axis=0)

    return {
        "mean": [round(float(x), 6) for x in mean.tolist()],
        "std": [round(float(x), 6) for x in std.tolist()],
        "min": [round(float(x), 6) for x in min_v.tolist()],
        "max": [round(float(x), 6) for x in max_v.tolist()],
        "q01": [round(float(x), 6) for x in q01.tolist()],
        "q99": [round(float(x), 6) for x in q99.tolist()],
    }


def compute_train_only_stats(
    output_dir: Path,
    train_episode_indices: list[int],
) -> dict[str, Any]:
    """Compute shared state/action normalization statistics from train split only."""
    if not train_episode_indices:
        raise ValueError("Cannot compute train-only stats with empty train split")

    state_chunks: list[np.ndarray] = []
    action_chunks: list[np.ndarray] = []

    for ep_idx in train_episode_indices:
        chunk_id = ep_idx // CHUNKS_SIZE
        pq_path = (
            output_dir
            / "data"
            / f"chunk-{chunk_id:03d}"
            / f"episode_{ep_idx:06d}.parquet"
        )
        table = pq.read_table(pq_path, columns=["observation.state", "action"])
        states = np.asarray(table["observation.state"].to_pylist(), dtype=np.float64)
        actions = np.asarray(table["action"].to_pylist(), dtype=np.float64)
        state_chunks.append(states)
        action_chunks.append(actions)

    all_states = np.concatenate(state_chunks, axis=0)
    all_actions = np.concatenate(action_chunks, axis=0)

    if all_states.shape[1] != all_actions.shape[1]:
        raise ValueError(
            "Shared state/action normalization requires matching joint counts, got "
            f"state={all_states.shape[1]} vs action={all_actions.shape[1]}"
        )

    # Shared State-Action Normalization: both vectors measure the same physical
    # quantity (joint angle) per corresponding joint, so a single mean/std pair is
    # fitted on the pooled (2 * N, D) train-only array. This makes z(state) ==
    # z(action) whenever action == state (robot stationary), removing any
    # artificial statistical offset the model would otherwise have to compensate.
    pooled = np.concatenate([all_states, all_actions], axis=0)
    shared_stats = _compute_array_stats(pooled)

    return {
        "computed_on": "train_only",
        "stats_mode": "shared_state_action",
        "num_train_episodes": len(train_episode_indices),
        "num_train_frames": int(all_states.shape[0]),
        "observation.state": {
            key: list(values) for key, values in shared_stats.items()
        },
        "action": {key: list(values) for key, values in shared_stats.items()},
        "state_mean": shared_stats["mean"],
        "state_std": shared_stats["std"],
        "action_mean": shared_stats["mean"],
        "action_std": shared_stats["std"],
    }


def _load_raw_take(
    take_dir: Path,
    cfg: RobotConfig,
    idle_eps: float,
    max_idle_run: int = 0,
) -> tuple[bool, dict[str, Any] | None, str]:
    """Parse, validate, and boundary-trim a single raw take directory."""
    meta_csv = take_dir / "meta.csv"
    images_dir = take_dir / "images"
    if not meta_csv.is_file() or not images_dir.is_dir():
        return False, None, f"Missing meta.csv or images/ in {take_dir.name}"

    mode_file = take_dir / "mode.txt"
    mode = (
        mode_file.read_text(encoding="utf-8").strip()
        if mode_file.is_file()
        else "pick_place"
    ) or "pick_place"

    num_joints = cfg.arm.num_joints
    joint_min = np.asarray(cfg.arm.joint_min, dtype=np.float32)
    joint_max = np.asarray(cfg.arm.joint_max, dtype=np.float32)

    raw_frame_indices: list[int] = []
    states_list: list[list[float]] = []
    actions_list: list[list[float]] = []

    with meta_csv.open("r", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row_idx, row in enumerate(reader):
            try:
                f_idx = int(row["frame_index"])
                state_vec = [float(row[f"state_{j}"]) for j in range(num_joints)]
                action_vec = [float(row[f"action_{j}"]) for j in range(num_joints)]
            except (KeyError, ValueError) as exc:
                return (
                    False,
                    None,
                    f"Malformed CSV row {row_idx} in {take_dir.name}: {exc}",
                )

            img_path = images_dir / f"frame_{f_idx:06d}.jpg"
            if not img_path.is_file():
                return (
                    False,
                    None,
                    f"Missing image {img_path.name} referenced by {take_dir.name}/meta.csv",
                )

            raw_frame_indices.append(f_idx)
            states_list.append(state_vec)
            actions_list.append(action_vec)

    if not raw_frame_indices:
        return False, None, f"Empty meta.csv in {take_dir.name}"

    states = np.asarray(states_list, dtype=np.float32)
    actions = np.asarray(actions_list, dtype=np.float32)

    if not (np.all(np.isfinite(states)) and np.all(np.isfinite(actions))):
        return (
            False,
            None,
            f"Non-finite (NaN/Inf) state or action values in {take_dir.name}",
        )

    # Enforce workspace bounds
    states = np.clip(states, joint_min, joint_max)
    actions = np.clip(actions, joint_min, joint_max)

    kept_indices = select_active_frame_indices(
        states, actions, eps=idle_eps, max_idle_run=max_idle_run
    )
    trimmed_len = len(kept_indices)
    min_required = cfg.control.chunk_size + cfg.control.n_obs_steps

    if trimmed_len < min_required:
        return (
            False,
            None,
            f"Episode too short after idle trim ({trimmed_len} frames < "
            f"chunk_size + n_obs_steps = {min_required})",
        )

    kept_image_paths = [
        images_dir / f"frame_{raw_frame_indices[i]:06d}.jpg" for i in kept_indices
    ]

    return (
        True,
        {
            "take_name": take_dir.name,
            "mode": mode,
            "image_paths": kept_image_paths,
            "states": states[kept_indices],
            "actions": actions[kept_indices],
            "raw_frames": len(raw_frame_indices),
            "trimmed_frames": trimmed_len,
        },
        "OK",
    )


def _write_episode_artifacts(
    output_dir: Path,
    episode_index: int,
    global_frame_offset: int,
    task_index: int,
    take_data: dict[str, Any],
    cfg: RobotConfig,
    fps: int,
) -> int:
    """Stream-encode one episode's MP4 video and write its Parquet table to disk."""
    chunk_id = episode_index // CHUNKS_SIZE
    parquet_dir = output_dir / "data" / f"chunk-{chunk_id:03d}"
    video_dir = output_dir / "videos" / f"chunk-{chunk_id:03d}" / VIDEO_KEY
    parquet_dir.mkdir(parents=True, exist_ok=True)
    video_dir.mkdir(parents=True, exist_ok=True)

    parquet_path = parquet_dir / f"episode_{episode_index:06d}.parquet"
    video_path = video_dir / f"episode_{episode_index:06d}.mp4"

    width = cfg.camera.width
    height = cfg.camera.height
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")  # type: ignore[attr-defined]
    writer = cv2.VideoWriter(str(video_path), fourcc, float(fps), (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"Failed to open cv2.VideoWriter for {video_path}")

    written_video_frames = 0
    try:
        for img_path in take_data["image_paths"]:
            bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
            if bgr is None:
                raise RuntimeError(f"Corrupt or unreadable JPEG frame: {img_path}")
            if bgr.shape[1] != width or bgr.shape[0] != height:
                bgr = cv2.resize(bgr, (width, height), interpolation=cv2.INTER_AREA)
            writer.write(bgr)
            written_video_frames += 1
    finally:
        writer.release()

    states: np.ndarray = take_data["states"]
    actions: np.ndarray = take_data["actions"]
    n_frames = int(states.shape[0])

    if written_video_frames != n_frames:
        raise RuntimeError(
            f"Video/tabular frame count mismatch for episode {episode_index}: "
            f"{written_video_frames} != {n_frames}"
        )

    timestamps = (np.arange(n_frames, dtype=np.float32) / float(fps)).tolist()
    table = pa.table(
        {
            "episode_index": pa.array([episode_index] * n_frames, type=pa.int64()),
            "frame_index": pa.array(list(range(n_frames)), type=pa.int64()),
            "index": pa.array(
                list(range(global_frame_offset, global_frame_offset + n_frames)),
                type=pa.int64(),
            ),
            "timestamp": pa.array(timestamps, type=pa.float32()),
            "task_index": pa.array([task_index] * n_frames, type=pa.int64()),
            "task": pa.array([take_data["mode"]] * n_frames, type=pa.string()),
            "observation.state": pa.array(
                states.astype(np.float32).tolist(),
                type=pa.list_(pa.float32(), cfg.arm.num_joints),
            ),
            "action": pa.array(
                actions.astype(np.float32).tolist(),
                type=pa.list_(pa.float32(), cfg.arm.num_joints),
            ),
        }
    )
    pq.write_table(table, parquet_path, compression="snappy")
    return n_frames


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    records: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            records.append(json.loads(line))
    return records


def _write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for rec in records:
            handle.write(json.dumps(rec) + "\n")


def convert_dataset(
    raw_dir: Path,
    output_dir: Path,
    cfg: RobotConfig,
    fps: int,
    seed: int,
    idle_eps: float,
    overwrite: bool,
    max_idle_run: int = 0,
) -> int:
    """Convert raw takes incrementally into LeRobot v2.1 format with train-only stats."""
    if not raw_dir.is_dir():
        print(f"[ERROR] Raw dataset directory does not exist: {raw_dir}")
        return 1

    if overwrite and output_dir.exists():
        print(f"[OVERWRITE] Removing existing output directory: {output_dir}")
        shutil.rmtree(output_dir)

    meta_dir = output_dir / "meta"
    meta_dir.mkdir(parents=True, exist_ok=True)

    processed_path = meta_dir / "processed_takes.json"
    processed_state: dict[str, Any] = (
        json.loads(processed_path.read_text(encoding="utf-8"))
        if processed_path.is_file()
        else {"processed": {}, "skipped": {}}
    )
    processed_map: dict[str, Any] = processed_state.setdefault("processed", {})
    skipped_map: dict[str, Any] = processed_state.setdefault("skipped", {})

    existing_episodes = _load_jsonl(meta_dir / "episodes.jsonl")
    existing_tasks = _load_jsonl(meta_dir / "tasks.jsonl")
    task_to_index: dict[str, int] = {
        str(item["task"]): int(item["task_index"]) for item in existing_tasks
    }

    next_ep_idx = len(existing_episodes)
    global_frame_offset = sum(int(ep["length"]) for ep in existing_episodes)

    take_dirs: list[Path] = []
    for category in TAKE_CATEGORIES:
        cat_dir = raw_dir / category
        if cat_dir.is_dir():
            take_dirs.extend(
                d
                for d in cat_dir.iterdir()
                if d.is_dir() and d.name.startswith("take_")
            )
    take_dirs.extend(
        d
        for d in raw_dir.iterdir()
        if d.is_dir() and d.name != "_staging" and d.name.startswith("take_")
    )
    take_dirs.sort(key=lambda p: p.relative_to(raw_dir).as_posix())
    random.Random(seed).shuffle(take_dirs)

    if not take_dirs and next_ep_idx == 0:
        print(
            f"[ERROR] No take_* directories found in {raw_dir} "
            f"(checked {', '.join(TAKE_CATEGORIES)} and root)"
        )
        return 1

    new_converted = 0
    for take_dir in take_dirs:
        take_key = take_dir.relative_to(raw_dir).as_posix()
        if take_key in processed_map:
            continue

        ok, take_data, msg = _load_raw_take(
            take_dir, cfg, idle_eps=idle_eps, max_idle_run=max_idle_run
        )
        if not ok or take_data is None:
            print(f"[SKIP] {take_key}: {msg}")
            skipped_map[take_key] = msg
            continue

        mode = str(take_data["mode"])
        if mode not in task_to_index:
            task_to_index[mode] = len(task_to_index)
        task_idx = task_to_index[mode]

        n_frames = _write_episode_artifacts(
            output_dir=output_dir,
            episode_index=next_ep_idx,
            global_frame_offset=global_frame_offset,
            task_index=task_idx,
            take_data=take_data,
            cfg=cfg,
            fps=fps,
        )

        ep_record = {
            "episode_index": next_ep_idx,
            "tasks": [mode],
            "length": n_frames,
            "source_take": take_key,
        }
        existing_episodes.append(ep_record)
        processed_map[take_key] = {
            "episode_index": next_ep_idx,
            "mode": mode,
            "length": n_frames,
            "raw_frames": take_data["raw_frames"],
        }
        skipped_map.pop(take_key, None)

        print(
            f"[CONVERTED] {take_key} -> episode_{next_ep_idx:06d} "
            f"(mode={mode!r}, frames={n_frames}/{take_data['raw_frames']})"
        )
        next_ep_idx += 1
        global_frame_offset += n_frames
        new_converted += 1

    total_episodes = len(existing_episodes)
    if total_episodes == 0:
        print(
            "[ERROR] Zero valid episodes available after filtering and horizon checks."
        )
        return 1

    tasks_records = [
        {"task_index": idx, "task": task_name}
        for task_name, idx in sorted(task_to_index.items(), key=lambda kv: kv[1])
    ]
    _write_jsonl(meta_dir / "episodes.jsonl", existing_episodes)
    _write_jsonl(meta_dir / "tasks.jsonl", tasks_records)
    processed_path.write_text(
        json.dumps(processed_state, indent=2) + "\n", encoding="utf-8"
    )

    # Episode-level stratified split (zero frame-level leakage)
    episode_modes = [str(ep["tasks"][0]) for ep in existing_episodes]
    splits = compute_stratified_episode_splits(episode_modes, seed=seed)
    splits_payload = {
        "split_granularity": "episode_index",
        "seed": seed,
        "train": splits["train"],
        "val": splits["val"],
        "test": splits["test"],
    }
    splits_path = meta_dir / "splits.json"
    splits_path.write_text(
        json.dumps(splits_payload, indent=2) + "\n", encoding="utf-8"
    )

    # Train-only normalization statistics
    stats_payload = compute_train_only_stats(output_dir, splits["train"])
    stats_path = meta_dir / "stats.json"
    stats_path.write_text(json.dumps(stats_payload, indent=2) + "\n", encoding="utf-8")

    # LeRobot v2.1 info.json
    total_chunks = math.ceil(total_episodes / float(CHUNKS_SIZE))
    info_payload = {
        "codebase_version": "v2.1",
        "robot_type": "cheap_arm_4dof",
        "fps": fps,
        "chunk_size": int(cfg.control.chunk_size),
        "n_obs_steps": int(cfg.control.n_obs_steps),
        "total_episodes": total_episodes,
        "total_frames": global_frame_offset,
        "total_tasks": len(tasks_records),
        "total_videos": total_episodes,
        "total_chunks": total_chunks,
        "chunks_size": CHUNKS_SIZE,
        "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
        "video_path": "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
        "features": {
            VIDEO_KEY: {
                "dtype": "video",
                "shape": [cfg.camera.height, cfg.camera.width, 3],
                "names": ["height", "width", "channel"],
                "info": {
                    "video.fps": float(fps),
                    "video.height": cfg.camera.height,
                    "video.width": cfg.camera.width,
                    "video.channels": 3,
                    "video.codec": "mp4v",
                },
            },
            "observation.state": {
                "dtype": "float32",
                "shape": [cfg.arm.num_joints],
                "names": list(cfg.arm.joint_names),
            },
            "action": {
                "dtype": "float32",
                "shape": [cfg.arm.num_joints],
                "names": list(cfg.arm.joint_names),
            },
            "timestamp": {"dtype": "float32", "shape": [1], "names": None},
            "frame_index": {"dtype": "int64", "shape": [1], "names": None},
            "episode_index": {"dtype": "int64", "shape": [1], "names": None},
            "index": {"dtype": "int64", "shape": [1], "names": None},
            "task_index": {"dtype": "int64", "shape": [1], "names": None},
        },
    }
    info_path = meta_dir / "info.json"
    info_path.write_text(json.dumps(info_payload, indent=2) + "\n", encoding="utf-8")

    # Lineage manifest with SHA-256 dataset_fingerprint
    info_sha = sha256_file(info_path)
    splits_sha = sha256_file(splits_path)
    stats_sha = sha256_file(stats_path)
    fingerprint = hashlib.sha256(
        f"{info_sha}:{splits_sha}:{stats_sha}".encode("utf-8")
    ).hexdigest()

    manifest_payload = {
        "schema_version": "1.0",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "split_seed": seed,
        "total_episodes": total_episodes,
        "total_frames": global_frame_offset,
        "split_counts": {
            "train": len(splits["train"]),
            "val": len(splits["val"]),
            "test": len(splits["test"]),
        },
        "sha256": {
            "info.json": info_sha,
            "splits.json": splits_sha,
            "stats.json": stats_sha,
        },
        "dataset_fingerprint": fingerprint,
    }
    (meta_dir / "manifest.json").write_text(
        json.dumps(manifest_payload, indent=2) + "\n", encoding="utf-8"
    )

    print(
        f"\n[SUMMARY] Conversion complete: total_episodes={total_episodes} "
        f"(+{new_converted} new), total_frames={global_frame_offset}, "
        f"splits=(train={len(splits['train'])}, val={len(splits['val'])}, test={len(splits['test'])}), "
        f"fingerprint={fingerprint[:16]}..."
    )
    return 0


def _render_verify_sanity_grid(
    output_dir: Path,
    total_episodes: int,
    joint_names: list[str],
    out_png: Path,
) -> None:
    """Render meta/verify_sanity_grid.png pairing sampled frames with state vs action curves."""
    sample_eps = sorted(list({0, total_episodes // 2, total_episodes - 1}))[:3]
    num_rows = len(sample_eps)

    fig, axes = plt.subplots(
        num_rows,
        4,
        figsize=(16, 4.2 * num_rows),
        squeeze=False,
    )

    for row_idx, ep_idx in enumerate(sample_eps):
        chunk_id = ep_idx // CHUNKS_SIZE
        pq_path = (
            output_dir
            / "data"
            / f"chunk-{chunk_id:03d}"
            / f"episode_{ep_idx:06d}.parquet"
        )
        vid_path = (
            output_dir
            / "videos"
            / f"chunk-{chunk_id:03d}"
            / VIDEO_KEY
            / f"episode_{ep_idx:06d}.mp4"
        )

        table = pq.read_table(pq_path, columns=["observation.state", "action", "task"])
        states = np.asarray(table["observation.state"].to_pylist(), dtype=np.float32)
        actions = np.asarray(table["action"].to_pylist(), dtype=np.float32)
        task_label = str(table["task"][0].as_py())
        n_frames = states.shape[0]
        frame_targets = [0, n_frames // 2, n_frames - 1]

        cap = cv2.VideoCapture(str(vid_path))
        sampled_rgb: list[np.ndarray] = []
        try:
            for f_idx in frame_targets:
                cap.set(cv2.CAP_PROP_POS_FRAMES, float(f_idx))
                ok, bgr = cap.read()
                if ok and bgr is not None:
                    sampled_rgb.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
                else:
                    sampled_rgb.append(np.zeros((288, 352, 3), dtype=np.uint8))
        finally:
            cap.release()

        for col_idx, (f_idx, rgb) in enumerate(zip(frame_targets, sampled_rgb)):
            ax_img = axes[row_idx, col_idx]
            ax_img.imshow(rgb)
            ax_img.set_title(
                f"Ep {ep_idx} ({task_label}) | Frame {f_idx}/{n_frames - 1}"
            )
            ax_img.axis("off")

        ax_traj = axes[row_idx, 3]
        t_axis = np.arange(n_frames)
        for j_idx, j_name in enumerate(joint_names):
            line = ax_traj.plot(t_axis, states[:, j_idx], label=f"{j_name} state")[0]
            ax_traj.plot(
                t_axis,
                actions[:, j_idx],
                linestyle="--",
                color=line.get_color(),
                alpha=0.85,
                label=f"{j_name} act",
            )
        ax_traj.set_title(f"Ep {ep_idx} State vs Action (deg)")
        ax_traj.set_xlabel("Frame")
        ax_traj.set_ylabel("Angle (deg)")
        ax_traj.grid(True, alpha=0.3)
        if row_idx == 0:
            ax_traj.legend(loc="upper right", fontsize=7, ncol=2)

    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=130)
    plt.close(fig)


def verify_dataset(output_dir: Path, cfg: RobotConfig) -> int:
    """Mandatory audit gate verifying metadata, zero leakage, tensor bounds, and MP4 parity."""
    print(f"\n=== Auditing Dataset: {output_dir} ===")
    errors: list[str] = []

    meta_dir = output_dir / "meta"
    for fname in REQUIRED_META_FILES:
        fpath = meta_dir / fname
        if not fpath.is_file():
            errors.append(f"Missing required metadata file: {fpath}")

    if errors:
        for err in errors:
            print(f"[FAIL] {err}")
        return 1

    info = json.loads((meta_dir / "info.json").read_text(encoding="utf-8"))
    splits = json.loads((meta_dir / "splits.json").read_text(encoding="utf-8"))
    stats = json.loads((meta_dir / "stats.json").read_text(encoding="utf-8"))
    manifest = json.loads((meta_dir / "manifest.json").read_text(encoding="utf-8"))

    # 1. Manifest SHA-256 integrity
    for tracked_name in ("info.json", "splits.json", "stats.json"):
        actual_hash = sha256_file(meta_dir / tracked_name)
        recorded_hash = manifest.get("sha256", {}).get(tracked_name)
        if actual_hash != recorded_hash:
            errors.append(
                f"Manifest SHA-256 mismatch for {tracked_name}: {actual_hash} != {recorded_hash}"
            )

    # 2. Train-only stats check
    if stats.get("computed_on") != "train_only":
        errors.append(
            f"stats.json must have computed_on='train_only', got {stats.get('computed_on')!r}"
        )
    for required_stat_key in (
        "observation.state",
        "action",
        "state_mean",
        "state_std",
        "action_mean",
        "action_std",
    ):
        if required_stat_key not in stats:
            errors.append(f"stats.json missing required key: {required_stat_key!r}")

    # 3. Episode-level split disjointness & coverage
    total_episodes = int(info.get("total_episodes", 0))
    target_fps = float(info.get("fps", cfg.arm.fps))
    train_set = set(splits.get("train", []))
    val_set = set(splits.get("val", []))
    test_set = set(splits.get("test", []))

    if not train_set:
        errors.append("splits.json 'train' split is empty")
    if not train_set.isdisjoint(val_set):
        errors.append(f"Data leakage: train and val overlap on {train_set & val_set}")
    if not train_set.isdisjoint(test_set):
        errors.append(f"Data leakage: train and test overlap on {train_set & test_set}")
    if not val_set.isdisjoint(test_set):
        errors.append(f"Data leakage: val and test overlap on {val_set & test_set}")
    if sorted(train_set | val_set | test_set) != list(range(total_episodes)):
        errors.append("splits.json union does not match exact range(0, total_episodes)")

    # 4. Per-episode Parquet tensor bounds & MP4 parity
    joint_min = np.asarray(cfg.arm.joint_min, dtype=np.float32)
    joint_max = np.asarray(cfg.arm.joint_max, dtype=np.float32)
    total_parquet_frames = 0

    for ep_idx in range(total_episodes):
        chunk_id = ep_idx // CHUNKS_SIZE
        pq_path = (
            output_dir
            / "data"
            / f"chunk-{chunk_id:03d}"
            / f"episode_{ep_idx:06d}.parquet"
        )
        vid_path = (
            output_dir
            / "videos"
            / f"chunk-{chunk_id:03d}"
            / VIDEO_KEY
            / f"episode_{ep_idx:06d}.mp4"
        )

        if not pq_path.is_file():
            errors.append(f"Missing Parquet file: {pq_path}")
            continue
        if not vid_path.is_file():
            errors.append(f"Missing MP4 video file: {vid_path}")
            continue

        table = pq.read_table(pq_path)
        states = np.asarray(table["observation.state"].to_pylist(), dtype=np.float32)
        actions = np.asarray(table["action"].to_pylist(), dtype=np.float32)
        n_rows = int(states.shape[0])
        total_parquet_frames += n_rows

        if states.shape != (n_rows, cfg.arm.num_joints) or actions.shape != (
            n_rows,
            cfg.arm.num_joints,
        ):
            errors.append(
                f"Episode {ep_idx}: invalid tensor shapes state={states.shape}, action={actions.shape}"
            )
            continue

        if not (np.all(np.isfinite(states)) and np.all(np.isfinite(actions))):
            errors.append(f"Episode {ep_idx}: contains NaN or Inf values")

        if np.any(states < joint_min) or np.any(states > joint_max):
            errors.append(
                f"Episode {ep_idx}: observation.state out of bounds [{joint_min}, {joint_max}]"
            )
        if np.any(actions < joint_min) or np.any(actions > joint_max):
            errors.append(
                f"Episode {ep_idx}: action out of bounds [{joint_min}, {joint_max}]"
            )

        cap = cv2.VideoCapture(str(vid_path))
        try:
            if not cap.isOpened():
                errors.append(f"Episode {ep_idx}: failed to open video {vid_path}")
                continue
            vid_fps = float(cap.get(cv2.CAP_PROP_FPS))
            vid_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            vid_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            actual_frames = 0
            while True:
                ok, _ = cap.read()
                if not ok:
                    break
                actual_frames += 1
        finally:
            cap.release()

        if actual_frames != n_rows:
            errors.append(
                f"Episode {ep_idx}: MP4 frame count ({actual_frames}) != Parquet rows ({n_rows})"
            )
        if (vid_h, vid_w) != (cfg.camera.height, cfg.camera.width):
            errors.append(
                f"Episode {ep_idx}: MP4 resolution ({vid_w}x{vid_h}) != "
                f"({cfg.camera.width}x{cfg.camera.height})"
            )
        if target_fps > 0 and abs(vid_fps - target_fps) / target_fps > 0.10:
            errors.append(
                f"Episode {ep_idx}: MP4 FPS drift > 10% (video={vid_fps:.2f}, target={target_fps:.2f})"
            )

    if total_parquet_frames != int(info.get("total_frames", -1)):
        errors.append(
            f"Total Parquet frames ({total_parquet_frames}) != info.json total_frames ({info.get('total_frames')})"
        )

    if errors:
        print(f"\n[AUDIT FAILED] {len(errors)} error(s) detected:")
        for err in errors:
            print(f"  - {err}")
        return 1

    sanity_png = meta_dir / "verify_sanity_grid.png"
    _render_verify_sanity_grid(
        output_dir=output_dir,
        total_episodes=total_episodes,
        joint_names=list(cfg.arm.joint_names),
        out_png=sanity_png,
    )

    print(
        f"[AUDIT PASSED] Verified {total_episodes} episodes ({total_parquet_frames} frames), "
        f"zero split leakage, train-only stats, exact MP4/Parquet parity.\n"
        f"Sanity grid rendered -> {sanity_png}"
    )
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for dataset conversion and audit."""
    parser = argparse.ArgumentParser(
        description="Step 3: Convert dataset_raw takes into leakage-free LeRobot v2.1 format."
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to robot_config.json",
    )
    parser.add_argument(
        "--raw-dir",
        type=str,
        default=None,
        help="Override input raw takes directory (default: config dataset_raw_dir)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Override output LeRobot dataset directory (default: config lerobot_dataset_dir)",
    )
    parser.add_argument(
        "--fps",
        type=int,
        default=None,
        help="Override target FPS (default: config arm.fps)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic seed for stratified episode split (default: 42)",
    )
    parser.add_argument(
        "--idle-eps",
        type=float,
        default=0.5,
        help="Degree threshold for trimming stationary start/end dead-zones (default: 0.5)",
    )
    parser.add_argument(
        "--max-idle-run",
        type=int,
        default=0,
        help="Max consecutive stationary frames allowed inside an episode (0 disables internal trimming, default: 0)",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Explicitly delete existing output dataset directory and rebuild from scratch",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Run mandatory dataset audit and render verify_sanity_grid.png after conversion",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Skip conversion and run mandatory dataset audit on existing output directory",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Run incremental dataset conversion and/or mandatory --verify audit gate."""
    args = parse_args(argv)

    overrides: dict[str, Any] = {}
    if args.raw_dir is not None:
        overrides["dataset_raw_dir"] = args.raw_dir
    if args.output_dir is not None:
        overrides["lerobot_dataset_dir"] = args.output_dir
    if args.fps is not None:
        overrides["fps"] = args.fps

    cfg_path = (
        Path(args.config).expanduser() if args.config else resolve_default_config_path()
    )
    cfg = load_config(
        path=cfg_path if cfg_path.is_file() else None, overrides=overrides
    )

    raw_dir = Path(cfg.control.dataset_raw_dir).expanduser()
    output_dir = Path(cfg.control.lerobot_dataset_dir).expanduser()

    if not args.verify_only:
        if args.max_idle_run < 0:
            print("[ERROR] --max-idle-run must be >= 0")
            return 1
        rc = convert_dataset(
            raw_dir=raw_dir,
            output_dir=output_dir,
            cfg=cfg,
            fps=cfg.arm.fps,
            seed=args.seed,
            idle_eps=args.idle_eps,
            overwrite=args.overwrite,
            max_idle_run=args.max_idle_run,
        )
        if rc != 0:
            return rc

    if args.verify or args.verify_only:
        return verify_dataset(output_dir=output_dir, cfg=cfg)

    return 0


if __name__ == "__main__":
    sys.exit(main())
