# File: scripts/step5_test_policy.py
"""ONNX Promotion Gate: verifies self-contained artifact, metadata, safety, zero-alloc & CPU p95."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
import tracemalloc

import numpy as np
import onnx

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_PKG_ROOT = REPO_ROOT / "src" / "vla_arm_nodes"
if str(SRC_PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_PKG_ROOT))

from vla_arm_nodes.arm_controller import ArmController  # noqa: E402
from vla_arm_nodes.config_schema import RobotConfig, load_config  # noqa: E402
from vla_arm_nodes.policy_runner import (  # noqa: E402
    ACTPolicyRunner,
    InferenceResult,
    REQUIRED_METADATA_KEYS,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments matching Makefile and manual promotion gate runs."""
    parser = argparse.ArgumentParser(
        description="Validate exported ACT ONNX model metadata, safety bounds, zero-alloc & CPU latency."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Path to robot_config.json (default: auto-resolved SSOT path)",
    )
    parser.add_argument(
        "--model-path",
        "--model",
        dest="model_path",
        type=Path,
        default=None,
        help="Path to self-contained .onnx file (default: control.model_path from config)",
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=None,
        help="Optional path to lerobot_dataset/ for validation sample rollout check",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        help="Execution provider target for runner/benchmark (default: cpu)",
    )
    parser.add_argument(
        "--runs",
        type=int,
        default=100,
        help="Number of timed inference benchmark iterations (default: 100)",
    )
    parser.add_argument(
        "--warmup",
        type=int,
        default=10,
        help="Number of warm-up iterations prior to timed benchmark (default: 10)",
    )
    parser.add_argument(
        "--max-p95-ms",
        type=float,
        default=100.0,
        help="Maximum allowed p95 latency in milliseconds (default: 100.0)",
    )
    return parser.parse_args(argv)


def _compute_subset_stats(
    dataset_dir: Path, episode_indices: list[int]
) -> dict[str, list[float]]:
    """Compute exact normalization stats over specific episodes for --overfit-n verification."""
    import pyarrow.parquet as pq  # type: ignore[import-untyped]  # noqa: PLC0415

    data_dir = dataset_dir / "data"
    state_list: list[np.ndarray] = []
    action_list: list[np.ndarray] = []

    for ep_idx in episode_indices:
        pq_matches = sorted(data_dir.rglob(f"episode_{int(ep_idx):06d}.parquet"))
        if not pq_matches:
            raise FileNotFoundError(
                f"Overfit episode {ep_idx} parquet not found under {data_dir}"
            )
        table = pq.read_table(pq_matches[0], columns=["observation.state", "action"])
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
        "state_mean": [round(float(x), 6) for x in s_mean],
        "state_std": [round(float(x), 6) for x in s_std],
        "action_mean": [round(float(x), 6) for x in a_mean],
        "action_std": [round(float(x), 6) for x in a_std],
    }


def _gate1_check_onnx_and_metadata(
    model_path: Path, cfg: RobotConfig, dataset_dir: Path
) -> dict[str, str]:
    """Gate 1: Self-contained .onnx check, onnx.checker, and metadata verification."""
    print(f"[Gate 1] Inspecting ONNX artifact: {model_path}")
    if not model_path.is_file():
        raise FileNotFoundError(
            f"ONNX model not found at {model_path}. Run `make train` or `make overfit` first."
        )
    if model_path.stat().st_size <= 0:
        raise ValueError(f"ONNX model file is empty: {model_path}")

    sidecar_path = Path(f"{model_path}.data")
    if sidecar_path.exists():
        raise RuntimeError(
            f"External data sidecar detected ({sidecar_path}); model must be exported with save_as_external_data=False."
        )

    model_proto = onnx.load(str(model_path), load_external_data=False)
    onnx.checker.check_model(model_proto)

    for init in model_proto.graph.initializer:
        if init.data_location == onnx.TensorProto.EXTERNAL:
            raise RuntimeError(
                f"Initializer '{init.name}' uses EXTERNAL data storage; self-contained .onnx required."
            )

    meta = {prop.key: prop.value for prop in model_proto.metadata_props}
    missing = [k for k in REQUIRED_METADATA_KEYS if k not in meta]
    if missing:
        raise ValueError(f"ONNX metadata_props missing required keys: {missing}")

    if int(meta["img_width"]) != cfg.camera.width:
        raise ValueError(
            f"Metadata img_width={meta['img_width']} != config camera.width={cfg.camera.width}"
        )
    if int(meta["img_height"]) != cfg.camera.height:
        raise ValueError(
            f"Metadata img_height={meta['img_height']} != config camera.height={cfg.camera.height}"
        )
    if str(meta["color_order"]).strip().upper() != "RGB":
        raise ValueError(f"Metadata color_order={meta['color_order']!r} != 'RGB'")
    if int(meta["num_joints"]) != cfg.arm.num_joints:
        raise ValueError(
            f"Metadata num_joints={meta['num_joints']} != config arm.num_joints={cfg.arm.num_joints}"
        )
    if int(meta["n_obs_steps"]) != cfg.control.n_obs_steps:
        raise ValueError(
            f"Metadata n_obs_steps={meta['n_obs_steps']} != config control.n_obs_steps={cfg.control.n_obs_steps}"
        )
    if int(meta["chunk_size"]) != cfg.control.chunk_size:
        raise ValueError(
            f"Metadata chunk_size={meta['chunk_size']} != config control.chunk_size={cfg.control.chunk_size}"
        )

    for stat_key in ("state_mean", "state_std", "action_mean", "action_std"):
        vec = np.asarray(json.loads(meta[stat_key]), dtype=np.float64)
        if vec.shape != (cfg.arm.num_joints,) or not np.all(np.isfinite(vec)):
            raise ValueError(f"Invalid normalization vector in metadata '{stat_key}'")

    manifest_path = dataset_dir / "meta" / "manifest.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        disk_fp = str(manifest.get("dataset_fingerprint", "unknown"))
        meta_fp = str(meta.get("dataset_fingerprint", "unknown"))
        if disk_fp != "unknown" and meta_fp != "unknown" and disk_fp != meta_fp:
            raise ValueError(
                f"Dataset fingerprint mismatch: ONNX '{meta_fp}' != {manifest_path} '{disk_fp}'"
            )

    train_mode = str(meta.get("train_mode", "full")).strip().lower()
    stats_source = str(meta.get("stats_source", "train_only")).strip().lower()
    overfit_eps = [int(e) for e in json.loads(meta.get("overfit_episodes", "[]"))]

    if train_mode == "overfit" and stats_source == "overfit_subset" and overfit_eps:
        if (dataset_dir / "data").is_dir():
            ref_stats = _compute_subset_stats(dataset_dir, overfit_eps)
            for stat_key in ("state_mean", "state_std", "action_mean", "action_std"):
                ref_vec = np.asarray(ref_stats[stat_key], dtype=np.float64)
                meta_vec = np.asarray(json.loads(meta[stat_key]), dtype=np.float64)
                if not np.allclose(ref_vec, meta_vec, atol=1e-5):
                    raise ValueError(
                        f"Overfit stats skew detected: ONNX metadata '{stat_key}' != episodes {overfit_eps}"
                    )
        print(
            f"  [INFO] Overfit-N artifact detected (episodes={overfit_eps}); "
            f"verified normalization stats against overfit subset."
        )
    else:
        stats_json_path = dataset_dir / "meta" / "stats.json"
        if stats_json_path.is_file():
            disk_stats = json.loads(stats_json_path.read_text(encoding="utf-8"))
            for stat_key in ("state_mean", "state_std", "action_mean", "action_std"):
                if stat_key in disk_stats:
                    disk_vec = np.asarray(disk_stats[stat_key], dtype=np.float64)
                    meta_vec = np.asarray(json.loads(meta[stat_key]), dtype=np.float64)
                    if not np.allclose(disk_vec, meta_vec, atol=1e-5):
                        raise ValueError(
                            f"Train-serve skew detected: ONNX metadata '{stat_key}' != {stats_json_path}"
                        )

    print(
        f"  [PASS] Self-contained ONNX ({model_path.stat().st_size / (1024 * 1024):.2f} MB), "
        f"metadata verified (mode={train_mode}, backbone={meta['backbone']}, "
        f"fingerprint={meta['dataset_fingerprint'][:12]}...)"
    )
    return meta


def _collect_validation_samples(
    dataset_dir: Path, cfg: RobotConfig, max_samples: int = 8
) -> list[tuple[np.ndarray, np.ndarray, str]]:
    """Collect real validation samples if lerobot_dataset exists, plus synthetic edge frames."""
    h, w = cfg.camera.height, cfg.camera.width
    num_joints = cfg.arm.num_joints
    home_state = np.asarray(cfg.arm.home_pose, dtype=np.float32)

    samples: list[tuple[np.ndarray, np.ndarray, str]] = []

    splits_path = dataset_dir / "meta" / "splits.json"
    data_dir = dataset_dir / "data"
    videos_dir = dataset_dir / "videos"

    if splits_path.is_file() and data_dir.is_dir():
        try:
            import pyarrow.parquet as pq  # type: ignore[import-untyped]  # noqa: PLC0415

            splits = json.loads(splits_path.read_text(encoding="utf-8"))
            val_eps = splits.get("val", []) or splits.get("train", [])
            for ep_idx in val_eps:
                if len(samples) >= max_samples:
                    break
                pq_matches = sorted(
                    data_dir.rglob(f"episode_{int(ep_idx):06d}.parquet")
                )
                if not pq_matches:
                    continue
                table = pq.read_table(pq_matches[0], columns=["observation.state"])
                state_rows = table["observation.state"].to_pylist()
                if not state_rows:
                    continue
                state_vec = np.asarray(state_rows[0], dtype=np.float32).reshape(
                    num_joints
                )

                frame_bgr: np.ndarray | None = None
                mp4_matches = sorted(videos_dir.rglob(f"episode_{int(ep_idx):06d}.mp4"))
                if mp4_matches:
                    try:
                        import cv2  # noqa: PLC0415

                        cap = cv2.VideoCapture(str(mp4_matches[0]))
                        ok, raw = cap.read()
                        cap.release()
                        if ok and raw is not None:
                            frame_bgr = cv2.resize(
                                raw, (w, h), interpolation=cv2.INTER_AREA
                            )
                    except Exception:
                        frame_bgr = None

                if frame_bgr is None:
                    rng = np.random.default_rng(seed=100 + int(ep_idx))
                    frame_bgr = rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8)

                samples.append((frame_bgr, state_vec, f"val_episode_{int(ep_idx):06d}"))
        except Exception as exc:
            print(
                f"  [WARN] Could not load validation parquet/mp4 samples ({exc}); continuing with synthetic checks."
            )

    rng = np.random.default_rng(seed=42)
    samples.append((np.zeros((h, w, 3), dtype=np.uint8), home_state, "synthetic_black"))
    samples.append(
        (np.full((h, w, 3), 255, dtype=np.uint8), home_state, "synthetic_white")
    )
    samples.append(
        (
            rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8),
            home_state,
            "synthetic_uniform_noise",
        )
    )
    return samples


def _gate2_check_safety_rollout(
    runner: ACTPolicyRunner, cfg: RobotConfig, dataset_dir: Path
) -> None:
    """Gate 2: Verify finite predictions and ArmController workspace/velocity safety bounds."""
    print(
        "[Gate 2] Verifying finite inference outputs & ArmController safety envelope..."
    )
    samples = _collect_validation_samples(dataset_dir=dataset_dir, cfg=cfg)
    joint_min = np.asarray(cfg.arm.joint_min, dtype=np.int32)
    joint_max = np.asarray(cfg.arm.joint_max, dtype=np.int32)
    controller = ArmController(cfg.arm)

    for frame_bgr, state_vec, label in samples:
        runner.reset()
        controller.reset()
        res = runner.predict(frame_bgr, state_vec, obs_timestamp=1.0)
        if not res.valid or not np.all(np.isfinite(res.action_chunk)):
            raise RuntimeError(f"Non-finite output detected on sample '{label}'")
        if res.action_chunk.shape != (cfg.control.chunk_size, cfg.arm.num_joints):
            raise RuntimeError(
                f"Unexpected chunk shape {res.action_chunk.shape} on sample '{label}'"
            )
        for step_idx in range(res.action_chunk.shape[0]):
            cmd = controller.step_to_target(res.action_chunk[step_idx])
            if np.any(cmd < joint_min) or np.any(cmd > joint_max):
                raise RuntimeError(
                    f"Safety envelope violation on '{label}' step {step_idx}: "
                    f"cmd={cmd.tolist()} outside [{joint_min.tolist()}, {joint_max.tolist()}]"
                )

    print(
        f"  [PASS] Verified {len(samples)} validation/synthetic rollouts x {cfg.control.chunk_size} steps "
        f"(100% finite, within joint_min/joint_max)."
    )


def _gate3_check_delay_and_zero_alloc(
    runner: ACTPolicyRunner, cfg: RobotConfig
) -> None:
    """Gate 3: Verify delay compensation cursor math and zero-allocation predict() hot path."""
    print("[Gate 3] Auditing delay compensation cursor & zero-allocation hot path...")
    dummy_chunk = np.zeros(
        (cfg.control.chunk_size, cfg.arm.num_joints), dtype=np.float32
    )
    res = InferenceResult(
        action_chunk=dummy_chunk,
        obs_timestamp=10.0,
        latency_ms=18.5,
        valid=True,
    )
    period_s = 1.0 / float(cfg.arm.fps)
    assert res.select_action_index(9.99, period_s) == 0
    assert res.select_action_index(10.00, period_s) == 0
    assert res.select_action_index(10.022, period_s) == 0
    assert res.select_action_index(10.045, period_s) == 1
    assert res.select_action_index(10.085, period_s) == 2
    assert res.select_action_index(12.00, period_s) == cfg.control.chunk_size - 1

    rng = np.random.default_rng(seed=7)
    frame = rng.integers(
        0, 256, size=(cfg.camera.height, cfg.camera.width, 3), dtype=np.uint8
    )
    state = np.asarray(cfg.arm.home_pose, dtype=np.float32)

    runner.reset()
    # Prime initial observation slot before measuring steady-state hot-path allocations
    _ = runner.predict(frame, state, obs_timestamp=1.0)

    tracemalloc.start()
    max_peak_bytes = 0
    for step in range(20):
        tracemalloc.reset_peak()
        res_tmp = runner.predict(frame, state, obs_timestamp=1.0 + step * period_s)
        _, peak_bytes = tracemalloc.get_traced_memory()
        del res_tmp
        if peak_bytes > max_peak_bytes:
            max_peak_bytes = peak_bytes
    tracemalloc.stop()

    # Single raw frame buffer is 352*288*4 = 405,504 bytes; zero-alloc hot path must stay < 4,096 bytes
    if max_peak_bytes > 4096:
        raise RuntimeError(
            f"Dynamic heap allocation detected on predict() hot path: peak={max_peak_bytes} bytes > 4096 bytes"
        )

    print(
        f"  [PASS] Delay compensation verified; steady-state hot-path peak allocation = {max_peak_bytes} bytes."
    )


def _gate4_benchmark_cpu_latency(
    model_path: Path,
    cfg: RobotConfig,
    device: str,
    warmup_runs: int,
    timed_runs: int,
    max_p95_ms: float,
) -> dict[str, float]:
    """Gate 4: Benchmark ONNX Runtime latency over 100 runs and enforce p95 <= 100.0 ms."""
    print(
        f"[Gate 4] Benchmarking {timed_runs} runs (warmup={warmup_runs}, device={device}, "
        f"threads={cfg.control.intra_op_num_threads})..."
    )
    bench_runner = ACTPolicyRunner(
        model_path=model_path,
        img_size=(cfg.camera.width, cfg.camera.height),
        num_joints=cfg.arm.num_joints,
        n_obs_steps=cfg.control.n_obs_steps,
        device=device,
        intra_op_num_threads=cfg.control.intra_op_num_threads,
        strict_stats=True,
    )
    rng = np.random.default_rng(seed=99)
    frame = rng.integers(
        0, 256, size=(cfg.camera.height, cfg.camera.width, 3), dtype=np.uint8
    )
    state = np.asarray(cfg.arm.home_pose, dtype=np.float32)

    for i in range(max(0, warmup_runs)):
        bench_runner.predict(frame, state, obs_timestamp=float(i) * 0.04)

    latencies_ms = np.empty((timed_runs,), dtype=np.float64)
    for i in range(timed_runs):
        t0 = time.perf_counter()
        res = bench_runner.predict(frame, state, obs_timestamp=float(i) * 0.04)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if not res.valid:
            raise RuntimeError(f"Invalid prediction during benchmark run {i}")
        latencies_ms[i] = elapsed_ms

    metrics = {
        "mean": float(np.mean(latencies_ms)),
        "p50": float(np.percentile(latencies_ms, 50)),
        "p95": float(np.percentile(latencies_ms, 95)),
        "p99": float(np.percentile(latencies_ms, 99)),
        "max": float(np.max(latencies_ms)),
    }
    print(
        f"  Providers : {bench_runner.active_providers}\n"
        f"  Latency   : mean={metrics['mean']:.2f} ms | p50={metrics['p50']:.2f} ms | "
        f"p95={metrics['p95']:.2f} ms | p99={metrics['p99']:.2f} ms | max={metrics['max']:.2f} ms"
    )

    if metrics["p95"] > max_p95_ms:
        raise RuntimeError(
            f"Promotion Gate FAILED: p95_latency_ms={metrics['p95']:.2f} ms exceeds threshold {max_p95_ms:.2f} ms"
        )

    print(
        f"  [PASS] p95_latency_ms={metrics['p95']:.2f} ms <= {max_p95_ms:.2f} ms (25 Hz budget with > 5 n_action_steps)."
    )
    return metrics


def main(argv: list[str] | None = None) -> int:
    """Execute all 4 ONNX deployment promotion gates and return exit code 0 or 1."""
    args = parse_args(argv)
    if args.runs <= 0:
        print("[ERROR] --runs must be >= 1", file=sys.stderr)
        return 1

    try:
        cfg = load_config(path=args.config)
        model_path = (
            args.model_path.expanduser()
            if args.model_path is not None
            else Path(cfg.control.model_path).expanduser()
        )
        dataset_dir = (
            args.dataset_dir.expanduser()
            if args.dataset_dir is not None
            else Path(cfg.control.lerobot_dataset_dir).expanduser()
        )

        _gate1_check_onnx_and_metadata(
            model_path=model_path, cfg=cfg, dataset_dir=dataset_dir
        )

        runner = ACTPolicyRunner(
            model_path=model_path,
            img_size=(cfg.camera.width, cfg.camera.height),
            num_joints=cfg.arm.num_joints,
            n_obs_steps=cfg.control.n_obs_steps,
            device=args.device,
            intra_op_num_threads=cfg.control.intra_op_num_threads,
            strict_stats=True,
        )

        _gate2_check_safety_rollout(runner=runner, cfg=cfg, dataset_dir=dataset_dir)
        _gate3_check_delay_and_zero_alloc(runner=runner, cfg=cfg)
        _gate4_benchmark_cpu_latency(
            model_path=model_path,
            cfg=cfg,
            device=args.device,
            warmup_runs=args.warmup,
            timed_runs=args.runs,
            max_p95_ms=args.max_p95_ms,
        )
    except Exception as exc:
        print(f"[PROMOTION GATE FAILED] {exc}", file=sys.stderr)
        return 1

    print(
        "[ALL PROMOTION GATES PASSED] Model is cleared for 25 Hz autonomous deployment."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
