# File: src/vla_arm_nodes/test/test_tier4_fault_injection.py
"""Tier 4: Dataset idempotency, 1-batch training smoke, backpressure & clock-injected faults."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import threading
import time
from typing import Any, Optional, Sequence

import cv2
import numpy as np
import pyarrow.parquet as pq
import pytest

from scripts import step3_convert_lerobot
from vla_arm_nodes.config_schema import RobotConfig, load_config
from vla_arm_nodes.policy_runner import InferenceResult

REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent
REPO_CONFIG_PATH = REPO_ROOT / "src" / "vla_arm_nodes" / "config" / "robot_config.json"


class FakeClock:
    """Deterministic controllable monotonic clock for zero-sleep watchdog testing."""

    def __init__(self, start_s: float = 100.0) -> None:
        self.now: float = float(start_s)

    def __call__(self) -> float:
        return self.now

    def advance(self, delta_s: float) -> float:
        self.now += float(delta_s)
        return self.now


class DummyCamera:
    """Offline CameraPort test double."""

    def __init__(self, fail_reads: int = 0) -> None:
        self.opened: bool = False
        self.released: int = 0
        self._fail_reads: int = fail_reads
        self._reads: int = 0

    def open(self) -> bool:
        self.opened = True
        return True

    def read(self) -> tuple[bool, Optional[np.ndarray], float]:
        self._reads += 1
        if self._reads <= self._fail_reads:
            return False, None, time.perf_counter()
        frame = np.full((288, 352, 3), 64, dtype=np.uint8)
        return True, frame, time.perf_counter()

    def release(self) -> None:
        self.opened = False
        self.released += 1


class DummyRunner:
    """Offline ACTPolicyRunner test double supporting custom/fault predictions."""

    def __init__(
        self,
        chunk: Optional[np.ndarray] = None,
        valid: bool = True,
        on_predict: Optional[threading.Event] = None,
    ) -> None:
        self._chunk = (
            chunk
            if chunk is not None
            else np.tile(np.array([[90.0, 90.0, 90.0, 0.0]], dtype=np.float32), (15, 1))
        )
        self._valid = valid
        self._on_predict = on_predict
        self.reset_calls: int = 0
        self.predict_calls: int = 0

    def reset(self) -> None:
        self.reset_calls += 1

    def predict(
        self,
        _raw_bgr: np.ndarray,
        _joint_state: np.ndarray,
        obs_timestamp: float = 0.0,
    ) -> InferenceResult:
        self.predict_calls += 1
        res = InferenceResult(
            action_chunk=self._chunk,
            obs_timestamp=obs_timestamp,
            latency_ms=4.0,
            valid=self._valid,
        )
        if self._on_predict is not None:
            self._on_predict.set()
        return res


class FakeTeleop:
    """Offline TeleopPort test double delivering queued keypresses cleanly."""

    def __init__(self) -> None:
        self._pending: list[str] = []
        self.closed: bool = False

    def push(self, keys: str) -> None:
        self._pending.append(keys)

    def poll_keys(self) -> str:
        if not self._pending:
            return ""
        return self._pending.pop(0)

    def pause(self) -> None:
        pass

    def resume(self) -> None:
        pass

    def prompt_line(self, _prompt: str) -> str:
        return ""

    def close(self) -> None:
        self.closed = True


def _write_synthetic_take(
    take_dir: Path,
    cfg: RobotConfig,
    mode: str,
    base_offset: int,
    num_active_frames: int = 24,
    lead_idle: int = 2,
    tail_idle: int = 2,
) -> None:
    """Write one synthetic raw take directory (images/, meta.csv, mode.txt)."""
    images_dir = take_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    (take_dir / "mode.txt").write_text(f"{mode}\n", encoding="utf-8")

    total = lead_idle + num_active_frames + tail_idle
    frame_img = np.full(
        (cfg.camera.height, cfg.camera.width, 3),
        (base_offset * 17) % 250,
        dtype=np.uint8,
    )
    with (take_dir / "meta.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "frame_index",
                "timestamp_s",
                "frame_timestamp_s",
                "skew_ms",
                "state_0",
                "state_1",
                "state_2",
                "state_3",
                "action_0",
                "action_1",
                "action_2",
                "action_3",
            ]
        )
        for idx in range(total):
            cv2.imwrite(str(images_dir / f"frame_{idx:06d}.jpg"), frame_img)
            step = max(0, min(num_active_frames - 1, idx - lead_idle))
            s0 = min(
                cfg.arm.joint_max[0], max(cfg.arm.joint_min[0], base_offset + step)
            )
            s1 = min(cfg.arm.joint_max[1], max(cfg.arm.joint_min[1], 30 + step))
            s2 = min(cfg.arm.joint_max[2], max(cfg.arm.joint_min[2], 30 + step))
            s3 = min(cfg.arm.joint_max[3], max(cfg.arm.joint_min[3], step))
            a0 = min(cfg.arm.joint_max[0], s0 + (1 if idx < total - tail_idle else 0))
            a1 = min(cfg.arm.joint_max[1], s1 + (1 if idx < total - tail_idle else 0))
            a2 = min(cfg.arm.joint_max[2], s2 + (1 if idx < total - tail_idle else 0))
            a3 = min(cfg.arm.joint_max[3], s3 + (1 if idx < total - tail_idle else 0))
            writer.writerow(
                [
                    idx,
                    f"{idx * 0.04:.6f}",
                    f"{idx * 0.04:.6f}",
                    "1.500",
                    s0,
                    s1,
                    s2,
                    s3,
                    a0,
                    a1,
                    a2,
                    a3,
                ]
            )


@pytest.fixture(scope="module")
def ros_runtime() -> Any:
    """Initialize rclpy once per module when ROS 2 is available; skip cleanly otherwise."""
    rclpy = pytest.importorskip("rclpy")
    initialized_here = False
    if not rclpy.ok():
        rclpy.init(args=None)
        initialized_here = True
    yield rclpy
    if initialized_here and rclpy.ok():
        rclpy.try_shutdown()


def test_step3_convert_idempotency_anti_leakage_and_verify(tmp_path: Path) -> None:
    """Running step3_convert_lerobot twice is idempotent with strictly train-only stats."""
    import random  # noqa: PLC0415

    cfg = load_config(path=REPO_CONFIG_PATH)
    raw_dir = tmp_path / "dataset_raw"
    out_dir = tmp_path / "lerobot_dataset"

    active_frames = max(22, cfg.control.chunk_size + cfg.control.n_obs_steps + 8)

    categories = ["standard", "standard", "recover", "recover", "dagger", "dagger"]
    take_names = [
        "take_000",
        "take_001",
        "take_000",
        "take_001",
        "take_000",
        "take_001",
    ]
    offsets = [10, 35, 60, 85, 110, 140]
    modes = ["pick_place", "stack", "pick_place", "stack", "pick_place", "stack"]
    for category, take_name, offset, mode in zip(
        categories, take_names, offsets, modes, strict=True
    ):
        _write_synthetic_take(
            raw_dir / category / take_name,
            cfg=cfg,
            mode=mode,
            base_offset=offset,
            num_active_frames=active_frames,
        )
    _write_synthetic_take(
        raw_dir / "standard" / "take_002",
        cfg=cfg,
        mode="pick_place",
        base_offset=20,
        num_active_frames=5,
        lead_idle=0,
        tail_idle=0,
    )

    rc1 = step3_convert_lerobot.convert_dataset(
        raw_dir=raw_dir,
        output_dir=out_dir,
        cfg=cfg,
        fps=cfg.arm.fps,
        seed=42,
        idle_eps=0.5,
        overwrite=False,
    )
    assert rc1 == 0
    info_first = json.loads(
        (out_dir / "meta" / "info.json").read_text(encoding="utf-8")
    )
    assert info_first["total_episodes"] == 6
    assert info_first["chunk_size"] == cfg.control.chunk_size
    assert info_first["n_obs_steps"] == cfg.control.n_obs_steps

    expected_order = sorted(
        [f"{cat}/{name}" for cat, name in zip(categories, take_names, strict=True)]
        + ["standard/take_002"]
    )
    random.Random(42).shuffle(expected_order)
    expected_valid_order = [k for k in expected_order if k != "standard/take_002"]

    episodes_first = [
        json.loads(line)
        for line in (out_dir / "meta" / "episodes.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    assert [ep["source_take"] for ep in episodes_first] == expected_valid_order
    assert [ep["source_take"] for ep in episodes_first] != sorted(expected_valid_order)

    processed_takes = json.loads(
        (out_dir / "meta" / "processed_takes.json").read_text(encoding="utf-8")
    )
    assert set(processed_takes["processed"].keys()) == set(expected_valid_order)
    assert "standard/take_002" in processed_takes["skipped"]

    rc2 = step3_convert_lerobot.convert_dataset(
        raw_dir=raw_dir,
        output_dir=out_dir,
        cfg=cfg,
        fps=cfg.arm.fps,
        seed=42,
        idle_eps=0.5,
        overwrite=False,
    )
    assert rc2 == 0
    info_second = json.loads(
        (out_dir / "meta" / "info.json").read_text(encoding="utf-8")
    )
    assert info_second["total_episodes"] == info_first["total_episodes"]
    assert info_second["total_frames"] == info_first["total_frames"]

    assert step3_convert_lerobot.verify_dataset(output_dir=out_dir, cfg=cfg) == 0
    assert (out_dir / "meta" / "verify_sanity_grid.png").is_file()

    splits = json.loads((out_dir / "meta" / "splits.json").read_text(encoding="utf-8"))
    stats = json.loads((out_dir / "meta" / "stats.json").read_text(encoding="utf-8"))
    train_eps = set(splits["train"])
    val_eps = set(splits["val"])
    test_eps = set(splits["test"])
    assert len(train_eps) >= 1 and len(val_eps) >= 1
    assert train_eps.isdisjoint(val_eps)
    assert train_eps.isdisjoint(test_eps)
    assert val_eps.isdisjoint(test_eps)
    assert stats["computed_on"] == "train_only"

    # Shared State-Action Normalization contract: one mean/std pair pooled over BOTH
    # observation.state and action of TRAIN episodes only (same physical joint angles).
    train_states: list[np.ndarray] = []
    train_actions: list[np.ndarray] = []
    all_pooled: list[np.ndarray] = []
    for ep_idx in range(info_second["total_episodes"]):
        pq_path = out_dir / "data" / "chunk-000" / f"episode_{ep_idx:06d}.parquet"
        table = pq.read_table(pq_path, columns=["observation.state", "action"])
        state_arr = np.asarray(table["observation.state"].to_pylist(), dtype=np.float64)
        action_arr = np.asarray(table["action"].to_pylist(), dtype=np.float64)
        all_pooled.append(np.concatenate([state_arr, action_arr], axis=0))
        if ep_idx in train_eps:
            train_states.append(state_arr)
            train_actions.append(action_arr)

    pooled_train = np.concatenate(
        [np.concatenate(train_states, axis=0), np.concatenate(train_actions, axis=0)],
        axis=0,
    )
    expected_train_mean = np.mean(pooled_train, axis=0)
    expected_train_std = np.maximum(np.std(pooled_train, axis=0), 1e-6)
    all_mean = np.mean(np.concatenate(all_pooled, axis=0), axis=0)

    assert stats["stats_mode"] == "shared_state_action"
    assert np.allclose(stats["state_mean"], expected_train_mean, atol=1e-5)
    assert np.allclose(stats["state_std"], expected_train_std, atol=1e-5)
    # state/action must share the exact same parameters (z(state) == z(action) at rest).
    assert stats["state_mean"] == stats["action_mean"]
    assert stats["state_std"] == stats["action_std"]
    assert stats["observation.state"]["mean"] == stats["action"]["mean"]
    assert stats["observation.state"]["std"] == stats["action"]["std"]
    assert stats["observation.state"]["min"] == stats["action"]["min"]
    assert stats["observation.state"]["max"] == stats["action"]["max"]
    # Train-only: pooling over ALL episodes must differ measurably (no val/test leakage).
    assert not np.allclose(expected_train_mean[0], all_mean[0], atol=1e-2)

    large_splits = step3_convert_lerobot.compute_stratified_episode_splits(
        ["pick_place"] * 6 + ["stack"] * 6,
        seed=42,
    )
    assert len(large_splits["train"]) >= 8
    assert len(large_splits["val"]) >= 1
    assert len(large_splits["test"]) >= 1
    assert set(large_splits["train"]).isdisjoint(set(large_splits["val"]))
    assert set(large_splits["train"]).isdisjoint(set(large_splits["test"]))
    assert set(large_splits["val"]).isdisjoint(set(large_splits["test"]))


def test_step4_train_act_single_batch_forward_backward_smoke() -> None:
    """1-batch synthetic forward + loss + backward + AdamW + EMA smoke test (100% offline)."""
    torch = pytest.importorskip("torch")
    from scripts.step4_train_act import (  # noqa: PLC0415
        ACTPolicy,
        ModelEMA,
        RobotArmAugmenter,
        build_optimizer,
        compute_act_loss,
        seed_everything,
    )

    seed_everything(42)

    aug = RobotArmAugmenter(img_height=288, img_width=352)
    synth_rgb = np.full((1, 288, 352, 3), 120, dtype=np.uint8)
    aug_out = aug.apply(synth_rgb, rng=np.random.default_rng(7))
    assert aug_out.shape == (1, 288, 352, 3)
    assert aug_out.dtype == np.uint8

    model = ACTPolicy(
        num_joints=4,
        n_obs_steps=1,
        chunk_size=15,
        img_height=288,
        img_width=352,
        d_model=64,
        nhead=4,
        num_encoder_layers=1,
        num_decoder_layers=1,
        dim_feedforward=128,
        latent_dim=8,
        dropout=0.0,
        pretrained_backbone=False,
    )
    model.train()
    optimizer = build_optimizer(model, lr=3e-4, weight_decay=1e-4)
    ema = ModelEMA(model, decay=0.99)

    imgs = torch.randn(2, 1, 3, 288, 352, dtype=torch.float32)
    state = torch.randn(2, 1, 4, dtype=torch.float32)
    target = torch.randn(2, 15, 4, dtype=torch.float32)

    optimizer.zero_grad(set_to_none=True)
    pred, mu, logvar = model(imgs, state, actions=target)
    assert pred.shape == (2, 15, 4)
    assert mu.shape == (2, 8)
    assert logvar.shape == (2, 8)

    total_loss, l1_loss, vel_loss, kl_div = compute_act_loss(
        pred=pred,
        target=target,
        mu=mu,
        logvar=logvar,
        kl_beta=1.0,
    )
    for loss_tensor in (total_loss, l1_loss, vel_loss, kl_div):
        assert torch.isfinite(loss_tensor)

    total_loss.backward()

    trainable = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    assert len(trainable) > 0
    nonzero_count = 0
    block_grad_norms: dict[str, float] = {
        "backbone": 0.0,
        "visual_proj": 0.0,
        "state_proj": 0.0,
        "cvae": 0.0,
        "encoder": 0.0,
        "decoder": 0.0,
        "action_head": 0.0,
    }
    for name, param in trainable:
        assert param.grad is not None, f"Missing gradient for {name}"
        assert torch.isfinite(param.grad).all(), f"Non-finite gradient for {name}"
        grad_sum = float(param.grad.abs().sum().item())
        if grad_sum > 0.0:
            nonzero_count += 1
        for key in block_grad_norms:
            if key in name:
                block_grad_norms[key] += grad_sum

    assert nonzero_count >= int(0.95 * len(trainable))
    for block_name, norm_val in block_grad_norms.items():
        assert norm_val > 0.0, f"Zero gradient across entire {block_name} block"

    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
    optimizer.step()
    ema.update(model)
    assert ema.updates == 1


@pytest.mark.ros
def test_data_collector_staging_writer_and_camera_buffer(
    tmp_path: Path,
    ros_runtime: Any,
) -> None:
    """Verify data_collector_node atomic _staging writer, skew helper & camera reconnect."""
    _ = ros_runtime
    from vla_arm_nodes.data_collector_node import (  # noqa: PLC0415
        AsyncTakeWriter,
        CameraFrameBuffer,
        FrameRecord,
        _next_take_directory,
        cleanup_stale_staging,
        evaluate_pair_skew,
        sanitize_mode_label,
    )

    assert sanitize_mode_label("  Pick & Place! ") == "pick_place"
    assert sanitize_mode_label("   ") == "pick_place"

    within, skew_ms = evaluate_pair_skew(10.015, 10.000, max_skew_s=0.02)
    assert within is True
    assert skew_ms == pytest.approx(15.0)

    stale_dir = tmp_path / "raw" / "_staging" / "take_abandoned"
    stale_dir.mkdir(parents=True, exist_ok=True)
    assert cleanup_stale_staging(tmp_path / "raw") == 1
    assert not stale_dir.exists()
    assert _next_take_directory(tmp_path / "raw").name == "take_000"

    staging = tmp_path / "raw" / "_staging" / "take_live"
    writer = AsyncTakeWriter(staging_dir=staging, num_joints=4)
    writer.start()
    for idx in range(3):
        rec = FrameRecord(
            frame_index=idx,
            bgr_frame=np.zeros((288, 352, 3), dtype=np.uint8),
            state=np.array([90, 90, 90, 0], dtype=np.int32),
            action=np.array([92, 90, 90, 0], dtype=np.int32),
            tick_timestamp_s=1.0 + idx * 0.04,
            frame_timestamp_s=1.0 + idx * 0.04,
            skew_ms=0.0,
        )
        assert writer.enqueue(rec) is True
    writer.stop_and_flush(timeout_s=5.0)
    assert writer.written_count == 3
    assert writer.write_errors == 0
    assert (staging / "meta.csv").is_file()
    assert (staging / "images" / "frame_000002.jpg").is_file()

    cam = DummyCamera(fail_reads=1)
    buf = CameraFrameBuffer(camera=cam, backoff_min_s=0.005, backoff_max_s=0.02)
    buf.start()
    try:
        deadline = time.perf_counter() + 2.0
        connected = False
        frame = None
        while time.perf_counter() < deadline:
            connected, frame, _ = buf.get_latest()
            if connected and frame is not None:
                break
            time.sleep(0.01)
        assert connected is True
        assert frame is not None
    finally:
        buf.stop()
    assert cam.released >= 1


@pytest.mark.ros
def test_data_collector_node_staged_commit_and_discard(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    ros_runtime: Any,
) -> None:
    """End-to-end offline DataCollectorNode test: record -> _staging -> commit take_000 & discard."""
    _ = ros_runtime
    from vla_arm_nodes.data_collector_node import DataCollectorNode  # noqa: PLC0415

    base_cfg = load_config(path=REPO_CONFIG_PATH)
    raw_dir = tmp_path / "dataset_raw"
    stale_dir = raw_dir / "_staging" / "take_stale_999"
    stale_dir.mkdir(parents=True, exist_ok=True)

    cfg_dict = base_cfg.model_dump()
    cfg_dict["control"]["dataset_raw_dir"] = str(raw_dir)
    isolated_cfg_path = tmp_path / "collector_cfg.json"
    isolated_cfg_path.write_text(json.dumps(cfg_dict), encoding="utf-8")
    monkeypatch.setenv("VLA_ARM_CONFIG_PATH", str(isolated_cfg_path))

    class ScriptedTeleop:
        def __init__(self) -> None:
            self._tick = 0
            self.closed = False
            self._prompts = iter(["y", "standard", "Stack_Blocks!", "n"])
            self.seen_prompts: list[str] = []

        def poll_keys(self) -> str:
            self._tick += 1
            if self._tick == 2:
                return "\n"
            if self._tick == 5:
                return "wr"
            if self._tick == 12:
                return "\n"
            if self._tick == 22:
                return " "
            if self._tick == 32:
                return " "
            if self._tick >= 34:
                return "q"
            return ""

        def pause(self) -> None:
            pass

        def resume(self) -> None:
            pass

        def prompt_line(self, prompt: str) -> str:
            self.seen_prompts.append(prompt)
            return next(self._prompts, "n")

        def close(self) -> None:
            self.closed = True

    teleop = ScriptedTeleop()
    node = DataCollectorNode(camera_port=DummyCamera(), teleop_port=teleop)
    try:
        assert not stale_dir.exists()
        node.run_collection_loop()

        captured_out = capsys.readouterr().out
        assert "[PROMPT] Save this take to dataset_raw?" in captured_out
        assert "[PROMPT] Choose target folder inside dataset_raw:" in captured_out
        assert any("y/N" in p for p in teleop.seen_prompts)
        assert any(
            "standard" in p and "recover" in p and "dagger" in p
            for p in teleop.seen_prompts
        )

        committed_take = raw_dir / "standard" / "take_000"
        assert committed_take.is_dir()
        assert (committed_take / "mode.txt").read_text(encoding="utf-8").strip() == (
            "stack_blocks"
        )
        assert (committed_take / "meta.csv").is_file()
        take_meta = json.loads(
            (committed_take / "take_meta.json").read_text(encoding="utf-8")
        )
        assert take_meta["category"] == "standard"
        assert take_meta["mode"] == "stack_blocks"
        assert take_meta["num_frames"] >= 1
        assert not (raw_dir / "standard" / "take_001").exists()
        assert not (raw_dir / "take_000").exists()
        assert list((raw_dir / "_staging").iterdir()) == []
        assert teleop.closed is True
    finally:
        node.destroy_node()


@pytest.mark.ros
def test_mcu_writer_backpressure_queue_maxsize_1_and_clamping(
    ros_runtime: Any,
) -> None:
    """MCUWriterNode Queue(maxsize=1) drops stale commands under serial backpressure."""
    _ = ros_runtime
    from std_msgs.msg import Int32MultiArray  # noqa: PLC0415

    from vla_arm_nodes.mcu_writer_node import MCUWriterNode  # noqa: PLC0415

    cfg = load_config(path=REPO_CONFIG_PATH)

    first_send_started = threading.Event()
    release_first_send = threading.Event()
    latest_delivered = threading.Event()
    expected_final = [
        max(lo, min(hi, raw))
        for raw, lo, hi in zip(
            [120, 110, 100, 45], cfg.arm.joint_min, cfg.arm.joint_max, strict=True
        )
    ]

    class BlockingFakeTransport:
        def __init__(self) -> None:
            self.sent: list[list[int]] = []
            self.closed: bool = False
            self._lock = threading.Lock()
            self._call_count: int = 0

        def send_angles(self, angles: Sequence[int]) -> bool:
            angles_list = [int(v) for v in angles]
            with self._lock:
                self._call_count += 1
                call_num = self._call_count
                self.sent.append(angles_list)
            if call_num == 1:
                first_send_started.set()
                release_first_send.wait(timeout=3.0)
            if angles_list == expected_final:
                latest_delivered.set()
            return True

        def close(self) -> None:
            self.closed = True

    transport = BlockingFakeTransport()
    node = MCUWriterNode(config=cfg, transport=transport)
    try:
        init_msg = Int32MultiArray()
        init_msg.data = list(cfg.arm.home_pose)
        node._on_servo_angles(init_msg)
        assert first_send_started.wait(timeout=2.0)

        bad_len_msg = Int32MultiArray()
        bad_len_msg.data = [90, 90]
        node._on_servo_angles(bad_len_msg)

        for step in range(19):
            stale_msg = Int32MultiArray()
            stale_msg.data = [30 + step, 90, 90, 10]
            node._on_servo_angles(stale_msg)

        oob_msg = Int32MultiArray()
        oob_msg.data = [999, -50, 999, 999]
        node._on_servo_angles(oob_msg)
        assert node._last_angles == [
            cfg.arm.joint_max[0],
            cfg.arm.joint_min[1],
            cfg.arm.joint_max[2],
            cfg.arm.joint_max[3],
        ]

        final_msg = Int32MultiArray()
        final_msg.data = list(expected_final)
        node._on_servo_angles(final_msg)

        assert node._tx_queue.maxsize == 1
        assert node._packets_dropped >= 19

        release_first_send.set()
        assert latest_delivered.wait(timeout=2.0)
        assert expected_final in transport.sent
        assert len(transport.sent) < 10
    finally:
        release_first_send.set()
        node.destroy_node()

    assert transport.closed is True


@pytest.mark.ros
def test_vla_inference_node_startup_grace_period_3s(ros_runtime: Any) -> None:
    """Startup grace period (3.0s) holds safely without false watchdog warnings."""
    _ = ros_runtime
    from vla_arm_nodes.vla_inference_node import VLAInferenceNode  # noqa: PLC0415

    cfg = load_config(path=REPO_CONFIG_PATH)
    clock = FakeClock(start_s=100.0)
    node = VLAInferenceNode(
        camera=DummyCamera(),
        runner=DummyRunner(),
        clock=clock,
        config=cfg,
        start_workers=False,
    )
    try:
        home = np.asarray(cfg.arm.home_pose, dtype=np.int32)
        assert node.mode == "WARMUP_GRACE"

        for dt in (0.5, 1.5, 0.95):
            clock.advance(dt)
            cmd = node.control_tick()
            assert node.mode == "WARMUP_GRACE"
            assert np.array_equal(cmd, home)

        clock.advance(0.10)
        cmd_after = node.control_tick()
        assert node.mode == "HOLD"
        assert np.array_equal(cmd_after, home)
    finally:
        node.destroy_node()


@pytest.mark.ros
def test_vla_inference_node_camera_disconnect_timeout_1_2s(ros_runtime: Any) -> None:
    """Camera disconnect > 1.2s engages HOLD preserving last safe pose (never 0 deg)."""
    _ = ros_runtime
    from vla_arm_nodes.vla_inference_node import VLAInferenceNode  # noqa: PLC0415

    cfg = load_config(path=REPO_CONFIG_PATH)
    clock = FakeClock(start_s=100.0)
    node = VLAInferenceNode(
        camera=DummyCamera(),
        runner=DummyRunner(),
        clock=clock,
        config=cfg,
        start_workers=False,
    )
    try:
        frame = np.zeros((288, 352, 3), dtype=np.uint8)
        target_chunk = np.tile(
            np.array([[120.0, 110.0, 115.0, 45.0]], dtype=np.float32), (15, 1)
        )

        clock.advance(0.5)
        with node._camera_lock:
            node._latest_frame = frame
            node._latest_frame_ts = clock.now
        node._result_slot.put_latest(
            InferenceResult(
                action_chunk=target_chunk,
                obs_timestamp=clock.now,
                latency_ms=12.0,
                valid=True,
            )
        )
        active_cmd = node.control_tick()
        assert node.mode == "ACTIVE"
        assert not np.array_equal(
            active_cmd, np.asarray(cfg.arm.home_pose, dtype=np.int32)
        )

        clock.advance(1.15)
        still_active_cmd = node.control_tick()
        assert node.mode == "ACTIVE"
        safe_pose_before_drop = still_active_cmd.copy()
        assert not np.all(safe_pose_before_drop == 0)

        clock.advance(0.10)
        held_cmd = node.control_tick()
        assert node.mode == "HOLD"
        assert node._request_runner_reset is True
        assert np.array_equal(held_cmd, safe_pose_before_drop)
        assert not np.all(held_cmd == 0)

        clock.advance(0.25)
        with node._camera_lock:
            node._latest_frame = frame
            node._latest_frame_ts = clock.now
        node._result_slot.put_latest(
            InferenceResult(
                action_chunk=target_chunk,
                obs_timestamp=clock.now,
                latency_ms=10.0,
                valid=True,
            )
        )
        node.control_tick()
        assert node.mode == "ACTIVE"
    finally:
        node.destroy_node()


@pytest.mark.ros
def test_vla_inference_node_ai_stall_over_1_0s_when_chunk_exhausted(
    ros_runtime: Any,
) -> None:
    """Inference stall > 1.0s with exhausted chunk triggers HOLD without snapping to 0."""
    _ = ros_runtime
    from vla_arm_nodes.vla_inference_node import VLAInferenceNode  # noqa: PLC0415

    cfg = load_config(path=REPO_CONFIG_PATH)
    clock = FakeClock(start_s=200.0)
    node = VLAInferenceNode(
        camera=DummyCamera(),
        runner=DummyRunner(),
        clock=clock,
        config=cfg,
        start_workers=False,
    )
    try:
        frame = np.zeros((288, 352, 3), dtype=np.uint8)
        target_chunk = np.tile(
            np.array([[115.0, 105.0, 110.0, 35.0]], dtype=np.float32), (15, 1)
        )

        clock.advance(0.5)
        with node._camera_lock:
            node._latest_frame = frame
            node._latest_frame_ts = clock.now
        node._result_slot.put_latest(
            InferenceResult(
                action_chunk=target_chunk,
                obs_timestamp=clock.now,
                latency_ms=15.0,
                valid=True,
            )
        )
        node.control_tick()
        assert node.mode == "ACTIVE"

        clock.advance(0.85)
        with node._camera_lock:
            node._latest_frame = frame
            node._latest_frame_ts = clock.now
        pre_stall_pose = node.control_tick()
        assert node.mode == "ACTIVE"
        assert not np.all(pre_stall_pose == 0)

        clock.advance(0.25)
        with node._camera_lock:
            node._latest_frame = frame
            node._latest_frame_ts = clock.now
        held_cmd = node.control_tick()
        assert node.mode == "HOLD"
        assert np.array_equal(held_cmd, pre_stall_pose)
        assert not np.all(held_cmd == 0)
    finally:
        node.destroy_node()


@pytest.mark.ros
@pytest.mark.parametrize("bad_val", [float("nan"), float("inf"), float("-inf")])
def test_vla_inference_node_nan_inf_fault_injection_triggers_hold(
    ros_runtime: Any,
    bad_val: float,
) -> None:
    """Injecting NaN/Inf via InferenceWorker immediately engages HOLD at last safe pose."""
    _ = ros_runtime
    from vla_arm_nodes.vla_inference_node import VLAInferenceNode  # noqa: PLC0415

    cfg = load_config(path=REPO_CONFIG_PATH)
    clock = FakeClock(start_s=300.0)
    fault_chunk = np.full((15, 4), 90.0, dtype=np.float32)
    fault_chunk[2, 1] = np.float32(bad_val)

    predict_done = threading.Event()
    faulty_runner = DummyRunner(chunk=fault_chunk, valid=False, on_predict=predict_done)
    node = VLAInferenceNode(
        camera=DummyCamera(),
        runner=faulty_runner,
        clock=clock,
        config=cfg,
        start_workers=False,
    )
    infer_thread: Optional[threading.Thread] = None
    try:
        frame = np.zeros((288, 352, 3), dtype=np.uint8)
        good_chunk = np.tile(
            np.array([[110.0, 108.0, 105.0, 30.0]], dtype=np.float32), (15, 1)
        )

        clock.advance(0.5)
        with node._camera_lock:
            node._latest_frame = frame
            node._latest_frame_ts = clock.now
        node._result_slot.put_latest(
            InferenceResult(
                action_chunk=good_chunk,
                obs_timestamp=clock.now,
                latency_ms=8.0,
                valid=True,
            )
        )
        safe_pose = node.control_tick()
        assert node.mode == "ACTIVE"
        assert not np.all(safe_pose == 0)

        infer_thread = threading.Thread(
            target=node._inference_worker_loop,
            name="test-nan-inference-worker",
            daemon=True,
        )
        infer_thread.start()
        assert predict_done.wait(timeout=2.0)

        deadline = time.perf_counter() + 1.0
        while not node._nan_fault_active and time.perf_counter() < deadline:
            time.sleep(0.005)
        assert node._nan_fault_active is True
        assert node._result_slot.get_nowait() is None

        clock.advance(0.04)
        with node._camera_lock:
            node._latest_frame = frame
            node._latest_frame_ts = clock.now
        held_cmd = node.control_tick()
        assert node.mode == "HOLD"
        assert np.array_equal(held_cmd, safe_pose)

        clock.advance(0.04)
        node._result_slot.put_latest(
            InferenceResult(
                action_chunk=good_chunk,
                obs_timestamp=clock.now,
                latency_ms=8.0,
                valid=True,
            )
        )
        node.control_tick()
        assert node.mode == "ACTIVE"
    finally:
        node.request_stop()
        if infer_thread is not None and infer_thread.is_alive():
            infer_thread.join(timeout=1.0)
        node.destroy_node()


@pytest.mark.ros
def test_vla_inference_node_3thread_worker_lifecycle(ros_runtime: Any) -> None:
    """Live 3-thread worker lifecycle reaches ACTIVE and tears down cleanly."""
    _ = ros_runtime
    from vla_arm_nodes.vla_inference_node import VLAInferenceNode  # noqa: PLC0415

    cfg = load_config(path=REPO_CONFIG_PATH)
    cam = DummyCamera(fail_reads=1)
    predict_event = threading.Event()
    runner = DummyRunner(
        chunk=np.tile(np.array([[98.0, 92.0, 94.0, 12.0]], dtype=np.float32), (15, 1)),
        valid=True,
        on_predict=predict_event,
    )
    node = VLAInferenceNode(
        camera=cam,
        runner=runner,
        config=cfg,
        start_workers=True,
    )
    try:
        assert predict_event.wait(timeout=2.0)
        deadline = time.perf_counter() + 2.0
        while node.mode != "ACTIVE" and time.perf_counter() < deadline:
            time.sleep(0.01)
        assert node.mode == "ACTIVE"
    finally:
        node.destroy_node()
    assert cam.released >= 1


@pytest.mark.ros
def test_vla_inference_node_hotkey_r_homing_and_1s_settle(ros_runtime: Any) -> None:
    """Pressing 'r' smoothly homes within max_step, holds 1.0s, resets & resumes ACTIVE."""
    _ = ros_runtime
    from vla_arm_nodes.vla_inference_node import VLAInferenceNode  # noqa: PLC0415

    cfg = load_config(path=REPO_CONFIG_PATH)
    home = np.asarray(cfg.arm.home_pose, dtype=np.int32)
    jmin = np.asarray(cfg.arm.joint_min, dtype=np.int32)
    jmax = np.asarray(cfg.arm.joint_max, dtype=np.int32)
    max_step = np.asarray(cfg.arm.max_step_per_tick, dtype=np.int32)
    away = np.where((jmax - home) >= (home - jmin), jmax, jmin).astype(np.float32)

    clock = FakeClock(start_s=500.0)
    teleop = FakeTeleop()
    node = VLAInferenceNode(
        camera=DummyCamera(),
        runner=DummyRunner(),
        clock=clock,
        config=cfg,
        start_workers=False,
        teleop=teleop,
        home_settle_s=1.0,
    )
    try:
        frame = np.zeros((cfg.camera.height, cfg.camera.width, 3), dtype=np.uint8)
        away_chunk = np.tile(away.reshape(1, -1), (15, 1))

        # Drive away from home in ACTIVE mode
        for _ in range(15):
            clock.advance(0.04)
            with node._camera_lock:
                node._latest_frame = frame
                node._latest_frame_ts = clock.now
            node._result_slot.put_latest(
                InferenceResult(
                    action_chunk=away_chunk,
                    obs_timestamp=clock.now,
                    latency_ms=5.0,
                    valid=True,
                )
            )
            prev_pose = node.control_tick()
        assert node.mode == "ACTIVE"
        assert not np.array_equal(prev_pose, home)

        # Press 'r' with a stale pre-home chunk waiting in _result_slot
        node._result_slot.put_latest(
            InferenceResult(
                action_chunk=away_chunk,
                obs_timestamp=clock.now,
                latency_ms=5.0,
                valid=True,
            )
        )
        teleop.push("r")

        for _ in range(40):
            clock.advance(0.04)
            with node._camera_lock:
                node._latest_frame = frame
                node._latest_frame_ts = clock.now
            cmd = node.control_tick()
            assert np.all(np.abs(cmd - prev_pose) <= max_step)
            assert np.all(cmd >= jmin) and np.all(cmd <= jmax)
            prev_pose = cmd
            if node.mode == "HOME_SETTLE":
                break
        assert node.mode == "HOME_SETTLE"
        assert np.array_equal(prev_pose, home)

        # Hold home_pose steadily for 0.96s (< 1.0s settle)
        for _ in range(24):
            clock.advance(0.04)
            with node._camera_lock:
                node._latest_frame = frame
                node._latest_frame_ts = clock.now
            cmd = node.control_tick()
            assert node.mode == "HOME_SETTLE"
            assert np.array_equal(cmd, home)

        # Crossing 1.0s settle transitions cleanly to post-home grace & requests runner reset
        clock.advance(0.08)
        with node._camera_lock:
            node._latest_frame = frame
            node._latest_frame_ts = clock.now
        cmd_resume_wait = node.control_tick()
        assert node.mode == "WARMUP_GRACE"
        assert node._request_runner_reset is True
        assert np.array_equal(cmd_resume_wait, home)

        # Fresh post-home inference immediately resumes ACTIVE
        clock.advance(0.04)
        node._result_slot.put_latest(
            InferenceResult(
                action_chunk=np.tile(home.astype(np.float32).reshape(1, -1), (15, 1)),
                obs_timestamp=clock.now,
                latency_ms=4.0,
                valid=True,
            )
        )
        node.control_tick()
        assert node.mode == "ACTIVE"

        # If camera is dead when settle finishes, node transitions safely to HOLD at home
        teleop.push("r")
        clock.advance(0.40)
        node.control_tick()
        assert node.mode == "HOME_SETTLE"
        clock.advance(1.50)  # Exceeds both 1.0s settle and 1.2s camera timeout
        held_home = node.control_tick()
        assert node.mode == "HOLD"
        assert np.array_equal(held_home, home)
    finally:
        node.destroy_node()
    assert teleop.closed is True


@pytest.mark.ros
def test_vla_inference_node_hotkey_r_ignores_stale_inflight_inference(
    ros_runtime: Any,
) -> None:
    """An in-flight predict() started before 'r' must be dropped and runner reset preserved."""
    _ = ros_runtime
    from vla_arm_nodes.vla_inference_node import VLAInferenceNode  # noqa: PLC0415

    cfg = load_config(path=REPO_CONFIG_PATH)
    home = np.asarray(cfg.arm.home_pose, dtype=np.int32).astype(np.float32)
    stale_chunk = np.tile(
        np.array([[10.0, 20.0, 30.0, 40.0]], dtype=np.float32), (15, 1)
    )
    fresh_chunk = np.tile(home.reshape(1, -1), (15, 1))

    first_entered = threading.Event()
    release_first = threading.Event()
    second_done = threading.Event()

    class BlockingRunner:
        def __init__(self) -> None:
            self.reset_calls: int = 0
            self.calls: int = 0

        def reset(self) -> None:
            self.reset_calls += 1

        def predict(
            self,
            _raw_bgr: np.ndarray,
            _joint_state: np.ndarray,
            obs_timestamp: float = 0.0,
        ) -> InferenceResult:
            self.calls += 1
            if self.calls == 1:
                first_entered.set()
                release_first.wait(timeout=2.0)
                return InferenceResult(
                    action_chunk=stale_chunk,
                    obs_timestamp=obs_timestamp,
                    latency_ms=5.0,
                    valid=True,
                )
            res = InferenceResult(
                action_chunk=fresh_chunk,
                obs_timestamp=obs_timestamp,
                latency_ms=5.0,
                valid=True,
            )
            second_done.set()
            return res

    clock = FakeClock(start_s=600.0)
    teleop = FakeTeleop()
    runner = BlockingRunner()
    node = VLAInferenceNode(
        camera=DummyCamera(),
        runner=runner,
        clock=clock,
        config=cfg,
        start_workers=False,
        teleop=teleop,
        home_settle_s=1.0,
    )
    infer_thread = threading.Thread(
        target=node._inference_worker_loop,
        name="test-stale-epoch-worker",
        daemon=True,
    )
    try:
        frame = np.zeros((cfg.camera.height, cfg.camera.width, 3), dtype=np.uint8)
        with node._camera_lock:
            node._latest_frame = frame
            node._latest_frame_ts = clock.now
        node.control_tick()

        infer_thread.start()
        assert first_entered.wait(timeout=2.0)

        # Press 'r' and complete home + 1.0s settle while call #1 is still blocked
        teleop.push("r")
        clock.advance(0.04)
        node.control_tick()
        assert node.mode == "HOME_SETTLE"
        clock.advance(1.05)
        with node._camera_lock:
            node._latest_frame = frame
            node._latest_frame_ts = clock.now
        node.control_tick()
        assert node.mode == "WARMUP_GRACE"

        # Unblock stale call #1; worker must discard it and reset before call #2
        release_first.set()
        assert second_done.wait(timeout=2.0)
        assert runner.reset_calls == 1
        queued = node._result_slot.get_nowait()
        assert queued is not None
        assert np.array_equal(queued.action_chunk, fresh_chunk)
    finally:
        release_first.set()
        node.request_stop()
        if infer_thread is not None and infer_thread.is_alive():
            infer_thread.join(timeout=1.0)
        node.destroy_node()


@pytest.mark.ros
def test_vla_inference_node_async_video_recorder_atomic_staging(
    tmp_path: Path,
    ros_runtime: Any,
) -> None:
    """Async video recorder writes playable file via _staging/ with sidecar metadata."""
    _ = ros_runtime
    from vla_arm_nodes.vla_inference_node import (  # noqa: PLC0415
        VLAInferenceNode,
        _redact_url_credentials,
    )

    assert (
        _redact_url_credentials("rtsp://user:secret@192.168.1.10:554/stream")
        == "rtsp://***@192.168.1.10:554/stream"
    )
    assert (
        _redact_url_credentials("http://192.168.3.105:8081")
        == "http://192.168.3.105:8081"
    )

    cfg = load_config(path=REPO_CONFIG_PATH)
    clock = FakeClock(start_s=700.0)
    teleop = FakeTeleop()
    node = VLAInferenceNode(
        camera=DummyCamera(),
        runner=DummyRunner(),
        clock=clock,
        config=cfg,
        start_workers=False,
        teleop=teleop,
        record_video=True,
        video_dir=tmp_path,
        video_overlay=True,
    )
    try:
        node._video_recorder.start()
        frame = np.full((cfg.camera.height, cfg.camera.width, 3), 80, dtype=np.uint8)
        home_chunk = np.tile(
            np.asarray(cfg.arm.home_pose, dtype=np.float32).reshape(1, -1), (15, 1)
        )

        # Capture WARMUP_GRACE, ACTIVE, HOMING/HOME_SETTLE & HOLD frames
        clock.advance(0.04)
        with node._camera_lock:
            node._latest_frame = frame
            node._latest_frame_ts = clock.now
        node.control_tick()

        clock.advance(0.04)
        with node._camera_lock:
            node._latest_frame = frame
            node._latest_frame_ts = clock.now
        node._result_slot.put_latest(
            InferenceResult(
                action_chunk=home_chunk,
                obs_timestamp=clock.now,
                latency_ms=6.0,
                valid=True,
            )
        )
        node.control_tick()

        teleop.push("r")
        clock.advance(0.04)
        with node._camera_lock:
            node._latest_frame = frame
            node._latest_frame_ts = clock.now
        node.control_tick()

        clock.advance(0.04)
        with node._camera_lock:
            node._latest_frame = frame
            node._latest_frame_ts = clock.now
        node.control_tick()

        clock.advance(1.50)  # Enter HOLD after settle when camera times out
        node.control_tick()
    finally:
        node.destroy_node()

    saved_path = node.video_path
    assert saved_path is not None and saved_path.is_file()
    assert saved_path.parent == tmp_path.resolve()
    assert not (tmp_path / "_staging").exists()

    sidecar = json.loads(saved_path.with_suffix(".json").read_text(encoding="utf-8"))
    assert sidecar["frames_written"] >= 5
    assert sidecar["home_triggers"] == 1
    assert sidecar["hold_transitions"] >= 1
    assert sidecar["shutdown_graceful"] is True

    cap = cv2.VideoCapture(str(saved_path))
    try:
        assert cap.isOpened()
        ok, decoded = cap.read()
        assert ok is True and decoded is not None
        assert decoded.shape == (cfg.camera.height, cfg.camera.width, 3)
    finally:
        cap.release()
