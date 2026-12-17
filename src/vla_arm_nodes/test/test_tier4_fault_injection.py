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
    cfg = load_config(path=REPO_CONFIG_PATH)
    raw_dir = tmp_path / "dataset_raw"
    out_dir = tmp_path / "lerobot_dataset"

    # Valid takes must exceed step3's `chunk_size + n_obs_steps` minimum for any
    # configured chunk_size (22 active frames for the default chunk_size = 15).
    active_frames = max(22, cfg.control.chunk_size + cfg.control.n_obs_steps + 8)

    # 6 valid takes with distinct base_offsets across 2 task modes + 1 too-short take
    offsets = [10, 35, 60, 85, 110, 140]
    modes = ["pick_place", "stack", "pick_place", "stack", "pick_place", "stack"]
    for idx, (offset, mode) in enumerate(zip(offsets, modes, strict=True)):
        _write_synthetic_take(
            raw_dir / f"take_{idx:03d}",
            cfg=cfg,
            mode=mode,
            base_offset=offset,
            num_active_frames=active_frames,
        )
    # Short take (< chunk_size + n_obs_steps = 16) must be skipped cleanly
    _write_synthetic_take(
        raw_dir / "take_006",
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
    # Training-critical horizon is persisted so standalone (Kaggle) runs stay in sync
    assert info_first["chunk_size"] == cfg.control.chunk_size
    assert info_first["n_obs_steps"] == cfg.control.n_obs_steps

    # Second run without --overwrite must be strictly idempotent (no duplicate episodes)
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

    # Mandatory --verify audit gate must pass and render sanity grid
    assert step3_convert_lerobot.verify_dataset(output_dir=out_dir, cfg=cfg) == 0
    assert (out_dir / "meta" / "verify_sanity_grid.png").is_file()

    # Anti-leakage check: splits disjoint & stats.json equals exact train-only Parquet mean/std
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

    train_states: list[np.ndarray] = []
    all_states: list[np.ndarray] = []
    for ep_idx in range(info_second["total_episodes"]):
        pq_path = out_dir / "data" / "chunk-000" / f"episode_{ep_idx:06d}.parquet"
        arr = np.asarray(
            pq.read_table(pq_path, columns=["observation.state"])[
                "observation.state"
            ].to_pylist(),
            dtype=np.float64,
        )
        all_states.append(arr)
        if ep_idx in train_eps:
            train_states.append(arr)

    expected_train_mean = np.mean(np.concatenate(train_states, axis=0), axis=0)
    expected_train_std = np.maximum(
        np.std(np.concatenate(train_states, axis=0), axis=0), 1e-6
    )
    all_mean = np.mean(np.concatenate(all_states, axis=0), axis=0)

    assert np.allclose(stats["state_mean"], expected_train_mean, atol=1e-5)
    assert np.allclose(stats["state_std"], expected_train_std, atol=1e-5)
    assert not np.allclose(expected_train_mean[0], all_mean[0], atol=1e-2)

    # Also verify >=10 episodes stratified split produces non-empty train, val, and test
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

    # Verify physics-safe augmentation preserves shape & uint8 dtype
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
            self._prompts = iter(["y", "Stack_Blocks!", "n"])

        def poll_keys(self) -> str:
            self._tick += 1
            if self._tick == 2:
                return "\n"  # Start take 1
            if self._tick == 5:
                return "wr"  # Move + return home
            if self._tick == 12:
                return "\n"  # Stop & commit take 1
            if self._tick == 22:
                return " "  # Start take 2
            if self._tick == 32:
                return " "  # Stop & discard take 2
            if self._tick >= 34:
                return "q"
            return ""

        def pause(self) -> None:
            pass

        def resume(self) -> None:
            pass

        def prompt_line(self, _prompt: str) -> str:
            return next(self._prompts, "n")

        def close(self) -> None:
            self.closed = True

    teleop = ScriptedTeleop()
    node = DataCollectorNode(camera_port=DummyCamera(), teleop_port=teleop)
    try:
        assert not stale_dir.exists()
        node.run_collection_loop()

        committed_take = raw_dir / "take_000"
        assert committed_take.is_dir()
        assert (committed_take / "mode.txt").read_text(encoding="utf-8").strip() == (
            "stack_blocks"
        )
        assert (committed_take / "meta.csv").is_file()
        take_meta = json.loads(
            (committed_take / "take_meta.json").read_text(encoding="utf-8")
        )
        assert take_meta["mode"] == "stack_blocks"
        assert take_meta["num_frames"] >= 1
        assert not (raw_dir / "take_001").exists()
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
    # The node clamps to the configured joint limits, so derive the delivered target
    # from the repo config instead of assuming the full uncalibrated range.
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
        # Trigger the first blocked transmission
        init_msg = Int32MultiArray()
        init_msg.data = list(cfg.arm.home_pose)
        node._on_servo_angles(init_msg)
        assert first_send_started.wait(timeout=2.0)

        # Wrong-length message must be ignored
        bad_len_msg = Int32MultiArray()
        bad_len_msg.data = [90, 90]
        node._on_servo_angles(bad_len_msg)

        # Burst 20 commands while writer thread is blocked -> Queue(maxsize=1) drops stale ones
        for step in range(19):
            stale_msg = Int32MultiArray()
            stale_msg.data = [30 + step, 90, 90, 10]
            node._on_servo_angles(stale_msg)

        # Out-of-bounds command gets clamped, then overwritten by expected_final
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
        # Intermediate stale commands were dropped rather than queued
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

        # Crossing 3.0s grace period with no camera frame triggers HOLD watchdog
        clock.advance(0.10)  # elapsed = 3.05s > 3.0s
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

        # Enter ACTIVE mode and move away from home & zero
        clock.advance(0.5)  # t = 100.5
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

        # Camera still within 1.2s timeout (age = 1.15s) -> remains ACTIVE
        clock.advance(1.15)  # t = 101.65
        still_active_cmd = node.control_tick()
        assert node.mode == "ACTIVE"
        safe_pose_before_drop = still_active_cmd.copy()
        assert not np.all(safe_pose_before_drop == 0)

        # Camera exceeds 1.2s timeout (age = 1.25s) -> transitions to HOLD at safe pose
        clock.advance(0.10)  # t = 101.75
        held_cmd = node.control_tick()
        assert node.mode == "HOLD"
        assert node._request_runner_reset is True
        assert np.array_equal(held_cmd, safe_pose_before_drop)
        assert not np.all(held_cmd == 0)

        # Camera reconnects with fresh frame & AI result -> recovers to ACTIVE
        clock.advance(0.25)  # t = 102.0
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

        # Initial healthy frame + AI chunk at t = 200.5
        clock.advance(0.5)  # t = 200.5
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

        # Camera stays fresh at t = 201.35 (ai_age = 0.85s <= 1.0s, chunk exhausted) -> still ACTIVE
        clock.advance(0.85)  # t = 201.35
        with node._camera_lock:
            node._latest_frame = frame
            node._latest_frame_ts = clock.now
        pre_stall_pose = node.control_tick()
        assert node.mode == "ACTIVE"
        assert not np.all(pre_stall_pose == 0)

        # Advance to t = 201.60 (camera fresh, ai_age = 1.10s > 1.0s, chunk exhausted) -> HOLD
        clock.advance(0.25)  # t = 201.60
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

        # First reach ACTIVE mode with a non-home, non-zero safe pose
        clock.advance(0.5)  # t = 300.5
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

        # Start only the real InferenceWorker loop so it consumes the queued obs and produces NaN/Inf
        infer_thread = threading.Thread(
            target=node._inference_worker_loop,
            name="test-nan-inference-worker",
            daemon=True,
        )
        infer_thread.start()
        assert predict_done.wait(timeout=2.0)

        # Wait briefly for worker loop to set _nan_fault_active after returning from predict()
        deadline = time.perf_counter() + 1.0
        while not node._nan_fault_active and time.perf_counter() < deadline:
            time.sleep(0.005)
        assert node._nan_fault_active is True
        assert node._result_slot.get_nowait() is None

        # Next control tick must immediately engage HOLD at safe_pose
        clock.advance(0.04)
        with node._camera_lock:
            node._latest_frame = frame
            node._latest_frame_ts = clock.now
        held_cmd = node.control_tick()
        assert node.mode == "HOLD"
        assert np.array_equal(held_cmd, safe_pose)

        # Recover cleanly when a valid finite chunk arrives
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
