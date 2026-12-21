# File: src/vla_arm_nodes/test/test_tier3_policy_parity.py
"""Tier 3: Synthetic ONNX metadata/NaN tests, train-serve parity & CRC-8 golden vectors."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import re
from typing import Any

import cv2
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
import pytest

from scripts import step3_convert_lerobot
from vla_arm_nodes.config_schema import (
    IMG_HEIGHT,
    IMG_WIDTH,
    NUM_JOINTS,
    load_config,
)
from vla_arm_nodes.policy_runner import (
    ACTION_OUTPUT_NAME,
    IMAGE_INPUT_NAME,
    IMAGENET_MEAN,
    IMAGENET_STD,
    REQUIRED_METADATA_KEYS,
    STATE_INPUT_NAME,
    ACTPolicyRunner,
    InferenceResult,
)
from vla_arm_nodes.protocol import (
    CRC8_INIT,
    CRC8_POLY,
    PACKET_HEADER,
    PACKET_SIZE,
    crc8,
    decode_packet,
    encode_packet,
)

REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent
REPO_CONFIG_PATH = REPO_ROOT / "src" / "vla_arm_nodes" / "config" / "robot_config.json"
FIRMWARE_MAIN_CPP = REPO_ROOT / "firmware" / "main.cpp"

DEFAULT_TEST_STATS: dict[str, list[float]] = {
    "state_mean": [90.0, 85.0, 95.0, 20.0],
    "state_std": [25.0, 20.0, 30.0, 15.0],
    "action_mean": [92.0, 88.0, 94.0, 22.0],
    "action_std": [24.0, 19.0, 28.0, 16.0],
}


def build_synthetic_act_onnx(
    out_path: Path,
    *,
    stats: dict[str, Any] | None = None,
    img_width: int = IMG_WIDTH,
    img_height: int = IMG_HEIGHT,
    num_joints: int = NUM_JOINTS,
    n_obs_steps: int = 1,
    chunk_size: int = 15,
    img_scale: float = 0.05,
    step_offsets: np.ndarray | None = None,
    metadata_overrides: dict[str, str] | None = None,
    drop_metadata_keys: set[str] | None = None,
) -> Path:
    """Create self-contained opset-17 synthetic ONNX graph with all 13 required metadata_props."""
    used_stats = stats if stats is not None else DEFAULT_TEST_STATS
    if step_offsets is None:
        offsets = (
            np.arange(chunk_size, dtype=np.float32).reshape(1, chunk_size, 1)
            * np.float32(0.01)
            * np.ones((1, 1, num_joints), dtype=np.float32)
        )
    else:
        offsets = np.asarray(step_offsets, dtype=np.float32)

    img_input = helper.make_tensor_value_info(
        IMAGE_INPUT_NAME,
        TensorProto.FLOAT,
        ["batch_size", n_obs_steps, 3, img_height, img_width],
    )
    state_input = helper.make_tensor_value_info(
        STATE_INPUT_NAME,
        TensorProto.FLOAT,
        ["batch_size", n_obs_steps, num_joints],
    )
    action_output = helper.make_tensor_value_info(
        ACTION_OUTPUT_NAME,
        TensorProto.FLOAT,
        ["batch_size", chunk_size, num_joints],
    )

    init_shape = numpy_helper.from_array(
        np.array([-1, 1, 1], dtype=np.int64), name="shape_b11"
    )
    init_scale = numpy_helper.from_array(
        np.array([img_scale], dtype=np.float32), name="img_scale"
    )
    init_offsets = numpy_helper.from_array(offsets, name="step_offsets")

    nodes = [
        helper.make_node(
            "ReduceMean",
            inputs=[IMAGE_INPUT_NAME],
            outputs=["img_mean_5d"],
            axes=[1, 2, 3, 4],
            keepdims=1,
        ),
        helper.make_node(
            "Reshape",
            inputs=["img_mean_5d", "shape_b11"],
            outputs=["img_mean_3d"],
        ),
        helper.make_node(
            "Mul",
            inputs=["img_mean_3d", "img_scale"],
            outputs=["img_term"],
        ),
        helper.make_node(
            "Add",
            inputs=[STATE_INPUT_NAME, "img_term"],
            outputs=["combined"],
        ),
        helper.make_node(
            "Add",
            inputs=["combined", "step_offsets"],
            outputs=[ACTION_OUTPUT_NAME],
        ),
    ]

    graph = helper.make_graph(
        nodes=nodes,
        name="synthetic_act_policy",
        inputs=[img_input, state_input],
        outputs=[action_output],
        initializer=[init_shape, init_scale, init_offsets],
    )
    model = helper.make_model(
        graph,
        producer_name="cheap_arm_act_test",
        opset_imports=[helper.make_opsetid("", 17)],
    )
    model.ir_version = 8

    meta: dict[str, str] = {
        "schema_version": "1.0",
        "backbone": "mobilenet_v3_small",
        "img_width": str(img_width),
        "img_height": str(img_height),
        "color_order": "RGB",
        "num_joints": str(num_joints),
        "n_obs_steps": str(n_obs_steps),
        "chunk_size": str(chunk_size),
        "state_mean": json.dumps(used_stats["state_mean"]),
        "state_std": json.dumps(used_stats["state_std"]),
        "action_mean": json.dumps(used_stats["action_mean"]),
        "action_std": json.dumps(used_stats["action_std"]),
        "dataset_fingerprint": "synthetic_sha256_fingerprint_test",
    }
    if metadata_overrides:
        meta.update(metadata_overrides)
    if drop_metadata_keys:
        for key in drop_metadata_keys:
            meta.pop(key, None)

    for key, val in meta.items():
        prop = model.metadata_props.add()
        prop.key = key
        prop.value = val

    out_path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save_model(model, str(out_path), save_as_external_data=False)
    onnx.checker.check_model(str(out_path))
    return out_path


def test_policy_runner_synthetic_onnx_shapes_and_denormalization(
    tmp_path: Path,
) -> None:
    """Verify ACTPolicyRunner buffer shapes, analytical forward pass & denormalization."""
    model_path = build_synthetic_act_onnx(tmp_path / "synthetic_act.onnx")
    runner = ACTPolicyRunner(
        model_path=model_path,
        img_size=(IMG_WIDTH, IMG_HEIGHT),
        num_joints=NUM_JOINTS,
        n_obs_steps=1,
        device="cpu",
        intra_op_num_threads=2,
        strict_stats=True,
    )

    assert set(REQUIRED_METADATA_KEYS).issubset(set(runner.metadata.keys()))
    assert runner.chunk_size == 15
    assert runner._img_buffer.shape == (1, 1, 3, IMG_HEIGHT, IMG_WIDTH)
    assert runner._state_buffer.shape == (1, 1, NUM_JOINTS)

    rng = np.random.default_rng(123)
    raw_bgr = rng.integers(0, 256, size=(IMG_HEIGHT, IMG_WIDTH, 3), dtype=np.uint8)
    joint_state = np.array([102.0, 74.0, 128.0, 35.0], dtype=np.float32)

    result = runner.predict(raw_bgr, joint_state, obs_timestamp=12.5)
    assert isinstance(result, InferenceResult)
    assert result.valid is True
    assert result.obs_timestamp == pytest.approx(12.5)
    assert result.latency_ms >= 0.0
    assert result.action_chunk.shape == (15, NUM_JOINTS)
    assert result.action_chunk.dtype == np.float32
    assert result.action_chunk.flags.writeable is False

    # Analytical reference calculation matching exact tensor contract
    rgb_f32 = raw_bgr[:, :, ::-1].astype(np.float32) / 255.0
    mean_arr = np.asarray(IMAGENET_MEAN, dtype=np.float32)
    std_arr = np.asarray(IMAGENET_STD, dtype=np.float32)
    norm_rgb = (rgb_f32 - mean_arr) / std_arr
    img_term = np.float32(0.05) * np.float32(np.mean(norm_rgb))

    s_mean = np.asarray(DEFAULT_TEST_STATS["state_mean"], dtype=np.float32)
    s_std = np.asarray(DEFAULT_TEST_STATS["state_std"], dtype=np.float32)
    a_mean = np.asarray(DEFAULT_TEST_STATS["action_mean"], dtype=np.float32)
    a_std = np.asarray(DEFAULT_TEST_STATS["action_std"], dtype=np.float32)
    norm_state = (joint_state - s_mean) / s_std

    offsets = (
        np.arange(15, dtype=np.float32).reshape(15, 1)
        * np.float32(0.01)
        * np.ones((1, NUM_JOINTS), dtype=np.float32)
    )
    expected_raw = norm_state.reshape(1, NUM_JOINTS) + img_term + offsets
    expected_deg = expected_raw * a_std.reshape(1, NUM_JOINTS) + a_mean.reshape(
        1, NUM_JOINTS
    )
    assert np.allclose(result.action_chunk, expected_deg, atol=1e-4)

    # Also exercise auto-resize path and reset()
    small_bgr = rng.integers(0, 256, size=(120, 160, 3), dtype=np.uint8)
    resized_res = runner.predict(small_bgr, [90.0, 90.0, 90.0, 0.0], obs_timestamp=13.0)
    assert resized_res.valid is True
    assert resized_res.action_chunk.shape == (15, NUM_JOINTS)
    runner.reset()
    assert np.all(runner._img_buffer == 0.0)


@pytest.mark.parametrize("bad_val", [np.nan, np.inf, -np.inf])
def test_policy_runner_marks_nan_and_inf_predictions_invalid(
    tmp_path: Path,
    bad_val: float,
) -> None:
    """ACTPolicyRunner must set valid=False whenever ONNX emits NaN or Inf."""
    bad_offsets = np.zeros((1, 15, NUM_JOINTS), dtype=np.float32)
    bad_offsets[0, 4, 2] = np.float32(bad_val)
    model_path = build_synthetic_act_onnx(
        tmp_path / f"bad_{bad_val}.onnx",
        step_offsets=bad_offsets,
    )
    runner = ACTPolicyRunner(
        model_path=model_path,
        img_size=(IMG_WIDTH, IMG_HEIGHT),
        num_joints=NUM_JOINTS,
        n_obs_steps=1,
        device="cpu",
        strict_stats=True,
    )
    frame = np.zeros((IMG_HEIGHT, IMG_WIDTH, 3), dtype=np.uint8)
    state = np.array([90.0, 90.0, 90.0, 0.0], dtype=np.float32)
    res = runner.predict(frame, state, obs_timestamp=1.0)
    assert res.valid is False
    assert res.action_chunk.shape == (15, NUM_JOINTS)


def test_policy_runner_strict_metadata_and_contract_validation(
    tmp_path: Path,
) -> None:
    """strict_stats=True rejects missing metadata, wrong color_order, shape or stats skew."""
    missing_key_model = build_synthetic_act_onnx(
        tmp_path / "missing_key.onnx",
        drop_metadata_keys={"dataset_fingerprint"},
    )
    with pytest.raises(ValueError, match="missing required custom_metadata_map"):
        ACTPolicyRunner(missing_key_model, device="cpu", strict_stats=True)

    bgr_model = build_synthetic_act_onnx(
        tmp_path / "bgr_order.onnx",
        metadata_overrides={"color_order": "BGR"},
    )
    with pytest.raises(ValueError, match="color_order"):
        ACTPolicyRunner(bgr_model, device="cpu", strict_stats=True)

    valid_model = build_synthetic_act_onnx(tmp_path / "valid.onnx")
    with pytest.raises(ValueError, match="Image input shape mismatch"):
        ACTPolicyRunner(
            valid_model, img_size=(320, 240), device="cpu", strict_stats=True
        )

    meta_mismatch_model = build_synthetic_act_onnx(
        tmp_path / "meta_mismatch.onnx",
        metadata_overrides={"img_width": "320", "img_height": "240"},
    )
    with pytest.raises(ValueError, match="Metadata image size"):
        ACTPolicyRunner(
            meta_mismatch_model,
            img_size=(IMG_WIDTH, IMG_HEIGHT),
            device="cpu",
            strict_stats=True,
        )

    skewed_stats = dict(DEFAULT_TEST_STATS)
    skewed_stats["action_mean"] = [0.0, 0.0, 0.0, 0.0]
    with pytest.raises(ValueError, match="train-serve skew"):
        ACTPolicyRunner(
            valid_model,
            stats=skewed_stats,
            device="cpu",
            strict_stats=True,
        )

    # strict_stats=False accepts nested LeRobot stats format cleanly
    nested_stats = {
        "observation.state": {
            "mean": DEFAULT_TEST_STATS["state_mean"],
            "std": DEFAULT_TEST_STATS["state_std"],
        },
        "action": {
            "mean": DEFAULT_TEST_STATS["action_mean"],
            "std": DEFAULT_TEST_STATS["action_std"],
        },
    }
    relaxed = ACTPolicyRunner(
        missing_key_model,
        stats=nested_stats,
        device="cpu",
        strict_stats=False,
    )
    assert relaxed.chunk_size == 15


def test_inference_result_delay_compensated_action_index() -> None:
    """InferenceResult.select_action_index compensates inference latency within [0, chunk-1]."""
    chunk = np.zeros((15, NUM_JOINTS), dtype=np.float32)
    res = InferenceResult(
        action_chunk=chunk, obs_timestamp=10.0, latency_ms=22.0, valid=True
    )
    assert res.select_action_index(9.99, period_s=0.04) == 0
    assert res.select_action_index(10.022, period_s=0.04) == 0
    assert res.select_action_index(10.041, period_s=0.04) == 1
    assert res.select_action_index(10.165, period_s=0.04) == 4
    assert res.select_action_index(15.0, period_s=0.04) == 14

    with pytest.raises(ValueError):
        res.select_action_index(10.0, period_s=0.0)


def test_train_serve_preprocessing_parity_atol_1e5(tmp_path: Path) -> None:
    """Training dataset preprocessing and ACTPolicyRunner preprocessing match within 1e-5."""
    pytest.importorskip("torch")
    from scripts.step4_train_act import LeRobotACTDataset  # noqa: PLC0415

    cfg = load_config(path=REPO_CONFIG_PATH)
    raw_dir = tmp_path / "dataset_raw"
    lerobot_dir = tmp_path / "lerobot_dataset"
    take_dir = raw_dir / "take_000"
    img_dir = take_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    (take_dir / "mode.txt").write_text("pick_place\n", encoding="utf-8")

    rng = np.random.default_rng(77)
    # Long enough to survive step3's `chunk_size + n_obs_steps` minimum for any
    # configured chunk_size (22 frames for the default chunk_size = 15).
    num_frames = max(22, cfg.control.chunk_size + cfg.control.n_obs_steps + 8)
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
        for idx in range(num_frames):
            frame_bgr = rng.integers(
                0, 256, size=(cfg.camera.height, cfg.camera.width, 3), dtype=np.uint8
            )
            cv2.imwrite(str(img_dir / f"frame_{idx:06d}.jpg"), frame_bgr)
            s = [60 + idx * 2, 50 + idx * 2, 70 + idx, 5 + idx]
            a = [62 + idx * 2, 52 + idx * 2, 71 + idx, 6 + idx]
            writer.writerow(
                [idx, f"{idx * 0.04:.6f}", f"{idx * 0.04:.6f}", "1.0", *s, *a]
            )

    rc = step3_convert_lerobot.convert_dataset(
        raw_dir=raw_dir,
        output_dir=lerobot_dir,
        cfg=cfg,
        fps=cfg.arm.fps,
        seed=42,
        idle_eps=0.5,
        overwrite=True,
    )
    assert rc == 0

    stats = json.loads(
        (lerobot_dir / "meta" / "stats.json").read_text(encoding="utf-8")
    )
    ds = LeRobotACTDataset(
        dataset_dir=lerobot_dir,
        episode_indices=[0],
        stats=stats,
        n_obs_steps=cfg.control.n_obs_steps,
        chunk_size=cfg.control.chunk_size,
        img_height=cfg.camera.height,
        img_width=cfg.camera.width,
        augmenter=None,
        cache_in_ram=False,
    )
    try:
        train_item = ds[3]
        raw_rgb_win = ds.get_raw_obs_window(3)
        raw_bgr = raw_rgb_win[0, :, :, ::-1].copy()
        ep_idx, t_idx = ds.sample_index[3]
        raw_state = ds.states_by_ep[ep_idx][t_idx]

        onnx_path = build_synthetic_act_onnx(
            tmp_path / "parity_act.onnx",
            stats=stats,
            img_width=cfg.camera.width,
            img_height=cfg.camera.height,
            num_joints=cfg.arm.num_joints,
            n_obs_steps=cfg.control.n_obs_steps,
            chunk_size=cfg.control.chunk_size,
        )
        runner = ACTPolicyRunner(
            model_path=onnx_path,
            img_size=(cfg.camera.width, cfg.camera.height),
            num_joints=cfg.arm.num_joints,
            n_obs_steps=cfg.control.n_obs_steps,
            device="cpu",
            strict_stats=True,
        )
        runner.predict(raw_bgr, raw_state, obs_timestamp=0.12)

        train_img = train_item["observation.images.main"].numpy()
        train_state = train_item["observation.state"].numpy()
        serve_img = runner._img_buffer[0]
        serve_state = runner._state_buffer[0]

        assert serve_img.shape == train_img.shape
        assert serve_state.shape == train_state.shape
        assert np.allclose(serve_img, train_img, atol=1e-5)
        assert np.allclose(serve_state, train_state, atol=1e-5)
    finally:
        ds.video_store.close()


@pytest.mark.parametrize(
    ("angles", "expected_hex", "expected_crc"),
    [
        ([90, 90, 90, 0], "AA 5A 5A 5A 00 63", 0x63),
        ([0, 0, 0, 0], "AA 00 00 00 00 2E", 0x2E),
        ([180, 180, 180, 180], "AA B4 B4 B4 B4 B1", 0xB1),
    ],
)
def test_protocol_golden_vectors_match_firmware_spec(
    angles: list[int],
    expected_hex: str,
    expected_crc: int,
) -> None:
    """Verify the 3 immutable CRC-8 golden byte vectors shared with firmware/main.cpp."""
    expected_bytes = bytes.fromhex(expected_hex)
    encoded = encode_packet(angles, num_joints=NUM_JOINTS)
    assert encoded == expected_bytes
    assert crc8(encoded[:-1]) == expected_crc
    assert encoded[-1] == expected_crc

    decoded, consumed = decode_packet(bytearray(encoded), num_joints=NUM_JOINTS)
    assert decoded == angles
    assert consumed == PACKET_SIZE

    # Corrupt CRC byte and append valid golden packet -> must resync cleanly
    corrupted = bytearray(encoded)
    corrupted[-1] ^= 0xFF
    stream = bytearray(b"\x11\x22\x33") + corrupted + bytearray(encoded)
    resynced, total_consumed = decode_packet(stream, num_joints=NUM_JOINTS)
    assert resynced == angles
    assert total_consumed == 3 + PACKET_SIZE + PACKET_SIZE
    assert len(stream) == 0


def test_protocol_and_config_constants_match_firmware_main_cpp() -> None:
    """Cross-language SSOT check: Python protocol/config constants match firmware/main.cpp."""
    assert FIRMWARE_MAIN_CPP.is_file(), f"Missing firmware file: {FIRMWARE_MAIN_CPP}"
    cpp_src = FIRMWARE_MAIN_CPP.read_text(encoding="utf-8")

    def _extract_int(pattern: str) -> int:
        match = re.search(pattern, cpp_src)
        assert match is not None, f"Pattern not found in firmware/main.cpp: {pattern}"
        return int(match.group(1), 0)

    def _extract_array(name: str) -> list[int]:
        match = re.search(rf"{name}\[NUM_JOINTS\]\s*=\s*\{{([^}}]+)\}}", cpp_src)
        assert match is not None, f"Array {name} not found in firmware/main.cpp"
        return [int(tok.strip(), 0) for tok in match.group(1).split(",")]

    cfg = load_config(path=REPO_CONFIG_PATH)

    assert (
        _extract_int(r"constexpr\s+uint8_t\s+NUM_JOINTS\s*=\s*(\w+);")
        == cfg.arm.num_joints
    )
    assert (
        _extract_int(r"constexpr\s+uint8_t\s+PACKET_HEADER\s*=\s*(\w+);")
        == PACKET_HEADER
    )
    assert _extract_int(r"constexpr\s+size_t\s+PACKET_SIZE\s*=\s*(\w+);") == PACKET_SIZE
    assert _extract_int(r"constexpr\s+uint8_t\s+CRC8_POLY\s*=\s*(\w+);") == CRC8_POLY
    assert _extract_int(r"constexpr\s+uint8_t\s+CRC8_INIT\s*=\s*(\w+);") == CRC8_INIT
    assert _extract_array("HOME_ANGLES") == list(cfg.arm.home_pose)
    assert _extract_array("JOINT_MIN") == list(cfg.arm.joint_min)
    assert _extract_array("JOINT_MAX") == list(cfg.arm.joint_max)
    assert (
        _extract_int(r"constexpr\s+uint32_t\s+PWM_FREQ_HZ\s*=\s*(\d+);")
        == cfg.arm.pwm_freq_hz
    )
    assert (
        _extract_int(r"constexpr\s+uint32_t\s+PWM_MIN_US\s*=\s*(\d+);")
        == cfg.arm.pwm_min_us
    )
    assert (
        _extract_int(r"constexpr\s+uint32_t\s+PWM_MAX_US\s*=\s*(\d+);")
        == cfg.arm.pwm_max_us
    )
    assert (
        _extract_int(r"WATCHDOG_TIMEOUT_TICKS\s*=\s*pdMS_TO_TICKS\((\d+)\);")
        == cfg.serial.mcu_watchdog_timeout_ms
    )


def test_protocol_rejects_invalid_inputs() -> None:
    """encode_packet and decode_packet reject bool, NaN/Inf, wrong length, and bad num_joints."""
    with pytest.raises(ValueError):
        encode_packet([90, 90, 90], num_joints=4)
    with pytest.raises(ValueError):
        encode_packet([True, 90, 90, 0], num_joints=4)
    with pytest.raises(ValueError):
        encode_packet([float("nan"), 90, 90, 0], num_joints=4)  # type: ignore[list-item]
    with pytest.raises(ValueError):
        encode_packet([90], num_joints=0)
    with pytest.raises(ValueError):
        decode_packet(bytearray(), num_joints=0)
