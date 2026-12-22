# File: src/vla_arm_nodes/test/test_tier2_properties.py
"""Tier 2: Hypothesis property-based fuzzing for ArmController bounds & CRC-8 resync."""

from __future__ import annotations

from pathlib import Path

from hypothesis import given, settings
from hypothesis import strategies as st
import numpy as np

from vla_arm_nodes.arm_controller import ArmController
from vla_arm_nodes.config_schema import RobotConfig, load_config
from vla_arm_nodes.protocol import (
    ANGLE_MAX,
    ANGLE_MIN,
    NUM_JOINTS,
    PACKET_HEADER,
    PACKET_SIZE,
    crc8,
    decode_packet,
    encode_packet,
)

REPO_CONFIG_PATH = (
    Path(__file__).resolve().parent.parent / "config" / "robot_config.json"
)
ROBOT_CONFIG: RobotConfig = load_config(path=REPO_CONFIG_PATH)
ARM_CONFIG = ROBOT_CONFIG.arm
assert ARM_CONFIG.max_step_per_tick is not None
JOINT_MIN = np.asarray(ARM_CONFIG.joint_min, dtype=np.int32)
JOINT_MAX = np.asarray(ARM_CONFIG.joint_max, dtype=np.int32)
MAX_STEP = np.asarray(ARM_CONFIG.max_step_per_tick, dtype=np.int32)

_VALID_ANGLE_LIST = st.lists(
    st.integers(min_value=ANGLE_MIN, max_value=ANGLE_MAX),
    min_size=NUM_JOINTS,
    max_size=NUM_JOINTS,
)
_NON_HEADER_BYTE = st.integers(min_value=0, max_value=255).filter(
    lambda b: b != PACKET_HEADER
)
_NON_HEADER_BYTES = st.lists(_NON_HEADER_BYTE, min_size=0, max_size=32).map(bytes)


@st.composite
def _noise_then_bad_crc_frame(draw: st.DrawFn) -> tuple[bytes, bytes]:
    """Draw leading noise plus a CRC-corrupted frame with NO accidental interior 0xAA.

    A corrupted CRC byte that happens to equal ``PACKET_HEADER`` (0xAA) is itself a
    valid resync anchor, so ``decode_packet`` may legitimately lock onto a different
    CRC-valid frame formed from the following bytes before reaching the intended
    packet. Excluding that value keeps the resync scenario unambiguous (the frame is
    guaranteed to have exactly one header byte, at its start).
    """
    prefix_noise = draw(_NON_HEADER_BYTES)
    payload = draw(st.lists(_NON_HEADER_BYTE, min_size=NUM_JOINTS, max_size=NUM_JOINTS))
    body = bytes([PACKET_HEADER, *payload])
    honest_crc = crc8(body)
    crc_xor = draw(
        st.integers(min_value=1, max_value=255).filter(
            lambda x: (honest_crc ^ x) != PACKET_HEADER
        )
    )
    return prefix_noise, body + bytes([honest_crc ^ crc_xor])


@settings(max_examples=200, deadline=None)
@given(
    targets=st.lists(
        st.lists(
            st.floats(
                min_value=-1000.0,
                max_value=1000.0,
                allow_nan=False,
                allow_infinity=False,
            ),
            min_size=ARM_CONFIG.num_joints,
            max_size=ARM_CONFIG.num_joints,
        ),
        min_size=1,
        max_size=12,
    )
)
def test_property_step_to_target_bounds_and_velocity_invariant(
    targets: list[list[float]],
) -> None:
    """Every step_to_target output stays int32, finite, in [min, max], within max_step."""
    ctrl = ArmController(ARM_CONFIG)
    prev = ctrl.get_state()

    for raw_target in targets:
        nxt = ctrl.step_to_target(np.asarray(raw_target, dtype=np.float64))
        assert nxt.dtype == np.int32
        assert nxt.shape == (ARM_CONFIG.num_joints,)
        assert np.all(np.isfinite(nxt))
        assert np.all(nxt >= JOINT_MIN)
        assert np.all(nxt <= JOINT_MAX)
        assert np.all(np.abs(nxt - prev) <= MAX_STEP)
        prev = nxt


@settings(max_examples=200, deadline=None)
@given(
    key_ticks=st.lists(
        st.text(
            alphabet=list(ARM_CONFIG.key_map.keys())
            + [" ", "q", "r", "x", "z", "\n", "1"],
            min_size=0,
            max_size=40,
        ),
        min_size=1,
        max_size=12,
    )
)
def test_property_step_from_keys_bounds_and_velocity_invariant(
    key_ticks: list[str],
) -> None:
    """Arbitrary key bursts never violate [joint_min, joint_max] or max_step_per_tick."""
    ctrl = ArmController(ARM_CONFIG)
    prev = ctrl.get_state()

    for key_str in key_ticks:
        nxt = ctrl.step_from_keys(key_str)
        assert nxt.dtype == np.int32
        assert nxt.shape == (ARM_CONFIG.num_joints,)
        assert np.all(nxt >= JOINT_MIN)
        assert np.all(nxt <= JOINT_MAX)
        assert np.all(np.abs(nxt - prev) <= MAX_STEP)
        prev = nxt


@settings(max_examples=150, deadline=None)
@given(
    targets=st.lists(
        st.lists(
            st.floats(
                min_value=-500.0,
                max_value=500.0,
                allow_nan=False,
                allow_infinity=False,
            ),
            min_size=ARM_CONFIG.num_joints,
            max_size=ARM_CONFIG.num_joints,
        ),
        min_size=1,
        max_size=6,
    ),
    hold_repeats=st.integers(min_value=2, max_value=10),
)
def test_property_hold_position_strictly_idempotent(
    targets: list[list[float]],
    hold_repeats: int,
) -> None:
    """hold_position() is strictly idempotent (s_{t+1} == s_t) and never corrupts bounds."""
    ctrl = ArmController(ARM_CONFIG)
    for target in targets:
        ctrl.step_to_target(np.asarray(target, dtype=np.float64))

    baseline = ctrl.get_state()
    for _ in range(hold_repeats):
        held = ctrl.hold_position()
        assert held.dtype == np.int32
        assert np.all(np.isfinite(held))
        assert np.all(held >= JOINT_MIN)
        assert np.all(held <= JOINT_MAX)
        assert np.array_equal(held, baseline)


@settings(max_examples=200, deadline=None)
@given(angles=_VALID_ANGLE_LIST)
def test_property_protocol_encode_decode_roundtrip(angles: list[int]) -> None:
    """Valid 4-joint packets encode to 6 bytes with valid CRC-8 and decode identically."""
    pkt = encode_packet(angles, num_joints=NUM_JOINTS)
    assert len(pkt) == PACKET_SIZE
    assert pkt[0] == PACKET_HEADER
    assert pkt[-1] == crc8(pkt[:-1])

    buf = bytearray(pkt)
    decoded, consumed = decode_packet(buf, num_joints=NUM_JOINTS)
    assert decoded == angles
    assert consumed == PACKET_SIZE
    assert len(buf) == 0


@settings(max_examples=200, deadline=None)
@given(
    raw_angles=st.lists(
        st.integers(min_value=-1000, max_value=1000),
        min_size=NUM_JOINTS,
        max_size=NUM_JOINTS,
    )
)
def test_property_protocol_encode_clamps_to_servo_range(
    raw_angles: list[int],
) -> None:
    """encode_packet clamps out-of-range degrees into [0, 180] before CRC computation."""
    expected = [max(ANGLE_MIN, min(ANGLE_MAX, a)) for a in raw_angles]
    pkt = encode_packet(raw_angles, num_joints=NUM_JOINTS)
    decoded, consumed = decode_packet(bytearray(pkt), num_joints=NUM_JOINTS)
    assert decoded == expected
    assert consumed == PACKET_SIZE


@settings(max_examples=200, deadline=None)
@given(
    angles=_VALID_ANGLE_LIST,
    byte_idx=st.integers(min_value=0, max_value=PACKET_SIZE - 1),
    bit_idx=st.integers(min_value=0, max_value=7),
)
def test_property_protocol_rejects_every_single_bit_flip(
    angles: list[int],
    byte_idx: int,
    bit_idx: int,
) -> None:
    """Flipping any single bit in a 6-byte CRC-8 frame is guaranteed to be rejected."""
    corrupted = bytearray(encode_packet(angles, num_joints=NUM_JOINTS))
    corrupted[byte_idx] ^= 1 << bit_idx
    decoded, _ = decode_packet(corrupted, num_joints=NUM_JOINTS)
    assert decoded is None


@settings(max_examples=200, deadline=None)
@given(
    noise_and_bad_frame=_noise_then_bad_crc_frame(),
    valid_angles=_VALID_ANGLE_LIST,
    trailing=st.binary(min_size=0, max_size=16),
)
def test_property_protocol_resyncs_past_noise_and_corrupted_header(
    noise_and_bad_frame: tuple[bytes, bytes],
    valid_angles: list[int],
    trailing: bytes,
) -> None:
    """Sliding 0xAA resync discards leading noise and bad-CRC frames to decode valid packet."""
    prefix_noise, bad_frame = noise_and_bad_frame
    good_frame = encode_packet(valid_angles, num_joints=NUM_JOINTS)

    buf = bytearray(prefix_noise + bad_frame + good_frame + trailing)
    decoded, consumed = decode_packet(buf, num_joints=NUM_JOINTS)
    assert decoded == valid_angles
    assert consumed == len(prefix_noise) + PACKET_SIZE + PACKET_SIZE
    assert bytes(buf) == trailing


def test_protocol_sliding_resync_accepts_first_crc_valid_window() -> None:
    """Pin the documented wire-format limit: a corrupted frame is not always skippable.

    If the corrupted CRC byte happens to equal ``PACKET_HEADER`` (0xAA) and the shifted
    window it opens is CRC-valid with in-range angle bytes, that window is
    indistinguishable from a genuine frame, so ``decode_packet`` (correctly) returns it
    before reaching the following valid packet. CRC-8 alone cannot disambiguate this
    (~1/256 false-accept); rejecting it would require a length field, a double header or
    a sequence number in the wire format. Bytes below are the exact CI-falsifying case.
    """
    corrupt_payload = [26, 1, 119, 69]
    corrupt_body = bytes([PACKET_HEADER, *corrupt_payload])
    corrupt_crc = crc8(corrupt_body) ^ 1  # -> 0xAA, i.e. a second header byte
    assert corrupt_crc == PACKET_HEADER

    good_frame = encode_packet([114, 178, 100, 162], num_joints=NUM_JOINTS)
    shifted_window = bytes([corrupt_crc, *good_frame[:4]])
    assert crc8(shifted_window) == good_frame[4]

    buf = bytearray(corrupt_body + bytes([corrupt_crc]) + good_frame)
    decoded, consumed = decode_packet(buf, num_joints=NUM_JOINTS)
    assert decoded == [PACKET_HEADER, 114, 178, 100]
    # 5 discarded bytes (corrupt header + payload) + 6 bytes of the shifted window.
    assert consumed == (PACKET_SIZE - 1) + PACKET_SIZE
    # The genuine packet's trailing CRC byte is left in the stream as noise.
    assert bytes(buf) == good_frame[-1:]


@settings(max_examples=150, deadline=None)
@given(
    packets=st.lists(_VALID_ANGLE_LIST, min_size=1, max_size=5),
    noises=st.lists(_NON_HEADER_BYTES, min_size=5, max_size=5),
)
def test_property_protocol_byte_by_byte_streaming_resync(
    packets: list[list[int]],
    noises: list[bytes],
) -> None:
    """Feeding noisy multi-packet streams 1 byte at a time recovers every packet in order."""
    wire = bytearray()
    for idx, angles in enumerate(packets):
        wire.extend(noises[idx])
        wire.extend(encode_packet(angles, num_joints=NUM_JOINTS))

    rx_buf = bytearray()
    recovered: list[list[int]] = []
    for byte in wire:
        rx_buf.append(byte)
        decoded, _ = decode_packet(rx_buf, num_joints=NUM_JOINTS)
        if decoded is not None:
            recovered.append(decoded)

    assert recovered == packets
    assert len(rx_buf) == 0


@settings(max_examples=200, deadline=None)
@given(random_stream=st.binary(min_size=0, max_size=128))
def test_property_protocol_arbitrary_fuzz_never_crashes_and_terminates(
    random_stream: bytes,
) -> None:
    """Arbitrary byte fuzzing terminates cleanly and only emits angles within [0, 180]."""
    buf = bytearray(random_stream)
    steps = 0
    while True:
        prev_len = len(buf)
        decoded, consumed = decode_packet(buf, num_joints=NUM_JOINTS)
        steps += 1
        assert steps <= len(random_stream) + 2
        if decoded is None:
            assert len(buf) < PACKET_SIZE
            if len(buf) > 0:
                assert buf[0] == PACKET_HEADER
            break
        assert consumed > 0
        assert len(buf) < prev_len
        assert len(decoded) == NUM_JOINTS
        assert all(ANGLE_MIN <= angle <= ANGLE_MAX for angle in decoded)
