"""Single-Source-of-Truth binary wire protocol (CRC-8 framing & sliding 0xAA resync).

Wire layout (6 bytes for 4 joints):
    [0xAA, s0, s1, s2, s3, crc8]
where s_i is uint8 clamped to [0, 180] and crc8 is CRC-8 (poly=0x07, init=0x00)
computed over [0xAA, s0, s1, s2, s3].

Pure hexagonal core module: zero imports of rclpy, serial, cv2, or torch.
"""

from __future__ import annotations

import math
from typing import Optional, Sequence

PACKET_HEADER: int = 0xAA
NUM_JOINTS: int = 4
PACKET_SIZE: int = NUM_JOINTS + 2
CRC8_POLY: int = 0x07
CRC8_INIT: int = 0x00
ANGLE_MIN: int = 0
ANGLE_MAX: int = 180


def crc8(data: bytes | bytearray | Sequence[int]) -> int:
    """Compute CRC-8 (polynomial 0x07, initial value 0x00, MSB-first)."""
    crc = CRC8_INIT
    for item in data:
        crc ^= int(item) & 0xFF
        for _ in range(8):
            if crc & 0x80:
                crc = ((crc << 1) ^ CRC8_POLY) & 0xFF
            else:
                crc = (crc << 1) & 0xFF
    return crc


def encode_packet(angles: Sequence[int], num_joints: int = 4) -> bytes:
    """Encode joint angles (degrees) into a CRC-8 protected binary packet."""
    if num_joints < 1:
        raise ValueError(f"num_joints must be >= 1, got {num_joints}")
    if len(angles) != num_joints:
        raise ValueError(f"Expected {num_joints} joint angles, got {len(angles)}")

    payload = bytearray(num_joints + 2)
    payload[0] = PACKET_HEADER
    for idx, raw_angle in enumerate(angles):
        if isinstance(raw_angle, bool):
            raise ValueError(f"Boolean value is not a valid joint angle at index {idx}")
        val_f = float(raw_angle)
        if not math.isfinite(val_f):
            raise ValueError(f"Non-finite joint angle {raw_angle!r} at index {idx}")
        clamped = max(ANGLE_MIN, min(ANGLE_MAX, int(round(val_f))))
        payload[1 + idx] = clamped

    payload[-1] = crc8(memoryview(payload)[:-1])
    return bytes(payload)


def decode_packet(
    buf: bytearray, num_joints: int = 4
) -> tuple[Optional[list[int]], int]:
    """Decode one valid packet from a streaming bytearray with sliding 0xAA resync.

    Mutates ``buf`` in-place to drop consumed/discarded bytes and returns
    ``(angles, total_bytes_consumed)``. If a complete valid packet has not yet
    arrived, returns ``(None, consumed_discarded_bytes)`` while preserving any
    candidate partial packet starting at ``0xAA``.
    """
    if num_joints < 1:
        raise ValueError(f"num_joints must be >= 1, got {num_joints}")

    packet_size = num_joints + 2
    consumed = 0

    while len(buf) > 0:
        if buf[0] != PACKET_HEADER:
            try:
                next_hdr = buf.index(PACKET_HEADER)
            except ValueError:
                discarded = len(buf)
                buf.clear()
                return None, consumed + discarded
            del buf[:next_hdr]
            consumed += next_hdr

        if len(buf) < packet_size:
            return None, consumed

        candidate_body = buf[: packet_size - 1]
        expected_crc = crc8(candidate_body)
        received_crc = buf[packet_size - 1]
        angles = [int(buf[1 + i]) for i in range(num_joints)]

        if received_crc == expected_crc and all(
            ANGLE_MIN <= a <= ANGLE_MAX for a in angles
        ):
            del buf[:packet_size]
            consumed += packet_size
            return angles, consumed

        # CRC mismatch or out-of-range byte: discard leading 0xAA and resync to next 0xAA.
        del buf[:1]
        consumed += 1

    return None, consumed
