"""Unit tests for the canonical 12-byte >III AudioFrameCodec."""

from __future__ import annotations

import struct

import pytest

from voxscholar.config import CANONICAL_FRAME_BYTES, CANONICAL_SAMPLE_RATE_HZ
from voxscholar.voice.audio_codec import AudioFrameCodec


@pytest.mark.unit
def test_encode_decode_round_trip() -> None:
    pcm = struct.pack("<4h", 0, 1000, -1000, 32767)
    frame = AudioFrameCodec.encode(turn_id=7, generation_id=42, seq=13, pcm_bytes=pcm)

    assert len(frame) == 12 + len(pcm)
    assert struct.unpack(">III", frame[:12]) == (7, 42, 13)

    decoded = AudioFrameCodec.decode(frame)
    assert decoded.turn_id == 7
    assert decoded.generation_id == 42
    assert decoded.seq == 13
    assert decoded.pcm_bytes == pcm


@pytest.mark.unit
def test_encode_empty_pcm_is_valid_header_only_frame() -> None:
    frame = AudioFrameCodec.encode(turn_id=0, generation_id=0, seq=0, pcm_bytes=b"")
    assert len(frame) == 12
    decoded = AudioFrameCodec.decode(frame)
    assert decoded.pcm_bytes == b""
    assert (decoded.turn_id, decoded.generation_id, decoded.seq) == (0, 0, 0)


@pytest.mark.unit
def test_encode_max_uint32_values() -> None:
    max_u32 = 2**32 - 1
    frame = AudioFrameCodec.encode(
        turn_id=max_u32,
        generation_id=max_u32,
        seq=1,
        pcm_bytes=b"\x00\x00",
    )
    decoded = AudioFrameCodec.decode(frame)
    assert decoded.turn_id == max_u32
    assert decoded.generation_id == max_u32
    assert decoded.seq == 1


@pytest.mark.unit
def test_encode_rejects_negative_header_fields() -> None:
    with pytest.raises(ValueError, match="non-negative"):
        AudioFrameCodec.encode(-1, 0, 0, b"")
    with pytest.raises(ValueError, match="non-negative"):
        AudioFrameCodec.encode(0, -1, 0, b"")
    with pytest.raises(ValueError, match="non-negative"):
        AudioFrameCodec.encode(0, 0, -1, b"")


@pytest.mark.unit
def test_encode_rejects_odd_byte_length_pcm() -> None:
    with pytest.raises(ValueError, match="even"):
        AudioFrameCodec.encode(1, 1, 0, b"\x00\x01\x02")


@pytest.mark.unit
@pytest.mark.parametrize("length", [0, 1, 4, 8, 11])
def test_decode_rejects_truncated_frame(length: int) -> None:
    with pytest.raises(ValueError, match="too short"):
        AudioFrameCodec.decode(b"\x00" * length)


@pytest.mark.unit
def test_duration_ms_canonical_frame() -> None:
    pcm = b"\x00" * CANONICAL_FRAME_BYTES
    assert AudioFrameCodec.duration_ms(pcm) == 32
    assert AudioFrameCodec.duration_ms(b"\x00" * (CANONICAL_SAMPLE_RATE_HZ * 2)) == 1000
    assert AudioFrameCodec.duration_ms(b"") == 0
