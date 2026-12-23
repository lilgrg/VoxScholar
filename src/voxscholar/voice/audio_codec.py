"""Binary audio wire codec for VoxScholar's downlink TTS WebSocket frames.

Canonical wire format (shared with ``frontend/app.js`` and API schemas):
    12-byte big-endian header ``>III`` = ``(turn_id, generation_id, seq)``
    followed by raw 16 kHz, 16-bit signed little-endian (``s16le``) mono PCM.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass

from voxscholar.config import (
    BINARY_TTS_HEADER_BYTES,
    BINARY_TTS_HEADER_FORMAT,
    CANONICAL_SAMPLE_RATE_HZ,
    CANONICAL_SAMPLE_WIDTH_BYTES,
)


@dataclass(frozen=True, slots=True)
class DecodedAudioFrame:
    """Unpacked downlink binary TTS frame."""

    turn_id: int
    generation_id: int
    seq: int
    pcm_bytes: bytes


class AudioFrameCodec:
    """Encodes and decodes fenced binary TTS PCM frames."""

    HEADER_FORMAT: str = BINARY_TTS_HEADER_FORMAT
    HEADER_BYTES: int = BINARY_TTS_HEADER_BYTES
    SAMPLE_RATE_HZ: int = CANONICAL_SAMPLE_RATE_HZ
    SAMPLE_WIDTH_BYTES: int = CANONICAL_SAMPLE_WIDTH_BYTES

    @classmethod
    def encode(cls, turn_id: int, generation_id: int, seq: int, pcm_bytes: bytes) -> bytes:
        """Pack ``(turn_id, generation_id, seq)`` + ``s16le`` PCM bytes."""
        if turn_id < 0 or generation_id < 0 or seq < 0:
            raise ValueError("turn_id, generation_id, and seq must be non-negative uint32 values")
        if len(pcm_bytes) % cls.SAMPLE_WIDTH_BYTES != 0:
            raise ValueError(f"PCM payload byte length must be even (s16le), got {len(pcm_bytes)}")
        header = struct.pack(cls.HEADER_FORMAT, turn_id, generation_id, seq)
        return header + pcm_bytes

    @classmethod
    def decode(cls, frame: bytes) -> DecodedAudioFrame:
        """Unpack a 12-byte ``>III`` header and trailing PCM payload."""
        if len(frame) < cls.HEADER_BYTES:
            raise ValueError(
                f"Binary TTS frame too short: expected >= {cls.HEADER_BYTES} bytes, got {len(frame)}"
            )
        turn_id, generation_id, seq = struct.unpack(cls.HEADER_FORMAT, frame[: cls.HEADER_BYTES])
        return DecodedAudioFrame(
            turn_id=turn_id,
            generation_id=generation_id,
            seq=seq,
            pcm_bytes=frame[cls.HEADER_BYTES :],
        )

    @classmethod
    def duration_ms(cls, pcm_bytes: bytes, *, sample_rate_hz: int | None = None) -> int:
        """Compute playback duration in milliseconds for ``s16le`` mono PCM bytes."""
        rate = sample_rate_hz or cls.SAMPLE_RATE_HZ
        samples = len(pcm_bytes) // cls.SAMPLE_WIDTH_BYTES
        return int((samples / max(1, rate)) * 1000.0)
