"""Zero-dependency mock TTS provider emitting valid 16 kHz s16le mono PCM."""

from __future__ import annotations

import asyncio
import math
import struct
from collections.abc import AsyncIterator

from voxscholar.config import (
    CANONICAL_FRAME_BYTES,
    CANONICAL_FRAME_SAMPLES,
    CANONICAL_SAMPLE_RATE_HZ,
)
from voxscholar.providers.base import AudioChunk


class MockTTSProvider:
    """Deterministic TTS stub yielding soft sine-wave PCM frames.

    Emitting real 16 kHz / 16-bit signed LE mono PCM bytes allows the WebSocket
    pipeline, ``AudioFrameCodec``, and browser AudioWorklet to be exercised
    end-to-end without installing Kokoro/PyTorch.
    """

    def __init__(
        self,
        *,
        sample_rate_hz: int = CANONICAL_SAMPLE_RATE_HZ,
        chunk_delay_s: float = 0.0,
    ) -> None:
        self._sample_rate_hz = sample_rate_hz
        self._chunk_delay_s = chunk_delay_s

    @property
    def sample_rate_hz(self) -> int:
        return self._sample_rate_hz

    async def synthesize_stream(
        self,
        text: str,
        *,
        voice: str | None = None,
    ) -> AsyncIterator[AudioChunk]:
        _ = voice
        cleaned = text.strip()
        if not cleaned:
            return

        # ~1 frame per 3 words, clamped between 2 and 12 frames so mocks stay fast.
        word_count = max(1, len(cleaned.split()))
        num_frames = max(2, min(12, math.ceil(word_count / 3)))
        freq_hz = 220.0
        amplitude = 1800

        for seq in range(num_frames):
            samples = [
                int(
                    amplitude
                    * math.sin(
                        2.0
                        * math.pi
                        * freq_hz
                        * ((seq * CANONICAL_FRAME_SAMPLES + i) / self._sample_rate_hz)
                    )
                )
                for i in range(CANONICAL_FRAME_SAMPLES)
            ]
            pcm_bytes = struct.pack(f"<{CANONICAL_FRAME_SAMPLES}h", *samples)
            assert len(pcm_bytes) == CANONICAL_FRAME_BYTES
            if self._chunk_delay_s > 0.0:
                await asyncio.sleep(self._chunk_delay_s)
            yield AudioChunk(
                pcm_bytes=pcm_bytes,
                sample_rate_hz=self._sample_rate_hz,
                seq=seq,
                is_final=(seq == num_frames - 1),
            )
