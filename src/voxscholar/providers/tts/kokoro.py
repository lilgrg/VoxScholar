"""Local Kokoro-82M TTS adapter (optional ``ml`` extra) with 24k -> 16k resampling."""

from __future__ import annotations

import asyncio
import struct
from collections.abc import AsyncIterator
from typing import Any

from voxscholar.config import CANONICAL_FRAME_SAMPLES, CANONICAL_SAMPLE_RATE_HZ
from voxscholar.providers.base import AudioChunk


def _resample_linear(samples: list[float], src_rate: int, dst_rate: int) -> list[float]:
    if src_rate == dst_rate or not samples:
        return samples
    ratio = src_rate / dst_rate
    out_len = max(1, int(len(samples) / ratio))
    out: list[float] = []
    last = len(samples) - 1
    for i in range(out_len):
        pos = i * ratio
        idx = int(pos)
        frac = pos - idx
        s0 = samples[min(idx, last)]
        s1 = samples[min(idx + 1, last)]
        out.append(s0 + (s1 - s0) * frac)
    return out


class KokoroTTSProvider:
    """Wraps Kokoro-82M behind ``TTSProvider`` and emits canonical 16 kHz PCM."""

    def __init__(
        self,
        *,
        default_voice: str = "af_heart",
        sample_rate_hz: int = CANONICAL_SAMPLE_RATE_HZ,
    ) -> None:
        self._default_voice = default_voice
        self._sample_rate_hz = sample_rate_hz
        self._pipeline: Any = None

    def _load_pipeline(self) -> Any:
        if self._pipeline is None:
            try:
                from kokoro import KPipeline
            except ImportError as exc:
                raise RuntimeError(
                    "kokoro is not installed. Install with: uv pip install -e '.[ml]'"
                ) from exc
            self._pipeline = KPipeline(lang_code="a")
        return self._pipeline

    @property
    def sample_rate_hz(self) -> int:
        return self._sample_rate_hz

    def _synthesize_sync(self, text: str, voice: str) -> list[bytes]:
        pipeline = self._load_pipeline()
        raw_samples: list[float] = []
        for _gs, _ps, audio in pipeline(text, voice=voice):
            if audio is not None:
                raw_samples.extend(float(x) for x in audio)
        resampled = _resample_linear(raw_samples, 24_000, self._sample_rate_hz)
        int16_vals = [max(-32768, min(32767, int(s * 32767.0))) for s in resampled]
        chunks: list[bytes] = []
        for start in range(0, len(int16_vals), CANONICAL_FRAME_SAMPLES):
            frame = int16_vals[start : start + CANONICAL_FRAME_SAMPLES]
            if frame:
                chunks.append(struct.pack(f"<{len(frame)}h", *frame))
        return chunks

    async def synthesize_stream(
        self,
        text: str,
        *,
        voice: str | None = None,
    ) -> AsyncIterator[AudioChunk]:
        cleaned = text.strip()
        if not cleaned:
            return
        frames = await asyncio.to_thread(
            self._synthesize_sync, cleaned, voice or self._default_voice
        )
        for seq, pcm_bytes in enumerate(frames):
            yield AudioChunk(
                pcm_bytes=pcm_bytes,
                sample_rate_hz=self._sample_rate_hz,
                seq=seq,
                is_final=(seq == len(frames) - 1),
            )
