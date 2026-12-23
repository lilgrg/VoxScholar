"""Zero-dependency mock STT provider for local dev and automated tests."""

from __future__ import annotations

import time

from voxscholar.config import CANONICAL_SAMPLE_RATE_HZ
from voxscholar.providers.base import TranscriptResult


class MockSTTProvider:
    """Deterministic STT stub returning a canned transcript for non-empty PCM."""

    def __init__(
        self, *, default_text: str = "What does the specification say about chunking?"
    ) -> None:
        self._default_text = default_text

    async def transcribe(
        self,
        pcm_bytes: bytes,
        *,
        sample_rate_hz: int = CANONICAL_SAMPLE_RATE_HZ,
        language: str = "en",
    ) -> TranscriptResult:
        _ = sample_rate_hz
        start = time.perf_counter()
        if not pcm_bytes:
            return TranscriptResult(
                text="", language=language, confidence=0.0, is_final=True, duration_ms=0
            )
        elapsed_ms = max(1, int((time.perf_counter() - start) * 1000))
        return TranscriptResult(
            text=self._default_text,
            language=language,
            confidence=0.98,
            is_final=True,
            duration_ms=elapsed_ms,
        )
