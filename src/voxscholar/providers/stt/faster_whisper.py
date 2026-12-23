"""Local ``faster-whisper`` STT adapter (optional ``ml`` extra)."""

from __future__ import annotations

import asyncio
import time
from typing import Any

from voxscholar.config import CANONICAL_SAMPLE_RATE_HZ
from voxscholar.providers.base import TranscriptResult


class FasterWhisperSTTProvider:
    """Wraps CTranslate2-backed ``faster-whisper`` behind ``STTProvider``."""

    def __init__(
        self,
        *,
        model_size: str = "small",
        device: str = "cpu",
        compute_type: str = "int8",
    ) -> None:
        self._model_size = model_size
        self._device = device
        self._compute_type = compute_type
        self._model: Any = None

    def _load_model(self) -> Any:
        if self._model is None:
            try:
                from faster_whisper import WhisperModel
            except ImportError as exc:
                raise RuntimeError(
                    "faster-whisper is not installed. Install with: uv pip install -e '.[ml]'"
                ) from exc
            self._model = WhisperModel(
                self._model_size,
                device=self._device,
                compute_type=self._compute_type,
            )
        return self._model

    def _transcribe_sync(self, pcm_bytes: bytes, language: str) -> TranscriptResult:
        import numpy as np

        start = time.perf_counter()
        audio = np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32) / 32768.0
        model = self._load_model()
        segments, info = model.transcribe(audio, language=language, vad_filter=False)
        text = " ".join(seg.text.strip() for seg in segments).strip()
        duration_ms = int((time.perf_counter() - start) * 1000)
        return TranscriptResult(
            text=text,
            language=getattr(info, "language", language) or language,
            confidence=0.95 if text else 0.0,
            is_final=True,
            duration_ms=duration_ms,
        )

    async def transcribe(
        self,
        pcm_bytes: bytes,
        *,
        sample_rate_hz: int = CANONICAL_SAMPLE_RATE_HZ,
        language: str = "en",
    ) -> TranscriptResult:
        _ = sample_rate_hz
        if not pcm_bytes:
            return TranscriptResult(
                text="", language=language, confidence=0.0, is_final=True, duration_ms=0
            )
        return await asyncio.to_thread(self._transcribe_sync, pcm_bytes, language)
