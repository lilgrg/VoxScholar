"""Voice Activity Detection (VAD) with zero-dependency energy default."""

from __future__ import annotations

import math
import struct
from typing import Protocol, runtime_checkable


@runtime_checkable
class VADDetector(Protocol):
    """Frame-level speech probability detector accepting ``s16le`` mono PCM."""

    def speech_probability(self, pcm_bytes: bytes) -> float:
        """Return speech probability in ``[0.0, 1.0]`` for one PCM frame."""
        ...


class EnergyVAD:
    """Fast RMS-energy VAD requiring zero ML dependencies.

    Maps frame RMS amplitude onto ``[0.0, 1.0]`` using a soft sigmoid curve so
    sustained speech registers reliably above barge-in thresholds while quiet
    room noise stays near ``0.0``.
    """

    def __init__(self, *, speech_rms_ref: float = 1200.0) -> None:
        self._speech_rms_ref = max(100.0, speech_rms_ref)

    def speech_probability(self, pcm_bytes: bytes) -> float:
        if len(pcm_bytes) < 2:
            return 0.0
        usable = len(pcm_bytes) - (len(pcm_bytes) % 2)
        sample_count = usable // 2
        if sample_count == 0:
            return 0.0
        samples = struct.unpack(f"<{sample_count}h", pcm_bytes[:usable])
        mean_sq = sum(s * s for s in samples) / sample_count
        rms = math.sqrt(mean_sq)
        if rms <= 50.0:
            return 0.0
        # Normalize cleanly so rms == speech_rms_ref -> ~0.85
        normalized = rms / self._speech_rms_ref
        return max(0.0, min(1.0, normalized / (normalized + 0.18)))
