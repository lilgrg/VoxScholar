"""Provider interfaces and canonical DTOs for swappable AI/ML backends."""

from voxscholar.providers.base import (
    AudioChunk,
    EmbeddingProvider,
    ExternalSearchProvider,
    LLMProvider,
    SearchHit,
    STTProvider,
    TranscriptResult,
    TTSProvider,
)

__all__ = [
    "AudioChunk",
    "EmbeddingProvider",
    "ExternalSearchProvider",
    "LLMProvider",
    "SearchHit",
    "STTProvider",
    "TTSProvider",
    "TranscriptResult",
]
