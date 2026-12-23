"""Provider composition root building concrete adapters from ``Settings``.

Fail-fast invariant:
    Unknown provider modes or mismatched embedding dimensions raise ``ValueError``
    at startup rather than surfacing mid-turn during a user's voice session.
"""

from __future__ import annotations

from dataclasses import dataclass

from voxscholar.config import Settings
from voxscholar.providers.base import (
    EmbeddingProvider,
    ExternalSearchProvider,
    LLMProvider,
    STTProvider,
    TTSProvider,
)
from voxscholar.providers.embedding.local_st import LocalSentenceTransformerEmbeddingProvider
from voxscholar.providers.embedding.mock import MockEmbeddingProvider
from voxscholar.providers.llm.mock import MockLLMProvider
from voxscholar.providers.llm.ollama import OllamaLLMProvider
from voxscholar.providers.llm.openai import OpenAILLMProvider
from voxscholar.providers.search.arxiv import ArxivSearchProvider
from voxscholar.providers.search.mock import MockSearchProvider
from voxscholar.providers.stt.faster_whisper import FasterWhisperSTTProvider
from voxscholar.providers.stt.mock import MockSTTProvider
from voxscholar.providers.tts.kokoro import KokoroTTSProvider
from voxscholar.providers.tts.mock import MockTTSProvider


@dataclass(frozen=True, slots=True)
class ProviderBundle:
    """All runtime AI/ML provider adapters wired for an application instance."""

    llm: LLMProvider
    embedding: EmbeddingProvider
    stt: STTProvider
    tts: TTSProvider
    search: ExternalSearchProvider
    names: dict[str, str]


def build_llm_provider(settings: Settings) -> LLMProvider:
    """Construct the configured ``LLMProvider`` adapter."""
    mode = settings.LLM_PROVIDER
    if mode == "mock":
        return MockLLMProvider()
    if mode == "ollama":
        return OllamaLLMProvider(
            base_url=settings.OLLAMA_BASE_URL,
            model_name=settings.LLM_MODEL,
            timeout_s=settings.LLM_REQUEST_TIMEOUT_S,
        )
    if mode == "openai":
        return OpenAILLMProvider(
            api_key=settings.OPENAI_API_KEY or "",
            model_name=settings.LLM_MODEL,
            timeout_s=settings.LLM_REQUEST_TIMEOUT_S,
        )
    raise ValueError(f"Unsupported LLM_PROVIDER: {mode!r}")


def build_embedding_provider(settings: Settings) -> EmbeddingProvider:
    """Construct the configured ``EmbeddingProvider`` and verify its dimensionality."""
    mode = settings.EMBEDDING_PROVIDER
    if settings.EMBEDDING_DIM <= 0:
        raise ValueError(f"EMBEDDING_DIM must be positive, got {settings.EMBEDDING_DIM}")
    if mode == "mock":
        provider: EmbeddingProvider = MockEmbeddingProvider(
            model_name=f"mock-{settings.EMBEDDING_MODEL}",
            dim=settings.EMBEDDING_DIM,
        )
    elif mode == "local_st":
        provider = LocalSentenceTransformerEmbeddingProvider(
            model_name=settings.EMBEDDING_MODEL,
            dim=settings.EMBEDDING_DIM,
        )
    else:
        raise ValueError(f"Unsupported EMBEDDING_PROVIDER: {mode!r}")

    if provider.dim != settings.EMBEDDING_DIM:
        raise ValueError(
            f"Embedding provider dim ({provider.dim}) does not match "
            f"EMBEDDING_DIM ({settings.EMBEDDING_DIM})"
        )
    return provider


def build_stt_provider(settings: Settings) -> STTProvider:
    """Construct the configured ``STTProvider`` adapter."""
    mode = settings.STT_PROVIDER
    if mode == "mock":
        return MockSTTProvider()
    if mode == "faster_whisper":
        return FasterWhisperSTTProvider(
            model_size=settings.STT_MODEL,
            device=settings.STT_DEVICE,
            compute_type=settings.STT_COMPUTE_TYPE,
        )
    raise ValueError(f"Unsupported STT_PROVIDER: {mode!r}")


def build_tts_provider(settings: Settings) -> TTSProvider:
    """Construct the configured ``TTSProvider`` adapter."""
    mode = settings.TTS_PROVIDER
    if mode == "mock":
        return MockTTSProvider(sample_rate_hz=settings.SAMPLE_RATE_HZ)
    if mode == "kokoro":
        return KokoroTTSProvider(
            default_voice=settings.TTS_VOICE,
            sample_rate_hz=settings.SAMPLE_RATE_HZ,
        )
    raise ValueError(f"Unsupported TTS_PROVIDER: {mode!r}")


def build_search_provider(settings: Settings) -> ExternalSearchProvider:
    """Construct the configured ``ExternalSearchProvider`` adapter."""
    mode = settings.SEARCH_PROVIDER
    if mode == "none":
        return MockSearchProvider()
    if mode == "arxiv":
        return ArxivSearchProvider(timeout_s=settings.EXTERNAL_SEARCH_TIMEOUT_S)
    raise ValueError(f"Unsupported SEARCH_PROVIDER: {mode!r}")


def build_providers(settings: Settings) -> ProviderBundle:
    """Build and validate the complete provider bundle from ``settings``."""
    llm = build_llm_provider(settings)
    embedding = build_embedding_provider(settings)
    stt = build_stt_provider(settings)
    tts = build_tts_provider(settings)
    search = build_search_provider(settings)
    return ProviderBundle(
        llm=llm,
        embedding=embedding,
        stt=stt,
        tts=tts,
        search=search,
        names={
            "llm": settings.LLM_PROVIDER,
            "embedding": settings.EMBEDDING_PROVIDER,
            "stt": settings.STT_PROVIDER,
            "tts": settings.TTS_PROVIDER,
            "search": settings.SEARCH_PROVIDER,
        },
    )
