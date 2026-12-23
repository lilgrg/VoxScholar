"""Abstract provider protocols and canonical DTOs for VoxScholar.

Architectural invariant (strict provider isolation):
    No module outside ``src/voxscholar/providers/`` may import third-party AI/ML
    SDKs directly. Callers depend exclusively on these ``@runtime_checkable``
    ``Protocol`` contracts and immutable DTOs.

Audio invariant:
    All PCM buffers crossing ``STTProvider`` and ``TTSProvider`` boundaries use
    VoxScholar's canonical internal audio format: **16,000 Hz, 16-bit signed
    little-endian (``s16le``), mono PCM**. Concrete adapters whose native sample
    rate differs (e.g., Kokoro's 24 kHz) MUST resample internally before
    returning or after receiving bytes.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol, runtime_checkable

from voxscholar.config import CANONICAL_SAMPLE_RATE_HZ


@dataclass(frozen=True, slots=True)
class TranscriptResult:
    """Final or partial speech-to-text transcription output.

    Attributes:
        text: Decoded utterance text (stripped; empty string if silence/noise).
        language: ISO-639-1 language code detected or configured (e.g., ``"en"``).
        confidence: Normalized confidence score in ``[0.0, 1.0]``.
        is_final: True once the utterance boundary is finalized.
        duration_ms: Wall-clock transcription duration in milliseconds (>= 0).
    """

    text: str
    language: str = "en"
    confidence: float = 1.0
    is_final: bool = True
    duration_ms: int = 0


@dataclass(frozen=True, slots=True)
class AudioChunk:
    """One chunk of canonical mono ``s16le`` PCM audio emitted by TTS.

    Attributes:
        pcm_bytes: Raw 16-bit signed little-endian mono PCM bytes. Length MUST
            be an even number of bytes (2 bytes per sample).
        sample_rate_hz: Sample rate in Hz. Canonical default is ``16000``.
        seq: Zero-based monotonic chunk index within a single synthesis stream.
        is_final: True on the last chunk of the synthesized segment.
    """

    pcm_bytes: bytes
    sample_rate_hz: int = CANONICAL_SAMPLE_RATE_HZ
    seq: int = 0
    is_final: bool = False


@dataclass(frozen=True, slots=True)
class SearchHit:
    """Normalized external scholarly or web retrieval hit.

    Attributes:
        title: Document or paper title.
        url: Canonical external URL (e.g., ``https://arxiv.org/abs/...``).
        snippet: Relevant excerpt or abstract text used for grounding.
        source_type: Origin connector identifier.
        page_number: Best-effort 1-indexed page anchor (defaults to ``1``).
        section_title: Optional heading or section label.
        score: Optional normalized relevance score in ``[0.0, 1.0]``.
        metadata: Connector-specific provenance (authors, year, arXiv ID).
    """

    title: str
    url: str
    snippet: str
    source_type: Literal["arxiv", "semantic_scholar", "web"] = "arxiv"
    page_number: int = 1
    section_title: str | None = None
    score: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@runtime_checkable
class LLMProvider(Protocol):
    """Text generation interface hiding vendor SDKs, retries, and timeouts."""

    @property
    def model_name(self) -> str:
        """Identifier of the backing model (logged in traces & eval runs)."""
        ...

    async def generate(
        self,
        prompt: str,
        *,
        system_prompt: str | None = None,
        temperature: float = 0.0,
        max_tokens: int | None = None,
        json_mode: bool = False,
    ) -> str:
        """Generate a complete response string for ``prompt``.

        Implementations MUST respect configured request timeouts and MUST NOT
        block the asyncio event loop.
        """
        ...

    async def stream(
        self,
        prompt: str,
        *,
        system_prompt: str | None = None,
        temperature: float = 0.0,
    ) -> AsyncIterator[str]:
        """Yield incremental text deltas as they are produced by the model."""
        ...


@runtime_checkable
class EmbeddingProvider(Protocol):
    """Dense vector embedding interface for hierarchical chunk indexing & search."""

    @property
    def model_name(self) -> str:
        """Canonical embedding model identifier (e.g., ``BAAI/bge-base-en-v1.5``)."""
        ...

    @property
    def dim(self) -> int:
        """Fixed output vector dimensionality (canonical default: ``768``)."""
        ...

    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed a batch of document passages preserving input order.

        Invariant:
            Returns ``len(texts)`` vectors, each of exact length ``self.dim``.
            Empty input returns ``[]`` without invoking remote APIs.
        """
        ...

    async def embed_query(self, text: str) -> list[float]:
        """Embed a single retrieval query into a vector of length ``self.dim``."""
        ...


@runtime_checkable
class STTProvider(Protocol):
    """Speech-to-text adapter accepting canonical 16 kHz ``s16le`` mono PCM."""

    async def transcribe(
        self,
        pcm_bytes: bytes,
        *,
        sample_rate_hz: int = CANONICAL_SAMPLE_RATE_HZ,
        language: str = "en",
    ) -> TranscriptResult:
        """Transcribe a finalized utterance buffer.

        Args:
            pcm_bytes: Raw 16-bit signed LE mono PCM bytes.
            sample_rate_hz: Input sample rate in Hz (default ``16000``).
            language: Expected ISO-639-1 language hint.

        Edge cases:
            Empty ``pcm_bytes`` returns ``TranscriptResult(text="")`` cleanly
            instead of raising.
        """
        ...


@runtime_checkable
class TTSProvider(Protocol):
    """Text-to-speech adapter emitting canonical 16 kHz ``s16le`` mono PCM chunks."""

    @property
    def sample_rate_hz(self) -> int:
        """Output PCM sample rate in Hz (canonical default: ``16000``)."""
        ...

    async def synthesize_stream(
        self,
        text: str,
        *,
        voice: str | None = None,
    ) -> AsyncIterator[AudioChunk]:
        """Stream PCM audio chunks for sanitized, Markdown-free ``text``.

        Invariants:
            - Callers MUST sanitize ``text`` before calling (zero Markdown).
            - Implementations resample native output to ``self.sample_rate_hz``
              and set ``is_final=True`` on the final yielded ``AudioChunk``.
            - Blank/whitespace-only ``text`` yields zero chunks cleanly.
        """
        ...


@runtime_checkable
class ExternalSearchProvider(Protocol):
    """Optional external scholarly/web search connector (ArXiv, Tavily, none)."""

    async def search(
        self,
        query: str,
        *,
        max_results: int = 5,
    ) -> list[SearchHit]:
        """Execute a bounded external search and return normalized hits.

        Edge cases:
            Blank queries or disabled search connectors return ``[]``.
            Timeouts and transient upstream failures should degrade cleanly or
            raise a typed provider error without hanging the turn loop.
        """
        ...
