"""Deterministic local mock embedding provider using hashed n-gram projections.

Why hashed token + character-trigram projections instead of random vectors:
    Random vectors make hybrid retrieval tests meaningless because unrelated and
    identical passages get random cosine scores. Projecting lowercased tokens
    (and character trigrams for light morphological robustness) into a fixed
    ``dim``-dimensional L2-normalized float32 vector ensures semantic overlap
    correlates monotonically with cosine similarity with zero ML dependencies.
"""

from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Sequence

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[-_.][a-z0-9]+)*")
_STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "how",
        "in",
        "is",
        "it",
        "of",
        "on",
        "or",
        "that",
        "the",
        "this",
        "to",
        "was",
        "what",
        "when",
        "where",
        "which",
        "why",
        "with",
        "does",
        "do",
        "would",
    }
)


def _hash_feature(feature: str, dim: int) -> tuple[int, float]:
    """Deterministically map a feature string to ``(bucket, sign)``."""
    digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
    raw = int.from_bytes(digest, "big")
    bucket = raw % dim
    sign = 1.0 if ((raw >> 63) & 1) == 0 else -1.0
    return bucket, sign


def _embed_text(text: str, dim: int) -> list[float]:
    vec = [0.0] * dim
    lowered = text.lower()
    tokens = _TOKEN_RE.findall(lowered)
    if not tokens:
        return vec

    for tok in tokens:
        weight = 0.25 if tok in _STOPWORDS else 1.0
        idx, sign = _hash_feature(f"tok:{tok}", dim)
        vec[idx] += sign * weight
        # Light subword sensitivity for hyphenated/numeric identifiers (e.g., bge-base-en-v1.5)
        if len(tok) >= 4:
            for i in range(len(tok) - 2):
                g_idx, g_sign = _hash_feature(f"tri:{tok[i : i + 3]}", dim)
                vec[g_idx] += g_sign * (0.2 * weight)

    norm = math.sqrt(sum(v * v for v in vec))
    if norm > 0.0:
        inv = 1.0 / norm
        vec = [v * inv for v in vec]
    return vec


class MockEmbeddingProvider:
    """Zero-dependency deterministic ``EmbeddingProvider`` for dev/CI/evals."""

    def __init__(self, *, model_name: str = "mock-bge-base-en-v1.5", dim: int = 768) -> None:
        if dim <= 0:
            raise ValueError(f"Embedding dimension must be positive, got {dim}")
        self._model_name = model_name
        self._dim = dim

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def dim(self) -> int:
        return self._dim

    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        return [_embed_text(text, self._dim) for text in texts]

    async def embed_query(self, text: str) -> list[float]:
        return _embed_text(text, self._dim)
