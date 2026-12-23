"""Local ``sentence-transformers`` embedding adapter (optional ``ml`` extra).

Imports ``sentence_transformers`` lazily so base installs without PyTorch stay
lightweight and fast to import.
"""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from typing import Any


class LocalSentenceTransformerEmbeddingProvider:
    """Wraps a local SentenceTransformer model behind ``EmbeddingProvider``."""

    def __init__(
        self,
        *,
        model_name: str = "BAAI/bge-base-en-v1.5",
        dim: int = 768,
    ) -> None:
        self._model_name = model_name
        self._dim = dim
        self._model: Any = None

    def _load_model(self) -> Any:
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as exc:
                raise RuntimeError(
                    "sentence-transformers is not installed. Install with: "
                    "uv pip install -e '.[ml]'"
                ) from exc
            self._model = SentenceTransformer(self._model_name)
        return self._model

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def dim(self) -> int:
        return self._dim

    def _encode_sync(self, texts: list[str]) -> list[list[float]]:
        model = self._load_model()
        vectors = model.encode(texts, normalize_embeddings=True)
        result = [list(map(float, row)) for row in vectors]
        if result and len(result[0]) != self._dim:
            raise ValueError(
                f"Embedding dimension mismatch for {self._model_name}: "
                f"expected {self._dim}, got {len(result[0])}"
            )
        return result

    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        return await asyncio.to_thread(self._encode_sync, list(texts))

    async def embed_query(self, text: str) -> list[float]:
        vectors = await asyncio.to_thread(self._encode_sync, [text])
        return vectors[0]
