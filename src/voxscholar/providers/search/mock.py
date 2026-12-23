"""Mock/no-op external scholarly search provider."""

from __future__ import annotations

import asyncio

from voxscholar.providers.base import SearchHit


class MockSearchProvider:
    """Deterministic external search stub supporting timeout/error simulation."""

    def __init__(
        self,
        *,
        hits: list[SearchHit] | None = None,
        delay_s: float = 0.0,
        raise_error: Exception | None = None,
    ) -> None:
        self._hits = list(hits) if hits else []
        self._delay_s = delay_s
        self._raise_error = raise_error

    async def search(self, query: str, *, max_results: int = 5) -> list[SearchHit]:
        if not query.strip():
            return []
        if self._delay_s > 0.0:
            await asyncio.sleep(self._delay_s)
        if self._raise_error is not None:
            raise self._raise_error
        return self._hits[:max_results]
