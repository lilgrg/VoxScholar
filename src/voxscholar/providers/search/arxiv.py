"""ArXiv Atom API connector using ``httpx`` with bounded timeout."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from urllib.parse import quote_plus

import httpx

from voxscholar.providers.base import SearchHit

_ATOM_NS = {"atom": "http://www.w3.org/2005/Atom"}


class ArxivSearchProvider:
    """Queries the public ArXiv Atom API and normalizes entries to ``SearchHit``."""

    def __init__(self, *, timeout_s: float = 4.0) -> None:
        self._timeout_s = timeout_s

    async def search(self, query: str, *, max_results: int = 5) -> list[SearchHit]:
        cleaned = query.strip()
        if not cleaned or max_results <= 0:
            return []

        url = (
            "https://export.arxiv.org/api/query"
            f"?search_query=all:{quote_plus(cleaned)}&start=0&max_results={max_results}"
        )
        async with httpx.AsyncClient(timeout=self._timeout_s) as client:
            resp = await client.get(url)
            resp.raise_for_status()
            return _parse_arxiv_atom(resp.text)


def _parse_arxiv_atom(xml_payload: str) -> list[SearchHit]:
    root = ET.fromstring(xml_payload)
    hits: list[SearchHit] = []
    for entry in root.findall("atom:entry", _ATOM_NS):
        entry_id = (entry.findtext("atom:id", default="", namespaces=_ATOM_NS) or "").strip()
        title = " ".join(
            (entry.findtext("atom:title", default="", namespaces=_ATOM_NS) or "").split()
        )
        summary = " ".join(
            (entry.findtext("atom:summary", default="", namespaces=_ATOM_NS) or "").split()
        )
        authors = [
            (a.findtext("atom:name", default="", namespaces=_ATOM_NS) or "").strip()
            for a in entry.findall("atom:author", _ATOM_NS)
        ]
        arxiv_id = entry_id.rsplit("/abs/", maxsplit=1)[-1] if "/abs/" in entry_id else entry_id
        if not title or not entry_id:
            continue
        hits.append(
            SearchHit(
                title=title,
                url=entry_id,
                snippet=summary[:600],
                source_type="arxiv",
                page_number=1,
                section_title="Abstract",
                metadata={"arxiv_id": arxiv_id, "authors": [a for a in authors if a]},
            )
        )
    return hits
