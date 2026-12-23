"""Citation resolution and anti-hallucination validator."""

from __future__ import annotations

import re

from voxscholar.agent.state import CitationRecord
from voxscholar.providers.base import SearchHit
from voxscholar.storage.models import ParentContext

_INLINE_LOCAL_CITE_RE = re.compile(r"\[(?P<file>[^,\]]+?),\s*p\.\s*(?P<page>\d+)\]")
_INLINE_ARXIV_CITE_RE = re.compile(r"\[arXiv:(?P<id>[^\]]+)\]", re.IGNORECASE)


def build_provenance_index(
    local_contexts: list[ParentContext],
    external_hits: list[SearchHit],
) -> tuple[dict[str, CitationRecord], dict[str, CitationRecord]]:
    """Build lookup tables for valid local ``filename:page`` and external ``arxiv_id`` refs."""
    local_map: dict[str, CitationRecord] = {}
    for ctx in local_contexts:
        key = f"{ctx.filename.lower()}:{ctx.page_number}"
        if key not in local_map:
            local_map[key] = CitationRecord(
                citation_id=f"c-{len(local_map) + 1}",
                source_type="local",
                doc_id=ctx.doc_id,
                filename=ctx.filename,
                page_number=ctx.page_number,
                section_title=ctx.section_title,
                chunk_id=ctx.matched_child_id or ctx.parent_chunk_id,
                snippet=ctx.content[:240],
            )

    external_map: dict[str, CitationRecord] = {}
    for hit in external_hits:
        arxiv_id = str(hit.metadata.get("arxiv_id", "")).strip()
        if arxiv_id:
            external_map[arxiv_id.lower()] = CitationRecord(
                citation_id=f"e-{len(external_map) + 1}",
                source_type=hit.source_type,
                filename=hit.title,
                page_number=max(1, hit.page_number),
                section_title=hit.section_title,
                url=hit.url,
                snippet=hit.snippet[:240],
            )
    return local_map, external_map


def validate_and_strip_citations(
    markdown: str,
    local_contexts: list[ParentContext],
    external_hits: list[SearchHit],
) -> tuple[str, list[CitationRecord]]:
    """Resolve inline citations against retrieved provenance and strip invalid ones.

    Invariant:
        Every returned ``CitationRecord`` corresponds to a real retrieved
        ``ParentContext`` or ``SearchHit``. Fabricated citations are removed
        from ``markdown`` cleanly rather than passed to the user.
    """
    local_map, external_map = build_provenance_index(local_contexts, external_hits)
    verified: dict[str, CitationRecord] = {}

    def _replace_local(match: re.Match[str]) -> str:
        filename = match.group("file").strip()
        page = int(match.group("page"))
        rec = local_map.get(f"{filename.lower()}:{page}")
        if rec is None:
            return ""
        verified[rec.citation_id] = rec
        return f"[{rec.filename}, p. {rec.page_number}]"

    def _replace_arxiv(match: re.Match[str]) -> str:
        arxiv_id = match.group("id").strip()
        rec = external_map.get(arxiv_id.lower())
        if rec is None:
            return ""
        verified[rec.citation_id] = rec
        return f"[arXiv:{arxiv_id}]"

    cleaned = _INLINE_LOCAL_CITE_RE.sub(_replace_local, markdown)
    cleaned = _INLINE_ARXIV_CITE_RE.sub(_replace_arxiv, cleaned)
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    cleaned = re.sub(r"\s+([.,;:])", r"\1", cleaned)
    return cleaned.strip(), list(verified.values())
