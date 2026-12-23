"""Unit tests for citation resolution and anti-hallucination stripping."""

from __future__ import annotations

from uuid import uuid4

import pytest

from voxscholar.agent.citations import validate_and_strip_citations
from voxscholar.providers.base import SearchHit
from voxscholar.storage.models import ParentContext


def _make_context(filename: str, page: int, content: str = "evidence text") -> ParentContext:
    return ParentContext(
        parent_chunk_id=uuid4(),
        doc_id=uuid4(),
        filename=filename,
        section_title="Section 1",
        page_number=page,
        content=content,
        score=0.9,
        matched_child_id=uuid4(),
    )


@pytest.mark.unit
def test_valid_local_citation_resolves_and_preserves_provenance() -> None:
    ctx = _make_context("rag_pipeline_rfc.md", 2, "Overlap is capped at 64 tokens.")
    markdown = "Overlap is 64 tokens [rag_pipeline_rfc.md, p. 2]."

    cleaned, citations = validate_and_strip_citations(markdown, [ctx], [])
    assert cleaned == "Overlap is 64 tokens [rag_pipeline_rfc.md, p. 2]."
    assert len(citations) == 1
    assert citations[0].source_type == "local"
    assert citations[0].filename == "rag_pipeline_rfc.md"
    assert citations[0].page_number == 2
    assert citations[0].doc_id == ctx.doc_id
    assert citations[0].chunk_id == ctx.matched_child_id


@pytest.mark.unit
def test_hallucinated_document_citation_is_stripped() -> None:
    ctx = _make_context("real_doc.md", 1)
    markdown = "Claim A [real_doc.md, p. 1]. Fabricated [ghost_paper.pdf, p. 99]."

    cleaned, citations = validate_and_strip_citations(markdown, [ctx], [])
    assert "ghost_paper.pdf" not in cleaned
    assert "[real_doc.md, p. 1]" in cleaned
    assert len(citations) == 1
    assert citations[0].filename == "real_doc.md"


@pytest.mark.unit
def test_mismatched_page_is_stripped_strictly() -> None:
    ctx = _make_context("spec.md", 1)
    markdown = "See spec [spec.md, p. 42]."

    cleaned, citations = validate_and_strip_citations(markdown, [ctx], [])
    assert cleaned == "See spec."
    assert citations == []


@pytest.mark.unit
def test_valid_and_invalid_arxiv_citations() -> None:
    hit = SearchHit(
        title="Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks",
        url="https://arxiv.org/abs/2005.11401",
        snippet="RAG combines parametric and non-parametric memory.",
        source_type="arxiv",
        page_number=1,
        metadata={"arxiv_id": "2005.11401"},
    )
    markdown = "RAG was proposed in [arXiv:2005.11401] and not in [arXiv:9999.99999]."

    cleaned, citations = validate_and_strip_citations(markdown, [], [hit])
    assert "[arXiv:2005.11401]" in cleaned
    assert "9999.99999" not in cleaned
    assert len(citations) == 1
    assert citations[0].source_type == "arxiv"
    assert citations[0].url == "https://arxiv.org/abs/2005.11401"
