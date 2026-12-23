"""Unit tests for hierarchical chunking, parsing, and DocumentIngestor."""

from __future__ import annotations

import pytest

from voxscholar.ingestion.chunker import build_hierarchical_chunks
from voxscholar.ingestion.parser import parse_markdown_or_text
from voxscholar.ingestion.pipeline import (
    DocumentIngestor,
    IngestionValidationError,
    validate_upload,
)
from voxscholar.storage.repository import InMemoryDocumentStore


@pytest.mark.unit
def test_parse_markdown_preserves_headings_pages_and_tables() -> None:
    md = (
        b"# Section One\n"
        b"First page body text.\n\n"
        b"| ColA | ColB |\n"
        b"| --- | --- |\n"
        b"| 1 | 2 |\n"
        b"\f"
        b"## Section Two\n"
        b"Second page body text.\n"
    )
    parsed = parse_markdown_or_text("spec.md", md, "text/markdown")

    assert parsed.filename == "spec.md"
    assert parsed.page_count == 2
    assert parsed.tables_extracted == 1
    assert len(parsed.sections) == 2
    assert parsed.sections[0].section_title == "Section One"
    assert parsed.sections[0].page_start == 1
    assert parsed.sections[0].tables_count == 1
    assert parsed.sections[1].section_title == "Section Two"
    assert parsed.sections[1].page_start == 2


@pytest.mark.unit
def test_chunker_links_parents_and_children_and_preserves_metadata() -> None:
    words = " ".join(f"word{i}" for i in range(120))
    md = f"# Intro\n{words}\n".encode()
    parsed = parse_markdown_or_text("long.md", md, "text/markdown")

    parents, children = build_hierarchical_chunks(
        parsed,
        parent_target_tokens=80,
        child_target_tokens=30,
        child_overlap_tokens=10,
    )

    assert len(parents) == 2
    assert len(children) >= 4
    for p in parents:
        assert p.metadata["filename"] == "long.md"
        assert p.section_title == "Intro"
        assert p.page_start == 1
    for c in children:
        assert 0 <= c.parent_index < len(parents)
        assert c.metadata["filename"] == "long.md"
        assert c.section_title == "Intro"
        assert c.page_number == 1
        assert c.token_count > 0


@pytest.mark.unit
def test_chunker_repeats_table_header_across_split_children() -> None:
    rows = "\n".join(f"| row{i} | val{i} |" for i in range(40))
    md = f"# Data Table\n| Key | Value |\n| --- | --- |\n{rows}\n".encode()
    parsed = parse_markdown_or_text("tables.md", md, "text/markdown")

    parents, children = build_hierarchical_chunks(
        parsed,
        parent_target_tokens=500,
        child_target_tokens=40,
        child_overlap_tokens=5,
    )
    assert len(parents) == 1
    assert len(children) > 1
    for child in children:
        assert "| Key | Value |" in child.content


@pytest.mark.unit
async def test_ingestor_sha256_idempotent_deduplication(
    ingestor: DocumentIngestor,
    store: InMemoryDocumentStore,
) -> None:
    payload = b"# Architecture\nChild chunks target 384 tokens with 64 overlap.\n"
    first = await ingestor.ingest_bytes("arch.md", payload, collection="default")
    second = await ingestor.ingest_bytes("arch_copy.md", payload, collection="default")

    assert first.deduplicated is False
    assert second.deduplicated is True
    assert second.document.doc_id == first.document.doc_id
    assert second.document.sha256 == first.document.sha256
    assert second.job.stage_detail == "deduplicated"
    assert second.job.parent_chunks == first.job.parent_chunks
    assert second.job.child_chunks == first.job.child_chunks

    docs, total = await store.list_documents()
    assert total == 1
    assert len(docs) == 1


@pytest.mark.unit
async def test_ingestor_allows_same_sha256_in_different_collections(
    ingestor: DocumentIngestor,
) -> None:
    payload = b"# Shared\nContent available in two collections.\n"
    r1 = await ingestor.ingest_bytes("doc.md", payload, collection="alpha")
    r2 = await ingestor.ingest_bytes("doc.md", payload, collection="beta")
    assert r1.deduplicated is False
    assert r2.deduplicated is False
    assert r1.document.doc_id != r2.document.doc_id


@pytest.mark.unit
def test_validate_upload_rejects_unsupported_extension() -> None:
    with pytest.raises(IngestionValidationError) as exc_info:
        validate_upload("malware.exe", b"MZ...", max_size_bytes=1024)
    assert exc_info.value.code == "UNSUPPORTED_MEDIA_TYPE"
    assert exc_info.value.status_code == 415


@pytest.mark.unit
def test_validate_upload_rejects_invalid_pdf_magic_bytes() -> None:
    with pytest.raises(IngestionValidationError) as exc_info:
        validate_upload("fake.pdf", b"not a real pdf", max_size_bytes=1024)
    assert exc_info.value.code == "INVALID_PDF_MAGIC_BYTES"
    assert exc_info.value.status_code == 422


@pytest.mark.unit
def test_validate_upload_rejects_empty_and_oversized_files() -> None:
    with pytest.raises(IngestionValidationError) as empty_exc:
        validate_upload("empty.md", b"", max_size_bytes=1024)
    assert empty_exc.value.code == "EMPTY_DOCUMENT"
    assert empty_exc.value.status_code == 422

    with pytest.raises(IngestionValidationError) as size_exc:
        validate_upload("big.txt", b"a" * 2048, max_size_bytes=1024)
    assert size_exc.value.code == "PAYLOAD_TOO_LARGE"
    assert size_exc.value.status_code == 413


@pytest.mark.unit
def test_validate_upload_accepts_valid_pdf_magic_bytes() -> None:
    mime = validate_upload("paper.pdf", b"%PDF-1.7\n%content", max_size_bytes=1024)
    assert mime == "application/pdf"
