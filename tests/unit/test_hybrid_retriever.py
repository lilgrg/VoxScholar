"""Unit tests for InMemoryDocumentStore hybrid dense + BM25 RRF retrieval."""

from __future__ import annotations

from uuid import uuid4

import pytest

from voxscholar.ingestion.pipeline import DocumentIngestor
from voxscholar.providers.embedding.mock import MockEmbeddingProvider
from voxscholar.storage.models import ChildChunkRecord, DocumentRecord, ParentChunkRecord
from voxscholar.storage.repository import InMemoryDocumentStore


@pytest.mark.unit
async def test_hybrid_search_empty_corpus_returns_empty(
    store: InMemoryDocumentStore,
    mock_embedding: MockEmbeddingProvider,
) -> None:
    q_vec = await mock_embedding.embed_query("consensus election timeout")
    results = await store.hybrid_search("consensus election timeout", q_vec, top_k=5)
    assert results == []


@pytest.mark.unit
async def test_hybrid_search_ranks_relevant_document_first(
    ingestor: DocumentIngestor,
    store: InMemoryDocumentStore,
    mock_embedding: MockEmbeddingProvider,
) -> None:
    await ingestor.ingest_bytes(
        "raft.md",
        b"# Consensus\nRaft leader election timeout is 150 ms to 300 ms.\n",
    )
    await ingestor.ingest_bytes(
        "cooking.md",
        b"# Pasta\nBoil salted water for ten minutes and drain spaghetti.\n",
    )

    query = "What is the Raft election timeout?"
    q_vec = await mock_embedding.embed_query(query)
    hits = await store.hybrid_search(query, q_vec, top_k=2)

    assert len(hits) == 2
    assert hits[0].filename == "raft.md"
    assert hits[0].score >= hits[1].score
    assert hits[0].page_number == 1


@pytest.mark.unit
async def test_hybrid_search_respects_doc_id_and_collection_filters(
    ingestor: DocumentIngestor,
    store: InMemoryDocumentStore,
    mock_embedding: MockEmbeddingProvider,
) -> None:
    r1 = await ingestor.ingest_bytes(
        "alpha.md",
        b"# Alpha\nDistributed log compaction triggers at 128 MB.\n",
        collection="engineering",
    )
    await ingestor.ingest_bytes(
        "beta.md",
        b"# Beta\nDistributed log compaction triggers at 256 MB.\n",
        collection="archive",
    )

    query = "log compaction threshold"
    q_vec = await mock_embedding.embed_query(query)

    filtered_by_doc = await store.hybrid_search(
        query,
        q_vec,
        top_k=5,
        doc_ids=[r1.document.doc_id],
    )
    assert len(filtered_by_doc) == 1
    assert filtered_by_doc[0].doc_id == r1.document.doc_id

    filtered_by_col = await store.hybrid_search(
        query,
        q_vec,
        top_k=5,
        collection="archive",
    )
    assert len(filtered_by_col) == 1
    assert filtered_by_col[0].filename == "beta.md"


@pytest.mark.unit
async def test_hybrid_search_deduplicates_per_parent(
    store: InMemoryDocumentStore,
    mock_embedding: MockEmbeddingProvider,
) -> None:
    doc_id = uuid4()
    parent_id = uuid4()
    doc = DocumentRecord(
        doc_id=doc_id,
        filename="multi_child.md",
        mime_type="text/markdown",
        sha256="abc123",
        size_bytes=100,
        page_count=1,
    )
    parent = ParentChunkRecord(
        parent_chunk_id=parent_id,
        doc_id=doc_id,
        section_title="Chunking",
        content="Full parent context mentioning BGE embeddings and HNSW index.",
        page_start=1,
        page_end=1,
        token_count=9,
        chunk_index=0,
    )
    vecs = await mock_embedding.embed_documents(
        [
            "BGE embeddings produce 768-dimensional vectors.",
            "HNSW index uses cosine distance with BGE embeddings.",
        ]
    )
    children = [
        ChildChunkRecord(
            child_chunk_id=uuid4(),
            parent_chunk_id=parent_id,
            doc_id=doc_id,
            content="BGE embeddings produce 768-dimensional vectors.",
            embedding=vecs[0],
            page_number=1,
            section_title="Chunking",
            token_count=5,
            chunk_index=0,
        ),
        ChildChunkRecord(
            child_chunk_id=uuid4(),
            parent_chunk_id=parent_id,
            doc_id=doc_id,
            content="HNSW index uses cosine distance with BGE embeddings.",
            embedding=vecs[1],
            page_number=1,
            section_title="Chunking",
            token_count=7,
            chunk_index=1,
        ),
    ]
    await store.upsert_document_bundle(doc, [parent], children)

    q_vec = await mock_embedding.embed_query("BGE embeddings HNSW")
    hits = await store.hybrid_search("BGE embeddings HNSW", q_vec, top_k=5)
    assert len(hits) == 1
    assert hits[0].parent_chunk_id == parent_id


@pytest.mark.unit
async def test_delete_document_is_idempotent_when_absent(
    ingestor: DocumentIngestor,
    store: InMemoryDocumentStore,
) -> None:
    missing_id = uuid4()
    deleted, p_del, c_del = await store.delete_document(missing_id)
    assert (deleted, p_del, c_del) == (False, 0, 0)

    res = await ingestor.ingest_bytes("temp.md", b"# Temp\nTemporary document content.\n")
    doc_id = res.document.doc_id

    first = await store.delete_document(doc_id)
    assert first[0] is True
    assert first[1] >= 1
    assert first[2] >= 1

    second = await store.delete_document(doc_id)
    assert second == (False, 0, 0)
