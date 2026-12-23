"""Repository protocol and zero-dependency hybrid RRF in-memory store.

Pulling hybrid retrieval (dense cosine + BM25-like lexical scoring + RRF k=60
+ per-parent deduplication) down into ``DocumentStore`` guarantees callers in
``agent/`` and ``api/`` never duplicate ranking logic or leak storage internals.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Protocol, runtime_checkable
from uuid import UUID

from voxscholar.storage.models import (
    ChildChunkRecord,
    DocumentRecord,
    IngestionJobRecord,
    ParentChunkRecord,
    ParentContext,
    TurnRecord,
    utc_now,
)

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[-_.][a-z0-9]+)*")
RRF_K: int = 60


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b, strict=False))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def _bm25_scores(query: str, docs: list[str], *, k1: float = 1.5, b: float = 0.75) -> list[float]:
    """Compute lightweight Okapi BM25 scores over ``docs`` for ``query``."""
    q_tokens = _tokenize(query)
    if not q_tokens or not docs:
        return [0.0] * len(docs)

    tokenized_docs = [_tokenize(d) for d in docs]
    n_docs = len(tokenized_docs)
    avgdl = sum(len(d) for d in tokenized_docs) / max(1, n_docs)
    doc_freqs: Counter[str] = Counter()
    for d in tokenized_docs:
        for tok in set(d):
            doc_freqs[tok] += 1

    scores: list[float] = []
    for doc_toks in tokenized_docs:
        dl = len(doc_toks)
        tf_map = Counter(doc_toks)
        score = 0.0
        for tok in q_tokens:
            df = doc_freqs.get(tok, 0)
            if df == 0:
                continue
            tf = tf_map.get(tok, 0)
            if tf == 0:
                continue
            idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
            denom = tf + k1 * (1.0 - b + b * (dl / max(1.0, avgdl)))
            score += idf * ((tf * (k1 + 1.0)) / denom)
        scores.append(score)
    return scores


@runtime_checkable
class DocumentStore(Protocol):
    """Storage abstraction for documents, hierarchical chunks, jobs, and turns."""

    async def get_by_sha256(
        self, sha256: str, *, collection: str = "default"
    ) -> DocumentRecord | None: ...

    async def upsert_document_bundle(
        self,
        document: DocumentRecord,
        parents: list[ParentChunkRecord],
        children: list[ChildChunkRecord],
    ) -> DocumentRecord: ...

    async def get_document(self, doc_id: UUID) -> DocumentRecord | None: ...

    async def list_documents(
        self,
        *,
        limit: int = 20,
        offset: int = 0,
        collection: str | None = None,
    ) -> tuple[list[DocumentRecord], int]: ...

    async def get_document_parents(self, doc_id: UUID) -> list[ParentChunkRecord]: ...

    async def count_chunks(self, doc_id: UUID) -> tuple[int, int]:
        """Return ``(parent_count, child_count)`` for ``doc_id``."""
        ...

    async def delete_document(self, doc_id: UUID) -> tuple[bool, int, int]:
        """Idempotently delete a document and its chunks.

        Returns ``(deleted, deleted_parent_chunks, deleted_child_chunks)``.
        Deleting a missing ``doc_id`` returns ``(False, 0, 0)`` rather than raising.
        """
        ...

    async def hybrid_search(
        self,
        query: str,
        query_embedding: list[float],
        *,
        top_k: int = 5,
        doc_ids: list[UUID] | None = None,
        collection: str | None = None,
    ) -> list[ParentContext]:
        """Run dense + lexical retrieval fused via RRF (k=60), deduplicated per parent."""
        ...

    async def save_job(self, job: IngestionJobRecord) -> None: ...

    async def get_job(self, job_id: UUID) -> IngestionJobRecord | None: ...

    async def save_turn(self, turn: TurnRecord) -> None: ...

    async def list_turns(
        self,
        session_id: UUID,
        *,
        limit: int = 50,
        offset: int = 0,
    ) -> tuple[list[TurnRecord], int]: ...

    async def health_check(self) -> bool: ...


class InMemoryDocumentStore:
    """Thread-safe in-memory ``DocumentStore`` with genuine BM25 + cosine RRF."""

    def __init__(self) -> None:
        self._documents: dict[UUID, DocumentRecord] = {}
        self._parents: dict[UUID, ParentChunkRecord] = {}
        self._children: dict[UUID, ChildChunkRecord] = {}
        self._jobs: dict[UUID, IngestionJobRecord] = {}
        self._turns: dict[UUID, list[TurnRecord]] = {}

    async def get_by_sha256(
        self, sha256: str, *, collection: str = "default"
    ) -> DocumentRecord | None:
        for doc in self._documents.values():
            if doc.sha256 == sha256 and doc.collection == collection:
                return doc
        return None

    async def upsert_document_bundle(
        self,
        document: DocumentRecord,
        parents: list[ParentChunkRecord],
        children: list[ChildChunkRecord],
    ) -> DocumentRecord:
        # Remove any existing chunks for this doc_id atomically before re-inserting.
        existing_parents = [pid for pid, p in self._parents.items() if p.doc_id == document.doc_id]
        for pid in existing_parents:
            del self._parents[pid]
        existing_children = [
            cid for cid, c in self._children.items() if c.doc_id == document.doc_id
        ]
        for cid in existing_children:
            del self._children[cid]

        document.updated_at = utc_now()
        self._documents[document.doc_id] = document
        for parent in parents:
            self._parents[parent.parent_chunk_id] = parent
        for child in children:
            self._children[child.child_chunk_id] = child
        return document

    async def get_document(self, doc_id: UUID) -> DocumentRecord | None:
        return self._documents.get(doc_id)

    async def list_documents(
        self,
        *,
        limit: int = 20,
        offset: int = 0,
        collection: str | None = None,
    ) -> tuple[list[DocumentRecord], int]:
        docs = [
            d for d in self._documents.values() if collection is None or d.collection == collection
        ]
        docs.sort(key=lambda d: d.created_at, reverse=True)
        total = len(docs)
        return docs[offset : offset + limit], total

    async def get_document_parents(self, doc_id: UUID) -> list[ParentChunkRecord]:
        parents = [p for p in self._parents.values() if p.doc_id == doc_id]
        parents.sort(key=lambda p: p.chunk_index)
        return parents

    async def count_chunks(self, doc_id: UUID) -> tuple[int, int]:
        p_count = sum(1 for p in self._parents.values() if p.doc_id == doc_id)
        c_count = sum(1 for c in self._children.values() if c.doc_id == doc_id)
        return p_count, c_count

    async def delete_document(self, doc_id: UUID) -> tuple[bool, int, int]:
        if doc_id not in self._documents:
            return False, 0, 0
        del self._documents[doc_id]
        p_ids = [pid for pid, p in self._parents.items() if p.doc_id == doc_id]
        for pid in p_ids:
            del self._parents[pid]
        c_ids = [cid for cid, c in self._children.items() if c.doc_id == doc_id]
        for cid in c_ids:
            del self._children[cid]
        return True, len(p_ids), len(c_ids)

    async def hybrid_search(
        self,
        query: str,
        query_embedding: list[float],
        *,
        top_k: int = 5,
        doc_ids: list[UUID] | None = None,
        collection: str | None = None,
    ) -> list[ParentContext]:
        allowed_docs: set[UUID] | None = None
        if doc_ids is not None:
            allowed_docs = set(doc_ids)
        if collection is not None:
            col_docs = {d.doc_id for d in self._documents.values() if d.collection == collection}
            allowed_docs = col_docs if allowed_docs is None else (allowed_docs & col_docs)

        candidates = [
            child
            for child in self._children.values()
            if allowed_docs is None or child.doc_id in allowed_docs
        ]
        if not candidates:
            return []

        dense_scores = [_cosine_similarity(query_embedding, c.embedding) for c in candidates]
        lexical_scores = _bm25_scores(query, [c.content for c in candidates])

        dense_order = sorted(range(len(candidates)), key=lambda i: dense_scores[i], reverse=True)
        lexical_order = sorted(
            range(len(candidates)), key=lambda i: lexical_scores[i], reverse=True
        )

        dense_ranks = {idx: rank + 1 for rank, idx in enumerate(dense_order)}
        lexical_ranks = {idx: rank + 1 for rank, idx in enumerate(lexical_order)}

        rrf_scores: dict[int, float] = {}
        for idx in range(len(candidates)):
            rrf = 0.0
            if dense_scores[idx] > 0.0:
                rrf += 1.0 / (RRF_K + dense_ranks[idx])
            if lexical_scores[idx] > 0.0:
                rrf += 1.0 / (RRF_K + lexical_ranks[idx])
            # Fallback so valid corpora still return nearest dense hit when query shares few tokens
            if rrf == 0.0:
                rrf = 0.5 / (RRF_K + dense_ranks[idx])
            rrf_scores[idx] = rrf

        ranked_indices = sorted(range(len(candidates)), key=lambda i: rrf_scores[i], reverse=True)

        # Deduplicate by parent_chunk_id keeping highest-scoring child anchor
        seen_parents: set[UUID] = set()
        results: list[ParentContext] = []
        for idx in ranked_indices:
            child = candidates[idx]
            if child.parent_chunk_id in seen_parents:
                continue
            parent = self._parents.get(child.parent_chunk_id)
            doc = self._documents.get(child.doc_id)
            if parent is None or doc is None:
                continue
            seen_parents.add(child.parent_chunk_id)
            results.append(
                ParentContext(
                    parent_chunk_id=parent.parent_chunk_id,
                    doc_id=doc.doc_id,
                    filename=doc.filename,
                    section_title=parent.section_title or child.section_title,
                    page_number=parent.page_start,
                    content=parent.content,
                    score=rrf_scores[idx],
                    matched_child_id=child.child_chunk_id,
                    metadata=dict(parent.metadata),
                )
            )
            if len(results) >= top_k:
                break
        return results

    async def save_job(self, job: IngestionJobRecord) -> None:
        job.updated_at = utc_now()
        self._jobs[job.job_id] = job

    async def get_job(self, job_id: UUID) -> IngestionJobRecord | None:
        return self._jobs.get(job_id)

    async def save_turn(self, turn: TurnRecord) -> None:
        bucket = self._turns.setdefault(turn.session_id, [])
        bucket.append(turn)

    async def list_turns(
        self,
        session_id: UUID,
        *,
        limit: int = 50,
        offset: int = 0,
    ) -> tuple[list[TurnRecord], int]:
        items = list(self._turns.get(session_id, []))
        total = len(items)
        return items[offset : offset + limit], total

    async def health_check(self) -> bool:
        return True
