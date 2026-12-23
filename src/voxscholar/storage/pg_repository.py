"""Production PostgreSQL 16 + ``pgvector`` HNSW + ``tsvector`` RRF repository.

Implements the same ``DocumentStore`` protocol as ``InMemoryDocumentStore`` and
matches the canonical DDL in ``docker/init-db/002_schema.sql`` column-for-column.
All SQLAlchemy/asyncpg imports stay lazy so zero-dependency dev/test runs do not
require PostgreSQL wheels.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any
from uuid import UUID

from voxscholar.storage.models import (
    ChildChunkRecord,
    DocumentRecord,
    IngestionJobRecord,
    ParentChunkRecord,
    ParentContext,
    TurnRecord,
)
from voxscholar.storage.repository import RRF_K


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _normalize_doc_status(status: str) -> str:
    """Map legacy in-memory ``ready`` label onto canonical Postgres enum ``indexed``."""
    return "indexed" if status == "ready" else status


class PostgresDocumentStore:
    """Async PostgreSQL ``DocumentStore`` executing hybrid RRF (k=60) in SQL."""

    def __init__(self, engine: Any) -> None:
        self._engine = engine

    async def get_by_sha256(
        self, sha256: str, *, collection: str = "default"
    ) -> DocumentRecord | None:
        from sqlalchemy import text

        sql = text(
            """
            SELECT id, filename, mime_type, file_hash, file_size_bytes, page_count,
                   status, metadata, created_at, updated_at
            FROM documents
            WHERE file_hash = :file_hash
              AND deleted_at IS NULL
              AND COALESCE(metadata->>'collection', 'default') = :collection
            LIMIT 1
            """
        )
        async with self._engine.connect() as conn:
            row = (
                (await conn.execute(sql, {"file_hash": sha256, "collection": collection}))
                .mappings()
                .first()
            )
        return _row_to_document(row) if row else None

    async def upsert_document_bundle(
        self,
        document: DocumentRecord,
        parents: list[ParentChunkRecord],
        children: list[ChildChunkRecord],
    ) -> DocumentRecord:
        from sqlalchemy import text

        doc_meta = dict(document.metadata)
        doc_meta.setdefault("collection", document.collection)

        async with self._engine.begin() as conn:
            await conn.execute(
                text(
                    """
                    INSERT INTO documents (
                        id, file_hash, filename, mime_type, file_size_bytes,
                        page_count, status, metadata, created_at, updated_at
                    ) VALUES (
                        :id, :file_hash, :filename, :mime_type, :file_size_bytes,
                        :page_count, CAST(:status AS document_status),
                        CAST(:metadata AS jsonb), :created_at, :updated_at
                    )
                    ON CONFLICT (id) DO UPDATE SET
                        filename = EXCLUDED.filename,
                        page_count = EXCLUDED.page_count,
                        status = EXCLUDED.status,
                        metadata = EXCLUDED.metadata,
                        updated_at = NOW()
                    """
                ),
                {
                    "id": document.doc_id,
                    "file_hash": document.sha256,
                    "filename": document.filename,
                    "mime_type": document.mime_type,
                    "file_size_bytes": document.size_bytes,
                    "page_count": document.page_count,
                    "status": _normalize_doc_status(document.status),
                    "metadata": json.dumps(doc_meta),
                    "created_at": document.created_at,
                    "updated_at": document.updated_at,
                },
            )
            await conn.execute(
                text("DELETE FROM parent_chunks WHERE doc_id = :doc_id"),
                {"doc_id": document.doc_id},
            )

            for parent in parents:
                await conn.execute(
                    text(
                        """
                        INSERT INTO parent_chunks (
                            id, doc_id, parent_index, filename, page_start, page_end,
                            section_title, content_markdown, content_plain,
                            token_count, content_hash, metadata
                        ) VALUES (
                            :id, :doc_id, :parent_index, :filename, :page_start, :page_end,
                            :section_title, :content_markdown, :content_plain,
                            :token_count, :content_hash, CAST(:metadata AS jsonb)
                        )
                        """
                    ),
                    {
                        "id": parent.parent_chunk_id,
                        "doc_id": parent.doc_id,
                        "parent_index": parent.chunk_index,
                        "filename": document.filename,
                        "page_start": parent.page_start,
                        "page_end": parent.page_end,
                        "section_title": parent.section_title,
                        "content_markdown": parent.content,
                        "content_plain": parent.content,
                        "token_count": max(1, parent.token_count),
                        "content_hash": _sha256_text(parent.content),
                        "metadata": json.dumps(parent.metadata),
                    },
                )

            for child in children:
                vec_literal = "[" + ",".join(f"{x:.6f}" for x in child.embedding) + "]"
                await conn.execute(
                    text(
                        """
                        INSERT INTO child_chunks (
                            id, doc_id, parent_id, chunk_index, filename, page_number,
                            section_title, content, token_count, content_hash,
                            embedding_model, embedding_dim, embedding, metadata
                        ) VALUES (
                            :id, :doc_id, :parent_id, :chunk_index, :filename, :page_number,
                            :section_title, :content, :token_count, :content_hash,
                            :embedding_model, :embedding_dim, CAST(:embedding AS vector),
                            CAST(:metadata AS jsonb)
                        )
                        """
                    ),
                    {
                        "id": child.child_chunk_id,
                        "doc_id": child.doc_id,
                        "parent_id": child.parent_chunk_id,
                        "chunk_index": child.chunk_index,
                        "filename": document.filename,
                        "page_number": child.page_number,
                        "section_title": child.section_title,
                        "content": child.content,
                        "token_count": max(1, child.token_count),
                        "content_hash": _sha256_text(child.content),
                        "embedding_model": str(
                            child.metadata.get("embedding_model", "BAAI/bge-base-en-v1.5")
                        ),
                        "embedding_dim": len(child.embedding),
                        "embedding": vec_literal,
                        "metadata": json.dumps(child.metadata),
                    },
                )
        return document

    async def get_document(self, doc_id: UUID) -> DocumentRecord | None:
        from sqlalchemy import text

        sql = text(
            """
            SELECT id, filename, mime_type, file_hash, file_size_bytes, page_count,
                   status, metadata, created_at, updated_at
            FROM documents
            WHERE id = :id AND deleted_at IS NULL
            """
        )
        async with self._engine.connect() as conn:
            row = (await conn.execute(sql, {"id": doc_id})).mappings().first()
        return _row_to_document(row) if row else None

    async def list_documents(
        self,
        *,
        limit: int = 20,
        offset: int = 0,
        collection: str | None = None,
    ) -> tuple[list[DocumentRecord], int]:
        from sqlalchemy import text

        clauses = ["deleted_at IS NULL"]
        params: dict[str, Any] = {"limit": limit, "offset": offset}
        if collection is not None:
            clauses.append("COALESCE(metadata->>'collection', 'default') = :collection")
            params["collection"] = collection
        where = "WHERE " + " AND ".join(clauses)

        async with self._engine.connect() as conn:
            total = int(
                (
                    await conn.execute(text(f"SELECT COUNT(*) FROM documents {where}"), params)
                ).scalar_one()
            )
            rows = (
                (
                    await conn.execute(
                        text(
                            f"""
                        SELECT id, filename, mime_type, file_hash, file_size_bytes, page_count,
                               status, metadata, created_at, updated_at
                        FROM documents {where}
                        ORDER BY created_at DESC
                        LIMIT :limit OFFSET :offset
                        """
                        ),
                        params,
                    )
                )
                .mappings()
                .all()
            )
        return [_row_to_document(r) for r in rows], total

    async def get_document_parents(self, doc_id: UUID) -> list[ParentChunkRecord]:
        from sqlalchemy import text

        async with self._engine.connect() as conn:
            rows = (
                (
                    await conn.execute(
                        text(
                            """
                        SELECT id, doc_id, section_title, content_markdown, page_start,
                               page_end, token_count, parent_index, metadata
                        FROM parent_chunks
                        WHERE doc_id = :doc_id
                        ORDER BY parent_index ASC
                        """
                        ),
                        {"doc_id": doc_id},
                    )
                )
                .mappings()
                .all()
            )
        return [
            ParentChunkRecord(
                parent_chunk_id=r["id"],
                doc_id=r["doc_id"],
                section_title=r["section_title"],
                content=r["content_markdown"],
                page_start=r["page_start"],
                page_end=r["page_end"],
                token_count=r["token_count"],
                chunk_index=r["parent_index"],
                metadata=dict(r["metadata"] or {}),
            )
            for r in rows
        ]

    async def count_chunks(self, doc_id: UUID) -> tuple[int, int]:
        from sqlalchemy import text

        async with self._engine.connect() as conn:
            p_count = int(
                (
                    await conn.execute(
                        text("SELECT COUNT(*) FROM parent_chunks WHERE doc_id = :doc_id"),
                        {"doc_id": doc_id},
                    )
                ).scalar_one()
            )
            c_count = int(
                (
                    await conn.execute(
                        text("SELECT COUNT(*) FROM child_chunks WHERE doc_id = :doc_id"),
                        {"doc_id": doc_id},
                    )
                ).scalar_one()
            )
        return p_count, c_count

    async def delete_document(self, doc_id: UUID) -> tuple[bool, int, int]:
        """Idempotently delete a document; returns ``(False, 0, 0)`` if absent."""
        from sqlalchemy import text

        p_count, c_count = await self.count_chunks(doc_id)
        async with self._engine.begin() as conn:
            result = await conn.execute(
                text("DELETE FROM documents WHERE id = :doc_id"),
                {"doc_id": doc_id},
            )
        if (result.rowcount or 0) == 0:
            return False, 0, 0
        return True, p_count, c_count

    async def hybrid_search(
        self,
        query: str,
        query_embedding: list[float],
        *,
        top_k: int = 5,
        doc_ids: list[UUID] | None = None,
        collection: str | None = None,
    ) -> list[ParentContext]:
        """Single-roundtrip RRF (k=60) using HNSW vector + generated ``c.tsv`` GIN index."""
        from sqlalchemy import text

        vec_literal = "[" + ",".join(f"{x:.6f}" for x in query_embedding) + "]"
        filters: list[str] = ["c.is_active = TRUE", "d.deleted_at IS NULL"]
        params: dict[str, Any] = {
            "query": query,
            "vec": vec_literal,
            "rrf_k": RRF_K,
            "pool": max(20, top_k * 6),
            "top_k": top_k,
        }
        if doc_ids is not None:
            filters.append("c.doc_id = ANY(:doc_ids)")
            params["doc_ids"] = list(doc_ids)
        if collection is not None:
            filters.append("COALESCE(d.metadata->>'collection', 'default') = :collection")
            params["collection"] = collection
        where_clause = "WHERE " + " AND ".join(filters)

        sql = text(
            f"""
            WITH dense AS (
                SELECT c.id, c.parent_id,
                       ROW_NUMBER() OVER (ORDER BY c.embedding <=> CAST(:vec AS vector)) AS rnk
                FROM child_chunks c
                JOIN documents d ON d.id = c.doc_id
                {where_clause}
                ORDER BY c.embedding <=> CAST(:vec AS vector)
                LIMIT :pool
            ),
            lexical AS (
                SELECT c.id, c.parent_id,
                       ROW_NUMBER() OVER (
                           ORDER BY ts_rank_cd(c.tsv, websearch_to_tsquery('english', :query), 32) DESC
                       ) AS rnk
                FROM child_chunks c
                JOIN documents d ON d.id = c.doc_id
                {where_clause}
                  AND c.tsv @@ websearch_to_tsquery('english', :query)
                ORDER BY ts_rank_cd(c.tsv, websearch_to_tsquery('english', :query), 32) DESC
                LIMIT :pool
            ),
            fused AS (
                SELECT COALESCE(dense.id, lexical.id) AS child_id,
                       COALESCE(dense.parent_id, lexical.parent_id) AS parent_id,
                       (COALESCE(1.0 / (:rrf_k + dense.rnk), 0.0)
                        + COALESCE(1.0 / (:rrf_k + lexical.rnk), 0.0)) AS rrf_score
                FROM dense
                FULL OUTER JOIN lexical ON dense.id = lexical.id
            ),
            dedup AS (
                SELECT DISTINCT ON (parent_id)
                       parent_id, child_id, rrf_score
                FROM fused
                ORDER BY parent_id, rrf_score DESC
            )
            SELECT p.id AS parent_chunk_id, p.doc_id, p.filename,
                   p.section_title, p.page_start, p.content_markdown AS content,
                   p.metadata, dedup.child_id, dedup.rrf_score
            FROM dedup
            JOIN parent_chunks p ON p.id = dedup.parent_id
            ORDER BY dedup.rrf_score DESC
            LIMIT :top_k
            """
        )
        async with self._engine.connect() as conn:
            rows = (await conn.execute(sql, params)).mappings().all()
        return [
            ParentContext(
                parent_chunk_id=r["parent_chunk_id"],
                doc_id=r["doc_id"],
                filename=r["filename"],
                section_title=r["section_title"],
                page_number=int(r["page_start"]),
                content=r["content"],
                score=float(r["rrf_score"]),
                matched_child_id=r["child_id"],
                metadata=dict(r["metadata"] or {}),
            )
            for r in rows
        ]

    async def save_job(self, job: IngestionJobRecord) -> None:
        from sqlalchemy import text

        stats = {
            "filename": job.filename,
            "progress_pct": job.progress_pct,
            "stage_detail": job.stage_detail,
            "parent_chunks": job.parent_chunks,
            "tables_extracted": job.tables_extracted,
            "processing_ms": job.processing_ms,
        }
        async with self._engine.begin() as conn:
            await conn.execute(
                text(
                    """
                    INSERT INTO ingestion_jobs (
                        id, doc_id, idempotency_key, status, parser_version,
                        embedding_model, embedding_dim, pages_processed, chunks_created,
                        error_code, error_message, stats, created_at, updated_at, completed_at
                    ) VALUES (
                        :id, :doc_id, :idempotency_key, CAST(:status AS ingestion_job_status),
                        :parser_version, :embedding_model, :embedding_dim,
                        :pages_processed, :chunks_created,
                        :error_code, :error_message, CAST(:stats AS jsonb),
                        :created_at, :updated_at, :completed_at
                    )
                    ON CONFLICT (id) DO UPDATE SET
                        status = EXCLUDED.status,
                        pages_processed = EXCLUDED.pages_processed,
                        chunks_created = EXCLUDED.chunks_created,
                        error_code = EXCLUDED.error_code,
                        error_message = EXCLUDED.error_message,
                        stats = EXCLUDED.stats,
                        updated_at = NOW(),
                        completed_at = EXCLUDED.completed_at
                    """
                ),
                {
                    "id": job.job_id,
                    "doc_id": job.doc_id,
                    "idempotency_key": str(job.job_id),
                    "status": job.status,
                    "parser_version": "docling-mvp",
                    "embedding_model": "BAAI/bge-base-en-v1.5",
                    "embedding_dim": 768,
                    "pages_processed": job.page_count,
                    "chunks_created": job.child_chunks,
                    "error_code": job.error_code,
                    "error_message": job.error_message,
                    "stats": json.dumps(stats),
                    "created_at": job.created_at,
                    "updated_at": job.updated_at,
                    "completed_at": job.completed_at,
                },
            )

    async def get_job(self, job_id: UUID) -> IngestionJobRecord | None:
        from sqlalchemy import text

        async with self._engine.connect() as conn:
            row = (
                (
                    await conn.execute(
                        text("SELECT * FROM ingestion_jobs WHERE id = :id"),
                        {"id": job_id},
                    )
                )
                .mappings()
                .first()
            )
        if not row:
            return None
        stats = dict(row["stats"] or {})
        return IngestionJobRecord(
            job_id=row["id"],
            doc_id=row["doc_id"],
            filename=str(stats.get("filename", "")),
            status=row["status"],
            progress_pct=int(stats.get("progress_pct", 0)),
            stage_detail=str(stats.get("stage_detail", row["status"])),
            page_count=int(row["pages_processed"]),
            parent_chunks=int(stats.get("parent_chunks", 0)),
            child_chunks=int(row["chunks_created"]),
            tables_extracted=int(stats.get("tables_extracted", 0)),
            processing_ms=int(stats.get("processing_ms", 0)),
            error_code=row["error_code"],
            error_message=row["error_message"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            completed_at=row["completed_at"],
        )

    async def save_turn(self, turn: TurnRecord) -> None:
        from sqlalchemy import text

        metadata = {"citations": list(turn.citations)}
        async with self._engine.begin() as conn:
            await conn.execute(
                text(
                    """
                    INSERT INTO turns (
                        session_id, turn_index, role, input_modality, user_transcript,
                        spoken_brief, research_memo, was_interrupted,
                        ttfa_ms, total_latency_ms, trace_id, metadata, created_at
                    ) VALUES (
                        :session_id, :turn_index, 'assistant',
                        CAST(:input_modality AS input_modality), :user_transcript,
                        :spoken_brief, :research_memo, :was_interrupted,
                        :ttfa_ms, :total_latency_ms, :trace_id,
                        CAST(:metadata AS jsonb), :created_at
                    )
                    ON CONFLICT (session_id, turn_index) DO UPDATE SET
                        spoken_brief = EXCLUDED.spoken_brief,
                        research_memo = EXCLUDED.research_memo,
                        was_interrupted = EXCLUDED.was_interrupted,
                        ttfa_ms = EXCLUDED.ttfa_ms,
                        total_latency_ms = EXCLUDED.total_latency_ms,
                        metadata = EXCLUDED.metadata
                    """
                ),
                {
                    "session_id": turn.session_id,
                    "turn_index": turn.turn_id,
                    "input_modality": turn.input_modality,
                    "user_transcript": turn.user_transcript,
                    "spoken_brief": turn.spoken_brief,
                    "research_memo": turn.research_memo,
                    "was_interrupted": turn.interrupted,
                    "ttfa_ms": turn.ttfa_ms,
                    "total_latency_ms": turn.total_ms,
                    "trace_id": turn.trace_id,
                    "metadata": json.dumps(metadata),
                    "created_at": turn.created_at,
                },
            )

    async def get_turns(
        self,
        session_id: UUID,
        *,
        limit: int = 50,
        offset: int = 0,
    ) -> tuple[list[TurnRecord], int]:
        from sqlalchemy import text

        async with self._engine.connect() as conn:
            total = int(
                (
                    await conn.execute(
                        text("SELECT COUNT(*) FROM turns WHERE session_id = :session_id"),
                        {"session_id": session_id},
                    )
                ).scalar_one()
            )
            rows = (
                (
                    await conn.execute(
                        text(
                            """
                        SELECT session_id, turn_index, input_modality, user_transcript,
                               spoken_brief, research_memo, was_interrupted,
                               ttfa_ms, total_latency_ms, trace_id, metadata, created_at
                        FROM turns
                        WHERE session_id = :session_id
                        ORDER BY turn_index ASC
                        LIMIT :limit OFFSET :offset
                        """
                        ),
                        {"session_id": session_id, "limit": limit, "offset": offset},
                    )
                )
                .mappings()
                .all()
            )
        turns: list[TurnRecord] = []
        for r in rows:
            meta = dict(r["metadata"] or {})
            turns.append(
                TurnRecord(
                    session_id=r["session_id"],
                    turn_id=int(r["turn_index"]),
                    input_modality=r["input_modality"],
                    user_transcript=r["user_transcript"] or "",
                    spoken_brief=r["spoken_brief"] or "",
                    research_memo=r["research_memo"] or "",
                    citations=list(meta.get("citations", [])),
                    interrupted=bool(r["was_interrupted"]),
                    ttfa_ms=int(r["ttfa_ms"] or 0),
                    total_ms=int(r["total_latency_ms"] or 0),
                    trace_id=r["trace_id"] or "",
                    created_at=r["created_at"],
                )
            )
        return turns, total

    async def health_check(self) -> bool:
        from sqlalchemy import text

        try:
            async with self._engine.connect() as conn:
                await conn.execute(text("SELECT 1"))
            return True
        except Exception:
            return False


def _row_to_document(row: Any) -> DocumentRecord:
    meta = dict(row["metadata"] or {})
    return DocumentRecord(
        doc_id=row["id"],
        filename=row["filename"],
        mime_type=row["mime_type"],
        sha256=row["file_hash"],
        size_bytes=int(row["file_size_bytes"]),
        page_count=int(row["page_count"] or 1),
        collection=str(meta.get("collection", "default")),
        status=row["status"],
        metadata=meta,
        created_at=row["created_at"],
        updated_at=row["updated_at"],
    )
