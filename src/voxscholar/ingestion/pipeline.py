"""Deep ingestion module: validate -> dedup -> parse -> chunk -> embed -> upsert."""

from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass
from pathlib import Path
from uuid import UUID, uuid4

from voxscholar.ingestion.chunker import build_hierarchical_chunks
from voxscholar.ingestion.parser import parse_document
from voxscholar.observability.logging import get_logger
from voxscholar.providers.base import EmbeddingProvider
from voxscholar.storage.models import (
    ChildChunkRecord,
    DocumentRecord,
    IngestionJobRecord,
    ParentChunkRecord,
    utc_now,
)
from voxscholar.storage.repository import DocumentStore

_logger = get_logger("voxscholar.ingestion")

ALLOWED_EXTENSIONS: frozenset[str] = frozenset({".pdf", ".md", ".markdown", ".txt", ".docx"})


class IngestionValidationError(ValueError):
    """Raised when an uploaded document fails size, extension, or magic-byte checks."""

    def __init__(self, code: str, message: str, *, status_code: int = 400) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.status_code = status_code


@dataclass(slots=True)
class IngestionResult:
    """Summary returned after synchronous document ingestion completes."""

    job: IngestionJobRecord
    document: DocumentRecord
    deduplicated: bool = False


def _detect_mime_type(filename: str, fallback_mime: str | None) -> str:
    ext = Path(filename).suffix.lower()
    if ext == ".pdf":
        return "application/pdf"
    if ext in {".md", ".markdown"}:
        return "text/markdown"
    if ext == ".txt":
        return "text/plain"
    if ext == ".docx":
        return "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
    return fallback_mime or "application/octet-stream"


def validate_upload(
    filename: str,
    raw_bytes: bytes,
    *,
    max_size_bytes: int,
) -> str:
    """Validate upload extension, payload size, and magic bytes for binary formats."""
    safe_name = Path(filename).name
    ext = Path(safe_name).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise IngestionValidationError(
            "UNSUPPORTED_MEDIA_TYPE",
            f"Unsupported file type {ext!r}. Allowed: {', '.join(sorted(ALLOWED_EXTENSIONS))}",
            status_code=415,
        )
    if not raw_bytes:
        raise IngestionValidationError(
            "EMPTY_DOCUMENT",
            "Uploaded document is empty.",
            status_code=422,
        )
    if len(raw_bytes) > max_size_bytes:
        raise IngestionValidationError(
            "PAYLOAD_TOO_LARGE",
            f"File exceeds maximum allowed size of {max_size_bytes} bytes.",
            status_code=413,
        )
    if ext == ".pdf" and not raw_bytes.startswith(b"%PDF-"):
        raise IngestionValidationError(
            "INVALID_PDF_MAGIC_BYTES",
            "File claims to be a PDF but is missing the %PDF- magic header.",
            status_code=422,
        )
    return _detect_mime_type(safe_name, None)


class DocumentIngestor:
    """Coordinates idempotent document ingestion behind a single deep interface."""

    def __init__(
        self,
        store: DocumentStore,
        embedding_provider: EmbeddingProvider,
        *,
        max_upload_size_bytes: int = 50 * 1024 * 1024,
    ) -> None:
        self._store = store
        self._embedding = embedding_provider
        self._max_upload_size_bytes = max_upload_size_bytes

    async def ingest_bytes(
        self,
        filename: str,
        raw_bytes: bytes,
        *,
        collection: str = "default",
        mime_type: str | None = None,
        job_id: UUID | None = None,
    ) -> IngestionResult:
        """Validate, deduplicate by SHA-256, parse, chunk, embed, and store atomically."""
        start = time.perf_counter()
        safe_name = Path(filename).name
        detected_mime = validate_upload(
            safe_name,
            raw_bytes,
            max_size_bytes=self._max_upload_size_bytes,
        )
        final_mime = (
            mime_type if mime_type and mime_type != "application/octet-stream" else detected_mime
        )
        sha256 = hashlib.sha256(raw_bytes).hexdigest()

        resolved_job_id = job_id or uuid4()

        # Idempotent SHA-256 deduplication per collection
        existing = await self._store.get_by_sha256(sha256, collection=collection)
        if existing is not None:
            p_count, c_count = await self._store.count_chunks(existing.doc_id)
            elapsed_ms = int((time.perf_counter() - start) * 1000)
            job = IngestionJobRecord(
                job_id=resolved_job_id,
                doc_id=existing.doc_id,
                filename=existing.filename,
                status="completed",
                progress_pct=100,
                stage_detail="deduplicated",
                page_count=existing.page_count,
                parent_chunks=p_count,
                child_chunks=c_count,
                processing_ms=elapsed_ms,
                completed_at=utc_now(),
            )
            await self._store.save_job(job)
            _logger.info("document_deduplicated", doc_id=str(existing.doc_id), sha256=sha256[:12])
            return IngestionResult(job=job, document=existing, deduplicated=True)

        doc_id = uuid4()
        job = IngestionJobRecord(
            job_id=resolved_job_id,
            doc_id=doc_id,
            filename=safe_name,
            status="parsing",
            progress_pct=15,
            stage_detail="parsing document",
        )
        await self._store.save_job(job)

        try:
            parsed = await parse_document(safe_name, raw_bytes, final_mime)

            job.status = "chunking"
            job.progress_pct = 40
            job.stage_detail = "building hierarchical chunks"
            await self._store.save_job(job)

            parent_drafts, child_drafts = build_hierarchical_chunks(parsed)

            job.status = "embedding"
            job.progress_pct = 65
            job.stage_detail = f"embedding {len(child_drafts)} child chunks"
            await self._store.save_job(job)

            vectors = await self._embedding.embed_documents([c.content for c in child_drafts])
            if len(vectors) != len(child_drafts):
                raise RuntimeError("Embedding provider returned mismatched vector count.")

            parent_records: list[ParentChunkRecord] = []
            parent_ids: list[UUID] = []
            for p_draft in parent_drafts:
                pid = uuid4()
                parent_ids.append(pid)
                parent_records.append(
                    ParentChunkRecord(
                        parent_chunk_id=pid,
                        doc_id=doc_id,
                        section_title=p_draft.section_title,
                        content=p_draft.content,
                        page_start=p_draft.page_start,
                        page_end=p_draft.page_end,
                        token_count=p_draft.token_count,
                        chunk_index=p_draft.chunk_index,
                        metadata=dict(p_draft.metadata),
                    )
                )

            child_records: list[ChildChunkRecord] = []
            for c_draft, vec in zip(child_drafts, vectors, strict=True):
                child_records.append(
                    ChildChunkRecord(
                        child_chunk_id=uuid4(),
                        parent_chunk_id=parent_ids[c_draft.parent_index],
                        doc_id=doc_id,
                        content=c_draft.content,
                        embedding=vec,
                        page_number=c_draft.page_number,
                        section_title=c_draft.section_title,
                        token_count=c_draft.token_count,
                        chunk_index=c_draft.chunk_index,
                        metadata=dict(c_draft.metadata),
                    )
                )

            job.status = "indexing"
            job.progress_pct = 90
            job.stage_detail = "writing document bundle"
            await self._store.save_job(job)

            document = DocumentRecord(
                doc_id=doc_id,
                filename=safe_name,
                mime_type=final_mime,
                sha256=sha256,
                size_bytes=len(raw_bytes),
                page_count=max(1, parsed.page_count),
                collection=collection,
                status="indexed",
                metadata={"tables_extracted": parsed.tables_extracted},
            )
            await self._store.upsert_document_bundle(document, parent_records, child_records)

            elapsed_ms = int((time.perf_counter() - start) * 1000)
            job.status = "completed"
            job.progress_pct = 100
            job.stage_detail = "completed"
            job.page_count = document.page_count
            job.parent_chunks = len(parent_records)
            job.child_chunks = len(child_records)
            job.tables_extracted = parsed.tables_extracted
            job.processing_ms = elapsed_ms
            job.completed_at = utc_now()
            await self._store.save_job(job)

            _logger.info(
                "document_ingested",
                doc_id=str(doc_id),
                filename=safe_name,
                parents=len(parent_records),
                children=len(child_records),
                elapsed_ms=elapsed_ms,
            )
            return IngestionResult(job=job, document=document, deduplicated=False)
        except Exception as exc:
            job.status = "failed"
            job.stage_detail = "failed"
            job.error_code = type(exc).__name__
            job.error_message = str(exc)
            job.completed_at = utc_now()
            await self._store.save_job(job)
            raise
