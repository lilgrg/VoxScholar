"""Document parser converting Markdown, plain text, or PDFs into sections.

Native Markdown/TXT parsing works with zero external dependencies. When PDF or
DOCX bytes are provided, Docling is loaded lazily so lightweight dev/CI builds
never pull in multi-gigabyte ML wheels.
"""

from __future__ import annotations

import asyncio
import re
from dataclasses import dataclass, field
from typing import Any

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.*)$")


@dataclass(slots=True)
class ParsedSection:
    """Logical section extracted from a document with page and heading provenance."""

    section_title: str
    content: str
    page_start: int = 1
    page_end: int = 1
    tables_count: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class ParsedDocument:
    """Normalized parser output consumed by the hierarchical chunker."""

    filename: str
    mime_type: str
    page_count: int
    tables_extracted: int
    sections: list[ParsedSection]
    metadata: dict[str, Any] = field(default_factory=dict)


def _count_markdown_tables(text: str) -> int:
    lines = text.splitlines()
    tables = 0
    in_table = False
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("|") and stripped.endswith("|") and "|" in stripped[1:-1]:
            if not in_table:
                tables += 1
                in_table = True
        else:
            in_table = False
    return tables


def parse_markdown_or_text(filename: str, raw_bytes: bytes, mime_type: str) -> ParsedDocument:
    """Parse UTF-8 Markdown or plain-text bytes preserving headings and form-feed pages."""
    text = raw_bytes.decode("utf-8", errors="replace").replace("\r\n", "\n").strip()
    if not text:
        return ParsedDocument(
            filename=filename,
            mime_type=mime_type,
            page_count=1,
            tables_extracted=0,
            sections=[],
        )

    pages = text.split("\f")
    page_count = max(1, len(pages))
    sections: list[ParsedSection] = []
    tables_total = 0

    for page_idx, page_text in enumerate(pages, start=1):
        current_title = "Document"
        current_lines: list[str] = []

        def _flush(title: str, lines: list[str], p_num: int) -> None:
            nonlocal tables_total
            body = "\n".join(lines).strip()
            if not body:
                return
            t_count = _count_markdown_tables(body)
            tables_total += t_count
            sections.append(
                ParsedSection(
                    section_title=title,
                    content=body,
                    page_start=p_num,
                    page_end=p_num,
                    tables_count=t_count,
                )
            )

        for line in page_text.splitlines():
            heading_match = _HEADING_RE.match(line.strip())
            if heading_match:
                _flush(current_title, current_lines, page_idx)
                current_title = heading_match.group(2).strip() or current_title
                current_lines = []
            else:
                current_lines.append(line)

        _flush(current_title, current_lines, page_idx)

    # If the file had only headings and no body text, retain raw content as one section.
    if not sections:
        sections.append(
            ParsedSection(section_title="Document", content=text, page_start=1, page_end=page_count)
        )

    return ParsedDocument(
        filename=filename,
        mime_type=mime_type,
        page_count=page_count,
        tables_extracted=tables_total,
        sections=sections,
    )


def _parse_pdf_with_docling_sync(filename: str, raw_bytes: bytes, mime_type: str) -> ParsedDocument:
    """Lazy Docling PDF conversion with fallback to plain UTF-8 text extraction."""
    try:
        import tempfile
        from pathlib import Path

        from docling.document_converter import DocumentConverter

        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=True) as tmp:
            tmp.write(raw_bytes)
            tmp.flush()
            converter = DocumentConverter()
            result = converter.convert(Path(tmp.name))
            md = result.document.export_to_markdown()
            return parse_markdown_or_text(filename, md.encode("utf-8"), mime_type)
    except ImportError:
        # Lightweight fallback when optional `ml` extra (Docling) is not installed.
        decoded = raw_bytes.decode("latin-1", errors="ignore")
        readable = re.sub(r"[^\x20-\x7E\n\r\t]", " ", decoded)
        readable = re.sub(r" {2,}", " ", readable).strip()
        return parse_markdown_or_text(filename, readable.encode("utf-8"), mime_type)


async def parse_document(filename: str, raw_bytes: bytes, mime_type: str) -> ParsedDocument:
    """Parse uploaded document bytes into normalized heading-scoped sections."""
    lowered = filename.lower()
    if mime_type == "application/pdf" or lowered.endswith(".pdf"):
        return await asyncio.to_thread(_parse_pdf_with_docling_sync, filename, raw_bytes, mime_type)
    return parse_markdown_or_text(filename, raw_bytes, mime_type)
