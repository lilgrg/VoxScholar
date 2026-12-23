"""Hierarchical parent/child chunker preserving provenance and table headers."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from voxscholar.ingestion.parser import ParsedDocument

DEFAULT_PARENT_TARGET_TOKENS: int = 1600
DEFAULT_CHILD_TARGET_TOKENS: int = 384
DEFAULT_CHILD_OVERLAP_TOKENS: int = 64


@dataclass(slots=True)
class ChunkDraft:
    """Pre-embedding child chunk linked to its parent draft index."""

    parent_index: int
    content: str
    page_number: int
    section_title: str
    token_count: int
    chunk_index: int
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class ParentDraft:
    """Coarse section-level parent chunk draft."""

    section_title: str
    content: str
    page_start: int
    page_end: int
    token_count: int
    chunk_index: int
    metadata: dict[str, Any] = field(default_factory=dict)


def estimate_tokens(text: str) -> int:
    """Fast deterministic token approximation (~1.3x whitespace words)."""
    words = text.split()
    return len(words) if not words else max(1, int(round(len(words) * 1.0)))


def _split_words_with_overlap(
    words: list[str],
    *,
    max_words: int,
    overlap_words: int,
) -> list[list[str]]:
    if not words:
        return []
    if len(words) <= max_words:
        return [words]

    step = max(1, max_words - overlap_words)
    windows: list[list[str]] = []
    start = 0
    while start < len(words):
        window = words[start : start + max_words]
        if not window:
            break
        windows.append(window)
        if start + max_words >= len(words):
            break
        start += step
    return windows


def _extract_table_header(text: str) -> tuple[str, str] | None:
    """Return ``(header_row, separator_row)`` if text begins with a Markdown table."""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if (
        len(lines) >= 2
        and lines[0].startswith("|")
        and lines[1].startswith("|")
        and "---" in lines[1]
    ):
        return lines[0], lines[1]
    return None


def build_hierarchical_chunks(
    parsed: ParsedDocument,
    *,
    parent_target_tokens: int = DEFAULT_PARENT_TARGET_TOKENS,
    child_target_tokens: int = DEFAULT_CHILD_TARGET_TOKENS,
    child_overlap_tokens: int = DEFAULT_CHILD_OVERLAP_TOKENS,
) -> tuple[list[ParentDraft], list[ChunkDraft]]:
    """Split a ``ParsedDocument`` into linked parent and overlapping child drafts."""
    parents: list[ParentDraft] = []
    children: list[ChunkDraft] = []

    parent_idx = 0
    child_idx = 0
    safe_overlap = min(child_overlap_tokens, max(0, child_target_tokens - 1))

    for section in parsed.sections:
        words = section.content.split()
        if not words:
            continue

        table_header = _extract_table_header(section.content)
        parent_windows = _split_words_with_overlap(
            words,
            max_words=parent_target_tokens,
            overlap_words=0,
        )
        for p_words in parent_windows:
            p_text = " ".join(p_words)
            if table_header is not None and not p_text.lstrip().startswith(table_header[0]):
                p_text = f"{table_header[0]}\n{table_header[1]}\n{p_text}"

            parents.append(
                ParentDraft(
                    section_title=section.section_title,
                    content=p_text,
                    page_start=section.page_start,
                    page_end=section.page_end,
                    token_count=estimate_tokens(p_text),
                    chunk_index=parent_idx,
                    metadata={"filename": parsed.filename, "tables_count": section.tables_count},
                )
            )

            child_windows = _split_words_with_overlap(
                p_words,
                max_words=child_target_tokens,
                overlap_words=safe_overlap,
            )
            for c_words in child_windows:
                c_text = " ".join(c_words)
                if table_header is not None and not c_text.lstrip().startswith(table_header[0]):
                    c_text = f"{table_header[0]}\n{table_header[1]}\n{c_text}"
                children.append(
                    ChunkDraft(
                        parent_index=parent_idx,
                        content=c_text,
                        page_number=section.page_start,
                        section_title=section.section_title,
                        token_count=estimate_tokens(c_text),
                        chunk_index=child_idx,
                        metadata={"filename": parsed.filename},
                    )
                )
                child_idx += 1

            parent_idx += 1

    return parents, children
