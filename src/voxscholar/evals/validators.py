"""Evaluation validators reusing VoxScholar's canonical runtime rules."""

from __future__ import annotations

from voxscholar.agent.citations import _INLINE_LOCAL_CITE_RE
from voxscholar.agent.state import CitationRecord
from voxscholar.voice.speech_sanitizer import FORBIDDEN_TTS_CHARS, validate_tts_buffer


def validate_citations(
    markdown: str, verified_citations: list[CitationRecord]
) -> tuple[bool, list[str]]:
    """Verify every inline ``[filename, p. X]`` matches a verified ``(filename, page_number)``."""
    allowed = {(c.filename.lower(), c.page_number) for c in verified_citations}
    unverified: list[str] = []
    for match in _INLINE_LOCAL_CITE_RE.finditer(markdown):
        fname = match.group("file").strip().lower()
        page = int(match.group("page"))
        if (fname, page) not in allowed:
            unverified.append(match.group(0))
    return (len(unverified) == 0, unverified)


__all__ = [
    "FORBIDDEN_TTS_CHARS",
    "validate_citations",
    "validate_tts_buffer",
]
