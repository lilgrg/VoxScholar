"""Single source of truth for TTS text sanitization and Markdown validation.

Both the runtime voice pipeline and the evaluation harness import
``FORBIDDEN_TTS_CHARS`` and ``validate_tts_buffer`` from this module so spoken
output rules can never drift between production and CI gates.
"""

from __future__ import annotations

import re

FORBIDDEN_TTS_CHARS: tuple[str, ...] = ("*", "#", "`", "|", "[", "]", "{", "}", "<", ">", "~")

_CODE_BLOCK_RE = re.compile(r"```.*?```", re.DOTALL)
_INLINE_CODE_RE = re.compile(r"`([^`]+)`")
_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\([^)]+\)")
_CITATION_RE = re.compile(r"\[[^\]]+\]")
_URL_RE = re.compile(r"https?://\S+")
_HEADING_RE = re.compile(r"^\s*#{1,6}\s+", re.MULTILINE)
_BULLET_RE = re.compile(r"^\s*[-*+]\s+", re.MULTILINE)
_TABLE_SEP_RE = re.compile(r"^\s*\|?[\s:-]+\|[\s|:-]*$", re.MULTILINE)
_WS_RE = re.compile(r"\s+")


def sanitize_for_tts(text: str) -> str:
    """Convert raw Markdown or LLM prose into clean, TTS-safe plain English.

    Guarantees that the returned string contains zero characters from
    ``FORBIDDEN_TTS_CHARS`` and collapses redundant whitespace.
    """
    if not text:
        return ""

    cleaned = _CODE_BLOCK_RE.sub(" ", text)
    cleaned = _MD_LINK_RE.sub(r"\1", cleaned)
    cleaned = _INLINE_CODE_RE.sub(r"\1", cleaned)
    cleaned = _CITATION_RE.sub("", cleaned)
    cleaned = _URL_RE.sub("", cleaned)
    cleaned = _HEADING_RE.sub("", cleaned)
    cleaned = _TABLE_SEP_RE.sub(" ", cleaned)
    cleaned = _BULLET_RE.sub("", cleaned)
    cleaned = cleaned.replace("|", ", ")

    for ch in FORBIDDEN_TTS_CHARS:
        cleaned = cleaned.replace(ch, "")

    cleaned = re.sub(r"\s+([.,!?;:])", r"\1", cleaned)
    cleaned = _WS_RE.sub(" ", cleaned).strip()
    return cleaned


def validate_tts_buffer(text: str) -> tuple[bool, list[str]]:
    """Verify ``text`` contains zero raw Markdown/forbidden TTS characters.

    Returns ``(is_clean, offending_chars)``.
    """
    offending = [ch for ch in FORBIDDEN_TTS_CHARS if ch in text]
    return (len(offending) == 0, offending)


def split_into_sentences(text: str) -> list[str]:
    """Split sanitized prose into natural speaking sentences for streaming TTS."""
    cleaned = sanitize_for_tts(text)
    if not cleaned:
        return []
    parts = re.split(r"(?<=[.!?])\s+", cleaned)
    return [part.strip() for part in parts if part.strip()]
