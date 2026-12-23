"""Unit tests for deterministic TTS sanitization and validation."""

from __future__ import annotations

import pytest

from voxscholar.voice.speech_sanitizer import (
    FORBIDDEN_TTS_CHARS,
    sanitize_for_tts,
    split_into_sentences,
    validate_tts_buffer,
)


@pytest.mark.unit
def test_forbidden_chars_constant_contains_core_markdown_symbols() -> None:
    for ch in ("*", "#", "`", "|", "[", "]", "{", "}", "<", ">", "~"):
        assert ch in FORBIDDEN_TTS_CHARS


@pytest.mark.unit
def test_sanitize_strips_headings_bold_italic_and_bullets() -> None:
    raw = (
        "# Heading One\n"
        "## Sub Heading\n"
        "- **Bold item** with *italic* text\n"
        "* Another bullet with ~~strikethrough~~\n"
    )
    cleaned = sanitize_for_tts(raw)
    is_clean, offending = validate_tts_buffer(cleaned)
    assert is_clean is True
    assert offending == []
    assert "Heading One" in cleaned
    assert "Bold item with italic text" in cleaned
    assert "Another bullet with strikethrough" in cleaned


@pytest.mark.unit
def test_sanitize_strips_citations_urls_and_code_blocks() -> None:
    raw = (
        "According to the spec [rag_pipeline_rfc.md, p. 1] and [arXiv:2401.12345], "
        "see https://example.com/paper for details.\n"
        "```python\nprint('secret code block')\n```\n"
        "Use `child_chunk_id` to join rows. Read [the docs](https://docs.example.com)."
    )
    cleaned = sanitize_for_tts(raw)
    is_clean, offending = validate_tts_buffer(cleaned)
    assert is_clean is True
    assert offending == []
    assert "https://" not in cleaned
    assert "secret code block" not in cleaned
    assert "rag_pipeline_rfc.md" not in cleaned
    assert "arXiv" not in cleaned
    assert "child_chunk_id" in cleaned
    assert "the docs" in cleaned


@pytest.mark.unit
def test_sanitize_strips_markdown_tables() -> None:
    raw = "| Model | Dim | Metric |\n| --- | --- | --- |\n| BGE | 768 | Cosine |\n"
    cleaned = sanitize_for_tts(raw)
    is_clean, offending = validate_tts_buffer(cleaned)
    assert is_clean is True
    assert offending == []
    assert "|" not in cleaned
    assert "BGE" in cleaned
    assert "768" in cleaned
    assert "Cosine" in cleaned


@pytest.mark.unit
def test_sanitize_empty_and_whitespace_edge_cases() -> None:
    assert sanitize_for_tts("") == ""
    assert sanitize_for_tts("   \n\t  ") == ""
    assert validate_tts_buffer("") == (True, [])
    assert split_into_sentences("") == []
    assert split_into_sentences("```code only```") == []


@pytest.mark.unit
def test_validate_tts_buffer_detects_every_forbidden_char() -> None:
    for ch in FORBIDDEN_TTS_CHARS:
        ok, offending = validate_tts_buffer(f"hello {ch} world")
        assert ok is False
        assert ch in offending


@pytest.mark.unit
def test_sanitize_fixes_punctuation_spacing_and_preserves_meaning() -> None:
    raw = "The overlap is 64 tokens [doc.md, p. 1] . Is that clear ?"
    cleaned = sanitize_for_tts(raw)
    assert cleaned == "The overlap is 64 tokens. Is that clear?"


@pytest.mark.unit
def test_split_into_sentences_sanitizes_and_splits() -> None:
    raw = "## Summary\nFirst sentence [a.md, p. 1]. Second sentence! Third question?"
    sentences = split_into_sentences(raw)
    assert sentences == ["Summary First sentence.", "Second sentence!", "Third question?"]
    for sent in sentences:
        assert validate_tts_buffer(sent) == (True, [])
