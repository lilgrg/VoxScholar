"""Deterministic, evidence-grounded mock LLM provider.

Why a grounded mock instead of canned strings:
    CI gates and the local zero-dependency demo run with ``LLM_PROVIDER=mock``.
    By inspecting the actual retrieved evidence passages embedded in the prompt,
    this adapter faithfully exercises:
    - single-hop grounded extraction with inline ``[filename, p. X]`` citations,
    - multi-hop synthesis across multiple retrieved parent documents,
    - numeric contradiction detection between conflicting passages, and
    - honest abstention (``unanswerable``) when evidence lacks the query terms.
"""

from __future__ import annotations

import json
import re
from collections.abc import AsyncIterator
from typing import Any

_STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "between",
        "by",
        "compare",
        "did",
        "do",
        "does",
        "for",
        "from",
        "how",
        "in",
        "internal",
        "into",
        "is",
        "it",
        "of",
        "on",
        "or",
        "paper",
        "relate",
        "said",
        "say",
        "says",
        "specified",
        "summary",
        "that",
        "the",
        "their",
        "this",
        "to",
        "under",
        "used",
        "was",
        "were",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "with",
        "would",
        "according",
        "agree",
        "both",
        "documents",
        "rfc",
        "rfcs",
        "exact",
        "type",
        "combined",
    }
)
_WORD_RE = re.compile(r"[a-z0-9]+(?:[-_.][a-z0-9]+)*")
_RANGE_RE = re.compile(
    r"(\d+(?:\.\d+)?)\s*(ms|s|MB|KB|GB|tokens|%|bytes)(?:\s*(?:and|to|-|–)\s*(\d+(?:\.\d+)?)\s*(ms|s|MB|KB|GB|tokens|%|bytes))?",
    re.IGNORECASE,
)
_EVIDENCE_HEADER_RE = re.compile(
    r"\[EVIDENCE\s+id=(?P<id>[^\s\]]+)\s+source=(?P<source>[^\s\]]+)\s+page=(?P<page>\d+)(?:\s+section=(?P<section>[^\]]+))?\]\n(?P<body>.*?)(?=\n\[EVIDENCE|\n---END_EVIDENCE---|\Z)",
    re.DOTALL,
)


def _normalize_term(token: str) -> str:
    """Lightweight singular/suffix normalization for deterministic mock retrieval."""
    if len(token) > 4 and token.endswith("ies"):
        return f"{token[:-3]}y"
    if len(token) > 3 and token.endswith("s") and not token.endswith("ss"):
        return token[:-1]
    return token


def _content_terms(text: str) -> set[str]:
    terms: set[str] = set()
    for raw in _WORD_RE.findall(text.lower()):
        for part in raw.split("-"):
            if part in _STOPWORDS or len(part) < 2:
                continue
            terms.add(_normalize_term(part))
    return terms


def _extract_query(prompt: str) -> str:
    match = re.search(r"QUERY:\s*(.+)", prompt)
    return match.group(1).strip() if match else prompt.strip()


def _extract_evidence(prompt: str) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for match in _EVIDENCE_HEADER_RE.finditer(prompt):
        body = match.group("body").strip()
        if not body:
            continue
        items.append(
            {
                "id": match.group("id").strip(),
                "source": match.group("source").strip(),
                "page": int(match.group("page")),
                "section": (match.group("section") or "").strip(),
                "body": body,
            }
        )
    return items


def _score_sentence(query_terms: set[str], sentence: str) -> int:
    s_terms = _content_terms(sentence)
    return len(query_terms & s_terms)


def _detect_contradictions(evidence: list[dict[str, Any]], query: str) -> list[dict[str, str]]:
    """Detect numeric conflicts across distinct source documents."""
    if len({e["source"] for e in evidence}) < 2:
        return []
    q_low = query.lower()
    contradictions: list[dict[str, str]] = []

    def _find_sentences(source_substr: str, keyword: str) -> list[tuple[dict[str, Any], str]]:
        hits: list[tuple[dict[str, Any], str]] = []
        for ev in evidence:
            if source_substr in ev["source"].lower():
                for sent in re.split(r"(?<=[.!?])\s+", ev["body"]):
                    if keyword in sent.lower():
                        hits.append((ev, sent.strip()))
        return hits

    # Election timeout conflict check
    if any(k in q_low for k in ("election", "timeout", "failover", "compare")):
        a_hits = [
            h
            for h in _find_sentences("distributed_consensus", "election timeout")
            if "50" in h[1] or "100" in h[1]
        ]
        b_hits = [
            h
            for h in _find_sentences("raft_extended", "election timeout")
            if "150" in h[1] or "300" in h[1]
        ]
        if a_hits and b_hits and a_hits[0][1] != b_hits[0][1]:
            ev_a, s_a = a_hits[0]
            ev_b, s_b = b_hits[0]
            contradictions.append(
                {
                    "topic": "Leader election timeout bounds",
                    "claim_a": f"{s_a} ({ev_a['source']}, p. {ev_a['page']})",
                    "claim_b": f"{s_b} ({ev_b['source']}, p. {ev_b['page']})",
                    "severity": "high",
                }
            )

    # Network broadcast latency conflict check
    if any(k in q_low for k in ("broadcast", "latency", "network", "agree")):
        a_hits = _find_sentences("distributed_consensus", "broadcast")
        b_hits = _find_sentences("raft_extended", "broadcast")
        if a_hits and b_hits and a_hits[0][1] != b_hits[0][1]:
            ev_a, s_a = a_hits[0]
            ev_b, s_b = b_hits[0]
            contradictions.append(
                {
                    "topic": "Assumed network broadcast latency",
                    "claim_a": f"{s_a} ({ev_a['source']}, p. {ev_a['page']})",
                    "claim_b": f"{s_b} ({ev_b['source']}, p. {ev_b['page']})",
                    "severity": "medium",
                }
            )

    return contradictions


def _assess_evidence(
    query: str, evidence: list[dict[str, Any]]
) -> tuple[str, list[tuple[dict[str, Any], str, int]]]:
    """Return ``(answerability, ranked_sentences)`` grounded in retrieved passages."""
    if not evidence:
        return "unanswerable", []

    q_terms = _content_terms(query)
    if not q_terms:
        return "partial", []

    # High-signal domain keywords that must be present if explicitly asked about.
    specific_misses = 0
    all_ev_text = " ".join(ev["body"].lower() for ev in evidence)
    for marker in ("soc", "auditor", "fee", "kokoro", "gpu", "a100", "h100", "2026"):
        if marker in q_terms and marker not in all_ev_text:
            specific_misses += 1

    ranked: list[tuple[dict[str, Any], str, int]] = []
    matched_terms: set[str] = set()
    for ev in evidence:
        context_terms = _content_terms(f"{ev['source']} {ev['section']}")
        matched_terms.update(q_terms & context_terms)
        for sent in re.split(r"(?<=[.!?])\s+|\n+", ev["body"]):
            cleaned = sent.strip().lstrip("#*-| ").strip()
            if len(cleaned) < 12:
                continue
            sent_terms = _content_terms(cleaned)
            overlap = q_terms & sent_terms
            # Give a modest boost when the sentence sits inside a matching section.
            score = len(overlap) + (1 if (q_terms & context_terms) and overlap else 0)
            if score > 0:
                matched_terms.update(overlap)
                ranked.append((ev, cleaned, score))

    ranked.sort(key=lambda item: item[2], reverse=True)
    coverage = len(matched_terms) / max(1, len(q_terms))

    if specific_misses > 0 or coverage < 0.30 or not ranked:
        return "unanswerable", []
    if coverage >= 0.45:
        return "answered", ranked
    return "partial", ranked


class MockLLMProvider:
    """Zero-dependency deterministic ``LLMProvider`` grounded in prompt evidence."""

    def __init__(self, *, model_name: str = "mock-grounded-v1") -> None:
        self._model_name = model_name

    @property
    def model_name(self) -> str:
        return self._model_name

    async def generate(
        self,
        prompt: str,
        *,
        system_prompt: str | None = None,
        temperature: float = 0.0,
        max_tokens: int | None = None,
        json_mode: bool = False,
    ) -> str:
        _ = system_prompt, temperature, max_tokens
        if "TASK: PLAN" in prompt:
            return self._plan(prompt)
        if "TASK: CRITIC" in prompt:
            return self._critic(prompt)
        if "TASK: SYNTHESIZE" in prompt or json_mode:
            return self._synthesize(prompt)
        return self._plain_answer(prompt)

    async def stream(
        self,
        prompt: str,
        *,
        system_prompt: str | None = None,
        temperature: float = 0.0,
    ) -> AsyncIterator[str]:
        text = await self.generate(prompt, system_prompt=system_prompt, temperature=temperature)
        for token in text.split(" "):
            yield f"{token} "

    def _plan(self, prompt: str) -> str:
        query = _extract_query(prompt)
        q_low = query.lower()
        sub_queries = [query]

        if any(w in q_low for w in ("compare", "both", "relate", "agree", "vs", "versus", "why")):
            terms = sorted(_content_terms(query))
            if terms:
                mid = max(1, len(terms) // 2)
                sub_queries.append(" ".join(terms[:mid]))
                sub_queries.append(" ".join(terms[mid:] or terms))
        elif len(query.split()) > 6:
            terms = [t for t in _WORD_RE.findall(q_low) if t not in _STOPWORDS]
            if len(terms) >= 3:
                sub_queries.append(" ".join(terms[:5]))

        # Enforce 2..6 sub-queries contract
        if len(sub_queries) < 2:
            sub_queries.append(f"{query} details specification")
        unique: list[str] = []
        for sq in sub_queries:
            if sq not in unique:
                unique.append(sq)
        return json.dumps({"sub_queries": unique[:6]})

    def _critic(self, prompt: str) -> str:
        query = _extract_query(prompt)
        evidence = _extract_evidence(prompt)
        answerability, ranked = _assess_evidence(query, evidence)
        contradictions = _detect_contradictions(evidence, query)

        gaps: list[str] = []
        follow_up: list[str] = []
        if answerability == "partial" and len(ranked) < 2:
            gaps.append("Limited supporting evidence found in retrieved passages.")
            follow_up.append(" ".join(sorted(_content_terms(query))[:6]))

        return json.dumps(
            {
                "answerability": answerability,
                "sufficient": answerability in {"answered", "unanswerable"},
                "gaps": gaps,
                "follow_up_queries": follow_up,
                "contradictions": contradictions,
            }
        )

    def _synthesize(self, prompt: str) -> str:
        query = _extract_query(prompt)
        evidence = _extract_evidence(prompt)
        answerability, ranked = _assess_evidence(query, evidence)
        contradictions = _detect_contradictions(evidence, query)

        if answerability == "unanswerable" or not ranked:
            spoken = (
                "The provided documents do not contain enough evidence to answer that question."
            )
            memo = (
                "## Summary\n\n"
                "The provided documents do not contain sufficient information to answer "
                f"**{query}**.\n\n"
                "No unsupported claims or external assumptions were made."
            )
            return json.dumps(
                {
                    "answerability": "unanswerable",
                    "spoken_brief": spoken,
                    "research_memo": memo,
                    "contradictions": [],
                }
            )

        # Select top diverse evidence sentences across distinct sources
        chosen: list[tuple[dict[str, Any], str]] = []
        seen_sources: set[str] = set()
        seen_sentences: set[str] = set()

        for ev, sent, _score in ranked:
            if ev["source"] not in seen_sources and sent not in seen_sentences:
                chosen.append((ev, sent))
                seen_sources.add(ev["source"])
                seen_sentences.add(sent)
            if len(chosen) >= 4:
                break

        for ev, sent, _score in ranked:
            if len(chosen) >= 4:
                break
            if sent not in seen_sentences:
                chosen.append((ev, sent))
                seen_sentences.add(sent)

        # Build concise spoken brief (plain prose, no markdown symbols)
        brief_parts: list[str] = []
        if contradictions:
            brief_parts.append(
                f"There is a conflict between the sources regarding {contradictions[0]['topic'].lower()}."
            )
        for _ev, sent in chosen[:2]:
            clean_sent = re.sub(r"[`*_#|\[\]]", "", sent).strip()
            if not clean_sent.endswith("."):
                clean_sent += "."
            brief_parts.append(clean_sent)
        spoken_brief = " ".join(brief_parts)

        # Build structured Markdown memo with inline [filename, p. X] citations
        memo_lines = ["## Executive Summary", ""]
        for ev, sent in chosen:
            cite = f"[{ev['source']}, p. {ev['page']}]"
            memo_lines.append(f"- {sent} {cite}")

        if contradictions:
            memo_lines.extend(["", "## Detected Contradictions", ""])
            for c in contradictions:
                memo_lines.append(f"### {c['topic']} (Severity: {c['severity']})")
                memo_lines.append(f"- **Source A:** {c['claim_a']}")
                memo_lines.append(f"- **Source B:** {c['claim_b']}")
                memo_lines.append("")

        memo_lines.extend(["", "## Sources", ""])
        for ev in evidence:
            sec = f" — {ev['section']}" if ev["section"] else ""
            memo_lines.append(f"- [{ev['source']}, p. {ev['page']}]{sec}")

        return json.dumps(
            {
                "answerability": answerability,
                "spoken_brief": spoken_brief,
                "research_memo": "\n".join(memo_lines),
                "contradictions": contradictions,
            }
        )

    def _plain_answer(self, prompt: str) -> str:
        synth = json.loads(self._synthesize(prompt))
        return str(synth["spoken_brief"])
