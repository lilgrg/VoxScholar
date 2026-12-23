"""Intent classifier and sub-second spoken acknowledgment generator."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

QueryRoute = Literal["conversational", "single_hop", "deep_research"]

_CONVERSATIONAL_TRIGGERS: frozenset[str] = frozenset(
    {"hi", "hello", "hey", "thanks", "thank you", "bye", "goodbye", "ok", "okay"}
)
_DEEP_RESEARCH_KEYWORDS: tuple[str, ...] = (
    "compare",
    "contradiction",
    "conflict",
    "agree",
    "relate",
    "why would",
    "across",
    "synthesize",
    "difference between",
    "versus",
    "vs",
    "multi",
    "tradeoff",
    "trade-off",
)


@dataclass(frozen=True, slots=True)
class RouteDecision:
    """Routing outcome selecting latency tier and optional thinking ack."""

    route: QueryRoute
    ack_text: str | None
    needs_research: bool


def classify_query(text: str) -> RouteDecision:
    """Classify user query into conversational, single-hop, or deep research."""
    cleaned = text.strip().lower().rstrip("?.!")
    if not cleaned or cleaned in _CONVERSATIONAL_TRIGGERS:
        return RouteDecision(
            route="conversational",
            ack_text=None,
            needs_research=False,
        )

    if any(kw in cleaned for kw in _DEEP_RESEARCH_KEYWORDS) or len(cleaned.split()) >= 14:
        return RouteDecision(
            route="deep_research",
            ack_text="Good question. Let me cross-check your documents for that.",
            needs_research=True,
        )

    return RouteDecision(
        route="single_hop",
        ack_text="Checking your documents now.",
        needs_research=True,
    )
