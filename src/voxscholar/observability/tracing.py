"""Lightweight in-memory span recorder matching the VoxScholar trace hierarchy.

Why a built-in tracer:
    Full OpenTelemetry / Phoenix / LangSmith exporters are optional extras.
    Keeping a dependency-free span tree in memory guarantees every turn, voice
    stage, and LangGraph node emits consistent latency records matching the
    canonical span names out of the box:

    ``turn``, ``vad``, ``stt``, ``router_ack``, ``langgraph.planner``,
    ``langgraph.retriever``, ``langgraph.critic``, ``langgraph.synthesizer``,
    ``speech_sanitizer``, ``tts``.
"""

from __future__ import annotations

import time
import uuid
from collections import deque
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any

from voxscholar.observability.logging import set_correlation_ids

CANONICAL_SPAN_NAMES: frozenset[str] = frozenset(
    {
        "turn",
        "vad",
        "stt",
        "router_ack",
        "langgraph.planner",
        "langgraph.retriever",
        "langgraph.critic",
        "langgraph.synthesizer",
        "speech_sanitizer",
        "tts",
    }
)


@dataclass(slots=True)
class SpanRecord:
    """Single completed timing span within a trace."""

    name: str
    trace_id: str
    span_id: str
    parent_span_id: str | None
    start_ns: int
    end_ns: int
    duration_ms: float
    attributes: dict[str, Any] = field(default_factory=dict)
    status: str = "ok"
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize span for JSON diagnostics or debug traces."""
        return {
            "name": self.name,
            "trace_id": self.trace_id,
            "span_id": self.span_id,
            "parent_span_id": self.parent_span_id,
            "duration_ms": round(self.duration_ms, 3),
            "attributes": dict(self.attributes),
            "status": self.status,
            "error": self.error,
        }


class _ActiveSpan:
    """Mutable handle exposed inside ``with span(...) as s:`` blocks."""

    def __init__(self, name: str, trace_id: str, span_id: str, parent_span_id: str | None) -> None:
        self.name = name
        self.trace_id = trace_id
        self.span_id = span_id
        self.parent_span_id = parent_span_id
        self.start_ns = time.perf_counter_ns()
        self.attributes: dict[str, Any] = {}
        self.status = "ok"
        self.error: str | None = None

    def set_attribute(self, key: str, value: Any) -> None:
        """Attach scalar or metadata attribute to the span."""
        self.attributes[key] = value


_current_span_var: ContextVar[_ActiveSpan | None] = ContextVar(
    "voxscholar_active_span", default=None
)
_recent_spans: deque[SpanRecord] = deque(maxlen=1000)


def new_trace_id() -> str:
    """Generate a 32-hex-character W3C-compatible trace ID."""
    return uuid.uuid4().hex


@contextmanager
def start_span(
    name: str,
    *,
    trace_id: str | None = None,
    attributes: dict[str, Any] | None = None,
) -> Iterator[_ActiveSpan]:
    """Record a nested timing span bound to the current async context."""
    parent = _current_span_var.get()
    resolved_trace_id = trace_id or (parent.trace_id if parent else new_trace_id())
    span_id = uuid.uuid4().hex[:16]
    active = _ActiveSpan(
        name=name,
        trace_id=resolved_trace_id,
        span_id=span_id,
        parent_span_id=parent.span_id if parent else None,
    )
    if attributes:
        active.attributes.update(attributes)

    set_correlation_ids(trace_id=resolved_trace_id)
    token = _current_span_var.set(active)
    try:
        yield active
    except Exception as exc:
        active.status = "error"
        active.error = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        end_ns = time.perf_counter_ns()
        _current_span_var.reset(token)
        record = SpanRecord(
            name=active.name,
            trace_id=active.trace_id,
            span_id=active.span_id,
            parent_span_id=active.parent_span_id,
            start_ns=active.start_ns,
            end_ns=end_ns,
            duration_ms=(end_ns - active.start_ns) / 1_000_000.0,
            attributes=active.attributes,
            status=active.status,
            error=active.error,
        )
        _recent_spans.append(record)


def get_recent_spans(*, trace_id: str | None = None, limit: int = 100) -> list[SpanRecord]:
    """Return recently completed spans, optionally filtered by ``trace_id``."""
    spans = list(_recent_spans)
    if trace_id is not None:
        spans = [s for s in spans if s.trace_id == trace_id]
    return spans[-limit:]


def clear_spans() -> None:
    """Clear in-memory span buffer (useful for isolated tests)."""
    _recent_spans.clear()
