"""Observability helpers: structured logging, span tracing, and metrics."""

from voxscholar.observability.logging import (
    configure_logging,
    get_logger,
    get_request_id,
    get_trace_id,
    set_correlation_ids,
)
from voxscholar.observability.metrics import MetricsRegistry, metrics_registry
from voxscholar.observability.tracing import (
    CANONICAL_SPAN_NAMES,
    SpanRecord,
    clear_spans,
    get_recent_spans,
    new_trace_id,
    start_span,
)

__all__ = [
    "CANONICAL_SPAN_NAMES",
    "MetricsRegistry",
    "SpanRecord",
    "clear_spans",
    "configure_logging",
    "get_logger",
    "get_recent_spans",
    "get_request_id",
    "get_trace_id",
    "metrics_registry",
    "new_trace_id",
    "set_correlation_ids",
    "start_span",
]
