"""Structured JSON logging configuration for VoxScholar.

Uses ``structlog`` so every log line carries correlation context (``request_id``,
``trace_id``, ``session_id``, ``turn_id``) without callers threading extra dicts
through every function signature.
"""

from __future__ import annotations

import logging
import sys
from contextvars import ContextVar
from typing import Any

import structlog

_request_id_var: ContextVar[str | None] = ContextVar("voxscholar_request_id", default=None)
_trace_id_var: ContextVar[str | None] = ContextVar("voxscholar_trace_id", default=None)


def set_correlation_ids(*, request_id: str | None = None, trace_id: str | None = None) -> None:
    """Bind request/trace correlation identifiers to the current async context."""
    if request_id is not None:
        _request_id_var.set(request_id)
    if trace_id is not None:
        _trace_id_var.set(trace_id)


def get_request_id() -> str | None:
    """Return the active ``request_id`` in the current context, if set."""
    return _request_id_var.get()


def get_trace_id() -> str | None:
    """Return the active ``trace_id`` in the current context, if set."""
    return _trace_id_var.get()


def _inject_correlation_ids(
    _logger: Any,
    _method_name: str,
    event_dict: dict[str, Any],
) -> dict[str, Any]:
    """Structlog processor that attaches active request/trace IDs automatically."""
    req_id = _request_id_var.get()
    trace_id = _trace_id_var.get()
    if req_id and "request_id" not in event_dict:
        event_dict["request_id"] = req_id
    if trace_id and "trace_id" not in event_dict:
        event_dict["trace_id"] = trace_id
    return event_dict


def configure_logging(level: str = "INFO") -> None:
    """Configure stdlib logging and structlog for single-line JSON output."""
    numeric_level = getattr(logging, level.upper(), logging.INFO)
    logging.basicConfig(
        format="%(message)s",
        stream=sys.stdout,
        level=numeric_level,
        force=True,
    )
    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            _inject_correlation_ids,
            structlog.processors.add_log_level,
            structlog.processors.TimeStamper(fmt="iso", utc=True),
            structlog.processors.StackInfoRenderer(),
            structlog.processors.format_exc_info,
            structlog.processors.JSONRenderer(),
        ],
        wrapper_class=structlog.make_filtering_bound_logger(numeric_level),
        context_class=dict,
        logger_factory=structlog.PrintLoggerFactory(),
        cache_logger_on_first_use=True,
    )


def get_logger(name: str = "voxscholar") -> structlog.BoundLogger:
    """Return a bound structlog logger tagged with ``logger_name``."""
    return structlog.get_logger().bind(logger_name=name)
