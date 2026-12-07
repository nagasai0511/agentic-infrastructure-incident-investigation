"""Small structured tracing helpers for correlating one assistant request."""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar, Token
from datetime import datetime, timezone
import hashlib
import json
import logging
import re
from typing import Any
from uuid import uuid4

_REQUEST_ID: ContextVar[str | None] = ContextVar("request_trace_id", default=None)
_OPERATION: ContextVar[str | None] = ContextVar("trace_operation", default=None)
_LOGGER = logging.getLogger("agent.trace")
_LOGGER.setLevel(logging.INFO)
_TRACE_HANDLER_MARKER = "_agent_trace_handler"
if not any(
    getattr(handler, _TRACE_HANDLER_MARKER, False) for handler in _LOGGER.handlers
):
    _trace_handler = logging.StreamHandler()
    _trace_handler.setLevel(logging.INFO)
    _trace_handler.setFormatter(logging.Formatter("%(message)s"))
    setattr(_trace_handler, _TRACE_HANDLER_MARKER, True)
    _LOGGER.addHandler(_trace_handler)
_LOGGER.propagate = False
_SECRET = re.compile(
    r"(?i)\b(password|passwd|token|secret|credential|api[_ -]?key|"
    r"authorization|access[_ -]?key|aws_secret_access_key|"
    r"aws_access_key_id|aws_session_token)\b\s*[:=]\s*(['\"]?)[^\s,;\"']+"
)
_BEARER = re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._~+/=-]+")
_AWS_KEY = re.compile(r"\b(?:AKIA|ASIA|ABSK)[A-Z0-9/+=_-]{12,}\b")


def _safe_value(value: Any) -> Any:
    if isinstance(value, str):
        value = _BEARER.sub("Bearer [REDACTED]", value)
        value = _AWS_KEY.sub("[REDACTED AWS KEY]", value)
        return _SECRET.sub(r"\1=[REDACTED]", value[:1_000])
    if isinstance(value, dict):
        return {
            str(key)[:100]: (
                "[REDACTED]"
                if _SECRET.search(str(key))
                else _safe_value(child)
            )
            for key, child in list(value.items())[:50]
        }
    if isinstance(value, (list, tuple)):
        return [_safe_value(child) for child in value[:50]]
    if value is None or isinstance(value, (bool, int, float)):
        return value
    return str(value)[:1_000]


def fingerprint(value: str | bytes) -> str:
    """Return a stable SHA-256 fingerprint without retaining the input."""
    encoded = value.encode("utf-8") if isinstance(value, str) else value
    return hashlib.sha256(encoded).hexdigest()


def begin_request_trace(
    entrypoint: str,
    input_text: str,
) -> tuple[str, Token[str | None]]:
    """Start a request trace and emit a content-free request event."""
    request_id = uuid4().hex
    token = _REQUEST_ID.set(request_id)
    trace_event(
        "application.request_started",
        entrypoint=entrypoint,
        input_chars=len(input_text),
        input_sha256=fingerprint(input_text),
    )
    return request_id, token


def end_request_trace(token: Token[str | None]) -> None:
    """Restore the previous trace context after the request finishes."""
    _REQUEST_ID.reset(token)


def current_request_id() -> str | None:
    return _REQUEST_ID.get()


def current_operation() -> str | None:
    return _OPERATION.get()


def set_operation(operation: str) -> Token[str | None]:
    return _OPERATION.set(operation)


def reset_operation(token: Token[str | None]) -> None:
    _OPERATION.reset(token)


@contextmanager
def operation_scope(operation: str):
    token = set_operation(operation)
    try:
        yield
    finally:
        reset_operation(token)


def trace_event(event: str, *, level: int = logging.INFO, **fields: Any) -> None:
    """Write one JSON log line with the active request ID and event fields."""
    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "event": event,
        "request_id": _REQUEST_ID.get() or "untracked",
        **{key: _safe_value(value) for key, value in fields.items()},
    }
    _LOGGER.log(
        level,
        "%s",
        json.dumps(record, sort_keys=True, separators=(",", ":"), default=str),
    )
