"""Zero-dependency OpenTelemetry GenAI tracing and OTLP/HTTP JSON export.

This module does not import the OpenTelemetry SDK. Spans use W3C TraceContext
identifiers, a ``ContextVar``-scoped active span so nested ``asyncio`` tasks
keep parent-child links, and OpenTelemetry GenAI semantic convention
attributes. Export is off unless ``PROAGENT_OTEL_EXPORTER`` is ``memory``,
``jsonl``, or ``otlp_http``.

Prompt text, tool payloads, API keys, and Authorization headers are omitted
unless ``PROAGENT_OTEL_CAPTURE_CONTENT=true``. Even then, secret-like values
are redacted.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import secrets
import threading
import time
from collections import deque
from contextlib import contextmanager
from contextvars import ContextVar, Token
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterator, List, Mapping, Optional, Protocol, Sequence
from urllib.parse import urlparse

from proagent_os.config import get_settings

logger = logging.getLogger("proagent.otel")

GENAI_EXPORTERS = frozenset({"memory", "jsonl", "otlp_http"})

OP_INVOKE_AGENT = "invoke_agent"
OP_CHAT = "chat"
OP_EXECUTE_TOOL = "execute_tool"
SPAN_HTTP_SERVER = "http.request"

_TRACEPARENT_RE = re.compile(
    r"^([0-9a-f]{2})-([0-9a-f]{32})-([0-9a-f]{16})-([0-9a-f]{2})$"
)
_HEX32_RE = re.compile(r"^[0-9a-f]{32}$")
_HEX16_RE = re.compile(r"^[0-9a-f]{16}$")
_ZERO_TRACE = "0" * 32
_ZERO_SPAN = "0" * 16

_SECRET_KEY_RE = re.compile(
    r"(^|[._-])(authorization|api[_-]?key|secret|password|passwd|token|cookie|credential|bearer)([._-]|$)",
    re.IGNORECASE,
)
_SECRET_VALUE_RE = re.compile(
    r"(?i)(sk-[A-Za-z0-9_\-]{8,}|bearer\s+[A-Za-z0-9._\-+=/]{8,}|api[_-]?key\s*[:=]\s*\S+)"
)
_CONTENT_KEYS = frozenset(
    {
        "gen_ai.prompt",
        "gen_ai.completion",
        "gen_ai.input.messages",
        "gen_ai.output.messages",
        "gen_ai.tool.input",
        "gen_ai.tool.output",
        "proagent.prompt",
        "proagent.completion",
        "proagent.tool.arguments",
        "proagent.tool.output",
    }
)

_current_span: ContextVar[Optional["Span"]] = ContextVar(
    "proagent_otel_current_span", default=None
)
_remote_parent: ContextVar[Optional["TraceParent"]] = ContextVar(
    "proagent_otel_remote_parent", default=None
)

_exporter_lock = threading.Lock()
_exporter: Optional["SpanExporter"] = None
_exporter_name: str = ""
_otlp_transport: Any = None
_pending_export_tasks: List[asyncio.Task[Any]] = []


@dataclass(frozen=True)
class TraceParent:
    """Parsed W3C ``traceparent`` fields."""

    version: str
    trace_id: str
    parent_span_id: str
    flags: str

    def header(self) -> str:
        return f"{self.version}-{self.trace_id}-{self.parent_span_id}-{self.flags}"


@dataclass
class Span:
    """One finished or in-flight GenAI span."""

    name: str
    trace_id: str
    span_id: str
    parent_span_id: str = ""
    kind: int = 1
    start_time_unix_nano: int = 0
    end_time_unix_nano: int = 0
    attributes: Dict[str, Any] = field(default_factory=dict)
    status_code: int = 1
    status_message: str = ""
    sampled: bool = True

    def set_attribute(self, key: str, value: Any) -> None:
        cleaned = _sanitize_attribute(key, value)
        if cleaned is None:
            return
        attr_key, attr_value = cleaned
        self.attributes[attr_key] = attr_value

    def set_attributes(self, attributes: Optional[Mapping[str, Any]]) -> None:
        if not attributes:
            return
        for key, value in attributes.items():
            self.set_attribute(key, value)

    def set_status(self, code: int, message: str = "") -> None:
        self.status_code = int(code)
        self.status_message = message or ""

    def traceparent(self) -> str:
        flags = "01" if self.sampled else "00"
        return format_traceparent(self.trace_id, self.span_id, flags)

    def to_record(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "trace_id": self.trace_id,
            "span_id": self.span_id,
            "parent_span_id": self.parent_span_id,
            "kind": self.kind,
            "start_time_unix_nano": self.start_time_unix_nano,
            "end_time_unix_nano": self.end_time_unix_nano,
            "attributes": dict(self.attributes),
            "status_code": self.status_code,
        }


class NoOpSpan:
    """Stand-in yielded when GenAI tracing is off."""

    name = ""
    trace_id = ""
    span_id = ""
    parent_span_id = ""
    attributes: Dict[str, Any] = {}

    def set_attribute(self, key: str, value: Any) -> None:
        return None

    def set_attributes(self, attributes: Optional[Mapping[str, Any]]) -> None:
        return None

    def set_status(self, code: int, message: str = "") -> None:
        return None

    def traceparent(self) -> str:
        return ""


_NOOP_SPAN = NoOpSpan()


class SpanExporter(Protocol):
    def export(self, spans: Sequence[Span]) -> None: ...

    def shutdown(self) -> None: ...


class NoneExporter:
    """Default exporter: no network, no file I/O."""

    def export(self, spans: Sequence[Span]) -> None:
        return None

    def shutdown(self) -> None:
        return None


class MemorySpanExporter:
    """In-memory ring buffer for tests and programmatic inspection."""

    def __init__(self, maxlen: int = 4096) -> None:
        self._spans: deque[Span] = deque(maxlen=max(1, int(maxlen)))
        self._lock = threading.Lock()

    def export(self, spans: Sequence[Span]) -> None:
        with self._lock:
            for span in spans:
                self._spans.append(span)

    def get_finished_spans(self) -> List[Span]:
        with self._lock:
            return list(self._spans)

    def clear(self) -> None:
        with self._lock:
            self._spans.clear()

    def shutdown(self) -> None:
        return None


class JsonlSpanExporter:
    """Append compact span JSON lines. I/O errors never raise to the caller."""

    def __init__(self, path: str) -> None:
        self.path = (path or "").strip()
        self._lock = threading.Lock()

    def export(self, spans: Sequence[Span]) -> None:
        if not self.path:
            logger.warning("PROAGENT_OTEL_JSONL_PATH is empty; JSONL export skipped")
            return
        try:
            target = Path(self.path)
            target.parent.mkdir(parents=True, exist_ok=True)
            lines = [
                json.dumps(span.to_record(), ensure_ascii=False, separators=(",", ":"), default=str)
                + "\n"
                for span in spans
            ]
            payload = "".join(lines)
            with self._lock:
                with open(target, "a", encoding="utf-8") as handle:
                    handle.write(payload)
                    handle.flush()
                    os.fsync(handle.fileno())
        except Exception:
            logger.warning("JSONL span export failed", exc_info=True)

    def shutdown(self) -> None:
        return None


class OtlpHttpJsonExporter:
    """POST OTLP/HTTP JSON traces. Failures are logged and swallowed."""

    def __init__(
        self,
        endpoint: str,
        *,
        headers: Optional[Mapping[str, str]] = None,
        timeout_s: float = 2.0,
        service_name: str = "proagent-os",
        transport: Any = None,
    ) -> None:
        self.endpoint = endpoint
        self.headers = dict(headers or {})
        self.timeout_s = timeout_s
        self.service_name = service_name
        self.transport = transport
        self._tasks: List[asyncio.Task[Any]] = []
        self._lock = threading.Lock()

    def export(self, spans: Sequence[Span]) -> None:
        if not spans:
            return
        payload = build_otlp_payload(spans, service_name=self.service_name)
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            thread = threading.Thread(
                target=self._export_sync,
                args=(payload,),
                name="proagent-otlp-export",
                daemon=True,
            )
            thread.start()
            return
        task = loop.create_task(self._export_async(payload))
        with self._lock:
            self._tasks.append(task)
            _pending_export_tasks.append(task)

        def _done(done: asyncio.Task[Any]) -> None:
            with self._lock:
                if done in self._tasks:
                    self._tasks.remove(done)
                if done in _pending_export_tasks:
                    _pending_export_tasks.remove(done)

        task.add_done_callback(_done)

    def _client_kwargs(self) -> Dict[str, Any]:
        kwargs: Dict[str, Any] = {"timeout": self.timeout_s}
        transport = self.transport if self.transport is not None else _otlp_transport
        if transport is not None:
            kwargs["transport"] = transport
        return kwargs

    def _request_headers(self) -> Dict[str, str]:
        headers = {"Content-Type": "application/json"}
        headers.update(self.headers)
        return headers

    async def _export_async(self, payload: Dict[str, Any]) -> None:
        try:
            import httpx

            async with httpx.AsyncClient(**self._client_kwargs()) as client:
                response = await client.post(
                    self.endpoint,
                    json=payload,
                    headers=self._request_headers(),
                )
                if response.status_code >= 400:
                    logger.warning(
                        "OTLP HTTP export returned status=%s",
                        response.status_code,
                    )
        except Exception:
            logger.warning("OTLP HTTP export failed", exc_info=True)

    def _export_sync(self, payload: Dict[str, Any]) -> None:
        try:
            import httpx

            with httpx.Client(**self._client_kwargs()) as client:
                response = client.post(
                    self.endpoint,
                    json=payload,
                    headers=self._request_headers(),
                )
                if response.status_code >= 400:
                    logger.warning(
                        "OTLP HTTP export returned status=%s",
                        response.status_code,
                    )
        except Exception:
            logger.warning("OTLP HTTP export failed", exc_info=True)

    async def flush(self) -> None:
        with self._lock:
            pending = list(self._tasks)
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)

    def shutdown(self) -> None:
        return None


def genai_tracing_enabled() -> bool:
    """True when the zero-dependency GenAI tracer should record spans."""
    try:
        return get_settings().otel_exporter in GENAI_EXPORTERS
    except Exception:
        return False


def capture_content_enabled() -> bool:
    try:
        return bool(get_settings().otel_capture_content)
    except Exception:
        return False


def parse_traceparent(header: Optional[str]) -> Optional[TraceParent]:
    """Parse a W3C ``traceparent`` header. Malformed values return ``None``."""
    if not header or not isinstance(header, str):
        return None
    text = header.strip().lower()
    if not text:
        return None
    # Future versions may append extra fields. Version 00 is exactly four parts.
    parts = text.split("-")
    if len(parts) < 4:
        return None
    version, trace_id, parent_id, flags = parts[0], parts[1], parts[2], parts[3]
    candidate = f"{version}-{trace_id}-{parent_id}-{flags}"
    match = _TRACEPARENT_RE.match(candidate)
    if match is None:
        return None
    if version == "ff":
        return None
    if version == "00" and len(parts) != 4:
        return None
    if trace_id == _ZERO_TRACE or parent_id == _ZERO_SPAN:
        return None
    if not _HEX32_RE.match(trace_id) or not _HEX16_RE.match(parent_id):
        return None
    return TraceParent(
        version=version,
        trace_id=trace_id,
        parent_span_id=parent_id,
        flags=flags,
    )


def format_traceparent(trace_id: str, span_id: str, flags: str = "01") -> str:
    return f"00-{trace_id}-{span_id}-{flags}"


def new_trace_id() -> str:
    while True:
        value = secrets.token_hex(16)
        if value != _ZERO_TRACE:
            return value


def new_span_id() -> str:
    while True:
        value = secrets.token_hex(8)
        if value != _ZERO_SPAN:
            return value


def current_span() -> Optional[Span]:
    span = _current_span.get()
    return span if isinstance(span, Span) else None


def current_traceparent() -> str:
    span = current_span()
    if span is None:
        return ""
    return span.traceparent()


def bind_remote_parent(parsed: Optional[TraceParent]) -> Token[Optional[TraceParent]]:
    return _remote_parent.set(parsed)


def reset_remote_parent(token: Token[Optional[TraceParent]]) -> None:
    _remote_parent.reset(token)


def validate_otel_endpoint(url: str) -> Optional[str]:
    """Return a cleaned http(s) URL, or ``None`` when the value is unsafe."""
    text = (url or "").strip()
    if not text:
        return None
    try:
        parsed = urlparse(text)
    except Exception:
        return None
    if parsed.scheme not in {"http", "https"}:
        return None
    if not parsed.netloc:
        return None
    if parsed.username or parsed.password:
        return None
    return text


def parse_otel_headers(raw: str) -> Dict[str, str]:
    """Parse ``Key=Value`` pairs. Values are never logged by this helper."""
    headers: Dict[str, str] = {}
    text = (raw or "").strip()
    if not text:
        return headers
    chunks: List[str]
    if text.startswith("{"):
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            parsed = None
        if isinstance(parsed, dict):
            for key, value in parsed.items():
                name = str(key).strip()
                if name:
                    headers[name] = str(value)
            return headers
    if "\n" in text:
        chunks = [line.strip() for line in text.splitlines() if line.strip()]
    else:
        chunks = [part.strip() for part in chunks_split(text) if part.strip()]
    for chunk in chunks:
        if "=" not in chunk:
            continue
        key, value = chunk.split("=", 1)
        name = key.strip()
        if name:
            headers[name] = value.strip()
    return headers


def chunks_split(text: str) -> List[str]:
    if "," in text:
        return text.split(",")
    return [text]


def set_otlp_transport(transport: Any) -> None:
    """Test hook: inject an httpx transport so export stays in-process."""
    global _otlp_transport
    _otlp_transport = transport


def reset_genai_tracing() -> None:
    """Drop cached exporter state. Does not import OpenTelemetry."""
    global _exporter, _exporter_name, _otlp_transport
    with _exporter_lock:
        exporter = _exporter
        _exporter = None
        _exporter_name = ""
    _otlp_transport = None
    _pending_export_tasks.clear()
    if exporter is not None:
        try:
            exporter.shutdown()
        except Exception:
            logger.warning("GenAI exporter shutdown failed", exc_info=True)
    _current_span.set(None)
    _remote_parent.set(None)


def shutdown_genai_tracing() -> None:
    reset_genai_tracing()


def get_memory_exporter() -> Optional[MemorySpanExporter]:
    exporter = _get_exporter()
    if isinstance(exporter, MemorySpanExporter):
        return exporter
    return None


def get_finished_spans() -> List[Span]:
    exporter = get_memory_exporter()
    if exporter is None:
        return []
    return exporter.get_finished_spans()


async def flush_genai_exports() -> None:
    exporter = _exporter
    flush = getattr(exporter, "flush", None)
    if flush is not None:
        result = flush()
        if asyncio.iscoroutine(result):
            await result
    pending = [task for task in list(_pending_export_tasks) if not task.done()]
    if pending:
        await asyncio.gather(*pending, return_exceptions=True)


def _get_exporter() -> SpanExporter:
    global _exporter, _exporter_name
    settings = get_settings()
    name = settings.otel_exporter
    with _exporter_lock:
        if _exporter is not None and _exporter_name == name:
            return _exporter
        _exporter = _build_exporter(settings)
        _exporter_name = name
        return _exporter


def _build_exporter(settings: Any) -> SpanExporter:
    name = settings.otel_exporter
    if name == "memory":
        return MemorySpanExporter()
    if name == "jsonl":
        return JsonlSpanExporter(getattr(settings, "otel_jsonl_path", "") or "")
    if name == "otlp_http":
        endpoint = (getattr(settings, "otel_endpoint", "") or "").strip()
        if not endpoint:
            endpoint = (getattr(settings, "otel_exporter_otlp_endpoint", "") or "").strip()
        safe = validate_otel_endpoint(endpoint)
        if safe is None:
            logger.warning(
                "PROAGENT_OTEL_ENDPOINT is missing or not an http(s) URL; OTLP export disabled"
            )
            return NoneExporter()
        headers = parse_otel_headers(getattr(settings, "otel_headers", "") or "")
        return OtlpHttpJsonExporter(
            safe,
            headers=headers,
            service_name=settings.otel_service_name or "proagent-os",
            transport=_otlp_transport,
        )
    return NoneExporter()


def _now_unix_nano() -> int:
    return time.time_ns()


def _sanitize_attribute(key: str, value: Any) -> Optional[tuple[str, Any]]:
    if value is None:
        return None
    name = str(key or "").strip()
    if not name:
        return None
    if _SECRET_KEY_RE.search(name):
        return None
    if name in _CONTENT_KEYS and not capture_content_enabled():
        return None
    if isinstance(value, bool):
        cleaned: Any = value
    elif isinstance(value, int) and not isinstance(value, bool):
        cleaned = int(value)
    elif isinstance(value, float):
        cleaned = float(value)
    elif isinstance(value, str):
        cleaned = _redact_text(value)
    else:
        cleaned = _redact_text(str(value))
    if isinstance(cleaned, str) and _SECRET_VALUE_RE.search(cleaned):
        cleaned = "[redacted]"
    return name, cleaned


def _redact_text(value: str, *, limit: int = 2000) -> str:
    text = value if len(value) <= limit else value[:limit]
    return _SECRET_VALUE_RE.sub("[redacted]", text)


def maybe_capture_content(span: Any, key: str, value: Any) -> None:
    """Attach prompt/tool payload only when capture is opted in."""
    if span is None or not capture_content_enabled():
        return
    if value is None:
        return
    setter = getattr(span, "set_attribute", None)
    if setter is None:
        return
    setter(key, value if isinstance(value, str) else str(value))


def _parent_ids() -> tuple[str, str, bool]:
    current = current_span()
    if current is not None:
        return current.trace_id, current.span_id, current.sampled
    remote = _remote_parent.get()
    if remote is not None:
        try:
            sampled = bool(int(remote.flags, 16) & 0x01)
        except ValueError:
            sampled = True
        return remote.trace_id, remote.parent_span_id, sampled
    return new_trace_id(), "", True


@contextmanager
def start_span(
    name: str,
    *,
    kind: int = 1,
    attributes: Optional[Mapping[str, Any]] = None,
) -> Iterator[Any]:
    """Start a GenAI span, or yield a no-op when tracing is off."""
    if not genai_tracing_enabled():
        yield _NOOP_SPAN
        return
    trace_id, parent_span_id, sampled = _parent_ids()
    span = Span(
        name=name,
        trace_id=trace_id,
        span_id=new_span_id(),
        parent_span_id=parent_span_id,
        kind=kind,
        start_time_unix_nano=_now_unix_nano(),
        sampled=sampled,
    )
    span.set_attributes(attributes)
    token = _current_span.set(span)
    try:
        yield span
    except Exception as exc:
        # HITL pauses and cooperative cancels are control flow, not span failures.
        if type(exc).__name__ not in {"RunPaused", "TaskCanceledError"}:
            span.set_status(2, type(exc).__name__)
        raise
    finally:
        span.end_time_unix_nano = _now_unix_nano()
        _current_span.reset(token)
        try:
            _get_exporter().export([span])
        except Exception:
            logger.warning("span export failed", exc_info=True)


@contextmanager
def invoke_agent_span(
    *,
    agent_name: str,
    tenant_id: str = "",
    task_id: str = "",
    session_id: Optional[str] = None,
    parent_task_id: Optional[str] = None,
    delegation_depth: Optional[int] = None,
) -> Iterator[Any]:
    attributes: Dict[str, Any] = {
        "gen_ai.operation.name": OP_INVOKE_AGENT,
        "gen_ai.agent.name": agent_name or "orchestrator",
    }
    if tenant_id:
        attributes["proagent.tenant_id"] = tenant_id
    if task_id:
        attributes["proagent.task_id"] = task_id
    if session_id:
        attributes["proagent.session_id"] = session_id
    if parent_task_id:
        attributes["proagent.parent_task_id"] = parent_task_id
    if delegation_depth is not None:
        attributes["proagent.delegation_depth"] = int(delegation_depth)
    with start_span(OP_INVOKE_AGENT, kind=1, attributes=attributes) as span:
        yield span


@contextmanager
def chat_span(
    *,
    system: str,
    model: str = "",
    attributes: Optional[Mapping[str, Any]] = None,
) -> Iterator[Any]:
    payload: Dict[str, Any] = {
        "gen_ai.operation.name": OP_CHAT,
        "gen_ai.system": system or "unknown",
    }
    if model:
        payload["gen_ai.request.model"] = model
    if attributes:
        payload.update(dict(attributes))
    with start_span(OP_CHAT, kind=3, attributes=payload) as span:
        yield span


@contextmanager
def execute_tool_span(
    *,
    tool_name: str,
    tool_call_id: str = "",
    attributes: Optional[Mapping[str, Any]] = None,
) -> Iterator[Any]:
    payload: Dict[str, Any] = {
        "gen_ai.operation.name": OP_EXECUTE_TOOL,
        "gen_ai.tool.name": tool_name or "",
    }
    if tool_call_id:
        payload["gen_ai.tool.call.id"] = tool_call_id
    if attributes:
        payload.update(dict(attributes))
    with start_span(OP_EXECUTE_TOOL, kind=1, attributes=payload) as span:
        yield span


@contextmanager
def http_server_span(
    *,
    method: str,
    path: str,
    traceparent_header: Optional[str] = None,
) -> Iterator[Any]:
    parsed = parse_traceparent(traceparent_header)
    remote_token = bind_remote_parent(parsed)
    try:
        attributes = {
            "http.method": method,
            "http.path": path,
        }
        with start_span(SPAN_HTTP_SERVER, kind=2, attributes=attributes) as span:
            yield span
    finally:
        reset_remote_parent(remote_token)


def record_chat_usage(
    span: Any,
    response: Any,
    *,
    messages: Any = None,
    request_model: str = "",
) -> None:
    """Attach GenAI usage, model, and estimated cost to a chat span."""
    if span is None or isinstance(span, NoOpSpan):
        return
    from proagent_os.metering import estimate_llm_cost_usd, llm_usage_breakdown

    model = getattr(response, "model", None) or request_model
    if model:
        span.set_attribute("gen_ai.request.model", str(model))
        span.set_attribute("gen_ai.response.model", str(model))
    breakdown = llm_usage_breakdown(response, messages=messages)
    span.set_attribute("gen_ai.usage.input_tokens", int(breakdown.get("prompt_tokens") or 0))
    span.set_attribute("gen_ai.usage.output_tokens", int(breakdown.get("completion_tokens") or 0))
    span.set_attribute(
        "gen_ai.usage.cache_read.input_tokens",
        int(breakdown.get("cached_input_tokens") or 0),
    )
    span.set_attribute(
        "gen_ai.usage.cache_creation.input_tokens",
        int(breakdown.get("cache_write_tokens") or 0),
    )
    usage = getattr(response, "usage", None) or {}
    cost = estimate_llm_cost_usd(
        int(breakdown.get("prompt_tokens") or 0),
        int(breakdown.get("completion_tokens") or 0),
        usage=usage if isinstance(usage, dict) else {},
        cached_input_tokens=int(breakdown.get("cached_input_tokens") or 0),
        cache_write_tokens=int(breakdown.get("cache_write_tokens") or 0),
    )
    span.set_attribute("proagent.cost_usd", float(cost))
    if capture_content_enabled():
        maybe_capture_content(span, "gen_ai.completion", getattr(response, "content", None) or "")


def typed_attribute(key: str, value: Any) -> Dict[str, Any]:
    if isinstance(value, bool):
        encoded: Dict[str, Any] = {"boolValue": value}
    elif isinstance(value, int) and not isinstance(value, bool):
        encoded = {"intValue": str(int(value))}
    elif isinstance(value, float):
        encoded = {"doubleValue": float(value)}
    else:
        encoded = {"stringValue": str(value)}
    return {"key": key, "value": encoded}


def build_otlp_payload(
    spans: Sequence[Span],
    *,
    service_name: str = "proagent-os",
) -> Dict[str, Any]:
    """Build an OTLP/HTTP JSON ``ExportTraceServiceRequest`` body."""
    otlp_spans = []
    for span in spans:
        item: Dict[str, Any] = {
            "traceId": span.trace_id,
            "spanId": span.span_id,
            "name": span.name,
            "kind": int(span.kind),
            "startTimeUnixNano": str(span.start_time_unix_nano),
            "endTimeUnixNano": str(span.end_time_unix_nano),
            "attributes": [
                typed_attribute(key, value) for key, value in span.attributes.items()
            ],
            "status": {"code": int(span.status_code)},
        }
        if span.parent_span_id:
            item["parentSpanId"] = span.parent_span_id
        if span.status_message:
            item["status"]["message"] = span.status_message
        otlp_spans.append(item)
    return {
        "resourceSpans": [
            {
                "resource": {
                    "attributes": [
                        typed_attribute("service.name", service_name or "proagent-os")
                    ]
                },
                "scopeSpans": [
                    {
                        "scope": {"name": "proagent_os"},
                        "spans": otlp_spans,
                    }
                ],
            }
        ]
    }
