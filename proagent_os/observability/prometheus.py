"""Zero-dependency Prometheus exposition (text format 0.0.4).

``PROAGENT_PROMETHEUS_METRICS_ENABLED`` defaults to false. When it is off,
``GET /metrics`` returns HTTP 404 and the record helpers are no-ops.

The registry is process-local and guarded by ``threading.Lock``. Route labels
use the FastAPI matched path template, or ``unmatched`` when no route matched,
so 404 scans cannot explode cardinality.
"""

from __future__ import annotations

import hmac
import threading
import time
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from fastapi import Request
from fastapi.responses import PlainTextResponse, Response

from proagent_os.config import get_settings

CONTENT_TYPE = "text/plain; version=0.0.4; charset=utf-8"

DEFAULT_BUCKETS: Tuple[float, ...] = (
    0.005,
    0.01,
    0.025,
    0.05,
    0.1,
    0.25,
    0.5,
    1.0,
    2.5,
    5.0,
    10.0,
)

_PROCESS_STARTED = time.monotonic()
_LOCK = threading.Lock()

_TASK_STATUSES = frozenset(
    {
        "completed",
        "failed",
        "canceled",
        "cancelled",
        "awaiting_human",
        "queued",
        "running",
    }
)
_TOKEN_TYPES = frozenset({"input", "output", "cached"})
_TOOL_OUTCOMES = frozenset({"ok", "error", "blocked", "awaiting_approval"})
_HITL_DECISIONS = frozenset({"approved", "rejected"})
_CACHE_RESULTS = frozenset({"hit", "miss"})


def escape_label_value(value: str) -> str:
    """Escape a Prometheus label value: ``\\``, ``"``, and newlines."""
    return (
        str(value)
        .replace("\\", "\\\\")
        .replace("\n", "\\n")
        .replace('"', '\\"')
    )


def _format_labels(labelnames: Sequence[str], values: Sequence[str]) -> str:
    if not labelnames:
        return ""
    parts = [
        f'{name}="{escape_label_value(value)}"'
        for name, value in zip(labelnames, values)
    ]
    return "{" + ",".join(parts) + "}"


def _metric_line(name: str, labels: str, value: float) -> str:
    if value == int(value) and abs(value) < 1e15:
        rendered = str(int(value))
    else:
        rendered = repr(float(value))
    return f"{name}{labels} {rendered}"


class Counter:
    def __init__(self, name: str, documentation: str, labelnames: Sequence[str] = ()) -> None:
        self.name = name
        self.documentation = documentation
        self.labelnames = tuple(labelnames)
        self._values: Dict[Tuple[str, ...], float] = {}

    def inc(self, amount: float = 1.0, **labels: str) -> None:
        if amount < 0:
            return
        key = tuple(str(labels.get(name, "")) for name in self.labelnames)
        self._values[key] = self._values.get(key, 0.0) + float(amount)

    def reset(self) -> None:
        self._values.clear()

    def render(self) -> List[str]:
        lines = [
            f"# HELP {self.name} {self.documentation}",
            f"# TYPE {self.name} counter",
        ]
        for key in sorted(self._values):
            labels = _format_labels(self.labelnames, key)
            lines.append(_metric_line(self.name, labels, self._values[key]))
        return lines


class Gauge:
    def __init__(self, name: str, documentation: str, labelnames: Sequence[str] = ()) -> None:
        self.name = name
        self.documentation = documentation
        self.labelnames = tuple(labelnames)
        self._values: Dict[Tuple[str, ...], float] = {}

    def set(self, value: float, **labels: str) -> None:
        key = tuple(str(labels.get(name, "")) for name in self.labelnames)
        self._values[key] = float(value)

    def reset(self) -> None:
        self._values.clear()

    def render(self, live: Optional[Mapping[Tuple[str, ...], float]] = None) -> List[str]:
        values = dict(self._values)
        if live:
            values.update(live)
        lines = [
            f"# HELP {self.name} {self.documentation}",
            f"# TYPE {self.name} gauge",
        ]
        if not values and not self.labelnames:
            lines.append(_metric_line(self.name, "", 0.0))
            return lines
        for key in sorted(values):
            labels = _format_labels(self.labelnames, key)
            lines.append(_metric_line(self.name, labels, values[key]))
        return lines


class Histogram:
    def __init__(
        self,
        name: str,
        documentation: str,
        buckets: Sequence[float] = DEFAULT_BUCKETS,
        labelnames: Sequence[str] = (),
    ) -> None:
        self.name = name
        self.documentation = documentation
        self.labelnames = tuple(labelnames)
        self.buckets = tuple(float(b) for b in buckets)
        self._counts: Dict[Tuple[str, ...], int] = {}
        self._sums: Dict[Tuple[str, ...], float] = {}
        self._bucket_hits: Dict[Tuple[str, ...], List[int]] = {}

    def observe(self, value: float, **labels: str) -> None:
        key = tuple(str(labels.get(name, "")) for name in self.labelnames)
        amount = float(value)
        self._counts[key] = self._counts.get(key, 0) + 1
        self._sums[key] = self._sums.get(key, 0.0) + amount
        hits = self._bucket_hits.get(key)
        if hits is None:
            hits = [0] * len(self.buckets)
            self._bucket_hits[key] = hits
        for index, bound in enumerate(self.buckets):
            if amount <= bound:
                hits[index] += 1

    def reset(self) -> None:
        self._counts.clear()
        self._sums.clear()
        self._bucket_hits.clear()

    def render(self) -> List[str]:
        lines = [
            f"# HELP {self.name} {self.documentation}",
            f"# TYPE {self.name} histogram",
        ]
        keys = sorted(self._counts) or ([()] if not self.labelnames else [])
        if not keys and not self.labelnames:
            keys = [()]
        for key in keys:
            count = int(self._counts.get(key, 0))
            total = float(self._sums.get(key, 0.0))
            hits = self._bucket_hits.get(key) or [0] * len(self.buckets)
            base = list(key)
            for index, bound in enumerate(self.buckets):
                le = _format_float_bucket(bound)
                labels = _format_labels((*self.labelnames, "le"), (*base, le))
                lines.append(_metric_line(f"{self.name}_bucket", labels, float(hits[index])))
            inf_labels = _format_labels((*self.labelnames, "le"), (*base, "+Inf"))
            lines.append(_metric_line(f"{self.name}_bucket", inf_labels, float(count)))
            unlabeled = _format_labels(self.labelnames, key)
            lines.append(_metric_line(f"{self.name}_sum", unlabeled, total))
            lines.append(_metric_line(f"{self.name}_count", unlabeled, float(count)))
        return lines


_BUCKET_LABELS = {
    0.005: "0.005",
    0.01: "0.01",
    0.025: "0.025",
    0.05: "0.05",
    0.1: "0.1",
    0.25: "0.25",
    0.5: "0.5",
    1.0: "1.0",
    2.5: "2.5",
    5.0: "5.0",
    10.0: "10.0",
}


def _format_float_bucket(bound: float) -> str:
    labeled = _BUCKET_LABELS.get(float(bound))
    if labeled is not None:
        return labeled
    text = f"{bound:.3f}".rstrip("0").rstrip(".")
    if "." not in text:
        return f"{text}.0"
    return text


class Registry:
    def __init__(self) -> None:
        self.http_requests = Counter(
            "proagent_http_requests_total",
            "HTTP requests by method, matched route template, and status class.",
            ("method", "route", "status_class"),
        )
        self.http_duration = Histogram(
            "proagent_http_request_duration_seconds",
            "HTTP request duration in seconds.",
        )
        self.tasks = Counter(
            "proagent_tasks_total",
            "Task outcomes recorded when a run finishes or pauses.",
            ("status",),
        )
        self.llm_tokens = Counter(
            "proagent_llm_tokens_total",
            "LLM tokens by type (input, output, cached).",
            ("type",),
        )
        self.llm_cost = Counter(
            "proagent_llm_cost_usd_total",
            "Estimated LLM cost in USD.",
        )
        self.tool_calls = Counter(
            "proagent_tool_calls_total",
            "Tool call outcomes.",
            ("outcome",),
        )
        self.hitl_decisions = Counter(
            "proagent_hitl_decisions_total",
            "HITL resume and reject decisions.",
            ("decision",),
        )
        self.cache_events = Counter(
            "proagent_cache_events_total",
            "Response-cache lookup results.",
            ("result",),
        )
        self.db_migrations = Gauge(
            "proagent_db_migrations_applied",
            "Number of applied SQLite schema migrations.",
        )
        self.process_uptime = Gauge(
            "proagent_process_uptime_seconds",
            "Process uptime in seconds.",
        )

    def reset(self) -> None:
        self.http_requests.reset()
        self.http_duration.reset()
        self.tasks.reset()
        self.llm_tokens.reset()
        self.llm_cost.reset()
        self.tool_calls.reset()
        self.hitl_decisions.reset()
        self.cache_events.reset()
        self.db_migrations.reset()
        self.process_uptime.reset()

    def render(self) -> str:
        migrations = float(_live_migration_count())
        uptime = max(0.0, time.monotonic() - _PROCESS_STARTED)
        chunks: List[str] = []
        chunks.extend(self.http_requests.render())
        chunks.extend(self.http_duration.render())
        chunks.extend(self.tasks.render())
        chunks.extend(self.llm_tokens.render())
        chunks.extend(self.llm_cost.render())
        chunks.extend(self.tool_calls.render())
        chunks.extend(self.hitl_decisions.render())
        chunks.extend(self.cache_events.render())
        chunks.extend(self.db_migrations.render({(): migrations}))
        chunks.extend(self.process_uptime.render({(): uptime}))
        return "\n".join(chunks) + "\n"


_REGISTRY = Registry()


def get_registry() -> Registry:
    return _REGISTRY


def metrics_enabled() -> bool:
    try:
        return bool(get_settings().prometheus_metrics_enabled)
    except Exception:
        return False


def reset_metrics() -> None:
    """Clear in-process counters. Tests call this between cases."""
    with _LOCK:
        _REGISTRY.reset()


def _live_migration_count() -> int:
    try:
        from proagent_os.db import get_db

        row = get_db().fetchone("SELECT COUNT(*) AS n FROM schema_migrations")
        if not row:
            return 0
        return max(0, int(row.get("n") or 0))
    except Exception:
        return 0


def _status_class(status_code: int) -> str:
    try:
        code = int(status_code)
    except (TypeError, ValueError):
        return "unknown"
    if code < 100:
        return "unknown"
    return f"{code // 100}xx"


_DOC_PATHS = frozenset(
    {"/openapi.json", "/docs", "/redoc", "/docs/oauth2-redirect"}
)


def route_template(request: Any) -> str:
    """Return the matched FastAPI path template, or ``unmatched``.

    Nested ``APIRouter`` routes expose a relative ``route.path`` (for example
    ``/{task_id}``). Rebuild the public template from the request path and
    ``path_params`` so labels stay low-cardinality and stable.
    """
    scope = getattr(request, "scope", None)
    if not isinstance(scope, dict):
        return "unmatched"
    path = ""
    url = getattr(request, "url", None)
    if url is not None:
        path = str(getattr(url, "path", "") or "")
    route = scope.get("route")
    if route is None:
        if path in _DOC_PATHS:
            return path
        return "unmatched"
    params = scope.get("path_params") or {}
    template = path or str(getattr(route, "path", "") or "")
    if isinstance(params, dict) and params and template:
        parts = template.split("/")
        used: set[str] = set()
        for index, part in enumerate(parts):
            for name, value in params.items():
                key = str(name)
                if key in used:
                    continue
                if part == str(value):
                    parts[index] = "{" + key + "}"
                    used.add(key)
                    break
        template = "/".join(parts)
    if template:
        return template
    rel = getattr(route, "path", None)
    if isinstance(rel, str) and rel:
        return rel
    return "unmatched"


def record_http_request(
    *,
    method: str,
    route: str,
    status_code: int,
    duration_seconds: float,
) -> None:
    if not metrics_enabled():
        return
    method_label = (method or "GET").upper()
    route_label = route or "unmatched"
    status_label = _status_class(status_code)
    with _LOCK:
        _REGISTRY.http_requests.inc(
            method=method_label,
            route=route_label,
            status_class=status_label,
        )
        _REGISTRY.http_duration.observe(max(0.0, float(duration_seconds)))


def record_task_outcome(status: str) -> None:
    if not metrics_enabled():
        return
    label = str(status or "").strip().lower() or "unknown"
    if label not in _TASK_STATUSES:
        label = "unknown"
    with _LOCK:
        _REGISTRY.tasks.inc(status=label)


def record_llm_usage(
    *,
    input_tokens: int = 0,
    output_tokens: int = 0,
    cached_tokens: int = 0,
    cost_usd: float = 0.0,
) -> None:
    if not metrics_enabled():
        return
    with _LOCK:
        if input_tokens:
            _REGISTRY.llm_tokens.inc(float(max(0, int(input_tokens))), type="input")
        if output_tokens:
            _REGISTRY.llm_tokens.inc(float(max(0, int(output_tokens))), type="output")
        if cached_tokens:
            _REGISTRY.llm_tokens.inc(float(max(0, int(cached_tokens))), type="cached")
        cost = float(cost_usd or 0.0)
        if cost > 0:
            _REGISTRY.llm_cost.inc(cost)


def record_tool_call(outcome: str) -> None:
    if not metrics_enabled():
        return
    label = str(outcome or "").strip().lower()
    if label not in _TOOL_OUTCOMES:
        label = "error"
    with _LOCK:
        _REGISTRY.tool_calls.inc(outcome=label)


def record_hitl_decision(decision: str) -> None:
    if not metrics_enabled():
        return
    label = str(decision or "").strip().lower()
    if label not in _HITL_DECISIONS:
        return
    with _LOCK:
        _REGISTRY.hitl_decisions.inc(decision=label)


def record_cache_event(result: str) -> None:
    if not metrics_enabled():
        return
    label = str(result or "").strip().lower()
    if label not in _CACHE_RESULTS:
        return
    with _LOCK:
        _REGISTRY.cache_events.inc(result=label)


def render_metrics() -> str:
    with _LOCK:
        return _REGISTRY.render()


def _bearer_token(request: Request) -> str:
    header = request.headers.get("authorization") or request.headers.get("Authorization") or ""
    if header.lower().startswith("bearer "):
        return header.split(" ", 1)[1].strip()
    return ""


def authorize_metrics_request(request: Request) -> Optional[Response]:
    """Return a 401 response when a metrics token is configured and missing/wrong."""
    expected = str(get_settings().prometheus_metrics_token or "")
    if not expected:
        return None
    provided = _bearer_token(request)
    if not provided or not hmac.compare_digest(provided, expected):
        return PlainTextResponse("unauthorized", status_code=401)
    return None


async def record_http_metrics(request: Request, call_next: Any) -> Any:
    """HTTP middleware. No-op unless Prometheus metrics are enabled."""
    if not metrics_enabled():
        return await call_next(request)
    started = time.perf_counter()
    status_code = 500
    try:
        response = await call_next(request)
        status_code = int(getattr(response, "status_code", 500) or 500)
        return response
    except Exception:
        status_code = 500
        raise
    finally:
        duration = time.perf_counter() - started
        record_http_request(
            method=str(getattr(request, "method", "GET") or "GET"),
            route=route_template(request),
            status_code=status_code,
            duration_seconds=duration,
        )


def metrics_response(request: Request) -> Response:
    if not metrics_enabled():
        return PlainTextResponse("Not Found", status_code=404)
    denied = authorize_metrics_request(request)
    if denied is not None:
        return denied
    return PlainTextResponse(render_metrics(), media_type=CONTENT_TYPE)
