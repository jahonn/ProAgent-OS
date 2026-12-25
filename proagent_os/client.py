"""Typed sync and async HTTP clients for the ProAgent OS FastAPI service.

Built on ``httpx`` (already a package dependency). Callers may inject a custom
``httpx.Client`` / ``httpx.AsyncClient`` or ``transport`` so tests can talk to
the ASGI app without opening a real network socket.

The API key is sent as ``Authorization: Bearer <api_key>``. It is never
included in ``repr()``, ``str()``, logs, or exception messages.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import (
    Any,
    AsyncIterator,
    Dict,
    Iterator,
    List,
    Mapping,
    Optional,
    Sequence,
    Union,
)
from urllib.parse import quote

import httpx

DEFAULT_BASE_URL = "http://127.0.0.1:8000"
DEFAULT_TIMEOUT = 30.0
_JSON_HEADERS = {"Accept": "application/json"}

PathLike = Union[str, Path]
FilePayload = Union[PathLike, bytes, bytearray, memoryview]


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class ProAgentError(Exception):
    """Base error for SDK, transport, and CLI failures."""


class ProAgentAPIError(ProAgentError):
    """HTTP error returned by the ProAgent OS API."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int,
        detail: Any = None,
        response_body: Any = None,
        headers: Optional[Mapping[str, str]] = None,
    ) -> None:
        super().__init__(message)
        self.status_code = int(status_code)
        self.detail = detail
        self.response_body = response_body
        self.headers = dict(headers or {})

    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}(status_code={self.status_code!r}, "
            f"detail={self.detail!r})"
        )


class ProAgentAuthError(ProAgentAPIError):
    """HTTP 401 or 403."""


class ProAgentNotFoundError(ProAgentAPIError):
    """HTTP 404."""


class ProAgentValidationError(ProAgentAPIError):
    """HTTP 422."""


class ProAgentRateLimitError(ProAgentAPIError):
    """HTTP 429. ``retry_after`` is parsed from the ``Retry-After`` header."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int,
        detail: Any = None,
        response_body: Any = None,
        headers: Optional[Mapping[str, str]] = None,
        retry_after: Optional[float] = None,
    ) -> None:
        super().__init__(
            message,
            status_code=status_code,
            detail=detail,
            response_body=response_body,
            headers=headers,
        )
        self.retry_after = retry_after


# ---------------------------------------------------------------------------
# SSE
# ---------------------------------------------------------------------------


@dataclass
class SSEEvent:
    """One Server-Sent Event. ``data`` is decoded JSON when the payload is JSON."""

    event: str
    data: Any
    raw_data: str
    id: Optional[str] = None


def decode_sse_data(raw_data: str) -> Any:
    """Decode a concatenated SSE ``data:`` payload as JSON, else return the string."""
    text = raw_data if isinstance(raw_data, str) else str(raw_data)
    stripped = text.strip()
    if not stripped:
        return text
    try:
        return json.loads(stripped)
    except (TypeError, ValueError, json.JSONDecodeError):
        return text


def parse_sse_lines(lines: Iterator[str] | Sequence[str]) -> Iterator[SSEEvent]:
    """Parse SSE frames from an iterable of lines (without requiring a trailing blank)."""
    event_name = "message"
    event_id: Optional[str] = None
    data_lines: List[str] = []
    saw_field = False

    def _flush() -> Optional[SSEEvent]:
        nonlocal event_name, event_id, data_lines, saw_field
        if not saw_field and not data_lines:
            return None
        raw = "\n".join(data_lines)
        item = SSEEvent(
            event=event_name or "message",
            data=decode_sse_data(raw),
            raw_data=raw,
            id=event_id,
        )
        event_name = "message"
        event_id = None
        data_lines = []
        saw_field = False
        return item

    for raw_line in lines:
        line = raw_line[:-1] if raw_line.endswith("\r") else raw_line
        if line == "":
            flushed = _flush()
            if flushed is not None:
                yield flushed
            continue
        if line.startswith(":"):
            continue
        saw_field = True
        if ":" in line:
            field, _, value = line.partition(":")
            if value.startswith(" "):
                value = value[1:]
        else:
            field, value = line, ""
        if field == "event":
            event_name = value or "message"
        elif field == "data":
            data_lines.append(value)
        elif field == "id":
            event_id = value or None
        # retry: and unknown fields are ignored, matching the SSE spec.

    flushed = _flush()
    if flushed is not None:
        yield flushed


def parse_sse_text(text: str) -> List[SSEEvent]:
    """Parse a complete SSE document into events."""
    return list(parse_sse_lines(text.splitlines()))


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------


def _env_base_url() -> str:
    value = (os.environ.get("PROAGENT_BASE_URL") or "").strip()
    return value or DEFAULT_BASE_URL


def _env_api_key() -> Optional[str]:
    value = os.environ.get("PROAGENT_API_KEY")
    if value is None:
        return None
    stripped = value.strip()
    return stripped or None


def _normalize_base_url(base_url: Optional[str]) -> str:
    raw = (base_url if base_url is not None else _env_base_url()).strip()
    if not raw:
        raw = DEFAULT_BASE_URL
    return raw.rstrip("/")


def parse_retry_after(headers: Mapping[str, str]) -> Optional[float]:
    """Parse ``Retry-After`` as delay seconds. HTTP-date values return ``None``."""
    raw = None
    for key, value in headers.items():
        if str(key).lower() == "retry-after":
            raw = value
            break
    if raw is None:
        return None
    text = str(raw).strip()
    if not text:
        return None
    try:
        return float(text)
    except (TypeError, ValueError):
        return None


def _header_map(headers: Mapping[str, str]) -> Dict[str, str]:
    return {str(key): str(value) for key, value in headers.items()}


def _decode_response_body(response: httpx.Response) -> Any:
    content_type = (response.headers.get("content-type") or "").lower()
    raw = response.content or b""
    if not raw:
        return None
    if "application/json" in content_type:
        try:
            return response.json()
        except (ValueError, json.JSONDecodeError):
            return raw.decode("utf-8", errors="replace")
    if "ndjson" in content_type or "jsonl" in content_type:
        text = raw.decode("utf-8", errors="replace")
        records: List[Any] = []
        for line in text.splitlines():
            if not line.strip():
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                records.append(line)
        return records
    if "text/" in content_type or "event-stream" in content_type:
        return raw.decode("utf-8", errors="replace")
    try:
        return response.json()
    except (ValueError, json.JSONDecodeError):
        return raw.decode("utf-8", errors="replace")


def _detail_from_body(body: Any) -> Any:
    if isinstance(body, dict) and "detail" in body:
        return body.get("detail")
    return body


def _error_message(status_code: int, detail: Any) -> str:
    if isinstance(detail, str) and detail.strip():
        return f"HTTP {status_code}: {detail.strip()}"
    if detail is not None:
        try:
            rendered = json.dumps(detail, ensure_ascii=False, default=str)
        except (TypeError, ValueError):
            rendered = str(detail)
        if rendered and rendered not in {"null", '""'}:
            return f"HTTP {status_code}: {rendered}"
    return f"HTTP {status_code}"


def raise_for_api_status(response: httpx.Response) -> None:
    """Raise a typed SDK error when ``response`` is an HTTP error."""
    if response.status_code < 400:
        return
    body = _decode_response_body(response)
    detail = _detail_from_body(body)
    headers = _header_map(response.headers)
    message = _error_message(response.status_code, detail)
    kwargs = {
        "status_code": response.status_code,
        "detail": detail,
        "response_body": body,
        "headers": headers,
    }
    if response.status_code in {401, 403}:
        raise ProAgentAuthError(message, **kwargs)
    if response.status_code == 404:
        raise ProAgentNotFoundError(message, **kwargs)
    if response.status_code == 422:
        raise ProAgentValidationError(message, **kwargs)
    if response.status_code == 429:
        raise ProAgentRateLimitError(
            message,
            retry_after=parse_retry_after(headers),
            **kwargs,
        )
    raise ProAgentAPIError(message, **kwargs)


def _quote(value: str) -> str:
    return quote(str(value), safe="")


def _drop_none(mapping: Mapping[str, Any]) -> Dict[str, Any]:
    return {key: value for key, value in mapping.items() if value is not None}


def _task_input(
    goal: Optional[str],
    input_text: Optional[str],
    context: Any,
) -> str:
    text = input_text if input_text is not None else goal
    if text is None:
        raise ProAgentError("task create requires goal or input")
    rendered = str(text)
    if context is None or context == "" or context == {}:
        return rendered
    if isinstance(context, str):
        extra = context
    else:
        extra = json.dumps(context, ensure_ascii=False, default=str)
    if extra:
        return f"{rendered}\n\nContext:\n{extra}"
    return rendered


def _task_create_body(
    *,
    goal: Optional[str] = None,
    input: Optional[str] = None,
    context: Any = None,
    session_id: Optional[str] = None,
    response_format: Any = None,
    background: bool = False,
    bypass_cache: bool = False,
    conversation_id: Optional[str] = None,
    output_schema: Optional[Mapping[str, Any]] = None,
    output_schema_name: Optional[str] = None,
    extra: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    body: Dict[str, Any] = {
        "input": _task_input(goal, input, context),
        "background": bool(background),
        "bypass_cache": bool(bypass_cache),
    }
    if conversation_id is not None:
        body["conversation_id"] = conversation_id
    if session_id is not None:
        body["session_id"] = session_id
    schema = output_schema
    if schema is None and isinstance(response_format, dict):
        schema = response_format
    if schema is not None:
        body["output_schema"] = dict(schema)
    if output_schema_name is not None:
        body["output_schema_name"] = output_schema_name
    elif isinstance(response_format, str) and response_format:
        body["output_schema_name"] = response_format
    if extra:
        for key, value in extra.items():
            if key not in body:
                body[key] = value
    return body


def _task_create_headers(
    *,
    idempotency_key: Optional[str],
    bypass_cache: bool,
) -> Dict[str, str]:
    headers: Dict[str, str] = {}
    if idempotency_key:
        headers["Idempotency-Key"] = str(idempotency_key)
    if bypass_cache:
        headers["X-Bypass-Cache"] = "true"
    return headers


def _file_upload(
    path_or_bytes: FilePayload,
    filename: Optional[str],
) -> Dict[str, Any]:
    if isinstance(path_or_bytes, (bytes, bytearray, memoryview)):
        name = filename or "upload.txt"
        return {"file": (name, bytes(path_or_bytes))}
    path = Path(path_or_bytes)
    name = filename or path.name or "upload.txt"
    return {"file": (name, path.read_bytes())}


def _decide_action(
    *,
    approve: Optional[bool],
    reject: Optional[bool],
    decision: Optional[str],
) -> str:
    token = (decision or "").strip().lower()
    wants_approve = bool(approve) or token in {"approve", "approved", "resume", "accept"}
    wants_reject = bool(reject) or token in {"reject", "rejected", "deny"}
    if wants_approve == wants_reject:
        raise ProAgentError("decide requires exactly one of approve or reject")
    return "approve" if wants_approve else "reject"


# ---------------------------------------------------------------------------
# Sync resources
# ---------------------------------------------------------------------------


class _SyncResource:
    def __init__(self, client: "ProAgentClient") -> None:
        self._client = client


class TasksAPI(_SyncResource):
    """``/api/v1/tasks`` helpers."""

    def create(
        self,
        goal: Optional[str] = None,
        *,
        input: Optional[str] = None,
        context: Any = None,
        session_id: Optional[str] = None,
        response_format: Any = None,
        background: bool = False,
        bypass_cache: bool = False,
        idempotency_key: Optional[str] = None,
        conversation_id: Optional[str] = None,
        output_schema: Optional[Mapping[str, Any]] = None,
        output_schema_name: Optional[str] = None,
        **extra: Any,
    ) -> Any:
        body = _task_create_body(
            goal=goal,
            input=input,
            context=context,
            session_id=session_id,
            response_format=response_format,
            background=background,
            bypass_cache=bypass_cache,
            conversation_id=conversation_id,
            output_schema=output_schema,
            output_schema_name=output_schema_name,
            extra=extra,
        )
        return self._client.request(
            "POST",
            "/api/v1/tasks",
            json=body,
            headers=_task_create_headers(
                idempotency_key=idempotency_key,
                bypass_cache=bypass_cache,
            ),
        )

    def get(self, task_id: str) -> Any:
        return self._client.request("GET", f"/api/v1/tasks/{_quote(task_id)}")

    def list(
        self,
        *,
        limit: int = 50,
        parent_task_id: Optional[str] = None,
        top_level_only: bool = False,
    ) -> Any:
        params = _drop_none(
            {
                "limit": limit,
                "parent_task_id": parent_task_id,
                "top_level_only": top_level_only if top_level_only else None,
            }
        )
        return self._client.request("GET", "/api/v1/tasks", params=params)

    def cancel(self, task_id: str, *, reason: str = "") -> Any:
        payload = {"reason": reason} if reason else None
        return self._client.request(
            "POST",
            f"/api/v1/tasks/{_quote(task_id)}/cancel",
            json=payload,
        )

    def decide(
        self,
        task_id: str,
        *,
        approve: Optional[bool] = None,
        reject: Optional[bool] = None,
        decision: Optional[str] = None,
        note: str = "",
        reason: Optional[str] = None,
        scope: str = "once",
        reexecute: bool = False,
        grant_ttl_s: Optional[int] = None,
        **extra: Any,
    ) -> Any:
        action = _decide_action(approve=approve, reject=reject, decision=decision)
        text = reason if reason is not None else note
        if action == "approve":
            body: Dict[str, Any] = {
                "note": text or "",
                "reexecute": bool(reexecute),
                "scope": scope,
            }
            if grant_ttl_s is not None:
                body["grant_ttl_s"] = grant_ttl_s
            body.update(extra)
            return self._client.request(
                "POST",
                f"/api/v1/tasks/{_quote(task_id)}/resume",
                json=body,
            )
        body = {"note": text or ""}
        body.update(extra)
        return self._client.request(
            "POST",
            f"/api/v1/tasks/{_quote(task_id)}/reject",
            json=body,
        )

    def replay(self, task_id: str) -> Any:
        return self._client.request("GET", f"/api/v1/tasks/{_quote(task_id)}/replay")

    def stream(
        self,
        goal: Optional[str] = None,
        *,
        task_id: Optional[str] = None,
        input: Optional[str] = None,
        context: Any = None,
        session_id: Optional[str] = None,
        response_format: Any = None,
        bypass_cache: bool = False,
        conversation_id: Optional[str] = None,
        output_schema: Optional[Mapping[str, Any]] = None,
        output_schema_name: Optional[str] = None,
        **extra: Any,
    ) -> Iterator[SSEEvent]:
        """Create a task via ``POST /api/v1/tasks/stream`` and yield SSE events.

        The FastAPI route streams a new run. There is no GET stream for an
        existing ``task_id``; pass ``goal`` / ``input`` the same way as
        :meth:`create`.
        """
        if task_id and not (goal or input):
            raise ProAgentError(
                "POST /api/v1/tasks/stream starts a new run; pass goal or input"
            )
        body = _task_create_body(
            goal=goal,
            input=input,
            context=context,
            session_id=session_id,
            response_format=response_format,
            background=False,
            bypass_cache=bypass_cache,
            conversation_id=conversation_id,
            output_schema=output_schema,
            output_schema_name=output_schema_name,
            extra=extra,
        )
        headers = _task_create_headers(idempotency_key=None, bypass_cache=bypass_cache)
        yield from self._client.stream_sse("POST", "/api/v1/tasks/stream", json=body, headers=headers)

    def last_cache_status(self) -> Optional[str]:
        return self._client.last_cache_status


class EvalsAPI(_SyncResource):
    """``/api/v1/evals`` helpers."""

    def create_suite(
        self,
        name: str,
        *,
        description: str = "",
        prompt_key: str = "",
        graders: Optional[Sequence[Mapping[str, Any]]] = None,
        thresholds: Optional[Mapping[str, Any]] = None,
        **extra: Any,
    ) -> Any:
        body: Dict[str, Any] = {
            "name": name,
            "description": description,
            "prompt_key": prompt_key,
        }
        if graders is not None:
            body["graders"] = list(graders)
        if thresholds is not None:
            body["thresholds"] = dict(thresholds)
        body.update(extra)
        return self._client.request("POST", "/api/v1/evals/suites", json=body)

    def list_suites(self, *, limit: int = 50, offset: int = 0) -> Any:
        return self._client.request(
            "GET",
            "/api/v1/evals/suites",
            params={"limit": limit, "offset": offset},
        )

    def get_suite(self, suite_id: str) -> Any:
        return self._client.request("GET", f"/api/v1/evals/suites/{_quote(suite_id)}")

    def delete_suite(self, suite_id: str) -> Any:
        return self._client.request("DELETE", f"/api/v1/evals/suites/{_quote(suite_id)}")

    def create_case(
        self,
        suite_id: str,
        goal: str,
        *,
        expected_output: Optional[str] = None,
        expected_tools: Optional[Sequence[str]] = None,
        assertions: Optional[Sequence[Mapping[str, Any]]] = None,
        metadata: Optional[Mapping[str, Any]] = None,
        source_task_id: Optional[str] = None,
        **extra: Any,
    ) -> Any:
        body: Dict[str, Any] = {"goal": goal}
        if expected_output is not None:
            body["expected_output"] = expected_output
        if expected_tools is not None:
            body["expected_tools"] = list(expected_tools)
        if assertions is not None:
            body["assertions"] = list(assertions)
        if metadata is not None:
            body["metadata"] = dict(metadata)
        if source_task_id is not None:
            body["source_task_id"] = source_task_id
        body.update(extra)
        return self._client.request(
            "POST",
            f"/api/v1/evals/suites/{_quote(suite_id)}/cases",
            json=body,
        )

    def list_cases(self, suite_id: str, *, limit: int = 50, offset: int = 0) -> Any:
        return self._client.request(
            "GET",
            f"/api/v1/evals/suites/{_quote(suite_id)}/cases",
            params={"limit": limit, "offset": offset},
        )

    def delete_case(self, suite_id: str, case_id: str) -> Any:
        return self._client.request(
            "DELETE",
            f"/api/v1/evals/suites/{_quote(suite_id)}/cases/{_quote(case_id)}",
        )

    def import_from_feedback(
        self,
        suite_id: str,
        *,
        min_rating: Optional[int] = None,
        max_rating: Optional[int] = None,
        thumbs: Optional[int] = None,
        label: Optional[str] = None,
        only_with_expected_output: bool = False,
        since: Optional[str] = None,
        limit: int = 100,
        **extra: Any,
    ) -> Any:
        body = _drop_none(
            {
                "min_rating": min_rating,
                "max_rating": max_rating,
                "thumbs": thumbs,
                "label": label,
                "only_with_expected_output": only_with_expected_output,
                "since": since,
                "limit": limit,
            }
        )
        body.update(extra)
        return self._client.request(
            "POST",
            f"/api/v1/evals/suites/{_quote(suite_id)}/cases/import-from-feedback",
            json=body,
        )

    def run_suite(
        self,
        suite_id: str,
        *,
        prompt_version: Optional[int] = None,
        baseline_run_id: Optional[str] = None,
        **extra: Any,
    ) -> Any:
        body = _drop_none(
            {
                "prompt_version": prompt_version,
                "baseline_run_id": baseline_run_id,
            }
        )
        body.update(extra)
        return self._client.request(
            "POST",
            f"/api/v1/evals/suites/{_quote(suite_id)}/runs",
            json=body,
        )

    def list_runs(self, suite_id: str, *, limit: int = 50, offset: int = 0) -> Any:
        return self._client.request(
            "GET",
            f"/api/v1/evals/suites/{_quote(suite_id)}/runs",
            params={"limit": limit, "offset": offset},
        )

    def get_run(self, run_id: str) -> Any:
        return self._client.request("GET", f"/api/v1/evals/runs/{_quote(run_id)}")

    def compare_runs(self, run_id: str, baseline_run_id: str) -> Any:
        return self._client.request(
            "GET",
            f"/api/v1/evals/runs/{_quote(run_id)}/compare/{_quote(baseline_run_id)}",
        )


class PromptsAPI(_SyncResource):
    """``/api/v1/prompts`` helpers."""

    def list(self) -> Any:
        return self._client.request("GET", "/api/v1/prompts")

    def create_version(
        self,
        name: str,
        template: str,
        *,
        variables: Optional[Sequence[str]] = None,
        metadata: Optional[Mapping[str, Any]] = None,
        created_by: Optional[str] = None,
        activate: bool = False,
        **extra: Any,
    ) -> Any:
        body: Dict[str, Any] = {"template": template, "activate": bool(activate)}
        if variables is not None:
            body["variables"] = list(variables)
        if metadata is not None:
            body["metadata"] = dict(metadata)
        if created_by is not None:
            body["created_by"] = created_by
        body.update(extra)
        return self._client.request(
            "POST",
            f"/api/v1/prompts/{_quote(name)}/versions",
            json=body,
        )

    def list_versions(self, name: str) -> Any:
        return self._client.request("GET", f"/api/v1/prompts/{_quote(name)}/versions")

    def get_version(self, name: str, version: int) -> Any:
        return self._client.request(
            "GET",
            f"/api/v1/prompts/{_quote(name)}/versions/{int(version)}",
        )

    def promote(self, name: str, version: int) -> Any:
        return self._client.request(
            "POST",
            f"/api/v1/prompts/{_quote(name)}/promote",
            json={"version": int(version)},
        )

    def rollback(self, name: str, version: Optional[int] = None) -> Any:
        body = {} if version is None else {"version": int(version)}
        return self._client.request(
            "POST",
            f"/api/v1/prompts/{_quote(name)}/rollback",
            json=body,
        )

    def set_canary(
        self,
        name: str,
        version: Optional[int],
        percent: int,
    ) -> Any:
        return self._client.request(
            "PUT",
            f"/api/v1/prompts/{_quote(name)}/canary",
            json={"version": version, "percent": int(percent)},
        )

    def resolve(
        self,
        name: str,
        *,
        seed: str = "",
        variables: Optional[Mapping[str, Any]] = None,
        fallback: str = "",
    ) -> Any:
        body: Dict[str, Any] = {"seed": seed, "fallback": fallback}
        if variables is not None:
            body["variables"] = dict(variables)
        return self._client.request(
            "POST",
            f"/api/v1/prompts/{_quote(name)}/resolve",
            json=body,
        )

    def delete(self, name: str) -> Any:
        return self._client.request("DELETE", f"/api/v1/prompts/{_quote(name)}")


class KnowledgeBaseAPI(_SyncResource):
    """``/api/v1/kb`` helpers."""

    def list_documents(self) -> Any:
        return self._client.request("GET", "/api/v1/kb/documents")

    def ingest_text(
        self,
        content: str,
        *,
        source: str = "manual",
        title: str = "",
        metadata: Optional[Mapping[str, Any]] = None,
        tags: Optional[Sequence[str]] = None,
        **extra: Any,
    ) -> Any:
        body: Dict[str, Any] = {
            "title": title,
            "content": content,
            "source": source,
        }
        if metadata is not None:
            body["metadata"] = dict(metadata)
        if tags is not None:
            body["tags"] = list(tags)
        body.update(extra)
        return self._client.request("POST", "/api/v1/kb/ingest/text", json=body)

    def ingest_url(self, url: str) -> Any:
        return self._client.request("POST", "/api/v1/kb/ingest/url", json={"url": url})

    def ingest_file(
        self,
        path_or_bytes: FilePayload,
        *,
        filename: Optional[str] = None,
    ) -> Any:
        return self._client.request(
            "POST",
            "/api/v1/kb/ingest/file",
            files=_file_upload(path_or_bytes, filename),
        )

    def search(
        self,
        query: str,
        *,
        top_k: int = 5,
        mode: Optional[str] = None,
        filters: Optional[Mapping[str, Any]] = None,
        **extra: Any,
    ) -> Any:
        body: Dict[str, Any] = {"query": query, "top_k": int(top_k)}
        if mode is not None:
            body["mode"] = mode
        if filters is not None:
            body["filters"] = dict(filters)
        body.update(extra)
        return self._client.request("POST", "/api/v1/kb/search", json=body)


class MemoriesAPI(_SyncResource):
    """``/api/v1/memories`` helpers."""

    def create(
        self,
        content: str,
        *,
        scope: str = "tenant",
        session_id: Optional[str] = None,
        memory_key: Optional[str] = None,
        tags: Optional[Sequence[str]] = None,
        importance: float = 0.5,
        ttl_s: Optional[float] = None,
        **extra: Any,
    ) -> Any:
        body: Dict[str, Any] = {
            "content": content,
            "scope": scope,
            "importance": importance,
        }
        if session_id is not None:
            body["session_id"] = session_id
        if memory_key is not None:
            body["memory_key"] = memory_key
        if tags is not None:
            body["tags"] = list(tags)
        if ttl_s is not None:
            body["ttl_s"] = ttl_s
        body.update(extra)
        return self._client.request("POST", "/api/v1/memories", json=body)

    def list(
        self,
        *,
        scope: Optional[str] = None,
        session_id: Optional[str] = None,
        tag: Optional[str] = None,
        limit: int = 50,
        offset: int = 0,
    ) -> Any:
        params = _drop_none(
            {
                "scope": scope,
                "session_id": session_id,
                "tag": tag,
                "limit": limit,
                "offset": offset,
            }
        )
        return self._client.request("GET", "/api/v1/memories", params=params)

    def get(self, memory_id: str) -> Any:
        return self._client.request("GET", f"/api/v1/memories/{_quote(memory_id)}")

    def search(
        self,
        query: str,
        *,
        session_id: Optional[str] = None,
        tags: Optional[Sequence[str]] = None,
        limit: int = 5,
        include_tenant_scope: bool = True,
    ) -> Any:
        params: Dict[str, Any] = {
            "q": query,
            "limit": limit,
            "include_tenant_scope": include_tenant_scope,
        }
        if session_id is not None:
            params["session_id"] = session_id
        if tags is not None:
            params["tags"] = list(tags)
        return self._client.request("GET", "/api/v1/memories/search", params=params)

    def delete(self, memory_id: str) -> Any:
        return self._client.request("DELETE", f"/api/v1/memories/{_quote(memory_id)}")


class CacheAPI(_SyncResource):
    """``/api/v1/cache`` helpers."""

    def get_policy(self) -> Any:
        return self._client.request("GET", "/api/v1/cache/policy")

    def update_policy(self, **fields: Any) -> Any:
        return self._client.request("PUT", "/api/v1/cache/policy", json=fields)

    def stats(self) -> Any:
        return self._client.request("GET", "/api/v1/cache/stats")

    def list_entries(
        self,
        *,
        namespace: Optional[str] = None,
        scope_key: Optional[str] = None,
        limit: int = 50,
        offset: int = 0,
    ) -> Any:
        params = _drop_none(
            {
                "namespace": namespace,
                "scope_key": scope_key,
                "limit": limit,
                "offset": offset,
            }
        )
        return self._client.request("GET", "/api/v1/cache/entries", params=params)

    def invalidate(
        self,
        *,
        namespace: Optional[str] = None,
        scope_key: Optional[str] = None,
    ) -> Any:
        params = _drop_none({"namespace": namespace, "scope_key": scope_key})
        return self._client.request("DELETE", "/api/v1/cache/entries", params=params)

    def delete_entry(self, entry_id: str) -> Any:
        return self._client.request(
            "DELETE",
            f"/api/v1/cache/entries/{_quote(entry_id)}",
        )


class FeedbackAPI(_SyncResource):
    """Task feedback helpers."""

    def create_for_task(
        self,
        task_id: str,
        *,
        rating: Optional[int] = None,
        thumbs: Optional[int] = None,
        label: str = "",
        comment: str = "",
        expected_output: Optional[str] = None,
        source: str = "human",
        metadata: Optional[Mapping[str, Any]] = None,
        **extra: Any,
    ) -> Any:
        body: Dict[str, Any] = {
            "label": label,
            "comment": comment,
            "source": source,
        }
        if rating is not None:
            body["rating"] = rating
        if thumbs is not None:
            body["thumbs"] = thumbs
        if expected_output is not None:
            body["expected_output"] = expected_output
        if metadata is not None:
            body["metadata"] = dict(metadata)
        body.update(extra)
        return self._client.request(
            "POST",
            f"/api/v1/tasks/{_quote(task_id)}/feedback",
            json=body,
        )

    def list_for_task(
        self,
        task_id: str,
        *,
        limit: int = 50,
        offset: int = 0,
    ) -> Any:
        return self._client.request(
            "GET",
            f"/api/v1/tasks/{_quote(task_id)}/feedback",
            params={"limit": limit, "offset": offset},
        )

    def list(
        self,
        *,
        label: Optional[str] = None,
        source: Optional[str] = None,
        min_rating: Optional[int] = None,
        max_rating: Optional[int] = None,
        thumbs: Optional[int] = None,
        since: Optional[str] = None,
        limit: int = 50,
        offset: int = 0,
    ) -> Any:
        params = _drop_none(
            {
                "label": label,
                "source": source,
                "min_rating": min_rating,
                "max_rating": max_rating,
                "thumbs": thumbs,
                "since": since,
                "limit": limit,
                "offset": offset,
            }
        )
        return self._client.request("GET", "/api/v1/feedback", params=params)

    def summary(
        self,
        *,
        since: Optional[str] = None,
        until: Optional[str] = None,
        source: Optional[str] = None,
        label: Optional[str] = None,
    ) -> Any:
        params = _drop_none(
            {"since": since, "until": until, "source": source, "label": label}
        )
        return self._client.request("GET", "/api/v1/feedback/summary", params=params)

    def export(
        self,
        *,
        format: str = "eval_jsonl",
        min_rating: Optional[int] = None,
        max_rating: Optional[int] = None,
        thumbs: Optional[int] = None,
        label: Optional[str] = None,
        only_with_expected_output: bool = False,
        since: Optional[str] = None,
        limit: int = 1000,
        apply_dlp: bool = True,
    ) -> Any:
        params = _drop_none(
            {
                "format": format,
                "min_rating": min_rating,
                "max_rating": max_rating,
                "thumbs": thumbs,
                "label": label,
                "only_with_expected_output": only_with_expected_output,
                "since": since,
                "limit": limit,
                "apply_dlp": apply_dlp,
            }
        )
        return self._client.request("GET", "/api/v1/feedback/export", params=params)

    def delete(self, feedback_id: str) -> Any:
        return self._client.request("DELETE", f"/api/v1/feedback/{_quote(feedback_id)}")


class SchedulesAPI(_SyncResource):
    """``/api/v1/schedules`` helpers."""

    def create(
        self,
        name: str,
        goal: str,
        *,
        context: Optional[Mapping[str, Any]] = None,
        session_id: Optional[str] = None,
        cron_expr: Optional[str] = None,
        interval_seconds: Optional[int] = None,
        timezone: str = "UTC",
        overlap_policy: str = "skip",
        max_runs: Optional[int] = None,
        enabled: bool = True,
        **extra: Any,
    ) -> Any:
        body: Dict[str, Any] = {
            "name": name,
            "goal": goal,
            "timezone": timezone,
            "overlap_policy": overlap_policy,
            "enabled": enabled,
        }
        if context is not None:
            body["context"] = dict(context)
        if session_id is not None:
            body["session_id"] = session_id
        if cron_expr is not None:
            body["cron_expr"] = cron_expr
        if interval_seconds is not None:
            body["interval_seconds"] = interval_seconds
        if max_runs is not None:
            body["max_runs"] = max_runs
        body.update(extra)
        return self._client.request("POST", "/api/v1/schedules", json=body)

    def list(self, *, enabled: Optional[bool] = None) -> Any:
        params = _drop_none({"enabled": enabled})
        return self._client.request("GET", "/api/v1/schedules", params=params)

    def get(self, schedule_id: str) -> Any:
        return self._client.request("GET", f"/api/v1/schedules/{_quote(schedule_id)}")

    def update(self, schedule_id: str, **fields: Any) -> Any:
        return self._client.request(
            "PATCH",
            f"/api/v1/schedules/{_quote(schedule_id)}",
            json=fields,
        )

    def delete(self, schedule_id: str) -> Any:
        return self._client.request(
            "DELETE",
            f"/api/v1/schedules/{_quote(schedule_id)}",
        )

    def pause(self, schedule_id: str) -> Any:
        return self._client.request(
            "POST",
            f"/api/v1/schedules/{_quote(schedule_id)}/pause",
        )

    def resume(self, schedule_id: str) -> Any:
        return self._client.request(
            "POST",
            f"/api/v1/schedules/{_quote(schedule_id)}/resume",
        )

    def trigger(self, schedule_id: str, *, force: bool = False) -> Any:
        return self._client.request(
            "POST",
            f"/api/v1/schedules/{_quote(schedule_id)}/trigger",
            json={"force": bool(force)},
        )


class DlpAPI(_SyncResource):
    """``/api/v1/dlp`` helpers."""

    def get_policy(self) -> Any:
        return self._client.request("GET", "/api/v1/dlp/policy")

    def update_policy(self, **fields: Any) -> Any:
        return self._client.request("PUT", "/api/v1/dlp/policy", json=fields)

    def reset_policy(self) -> Any:
        return self._client.request("DELETE", "/api/v1/dlp/policy")

    def test(
        self,
        text: str,
        *,
        mode: Optional[str] = None,
        detectors: Optional[Sequence[str]] = None,
        custom_rules: Optional[Sequence[Mapping[str, Any]]] = None,
        **extra: Any,
    ) -> Any:
        body: Dict[str, Any] = {"text": text}
        if mode is not None:
            body["mode"] = mode
        if detectors is not None:
            body["detectors"] = list(detectors)
        if custom_rules is not None:
            body["custom_rules"] = [dict(rule) for rule in custom_rules]
        body.update(extra)
        return self._client.request("POST", "/api/v1/dlp/test", json=body)


class UsageAPI(_SyncResource):
    """``/api/v1/usage`` helpers."""

    def get(self, tenant_id: Optional[str] = None) -> Any:
        params = _drop_none({"tenant_id": tenant_id})
        return self._client.request("GET", "/api/v1/usage", params=params)


class SessionsAPI(_SyncResource):
    """``/api/v1/sessions`` helpers."""

    def list_approval_grants(self, session_id: str) -> Any:
        return self._client.request(
            "GET",
            f"/api/v1/sessions/{_quote(session_id)}/approval-grants",
        )

    def revoke_approval_grants(
        self,
        session_id: str,
        tool_name: Optional[str] = None,
    ) -> Any:
        params = _drop_none({"tool_name": tool_name})
        return self._client.request(
            "DELETE",
            f"/api/v1/sessions/{_quote(session_id)}/approval-grants",
            params=params,
        )


# ---------------------------------------------------------------------------
# Async resources (same surface, awaitable)
# ---------------------------------------------------------------------------


class _AsyncResource:
    def __init__(self, client: "AsyncProAgentClient") -> None:
        self._client = client


class AsyncTasksAPI(_AsyncResource):
    async def create(
        self,
        goal: Optional[str] = None,
        *,
        input: Optional[str] = None,
        context: Any = None,
        session_id: Optional[str] = None,
        response_format: Any = None,
        background: bool = False,
        bypass_cache: bool = False,
        idempotency_key: Optional[str] = None,
        conversation_id: Optional[str] = None,
        output_schema: Optional[Mapping[str, Any]] = None,
        output_schema_name: Optional[str] = None,
        **extra: Any,
    ) -> Any:
        body = _task_create_body(
            goal=goal,
            input=input,
            context=context,
            session_id=session_id,
            response_format=response_format,
            background=background,
            bypass_cache=bypass_cache,
            conversation_id=conversation_id,
            output_schema=output_schema,
            output_schema_name=output_schema_name,
            extra=extra,
        )
        return await self._client.request(
            "POST",
            "/api/v1/tasks",
            json=body,
            headers=_task_create_headers(
                idempotency_key=idempotency_key,
                bypass_cache=bypass_cache,
            ),
        )

    async def get(self, task_id: str) -> Any:
        return await self._client.request("GET", f"/api/v1/tasks/{_quote(task_id)}")

    async def list(
        self,
        *,
        limit: int = 50,
        parent_task_id: Optional[str] = None,
        top_level_only: bool = False,
    ) -> Any:
        params = _drop_none(
            {
                "limit": limit,
                "parent_task_id": parent_task_id,
                "top_level_only": top_level_only if top_level_only else None,
            }
        )
        return await self._client.request("GET", "/api/v1/tasks", params=params)

    async def cancel(self, task_id: str, *, reason: str = "") -> Any:
        payload = {"reason": reason} if reason else None
        return await self._client.request(
            "POST",
            f"/api/v1/tasks/{_quote(task_id)}/cancel",
            json=payload,
        )

    async def decide(
        self,
        task_id: str,
        *,
        approve: Optional[bool] = None,
        reject: Optional[bool] = None,
        decision: Optional[str] = None,
        note: str = "",
        reason: Optional[str] = None,
        scope: str = "once",
        reexecute: bool = False,
        grant_ttl_s: Optional[int] = None,
        **extra: Any,
    ) -> Any:
        action = _decide_action(approve=approve, reject=reject, decision=decision)
        text = reason if reason is not None else note
        if action == "approve":
            body: Dict[str, Any] = {
                "note": text or "",
                "reexecute": bool(reexecute),
                "scope": scope,
            }
            if grant_ttl_s is not None:
                body["grant_ttl_s"] = grant_ttl_s
            body.update(extra)
            return await self._client.request(
                "POST",
                f"/api/v1/tasks/{_quote(task_id)}/resume",
                json=body,
            )
        body = {"note": text or ""}
        body.update(extra)
        return await self._client.request(
            "POST",
            f"/api/v1/tasks/{_quote(task_id)}/reject",
            json=body,
        )

    async def replay(self, task_id: str) -> Any:
        return await self._client.request(
            "GET", f"/api/v1/tasks/{_quote(task_id)}/replay"
        )

    async def stream(
        self,
        goal: Optional[str] = None,
        *,
        task_id: Optional[str] = None,
        input: Optional[str] = None,
        context: Any = None,
        session_id: Optional[str] = None,
        response_format: Any = None,
        bypass_cache: bool = False,
        conversation_id: Optional[str] = None,
        output_schema: Optional[Mapping[str, Any]] = None,
        output_schema_name: Optional[str] = None,
        **extra: Any,
    ) -> AsyncIterator[SSEEvent]:
        if task_id and not (goal or input):
            raise ProAgentError(
                "POST /api/v1/tasks/stream starts a new run; pass goal or input"
            )
        body = _task_create_body(
            goal=goal,
            input=input,
            context=context,
            session_id=session_id,
            response_format=response_format,
            background=False,
            bypass_cache=bypass_cache,
            conversation_id=conversation_id,
            output_schema=output_schema,
            output_schema_name=output_schema_name,
            extra=extra,
        )
        headers = _task_create_headers(idempotency_key=None, bypass_cache=bypass_cache)
        async for event in self._client.stream_sse(
            "POST", "/api/v1/tasks/stream", json=body, headers=headers
        ):
            yield event

    def last_cache_status(self) -> Optional[str]:
        return self._client.last_cache_status


class AsyncEvalsAPI(_AsyncResource):
    async def create_suite(
        self,
        name: str,
        *,
        description: str = "",
        prompt_key: str = "",
        graders: Optional[Sequence[Mapping[str, Any]]] = None,
        thresholds: Optional[Mapping[str, Any]] = None,
        **extra: Any,
    ) -> Any:
        body: Dict[str, Any] = {
            "name": name,
            "description": description,
            "prompt_key": prompt_key,
        }
        if graders is not None:
            body["graders"] = list(graders)
        if thresholds is not None:
            body["thresholds"] = dict(thresholds)
        body.update(extra)
        return await self._client.request("POST", "/api/v1/evals/suites", json=body)

    async def list_suites(self, *, limit: int = 50, offset: int = 0) -> Any:
        return await self._client.request(
            "GET",
            "/api/v1/evals/suites",
            params={"limit": limit, "offset": offset},
        )

    async def get_suite(self, suite_id: str) -> Any:
        return await self._client.request(
            "GET", f"/api/v1/evals/suites/{_quote(suite_id)}"
        )

    async def delete_suite(self, suite_id: str) -> Any:
        return await self._client.request(
            "DELETE", f"/api/v1/evals/suites/{_quote(suite_id)}"
        )

    async def create_case(
        self,
        suite_id: str,
        goal: str,
        *,
        expected_output: Optional[str] = None,
        expected_tools: Optional[Sequence[str]] = None,
        assertions: Optional[Sequence[Mapping[str, Any]]] = None,
        metadata: Optional[Mapping[str, Any]] = None,
        source_task_id: Optional[str] = None,
        **extra: Any,
    ) -> Any:
        body: Dict[str, Any] = {"goal": goal}
        if expected_output is not None:
            body["expected_output"] = expected_output
        if expected_tools is not None:
            body["expected_tools"] = list(expected_tools)
        if assertions is not None:
            body["assertions"] = list(assertions)
        if metadata is not None:
            body["metadata"] = dict(metadata)
        if source_task_id is not None:
            body["source_task_id"] = source_task_id
        body.update(extra)
        return await self._client.request(
            "POST",
            f"/api/v1/evals/suites/{_quote(suite_id)}/cases",
            json=body,
        )

    async def list_cases(
        self, suite_id: str, *, limit: int = 50, offset: int = 0
    ) -> Any:
        return await self._client.request(
            "GET",
            f"/api/v1/evals/suites/{_quote(suite_id)}/cases",
            params={"limit": limit, "offset": offset},
        )

    async def delete_case(self, suite_id: str, case_id: str) -> Any:
        return await self._client.request(
            "DELETE",
            f"/api/v1/evals/suites/{_quote(suite_id)}/cases/{_quote(case_id)}",
        )

    async def import_from_feedback(
        self,
        suite_id: str,
        *,
        min_rating: Optional[int] = None,
        max_rating: Optional[int] = None,
        thumbs: Optional[int] = None,
        label: Optional[str] = None,
        only_with_expected_output: bool = False,
        since: Optional[str] = None,
        limit: int = 100,
        **extra: Any,
    ) -> Any:
        body = _drop_none(
            {
                "min_rating": min_rating,
                "max_rating": max_rating,
                "thumbs": thumbs,
                "label": label,
                "only_with_expected_output": only_with_expected_output,
                "since": since,
                "limit": limit,
            }
        )
        body.update(extra)
        return await self._client.request(
            "POST",
            f"/api/v1/evals/suites/{_quote(suite_id)}/cases/import-from-feedback",
            json=body,
        )

    async def run_suite(
        self,
        suite_id: str,
        *,
        prompt_version: Optional[int] = None,
        baseline_run_id: Optional[str] = None,
        **extra: Any,
    ) -> Any:
        body = _drop_none(
            {
                "prompt_version": prompt_version,
                "baseline_run_id": baseline_run_id,
            }
        )
        body.update(extra)
        return await self._client.request(
            "POST",
            f"/api/v1/evals/suites/{_quote(suite_id)}/runs",
            json=body,
        )

    async def list_runs(
        self, suite_id: str, *, limit: int = 50, offset: int = 0
    ) -> Any:
        return await self._client.request(
            "GET",
            f"/api/v1/evals/suites/{_quote(suite_id)}/runs",
            params={"limit": limit, "offset": offset},
        )

    async def get_run(self, run_id: str) -> Any:
        return await self._client.request("GET", f"/api/v1/evals/runs/{_quote(run_id)}")

    async def compare_runs(self, run_id: str, baseline_run_id: str) -> Any:
        return await self._client.request(
            "GET",
            f"/api/v1/evals/runs/{_quote(run_id)}/compare/{_quote(baseline_run_id)}",
        )


class AsyncPromptsAPI(_AsyncResource):
    async def list(self) -> Any:
        return await self._client.request("GET", "/api/v1/prompts")

    async def create_version(
        self,
        name: str,
        template: str,
        *,
        variables: Optional[Sequence[str]] = None,
        metadata: Optional[Mapping[str, Any]] = None,
        created_by: Optional[str] = None,
        activate: bool = False,
        **extra: Any,
    ) -> Any:
        body: Dict[str, Any] = {"template": template, "activate": bool(activate)}
        if variables is not None:
            body["variables"] = list(variables)
        if metadata is not None:
            body["metadata"] = dict(metadata)
        if created_by is not None:
            body["created_by"] = created_by
        body.update(extra)
        return await self._client.request(
            "POST",
            f"/api/v1/prompts/{_quote(name)}/versions",
            json=body,
        )

    async def list_versions(self, name: str) -> Any:
        return await self._client.request(
            "GET", f"/api/v1/prompts/{_quote(name)}/versions"
        )

    async def get_version(self, name: str, version: int) -> Any:
        return await self._client.request(
            "GET",
            f"/api/v1/prompts/{_quote(name)}/versions/{int(version)}",
        )

    async def promote(self, name: str, version: int) -> Any:
        return await self._client.request(
            "POST",
            f"/api/v1/prompts/{_quote(name)}/promote",
            json={"version": int(version)},
        )

    async def rollback(self, name: str, version: Optional[int] = None) -> Any:
        body = {} if version is None else {"version": int(version)}
        return await self._client.request(
            "POST",
            f"/api/v1/prompts/{_quote(name)}/rollback",
            json=body,
        )

    async def set_canary(
        self,
        name: str,
        version: Optional[int],
        percent: int,
    ) -> Any:
        return await self._client.request(
            "PUT",
            f"/api/v1/prompts/{_quote(name)}/canary",
            json={"version": version, "percent": int(percent)},
        )

    async def resolve(
        self,
        name: str,
        *,
        seed: str = "",
        variables: Optional[Mapping[str, Any]] = None,
        fallback: str = "",
    ) -> Any:
        body: Dict[str, Any] = {"seed": seed, "fallback": fallback}
        if variables is not None:
            body["variables"] = dict(variables)
        return await self._client.request(
            "POST",
            f"/api/v1/prompts/{_quote(name)}/resolve",
            json=body,
        )

    async def delete(self, name: str) -> Any:
        return await self._client.request("DELETE", f"/api/v1/prompts/{_quote(name)}")


class AsyncKnowledgeBaseAPI(_AsyncResource):
    async def list_documents(self) -> Any:
        return await self._client.request("GET", "/api/v1/kb/documents")

    async def ingest_text(
        self,
        content: str,
        *,
        source: str = "manual",
        title: str = "",
        metadata: Optional[Mapping[str, Any]] = None,
        tags: Optional[Sequence[str]] = None,
        **extra: Any,
    ) -> Any:
        body: Dict[str, Any] = {
            "title": title,
            "content": content,
            "source": source,
        }
        if metadata is not None:
            body["metadata"] = dict(metadata)
        if tags is not None:
            body["tags"] = list(tags)
        body.update(extra)
        return await self._client.request("POST", "/api/v1/kb/ingest/text", json=body)

    async def ingest_url(self, url: str) -> Any:
        return await self._client.request(
            "POST", "/api/v1/kb/ingest/url", json={"url": url}
        )

    async def ingest_file(
        self,
        path_or_bytes: FilePayload,
        *,
        filename: Optional[str] = None,
    ) -> Any:
        return await self._client.request(
            "POST",
            "/api/v1/kb/ingest/file",
            files=_file_upload(path_or_bytes, filename),
        )

    async def search(
        self,
        query: str,
        *,
        top_k: int = 5,
        mode: Optional[str] = None,
        filters: Optional[Mapping[str, Any]] = None,
        **extra: Any,
    ) -> Any:
        body: Dict[str, Any] = {"query": query, "top_k": int(top_k)}
        if mode is not None:
            body["mode"] = mode
        if filters is not None:
            body["filters"] = dict(filters)
        body.update(extra)
        return await self._client.request("POST", "/api/v1/kb/search", json=body)


class AsyncMemoriesAPI(_AsyncResource):
    async def create(
        self,
        content: str,
        *,
        scope: str = "tenant",
        session_id: Optional[str] = None,
        memory_key: Optional[str] = None,
        tags: Optional[Sequence[str]] = None,
        importance: float = 0.5,
        ttl_s: Optional[float] = None,
        **extra: Any,
    ) -> Any:
        body: Dict[str, Any] = {
            "content": content,
            "scope": scope,
            "importance": importance,
        }
        if session_id is not None:
            body["session_id"] = session_id
        if memory_key is not None:
            body["memory_key"] = memory_key
        if tags is not None:
            body["tags"] = list(tags)
        if ttl_s is not None:
            body["ttl_s"] = ttl_s
        body.update(extra)
        return await self._client.request("POST", "/api/v1/memories", json=body)

    async def list(
        self,
        *,
        scope: Optional[str] = None,
        session_id: Optional[str] = None,
        tag: Optional[str] = None,
        limit: int = 50,
        offset: int = 0,
    ) -> Any:
        params = _drop_none(
            {
                "scope": scope,
                "session_id": session_id,
                "tag": tag,
                "limit": limit,
                "offset": offset,
            }
        )
        return await self._client.request("GET", "/api/v1/memories", params=params)

    async def get(self, memory_id: str) -> Any:
        return await self._client.request("GET", f"/api/v1/memories/{_quote(memory_id)}")

    async def search(
        self,
        query: str,
        *,
        session_id: Optional[str] = None,
        tags: Optional[Sequence[str]] = None,
        limit: int = 5,
        include_tenant_scope: bool = True,
    ) -> Any:
        params: Dict[str, Any] = {
            "q": query,
            "limit": limit,
            "include_tenant_scope": include_tenant_scope,
        }
        if session_id is not None:
            params["session_id"] = session_id
        if tags is not None:
            params["tags"] = list(tags)
        return await self._client.request(
            "GET", "/api/v1/memories/search", params=params
        )

    async def delete(self, memory_id: str) -> Any:
        return await self._client.request(
            "DELETE", f"/api/v1/memories/{_quote(memory_id)}"
        )


class AsyncCacheAPI(_AsyncResource):
    async def get_policy(self) -> Any:
        return await self._client.request("GET", "/api/v1/cache/policy")

    async def update_policy(self, **fields: Any) -> Any:
        return await self._client.request("PUT", "/api/v1/cache/policy", json=fields)

    async def stats(self) -> Any:
        return await self._client.request("GET", "/api/v1/cache/stats")

    async def list_entries(
        self,
        *,
        namespace: Optional[str] = None,
        scope_key: Optional[str] = None,
        limit: int = 50,
        offset: int = 0,
    ) -> Any:
        params = _drop_none(
            {
                "namespace": namespace,
                "scope_key": scope_key,
                "limit": limit,
                "offset": offset,
            }
        )
        return await self._client.request("GET", "/api/v1/cache/entries", params=params)

    async def invalidate(
        self,
        *,
        namespace: Optional[str] = None,
        scope_key: Optional[str] = None,
    ) -> Any:
        params = _drop_none({"namespace": namespace, "scope_key": scope_key})
        return await self._client.request(
            "DELETE", "/api/v1/cache/entries", params=params
        )

    async def delete_entry(self, entry_id: str) -> Any:
        return await self._client.request(
            "DELETE",
            f"/api/v1/cache/entries/{_quote(entry_id)}",
        )


class AsyncFeedbackAPI(_AsyncResource):
    async def create_for_task(
        self,
        task_id: str,
        *,
        rating: Optional[int] = None,
        thumbs: Optional[int] = None,
        label: str = "",
        comment: str = "",
        expected_output: Optional[str] = None,
        source: str = "human",
        metadata: Optional[Mapping[str, Any]] = None,
        **extra: Any,
    ) -> Any:
        body: Dict[str, Any] = {
            "label": label,
            "comment": comment,
            "source": source,
        }
        if rating is not None:
            body["rating"] = rating
        if thumbs is not None:
            body["thumbs"] = thumbs
        if expected_output is not None:
            body["expected_output"] = expected_output
        if metadata is not None:
            body["metadata"] = dict(metadata)
        body.update(extra)
        return await self._client.request(
            "POST",
            f"/api/v1/tasks/{_quote(task_id)}/feedback",
            json=body,
        )

    async def list_for_task(
        self,
        task_id: str,
        *,
        limit: int = 50,
        offset: int = 0,
    ) -> Any:
        return await self._client.request(
            "GET",
            f"/api/v1/tasks/{_quote(task_id)}/feedback",
            params={"limit": limit, "offset": offset},
        )

    async def list(
        self,
        *,
        label: Optional[str] = None,
        source: Optional[str] = None,
        min_rating: Optional[int] = None,
        max_rating: Optional[int] = None,
        thumbs: Optional[int] = None,
        since: Optional[str] = None,
        limit: int = 50,
        offset: int = 0,
    ) -> Any:
        params = _drop_none(
            {
                "label": label,
                "source": source,
                "min_rating": min_rating,
                "max_rating": max_rating,
                "thumbs": thumbs,
                "since": since,
                "limit": limit,
                "offset": offset,
            }
        )
        return await self._client.request("GET", "/api/v1/feedback", params=params)

    async def summary(
        self,
        *,
        since: Optional[str] = None,
        until: Optional[str] = None,
        source: Optional[str] = None,
        label: Optional[str] = None,
    ) -> Any:
        params = _drop_none(
            {"since": since, "until": until, "source": source, "label": label}
        )
        return await self._client.request(
            "GET", "/api/v1/feedback/summary", params=params
        )

    async def export(
        self,
        *,
        format: str = "eval_jsonl",
        min_rating: Optional[int] = None,
        max_rating: Optional[int] = None,
        thumbs: Optional[int] = None,
        label: Optional[str] = None,
        only_with_expected_output: bool = False,
        since: Optional[str] = None,
        limit: int = 1000,
        apply_dlp: bool = True,
    ) -> Any:
        params = _drop_none(
            {
                "format": format,
                "min_rating": min_rating,
                "max_rating": max_rating,
                "thumbs": thumbs,
                "label": label,
                "only_with_expected_output": only_with_expected_output,
                "since": since,
                "limit": limit,
                "apply_dlp": apply_dlp,
            }
        )
        return await self._client.request(
            "GET", "/api/v1/feedback/export", params=params
        )

    async def delete(self, feedback_id: str) -> Any:
        return await self._client.request(
            "DELETE", f"/api/v1/feedback/{_quote(feedback_id)}"
        )


class AsyncSchedulesAPI(_AsyncResource):
    async def create(
        self,
        name: str,
        goal: str,
        *,
        context: Optional[Mapping[str, Any]] = None,
        session_id: Optional[str] = None,
        cron_expr: Optional[str] = None,
        interval_seconds: Optional[int] = None,
        timezone: str = "UTC",
        overlap_policy: str = "skip",
        max_runs: Optional[int] = None,
        enabled: bool = True,
        **extra: Any,
    ) -> Any:
        body: Dict[str, Any] = {
            "name": name,
            "goal": goal,
            "timezone": timezone,
            "overlap_policy": overlap_policy,
            "enabled": enabled,
        }
        if context is not None:
            body["context"] = dict(context)
        if session_id is not None:
            body["session_id"] = session_id
        if cron_expr is not None:
            body["cron_expr"] = cron_expr
        if interval_seconds is not None:
            body["interval_seconds"] = interval_seconds
        if max_runs is not None:
            body["max_runs"] = max_runs
        body.update(extra)
        return await self._client.request("POST", "/api/v1/schedules", json=body)

    async def list(self, *, enabled: Optional[bool] = None) -> Any:
        params = _drop_none({"enabled": enabled})
        return await self._client.request("GET", "/api/v1/schedules", params=params)

    async def get(self, schedule_id: str) -> Any:
        return await self._client.request(
            "GET", f"/api/v1/schedules/{_quote(schedule_id)}"
        )

    async def update(self, schedule_id: str, **fields: Any) -> Any:
        return await self._client.request(
            "PATCH",
            f"/api/v1/schedules/{_quote(schedule_id)}",
            json=fields,
        )

    async def delete(self, schedule_id: str) -> Any:
        return await self._client.request(
            "DELETE",
            f"/api/v1/schedules/{_quote(schedule_id)}",
        )

    async def pause(self, schedule_id: str) -> Any:
        return await self._client.request(
            "POST",
            f"/api/v1/schedules/{_quote(schedule_id)}/pause",
        )

    async def resume(self, schedule_id: str) -> Any:
        return await self._client.request(
            "POST",
            f"/api/v1/schedules/{_quote(schedule_id)}/resume",
        )

    async def trigger(self, schedule_id: str, *, force: bool = False) -> Any:
        return await self._client.request(
            "POST",
            f"/api/v1/schedules/{_quote(schedule_id)}/trigger",
            json={"force": bool(force)},
        )


class AsyncDlpAPI(_AsyncResource):
    async def get_policy(self) -> Any:
        return await self._client.request("GET", "/api/v1/dlp/policy")

    async def update_policy(self, **fields: Any) -> Any:
        return await self._client.request("PUT", "/api/v1/dlp/policy", json=fields)

    async def reset_policy(self) -> Any:
        return await self._client.request("DELETE", "/api/v1/dlp/policy")

    async def test(
        self,
        text: str,
        *,
        mode: Optional[str] = None,
        detectors: Optional[Sequence[str]] = None,
        custom_rules: Optional[Sequence[Mapping[str, Any]]] = None,
        **extra: Any,
    ) -> Any:
        body: Dict[str, Any] = {"text": text}
        if mode is not None:
            body["mode"] = mode
        if detectors is not None:
            body["detectors"] = list(detectors)
        if custom_rules is not None:
            body["custom_rules"] = [dict(rule) for rule in custom_rules]
        body.update(extra)
        return await self._client.request("POST", "/api/v1/dlp/test", json=body)


class AsyncUsageAPI(_AsyncResource):
    async def get(self, tenant_id: Optional[str] = None) -> Any:
        params = _drop_none({"tenant_id": tenant_id})
        return await self._client.request("GET", "/api/v1/usage", params=params)


class AsyncSessionsAPI(_AsyncResource):
    async def list_approval_grants(self, session_id: str) -> Any:
        return await self._client.request(
            "GET",
            f"/api/v1/sessions/{_quote(session_id)}/approval-grants",
        )

    async def revoke_approval_grants(
        self,
        session_id: str,
        tool_name: Optional[str] = None,
    ) -> Any:
        params = _drop_none({"tool_name": tool_name})
        return await self._client.request(
            "DELETE",
            f"/api/v1/sessions/{_quote(session_id)}/approval-grants",
            params=params,
        )


# ---------------------------------------------------------------------------
# Clients
# ---------------------------------------------------------------------------


class _ClientConfig:
    def __init__(
        self,
        *,
        base_url: Optional[str],
        api_key: Optional[str],
        timeout: float,
    ) -> None:
        self.base_url = _normalize_base_url(base_url)
        self._api_key = api_key if api_key is not None else _env_api_key()
        self.timeout = float(timeout)

    def url(self, path: str) -> str:
        if path.startswith("http://") or path.startswith("https://"):
            return path
        if not path.startswith("/"):
            path = "/" + path
        return f"{self.base_url}{path}"

    def headers(self, extra: Optional[Mapping[str, str]] = None) -> Dict[str, str]:
        headers = dict(_JSON_HEADERS)
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        if extra:
            headers.update({str(k): str(v) for k, v in extra.items()})
        return headers

    def public_repr(self, cls_name: str) -> str:
        return f"{cls_name}(base_url={self.base_url!r}, timeout={self.timeout!r})"


class ProAgentClient:
    """Synchronous ProAgent OS API client."""

    def __init__(
        self,
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
        timeout: float = DEFAULT_TIMEOUT,
        *,
        client: Optional[httpx.Client] = None,
        transport: Optional[httpx.BaseTransport] = None,
    ) -> None:
        self._config = _ClientConfig(
            base_url=base_url, api_key=api_key, timeout=timeout
        )
        self.base_url = self._config.base_url
        self.timeout = self._config.timeout
        self._owns_client = client is None
        if client is not None:
            self._http = client
        else:
            kwargs: Dict[str, Any] = {"timeout": self.timeout}
            if transport is not None:
                kwargs["transport"] = transport
            self._http = httpx.Client(**kwargs)
        self._last_response: Optional[httpx.Response] = None
        self.tasks = TasksAPI(self)
        self.evals = EvalsAPI(self)
        self.prompts = PromptsAPI(self)
        self.kb = KnowledgeBaseAPI(self)
        self.memories = MemoriesAPI(self)
        self.cache = CacheAPI(self)
        self.feedback = FeedbackAPI(self)
        self.schedules = SchedulesAPI(self)
        self.dlp = DlpAPI(self)
        self.usage = UsageAPI(self)
        self.sessions = SessionsAPI(self)

    def __repr__(self) -> str:
        return self._config.public_repr(type(self).__name__)

    def __str__(self) -> str:
        return self.__repr__()

    def __enter__(self) -> "ProAgentClient":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    @property
    def last_response(self) -> Optional[httpx.Response]:
        return self._last_response

    @property
    def last_headers(self) -> Dict[str, str]:
        if self._last_response is None:
            return {}
        return _header_map(self._last_response.headers)

    @property
    def last_cache_status(self) -> Optional[str]:
        headers = self.last_headers
        for key, value in headers.items():
            if key.lower() == "x-cache":
                return value
        return None

    def close(self) -> None:
        if self._owns_client:
            self._http.close()

    def health(self) -> Any:
        return self.request("GET", "/health")

    def request(
        self,
        method: str,
        path: str,
        *,
        json: Any = None,
        params: Optional[Mapping[str, Any]] = None,
        headers: Optional[Mapping[str, str]] = None,
        files: Any = None,
        data: Any = None,
    ) -> Any:
        request_kwargs: Dict[str, Any] = {
            "json": json,
            "params": params,
            "headers": self._config.headers(headers),
            "files": files,
            "data": data,
        }
        if self._owns_client:
            request_kwargs["timeout"] = self.timeout
        try:
            response = self._http.request(
                method,
                self._config.url(path),
                **request_kwargs,
            )
        except httpx.HTTPError as exc:
            raise ProAgentError(f"request failed: {type(exc).__name__}") from None
        self._last_response = response
        raise_for_api_status(response)
        return _decode_response_body(response)

    def stream_sse(
        self,
        method: str,
        path: str,
        *,
        json: Any = None,
        params: Optional[Mapping[str, Any]] = None,
        headers: Optional[Mapping[str, str]] = None,
    ) -> Iterator[SSEEvent]:
        extra = dict(headers or {})
        extra.setdefault("Accept", "text/event-stream")
        try:
            stream_kwargs: Dict[str, Any] = {
                "json": json,
                "params": params,
                "headers": self._config.headers(extra),
            }
            if self._owns_client:
                stream_kwargs["timeout"] = self.timeout
            with self._http.stream(
                method,
                self._config.url(path),
                **stream_kwargs,
            ) as response:
                self._last_response = response
                if response.status_code >= 400:
                    response.read()
                    raise_for_api_status(response)
                yield from parse_sse_lines(response.iter_lines())
        except ProAgentError:
            raise
        except httpx.HTTPError as exc:
            raise ProAgentError(f"request failed: {type(exc).__name__}") from None


class AsyncProAgentClient:
    """Asynchronous ProAgent OS API client."""

    def __init__(
        self,
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
        timeout: float = DEFAULT_TIMEOUT,
        *,
        client: Optional[httpx.AsyncClient] = None,
        transport: Optional[httpx.AsyncBaseTransport] = None,
    ) -> None:
        self._config = _ClientConfig(
            base_url=base_url, api_key=api_key, timeout=timeout
        )
        self.base_url = self._config.base_url
        self.timeout = self._config.timeout
        self._owns_client = client is None
        if client is not None:
            self._http = client
        else:
            kwargs: Dict[str, Any] = {"timeout": self.timeout}
            if transport is not None:
                kwargs["transport"] = transport
            self._http = httpx.AsyncClient(**kwargs)
        self._last_response: Optional[httpx.Response] = None
        self.tasks = AsyncTasksAPI(self)
        self.evals = AsyncEvalsAPI(self)
        self.prompts = AsyncPromptsAPI(self)
        self.kb = AsyncKnowledgeBaseAPI(self)
        self.memories = AsyncMemoriesAPI(self)
        self.cache = AsyncCacheAPI(self)
        self.feedback = AsyncFeedbackAPI(self)
        self.schedules = AsyncSchedulesAPI(self)
        self.dlp = AsyncDlpAPI(self)
        self.usage = AsyncUsageAPI(self)
        self.sessions = AsyncSessionsAPI(self)

    def __repr__(self) -> str:
        return self._config.public_repr(type(self).__name__)

    def __str__(self) -> str:
        return self.__repr__()

    async def __aenter__(self) -> "AsyncProAgentClient":
        return self

    async def __aexit__(self, *exc: Any) -> None:
        await self.aclose()

    @property
    def last_response(self) -> Optional[httpx.Response]:
        return self._last_response

    @property
    def last_headers(self) -> Dict[str, str]:
        if self._last_response is None:
            return {}
        return _header_map(self._last_response.headers)

    @property
    def last_cache_status(self) -> Optional[str]:
        headers = self.last_headers
        for key, value in headers.items():
            if key.lower() == "x-cache":
                return value
        return None

    async def aclose(self) -> None:
        if self._owns_client:
            await self._http.aclose()

    async def close(self) -> None:
        await self.aclose()

    async def health(self) -> Any:
        return await self.request("GET", "/health")

    async def request(
        self,
        method: str,
        path: str,
        *,
        json: Any = None,
        params: Optional[Mapping[str, Any]] = None,
        headers: Optional[Mapping[str, str]] = None,
        files: Any = None,
        data: Any = None,
    ) -> Any:
        try:
            response = await self._http.request(
                method,
                self._config.url(path),
                json=json,
                params=params,
                headers=self._config.headers(headers),
                files=files,
                data=data,
                timeout=self.timeout,
            )
        except httpx.HTTPError as exc:
            raise ProAgentError(f"request failed: {type(exc).__name__}") from None
        self._last_response = response
        raise_for_api_status(response)
        return _decode_response_body(response)

    async def stream_sse(
        self,
        method: str,
        path: str,
        *,
        json: Any = None,
        params: Optional[Mapping[str, Any]] = None,
        headers: Optional[Mapping[str, str]] = None,
    ) -> AsyncIterator[SSEEvent]:
        extra = dict(headers or {})
        extra.setdefault("Accept", "text/event-stream")
        try:
            async with self._http.stream(
                method,
                self._config.url(path),
                json=json,
                params=params,
                headers=self._config.headers(extra),
                timeout=self.timeout,
            ) as response:
                self._last_response = response
                if response.status_code >= 400:
                    await response.aread()
                    raise_for_api_status(response)
                yield_lines = response.aiter_lines()
                # Buffer lines so the shared parser can run; SSE frames are small.
                collected: List[str] = []
                async for line in yield_lines:
                    collected.append(line)
                    if line == "":
                        for event in parse_sse_lines(collected):
                            yield event
                        collected = []
                if collected:
                    for event in parse_sse_lines(collected):
                        yield event
        except ProAgentError:
            raise
        except httpx.HTTPError as exc:
            raise ProAgentError(f"request failed: {type(exc).__name__}") from None


__all__ = [
    "AsyncProAgentClient",
    "DEFAULT_BASE_URL",
    "DEFAULT_TIMEOUT",
    "ProAgentAPIError",
    "ProAgentAuthError",
    "ProAgentClient",
    "ProAgentError",
    "ProAgentNotFoundError",
    "ProAgentRateLimitError",
    "ProAgentValidationError",
    "SSEEvent",
    "decode_sse_data",
    "parse_retry_after",
    "parse_sse_lines",
    "parse_sse_text",
]
