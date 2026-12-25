"""Opt-in OpenAI-compatible gateway for ``/v1/models`` and ``/v1/chat/completions``.

When ``PROAGENT_OPENAI_COMPAT_ENABLED`` is false both routes return HTTP 404.
When enabled, OpenAI SDKs, Open WebUI, Cursor, or a LiteLLM router can point
``base_url`` at this process. Requests reuse tenant auth, RBAC, scoped keys,
quotas, the orchestrator task pipeline (KB/RAG, tools, HITL, DLP, prompt
registry, usage ledger, audit log, response cache), and Idempotency-Key.
"""

from __future__ import annotations

import json
import logging
import re
import time
import uuid
from typing import Any, AsyncIterator, Dict, List, Mapping, Optional, Tuple

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse

from proagent_os.auth import enforce, enforce_if_scoped, require_tenant
from proagent_os.config import get_settings
from proagent_os.db import get_db, new_id
from proagent_os.harness.dlp import DlpBlockedError
from proagent_os.harness.idempotency import (
    IdempotencyConflict,
    IdempotencyKeyError,
    claim_idempotency_key,
    complete_idempotency_key,
    hash_request_payload,
    release_idempotency_key,
    validate_idempotency_key,
)
from proagent_os.harness.quotas import TenantQuotaExceeded, check_tenant_quota
from proagent_os.harness.replay import redact_secrets
from proagent_os.harness.session_grants import normalize_session_id
from proagent_os.harness.structured_output import (
    OutputSchemaError,
    normalize_schema_name,
    validate_output_schema,
)
from proagent_os.rbac import Permission
from proagent_os.services import get_services

logger = logging.getLogger("proagent.openai_compat")

router = APIRouter()

DEFAULT_MODEL = "proagent-default"
OWNED_BY = "proagent-os"
DISABLED_DETAIL = "OpenAI-compatible gateway is disabled"
HITL_PUBLIC_STATUS = "awaiting_approval"
_SESSION_SANITIZE_RE = re.compile(r"[^A-Za-z0-9_.:-]+")
_TRUE_VALUES = frozenset({"1", "true", "yes", "on"})


def openai_compat_enabled() -> bool:
    return bool(get_settings().openai_compat_enabled)


def is_openai_compat_path(path: str) -> bool:
    return path == "/v1" or path.startswith("/v1/")


def openai_error_body(
    message: str,
    *,
    error_type: str = "invalid_request_error",
    code: Optional[str] = None,
    param: Optional[str] = None,
) -> Dict[str, Any]:
    error: Dict[str, Any] = {"message": message, "type": error_type}
    if code:
        error["code"] = code
    if param:
        error["param"] = param
    return {"error": error}


def openai_error_response(
    status_code: int,
    message: str,
    *,
    error_type: Optional[str] = None,
    code: Optional[str] = None,
    param: Optional[str] = None,
    headers: Optional[Mapping[str, str]] = None,
) -> JSONResponse:
    resolved_type = error_type or _error_type_for_status(status_code)
    resolved_code = code or _error_code_for_status(status_code)
    return JSONResponse(
        status_code=status_code,
        content=openai_error_body(
            message,
            error_type=resolved_type,
            code=resolved_code,
            param=param,
        ),
        headers=dict(headers or {}),
    )


def http_exception_to_openai(exc: HTTPException) -> JSONResponse:
    detail = exc.detail
    if isinstance(detail, dict):
        message = str(detail.get("message") or detail.get("detail") or detail)
    elif isinstance(detail, list):
        message = json.dumps(detail, ensure_ascii=False, default=str)
    else:
        message = str(detail or "Request failed")
    headers = dict(exc.headers or {})
    return openai_error_response(int(exc.status_code), message, headers=headers)


def dlp_blocked_to_openai(exc: DlpBlockedError) -> JSONResponse:
    detail = exc.public_detail()
    message = "DLP blocked this request"
    detectors = detail.get("detectors") or []
    if detectors:
        message = f"{message} ({', '.join(str(item) for item in detectors)})"
    return openai_error_response(
        400,
        message,
        error_type="invalid_request_error",
        code="dlp_blocked",
    )


def _error_type_for_status(status_code: int) -> str:
    if status_code == 401:
        return "authentication_error"
    if status_code == 403:
        return "permission_error"
    if status_code == 429:
        return "rate_limit_error"
    if status_code >= 500:
        return "server_error"
    return "invalid_request_error"


def _error_code_for_status(status_code: int) -> str:
    mapping = {
        400: "invalid_request",
        401: "invalid_api_key",
        403: "insufficient_permissions",
        404: "not_found",
        409: "conflict",
        422: "invalid_request",
        429: "rate_limit_exceeded",
    }
    return mapping.get(status_code, "error")


def _require_enabled() -> Optional[JSONResponse]:
    if openai_compat_enabled():
        return None
    return openai_error_response(
        404,
        DISABLED_DETAIL,
        error_type="invalid_request_error",
        code="openai_compat_disabled",
    )


def _require_tenant_principal(tenant: dict) -> str:
    if tenant.get("is_admin"):
        raise HTTPException(400, "Use a tenant API key")
    return str(tenant["id"])


async def _authenticate(request: Request) -> dict:
    return await require_tenant(
        authorization=request.headers.get("authorization"),
        x_api_key=request.headers.get("x-api-key"),
    )


def _header_truthy(request: Request, *names: str) -> bool:
    for name in names:
        raw = str(request.headers.get(name) or "").strip().lower()
        if raw in _TRUE_VALUES:
            return True
    return False


def _content_to_text(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: List[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
                continue
            if not isinstance(item, dict):
                continue
            kind = str(item.get("type") or "text")
            if kind == "text" and item.get("text") is not None:
                parts.append(str(item.get("text") or ""))
        return "".join(parts)
    return str(content)


def _normalize_messages(raw: Any) -> List[Dict[str, str]]:
    if not isinstance(raw, list) or not raw:
        raise HTTPException(400, "messages must be a non-empty list")
    normalized: List[Dict[str, str]] = []
    for index, item in enumerate(raw):
        if not isinstance(item, dict):
            raise HTTPException(400, f"messages[{index}] must be an object")
        role = str(item.get("role") or "").strip().lower()
        if role not in {"system", "user", "assistant", "tool", "developer"}:
            raise HTTPException(400, f"messages[{index}].role is invalid")
        text = _content_to_text(item.get("content")).strip()
        if role == "user" and not text:
            raise HTTPException(400, f"messages[{index}] is missing user content")
        normalized.append({"role": role, "content": text})
    if not any(item["role"] == "user" and item["content"] for item in normalized):
        raise HTTPException(400, "messages must include a user message")
    return normalized


def _split_goal_and_context(messages: List[Dict[str, str]]) -> Tuple[str, str]:
    last_user = -1
    for index, item in enumerate(messages):
        if item["role"] == "user" and item["content"]:
            last_user = index
    if last_user < 0:
        raise HTTPException(400, "messages must include a user message")
    goal = messages[last_user]["content"]
    prior = messages[:last_user]
    trailing = messages[last_user + 1 :]
    blocks: List[str] = []
    system_lines = [
        item["content"]
        for item in prior
        if item["role"] in {"system", "developer"} and item["content"]
    ]
    if system_lines:
        blocks.append("System instructions:\n" + "\n\n".join(system_lines))
    history_lines = [
        f"{item['role']}: {item['content']}"
        for item in prior
        if item["role"] not in {"system", "developer"} and item["content"]
    ]
    if history_lines:
        blocks.append("Previous conversation:\n" + "\n".join(history_lines))
    if trailing:
        trailing_lines = [
            f"{item['role']}: {item['content']}"
            for item in trailing
            if item["content"]
        ]
        if trailing_lines:
            blocks.append("Later turns:\n" + "\n".join(trailing_lines))
    if not blocks:
        return goal, goal
    context = "\n\n".join(blocks)
    return goal, f"{context}\n\nCurrent request:\n{goal}"


def _sanitize_session_candidate(raw: Any) -> str:
    if raw is None:
        return ""
    text = str(raw).strip()
    if not text:
        return ""
    cleaned = _SESSION_SANITIZE_RE.sub("_", text)[:128]
    return normalize_session_id(cleaned)


def _caller_session_id(request: Request, body: Mapping[str, Any]) -> str:
    """Return the caller-supplied session identity, or ``''`` when omitted.

    Generated fallback ids stay out of this value so Idempotency-Key retries
    hash a stable payload.
    """
    header = str(request.headers.get("X-ProAgent-Session-Id") or "").strip()
    if header:
        normalized = normalize_session_id(header)
        if not normalized:
            raise HTTPException(400, "X-ProAgent-Session-Id is invalid")
        return normalized
    body_session = body.get("session_id")
    if body_session not in (None, ""):
        normalized = normalize_session_id(str(body_session))
        if not normalized:
            raise HTTPException(400, "session_id is invalid")
        return normalized
    user = body.get("user")
    if user not in (None, ""):
        sanitized = _sanitize_session_candidate(user)
        if sanitized:
            return sanitized
    return ""


def _resolve_session_id(request: Request, body: Mapping[str, Any]) -> str:
    supplied = _caller_session_id(request, body)
    if supplied:
        return supplied
    return f"sess_{uuid.uuid4().hex}"


def _conversation_id_for_session(tenant_id: str, session_id: str) -> Optional[str]:
    if not session_id:
        return None
    row = get_db().fetchone(
        """
        SELECT conversation_id FROM tasks
        WHERE tenant_id=? AND session_id=? AND conversation_id IS NOT NULL
          AND conversation_id != ''
        ORDER BY created_at DESC LIMIT 1
        """,
        (tenant_id, session_id),
    )
    if not row:
        return None
    conversation_id = str(row.get("conversation_id") or "").strip()
    return conversation_id or None


def _wants_bypass_cache(request: Request, body: Mapping[str, Any]) -> bool:
    if bool(body.get("bypass_cache")):
        return True
    return _header_truthy(
        request,
        "X-ProAgent-Bypass-Cache",
        "X-Bypass-Cache",
    )


def _output_schema_from_body(body: Mapping[str, Any]) -> Tuple[Optional[dict], Optional[str]]:
    response_format = body.get("response_format")
    if not isinstance(response_format, dict):
        return None, None
    kind = str(response_format.get("type") or "").strip()
    if kind != "json_schema":
        return None, None
    spec = response_format.get("json_schema")
    if not isinstance(spec, dict):
        raise HTTPException(400, "response_format.json_schema must be an object")
    schema = spec.get("schema")
    try:
        validated = validate_output_schema(schema)
        name = normalize_schema_name(spec.get("name"))
    except OutputSchemaError as exc:
        raise HTTPException(400, str(exc)) from None
    return validated, name


def _enforce_quota(tenant: dict) -> None:
    tenant_id = str(tenant.get("id") or "")
    try:
        check_tenant_quota(tenant_id)
    except TenantQuotaExceeded as exc:
        raise HTTPException(
            status_code=429,
            detail=exc.as_detail() if hasattr(exc, "as_detail") else str(exc),
            headers={"Retry-After": str(exc.retry_after_s)},
        ) from None


def _usage_for_task(tenant_id: str, task_id: str) -> Dict[str, int]:
    prompt = completion = total = 0
    if tenant_id and task_id:
        try:
            row = get_db().fetchone(
                """
                SELECT COALESCE(SUM(prompt_tokens), 0) AS prompt_tokens,
                       COALESCE(SUM(completion_tokens), 0) AS completion_tokens,
                       COALESCE(SUM(total_tokens), 0) AS total_tokens
                FROM tenant_usage_ledger
                WHERE tenant_id=? AND task_id=?
                """,
                (tenant_id, task_id),
            )
        except Exception:
            row = None
        if row is not None:
            prompt = int(row.get("prompt_tokens") or 0)
            completion = int(row.get("completion_tokens") or 0)
            total = int(row.get("total_tokens") or 0)
    if total == 0:
        total = prompt + completion
    return {
        "prompt_tokens": max(0, prompt),
        "completion_tokens": max(0, completion),
        "total_tokens": max(0, total),
    }


def _scrub_outbound_text(tenant_id: str, text: str, *, task_id: str = "") -> str:
    redacted = redact_secrets(text)
    content = redacted if isinstance(redacted, str) else str(text)
    if not tenant_id:
        return content
    try:
        from proagent_os.harness.dlp import scrub_tool_output

        scrubbed = scrub_tool_output(content, tenant_id=tenant_id, task_id=task_id)
        return scrubbed if isinstance(scrubbed, str) else content
    except DlpBlockedError:
        raise
    except Exception:
        logger.debug("openai compat dlp outbound scrub skipped", exc_info=True)
        return content


def _public_task_status(status: str) -> str:
    if status == "awaiting_human":
        return HITL_PUBLIC_STATUS
    return status or "completed"


def _cache_header(result: Mapping[str, Any]) -> Optional[str]:
    try:
        from proagent_os.harness.cache import cache_header_for_result

        return cache_header_for_result(result)
    except Exception:
        return None


def _assistant_content_for_result(
    tenant_id: str,
    result: Mapping[str, Any],
) -> Tuple[str, str, str]:
    task_id = str(result.get("task_id") or result.get("id") or "")
    status = str(result.get("status") or "")
    if status == "awaiting_human":
        reason = str(result.get("pause_reason") or "human approval required").strip()
        content = (
            "This request is paused for human approval. "
            f"task_id={task_id}. status={HITL_PUBLIC_STATUS}. {reason} "
            "Approve or reject the task through the ProAgent OS HITL API, "
            "then retry or poll the task."
        )
        return _scrub_outbound_text(tenant_id, content, task_id=task_id), task_id, status
    raw = result.get("result")
    if raw in (None, "") and result.get("structured_output") is not None:
        raw = json.dumps(result.get("structured_output"), ensure_ascii=False)
    content = "" if raw is None else str(raw)
    if status == "failed" and not content:
        content = "The ProAgent OS task failed."
    return _scrub_outbound_text(tenant_id, content, task_id=task_id), task_id, status


def _completion_payload(
    *,
    task_id: str,
    model: str,
    content: str,
    usage: Mapping[str, int],
    created: Optional[int] = None,
) -> Dict[str, Any]:
    completion_id = f"chatcmpl-{task_id or new_id('chat')}"
    return {
        "id": completion_id,
        "object": "chat.completion",
        "created": int(created or time.time()),
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": int(usage.get("prompt_tokens") or 0),
            "completion_tokens": int(usage.get("completion_tokens") or 0),
            "total_tokens": int(usage.get("total_tokens") or 0),
        },
    }


def _chunk_payload(
    *,
    completion_id: str,
    created: int,
    model: str,
    delta: Mapping[str, Any],
    finish_reason: Optional[str] = None,
    usage: Optional[Mapping[str, int]] = None,
) -> Dict[str, Any]:
    payload: Dict[str, Any] = {
        "id": completion_id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [
            {
                "index": 0,
                "delta": dict(delta),
                "finish_reason": finish_reason,
            }
        ],
    }
    if usage is not None:
        payload["usage"] = {
            "prompt_tokens": int(usage.get("prompt_tokens") or 0),
            "completion_tokens": int(usage.get("completion_tokens") or 0),
            "total_tokens": int(usage.get("total_tokens") or 0),
        }
    return payload


def _sse_data(payload: Any) -> str:
    if payload == "[DONE]":
        return "data: [DONE]\n\n"
    return f"data: {json.dumps(payload, ensure_ascii=False, separators=(',', ':'))}\n\n"


def _content_chunks(text: str, *, size: int = 80) -> List[str]:
    if not text:
        return [""]
    return [text[index : index + size] for index in range(0, len(text), size)]


def _response_headers(
    *,
    task_id: str,
    status: str,
    cache_status: Optional[str] = None,
    extra: Optional[Mapping[str, str]] = None,
) -> Dict[str, str]:
    headers = {
        "X-ProAgent-Task-Id": task_id,
        "X-ProAgent-Task-Status": _public_task_status(status),
    }
    if cache_status:
        headers["X-Cache"] = cache_status
    if extra:
        headers.update(dict(extra))
    return headers


def _list_models() -> List[Dict[str, Any]]:
    created = 1700000000
    models = [
        {
            "id": DEFAULT_MODEL,
            "object": "model",
            "created": created,
            "owned_by": OWNED_BY,
        }
    ]
    seen = {DEFAULT_MODEL}
    try:
        agents = list(get_services().agents.list())
    except Exception:
        logger.exception("openai compat model list failed")
        agents = []
    for agent in agents:
        agent_id = str(getattr(agent, "id", "") or "").strip()
        if not agent_id or agent_id in seen:
            continue
        seen.add(agent_id)
        models.append(
            {
                "id": agent_id,
                "object": "model",
                "created": created,
                "owned_by": OWNED_BY,
            }
        )
    return models


async def _read_json_body(request: Request) -> Dict[str, Any]:
    try:
        payload = await request.json()
    except Exception:
        raise HTTPException(400, "Request body must be valid JSON") from None
    if not isinstance(payload, dict):
        raise HTTPException(400, "Request body must be a JSON object")
    return payload


async def _run_completion_task(
    tenant: dict,
    *,
    input_text: str,
    session_id: str,
    conversation_id: Optional[str],
    output_schema: Optional[dict],
    output_schema_name: Optional[str],
    bypass_cache: bool,
) -> Dict[str, Any]:
    _enforce_quota(tenant)
    result = await get_services().orchestrator.run_task(
        str(tenant["id"]),
        input_text,
        conversation_id=conversation_id,
        session_id=session_id or None,
        output_schema=output_schema,
        output_schema_name=output_schema_name,
        bypass_cache=bypass_cache,
    )
    return result if isinstance(result, dict) else {}


@router.get("/models")
async def list_models(request: Request) -> Any:
    disabled = _require_enabled()
    if disabled is not None:
        return disabled
    tenant = await _authenticate(request)
    _require_tenant_principal(tenant)
    enforce(tenant, Permission.TASK_READ)
    enforce_if_scoped(tenant, Permission.TASK_READ)
    return {"object": "list", "data": _list_models()}


@router.post("/chat/completions")
async def chat_completions(request: Request) -> Any:
    disabled = _require_enabled()
    if disabled is not None:
        return disabled
    tenant = await _authenticate(request)
    tenant_id = _require_tenant_principal(tenant)
    enforce(tenant, Permission.TASK_WRITE)
    enforce_if_scoped(tenant, Permission.TASK_WRITE)

    body = await _read_json_body(request)
    messages = _normalize_messages(body.get("messages"))
    _goal, input_text = _split_goal_and_context(messages)
    model = str(body.get("model") or DEFAULT_MODEL).strip() or DEFAULT_MODEL
    stream = bool(body.get("stream"))
    stream_options = body.get("stream_options") if isinstance(body.get("stream_options"), dict) else {}
    include_usage = bool(stream_options.get("include_usage"))
    caller_session_id = _caller_session_id(request, body)
    session_id = caller_session_id or f"sess_{uuid.uuid4().hex}"
    conversation_id = _conversation_id_for_session(tenant_id, session_id)
    bypass_cache = _wants_bypass_cache(request, body)
    output_schema, output_schema_name = _output_schema_from_body(body)

    idempotency_header = request.headers.get("Idempotency-Key")
    idempotency_key: Optional[str] = None
    if idempotency_header is not None:
        try:
            idempotency_key = validate_idempotency_key(idempotency_header)
        except IdempotencyKeyError as exc:
            raise HTTPException(400, str(exc)) from None
        request_hash = hash_request_payload(
            {
                "model": model,
                "messages": messages,
                "session_id": caller_session_id,
                "stream": stream,
                "bypass_cache": bypass_cache,
                "output_schema": output_schema,
                "output_schema_name": output_schema_name,
            }
        )
        try:
            claim = claim_idempotency_key(tenant_id, idempotency_key, request_hash)
        except IdempotencyConflict as exc:
            raise HTTPException(409, exc.detail) from None
        if claim.replayed:
            replayed = claim.response or {}
            headers = _response_headers(
                task_id=str(replayed.get("id") or "").replace("chatcmpl-", ""),
                status="completed",
                extra={
                    "Idempotency-Key": idempotency_key,
                    "X-Idempotency-Replayed": "true",
                },
            )
            if stream:
                return _streaming_from_completion(replayed, headers=headers, include_usage=include_usage)
            return JSONResponse(content=replayed, status_code=claim.http_status, headers=headers)

    try:
        result = await _run_completion_task(
            tenant,
            input_text=input_text,
            session_id=session_id,
            conversation_id=conversation_id,
            output_schema=output_schema,
            output_schema_name=output_schema_name,
            bypass_cache=bypass_cache,
        )
    except DlpBlockedError:
        if idempotency_key:
            release_idempotency_key(tenant_id, idempotency_key)
        raise
    except HTTPException:
        if idempotency_key:
            release_idempotency_key(tenant_id, idempotency_key)
        raise
    except Exception:
        if idempotency_key:
            release_idempotency_key(tenant_id, idempotency_key)
        logger.exception("openai compat chat completion failed tenant_id=%s", tenant_id)
        raise HTTPException(500, "Chat completion failed") from None

    try:
        content, task_id, status = _assistant_content_for_result(tenant_id, result)
    except DlpBlockedError:
        if idempotency_key:
            release_idempotency_key(tenant_id, idempotency_key)
        raise

    usage = _usage_for_task(tenant_id, task_id)
    created = int(time.time())
    payload = _completion_payload(
        task_id=task_id,
        model=model,
        content=content,
        usage=usage,
        created=created,
    )
    cache_status = _cache_header(result)
    extra_headers: Dict[str, str] = {}
    if idempotency_key:
        complete_idempotency_key(
            tenant_id,
            idempotency_key,
            task_id=task_id,
            response=payload,
            http_status=200,
        )
        extra_headers["Idempotency-Key"] = idempotency_key
        extra_headers["X-Idempotency-Replayed"] = "false"
    headers = _response_headers(
        task_id=task_id,
        status=status,
        cache_status=cache_status,
        extra=extra_headers,
    )
    if stream:
        return _streaming_from_completion(
            payload,
            headers=headers,
            include_usage=include_usage,
        )
    return JSONResponse(content=payload, status_code=200, headers=headers)


def _streaming_from_completion(
    payload: Mapping[str, Any],
    *,
    headers: Mapping[str, str],
    include_usage: bool,
) -> StreamingResponse:
    completion_id = str(payload.get("id") or f"chatcmpl-{new_id('chat')}")
    created = int(payload.get("created") or time.time())
    model = str(payload.get("model") or DEFAULT_MODEL)
    choices = payload.get("choices") if isinstance(payload.get("choices"), list) else []
    content = ""
    if choices and isinstance(choices[0], dict):
        message = choices[0].get("message") if isinstance(choices[0].get("message"), dict) else {}
        content = str(message.get("content") or "")
    usage = payload.get("usage") if isinstance(payload.get("usage"), dict) else {}

    async def _generate() -> AsyncIterator[str]:
        yield _sse_data(
            _chunk_payload(
                completion_id=completion_id,
                created=created,
                model=model,
                delta={"role": "assistant"},
            )
        )
        for piece in _content_chunks(content):
            yield _sse_data(
                _chunk_payload(
                    completion_id=completion_id,
                    created=created,
                    model=model,
                    delta={"content": piece},
                )
            )
        final_usage = usage if include_usage else None
        yield _sse_data(
            _chunk_payload(
                completion_id=completion_id,
                created=created,
                model=model,
                delta={},
                finish_reason="stop",
                usage=final_usage,
            )
        )
        yield _sse_data("[DONE]")

    stream_headers = {
        "Cache-Control": "no-cache",
        "X-Accel-Buffering": "no",
        **dict(headers),
    }
    return StreamingResponse(
        _generate(),
        media_type="text/event-stream",
        headers=stream_headers,
    )
