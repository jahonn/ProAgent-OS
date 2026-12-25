"""A2A discovery and JSON-RPC routes.

Discovery Agent Cards are public and unauthenticated. The JSON-RPC endpoint
requires tenant auth, RBAC, and scoped-key checks. When
``PROAGENT_A2A_ENABLED`` is false every A2A route returns HTTP 404.
"""

from __future__ import annotations

import asyncio
import json
import logging
from typing import Any, Dict, Optional

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse

from proagent_os.auth import enforce, require_tenant
from proagent_os.config import get_settings
from proagent_os.db import get_db
from proagent_os.harness.a2a import (
    A2A_FORBIDDEN,
    A2A_TASK_NOT_CANCELABLE,
    A2A_TASK_NOT_FOUND,
    CANCEL_METHODS,
    GET_METHODS,
    JSONRPC_INTERNAL_ERROR,
    JSONRPC_INVALID_PARAMS,
    JSONRPC_METHOD_NOT_FOUND,
    SEND_METHODS,
    STREAM_METHODS,
    SUPPORTED_METHODS,
    A2AError,
    annotate_a2a_span,
    artifact_update_event,
    build_agent_card,
    extract_goal_from_a2a_params,
    force_failed_a2a_task,
    is_terminal_a2a_state,
    jsonrpc_error,
    jsonrpc_result,
    owned_task_row,
    parse_jsonrpc_body,
    persist_failed_if_active,
    resolve_a2a_rpc_url,
    resolve_run_context,
    status_update_event,
    task_to_a2a_object,
    validate_jsonrpc_envelope,
)
from proagent_os.harness.audit import (
    EVENT_TASK_CANCEL_REQUESTED,
    EVENT_TASK_CANCELED,
    record_principal_audit_event,
    resolve_audit_actor,
)
from proagent_os.harness.background import BackgroundQueueFull, BackgroundRunnerClosed
from proagent_os.harness.cancellation import (
    ACTIVE_STATUSES,
    STATUS_AWAITING_HUMAN,
    STATUS_CANCELED,
    TERMINAL_STATUSES,
    cancel_awaiting_human_task,
    request_task_cancellation,
)
from proagent_os.harness.events import (
    EVENT_HITL_PAUSED,
    EVENT_TASK_CANCELED as EVENT_STREAM_CANCELED,
    EVENT_TASK_COMPLETED,
    EVENT_TASK_FAILED,
    EVENT_TASK_STARTED,
    EventEmitter,
    iter_sse_frames,
    sanitize_error_message,
)
from proagent_os.harness.quotas import TenantQuotaExceeded, check_tenant_quota
from proagent_os.harness.session_grants import normalize_session_id
from proagent_os.rbac import Permission
from proagent_os.services import get_services

logger = logging.getLogger("proagent.a2a.api")

discovery_router = APIRouter()
rpc_router = APIRouter()

EVENT_A2A_RPC = "a2a.rpc"


def _a2a_enabled() -> bool:
    return bool(get_settings().a2a_enabled)


def _require_a2a_enabled() -> None:
    if not _a2a_enabled():
        raise HTTPException(status_code=404, detail="Not Found")


def _agent_card_payload(request: Request) -> Dict[str, Any]:
    settings = get_settings()
    url = resolve_a2a_rpc_url(
        public_url=settings.a2a_public_url,
        request_base_url=str(request.base_url),
    )
    skills = []
    try:
        skills = list(get_services().skills.list())
    except Exception:
        logger.exception("a2a agent card skill list failed")
    return build_agent_card(url=url, skills=skills)


@discovery_router.get("/.well-known/agent.json")
def well_known_agent_json(request: Request) -> Dict[str, Any]:
    _require_a2a_enabled()
    return _agent_card_payload(request)


@discovery_router.get("/.well-known/agent-card.json")
def well_known_agent_card_json(request: Request) -> Dict[str, Any]:
    _require_a2a_enabled()
    return _agent_card_payload(request)


def _rpc_http_error(exc: A2AError, request_id: Any = None) -> JSONResponse:
    rid = exc.request_id if exc.request_id is not None else request_id
    return JSONResponse(content=jsonrpc_error(rid, exc.code, exc.message, data=exc.data))


def _require_tenant_writer(tenant: dict) -> None:
    if tenant.get("is_admin"):
        raise A2AError(A2A_FORBIDDEN, "Forbidden")
    try:
        enforce(tenant, Permission.TASK_WRITE)
    except HTTPException as exc:
        raise A2AError(A2A_FORBIDDEN, "Forbidden", data={"detail": exc.detail}) from None


def _require_permission(tenant: dict, permission: Permission) -> None:
    if tenant.get("is_admin") and permission != Permission.TASK_READ:
        raise A2AError(A2A_FORBIDDEN, "Forbidden")
    try:
        enforce(tenant, permission)
    except HTTPException as exc:
        raise A2AError(A2A_FORBIDDEN, "Forbidden", data={"detail": exc.detail}) from None


def _enforce_quota(tenant: dict) -> None:
    tenant_id = str(tenant.get("id") or "")
    try:
        check_tenant_quota(tenant_id)
    except TenantQuotaExceeded as exc:
        raise HTTPException(
            status_code=429,
            detail=exc.as_detail(),
            headers={"Retry-After": str(exc.retry_after_s)},
        ) from None


def _session_id(raw: Optional[str]) -> Optional[str]:
    if not raw:
        return None
    normalized = normalize_session_id(raw)
    return normalized or None


def _record_a2a_audit(tenant: dict, method: str, *, task_id: str = "") -> None:
    try:
        record_principal_audit_event(
            tenant,
            EVENT_A2A_RPC,
            tenant_id=str(tenant.get("id") or ""),
            task_id=task_id,
            details={"method": method},
        )
    except Exception:
        logger.debug("a2a audit skipped method=%s", method, exc_info=True)


def _task_id_param(params: Dict[str, Any]) -> str:
    task_id = str(params.get("id") or "").strip()
    if not task_id:
        raise A2AError(JSONRPC_INVALID_PARAMS, "Invalid params: id is required")
    return task_id


async def _run_blocking_task(
    tenant: dict,
    extracted: Dict[str, Any],
) -> Dict[str, Any]:
    _enforce_quota(tenant)
    extracted = resolve_run_context(str(tenant["id"]), extracted)
    result = await get_services().orchestrator.run_task(
        str(tenant["id"]),
        extracted["goal"],
        conversation_id=extracted.get("conversation_id"),
        session_id=_session_id(extracted.get("session_id")),
    )
    task_id = str((result or {}).get("task_id") or "")
    row = owned_task_row(task_id, str(tenant["id"]))
    return task_to_a2a_object(row)


async def _run_nonblocking_task(
    tenant: dict,
    extracted: Dict[str, Any],
) -> Dict[str, Any]:
    _enforce_quota(tenant)
    extracted = resolve_run_context(str(tenant["id"]), extracted)
    try:
        accepted = await get_services().background.submit(
            str(tenant["id"]),
            extracted["goal"],
            conversation_id=extracted.get("conversation_id"),
            session_id=_session_id(extracted.get("session_id")),
        )
    except BackgroundQueueFull as exc:
        raise HTTPException(429, exc.detail) from None
    except BackgroundRunnerClosed as exc:
        raise HTTPException(503, exc.detail) from None
    task_id = str(accepted.get("task_id") or accepted.get("id") or "")
    row = owned_task_row(task_id, str(tenant["id"]))
    return task_to_a2a_object(row)


def _cancel_owned_task(tenant: dict, task_id: str) -> Dict[str, Any]:
    tenant_id = str(tenant["id"])
    row = owned_task_row(task_id, tenant_id)
    status = str(row.get("status") or "")
    actor = resolve_audit_actor(tenant)

    if status == STATUS_CANCELED:
        return task_to_a2a_object(row)
    if status in TERMINAL_STATUSES:
        raise A2AError(A2A_TASK_NOT_CANCELABLE, "Task cannot be canceled")

    if status == STATUS_AWAITING_HUMAN:
        updated = cancel_awaiting_human_task(
            tenant_id,
            task_id,
            reason="a2a tasks/cancel",
            requested_by=actor,
        )
        if updated is not None:
            record_principal_audit_event(
                tenant,
                EVENT_TASK_CANCELED,
                tenant_id=tenant_id,
                task_id=task_id,
                details={"reason": "a2a tasks/cancel", "immediate": True},
            )
            refreshed = owned_task_row(task_id, tenant_id)
            return task_to_a2a_object(refreshed)

    if status not in ACTIVE_STATUSES and status != STATUS_AWAITING_HUMAN:
        pass

    record = request_task_cancellation(
        tenant_id,
        task_id,
        reason="a2a tasks/cancel",
        requested_by=actor,
    )
    latest = owned_task_row(task_id, tenant_id)
    latest_status = str(latest.get("status") or "")
    if latest_status == STATUS_CANCELED:
        return task_to_a2a_object(latest)
    if latest_status in TERMINAL_STATUSES:
        raise A2AError(A2A_TASK_NOT_CANCELABLE, "Task cannot be canceled")
    if latest_status == STATUS_AWAITING_HUMAN:
        updated = cancel_awaiting_human_task(
            tenant_id,
            task_id,
            reason="a2a tasks/cancel",
            requested_by=actor,
        )
        if updated is not None:
            record_principal_audit_event(
                tenant,
                EVENT_TASK_CANCELED,
                tenant_id=tenant_id,
                task_id=task_id,
                details={"reason": "a2a tasks/cancel", "immediate": True},
            )
            return task_to_a2a_object(owned_task_row(task_id, tenant_id))
    if record.get("created"):
        record_principal_audit_event(
            tenant,
            EVENT_TASK_CANCEL_REQUESTED,
            tenant_id=tenant_id,
            task_id=task_id,
            details={"reason": "a2a tasks/cancel", "status": latest_status},
        )
    return task_to_a2a_object(latest)


def _sse_rpc(request_id: Any, result: Any) -> str:
    payload = json.dumps(
        jsonrpc_result(request_id, result),
        ensure_ascii=False,
        separators=(",", ":"),
        default=str,
    )
    return f"data: {payload}\n\n"


async def _stream_task(
    request: Request,
    tenant: dict,
    extracted: Dict[str, Any],
    request_id: Any,
) -> StreamingResponse:
    _enforce_quota(tenant)
    extracted = resolve_run_context(str(tenant["id"]), extracted)
    settings = get_settings()
    emitter = EventEmitter(maxsize=settings.sse_queue_maxsize)
    heartbeat_s = float(settings.sse_heartbeat_s)
    tenant_id = str(tenant["id"])
    goal = extracted["goal"]
    session_id = _session_id(extracted.get("session_id"))
    conversation_id = extracted.get("conversation_id")

    async def _run() -> None:
        try:
            await get_services().orchestrator.run_task(
                tenant_id,
                goal,
                conversation_id=conversation_id,
                session_id=session_id,
                event_sink=emitter,
            )
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.info(
                "a2a_stream_failed tenant_id=%s error=%s",
                tenant_id,
                sanitize_error_message(exc),
            )
            if not emitter.terminal:
                await emitter.emit(
                    EVENT_TASK_FAILED,
                    {
                        "task_id": emitter.task_id,
                        "error": sanitize_error_message(exc),
                    },
                    task_id=emitter.task_id or None,
                )
        finally:
            if not emitter.terminal:
                await emitter.emit(
                    EVENT_TASK_FAILED,
                    {
                        "task_id": emitter.task_id,
                        "error": "stream ended without a terminal event",
                    },
                    task_id=emitter.task_id or None,
                )
            await emitter.close()

    async def _generate():
        runner = asyncio.create_task(_run())
        emitted_working = False
        emitted_artifact = False
        emitted_final = False
        try:
            async for frame in iter_sse_frames(emitter, heartbeat_s=heartbeat_s):
                if await request.is_disconnected():
                    break
                if frame.startswith(":"):
                    yield frame
                    continue
                event_name = ""
                event_data: Dict[str, Any] = {}
                data_lines = []
                for line in frame.splitlines():
                    if line.startswith("event:"):
                        event_name = line.split(":", 1)[1].strip()
                    elif line.startswith("data:"):
                        data_lines.append(line.split(":", 1)[1].strip())
                if data_lines:
                    try:
                        parsed = json.loads("\n".join(data_lines))
                        if isinstance(parsed, dict):
                            event_data = parsed
                    except json.JSONDecodeError:
                        event_data = {}
                task_id = str(emitter.task_id or event_data.get("task_id") or "")
                if not task_id:
                    continue
                if event_name == EVENT_TASK_FAILED:
                    persist_failed_if_active(
                        tenant_id,
                        task_id,
                        str(event_data.get("error") or "Task failed"),
                    )
                try:
                    task = task_to_a2a_object(owned_task_row(task_id, tenant_id))
                except A2AError:
                    continue
                if event_name == EVENT_TASK_FAILED:
                    task = force_failed_a2a_task(
                        task,
                        str(event_data.get("error") or "Task failed"),
                    )
                if not emitted_working:
                    working = dict(task)
                    status = dict(working.get("status") or {})
                    if status.get("state") not in {"completed", "failed", "canceled", "input-required"}:
                        status["state"] = "working"
                        working["status"] = status
                    yield _sse_rpc(request_id, status_update_event(working, final=False))
                    emitted_working = True
                if event_name == EVENT_TASK_STARTED:
                    continue
                if event_name == EVENT_TASK_COMPLETED:
                    artifacts = task.get("artifacts") or []
                    if artifacts and not emitted_artifact:
                        yield _sse_rpc(
                            request_id,
                            artifact_update_event(task, artifacts[0]),
                        )
                        emitted_artifact = True
                    yield _sse_rpc(request_id, status_update_event(task, final=True))
                    emitted_final = True
                    continue
                if event_name in {EVENT_HITL_PAUSED, EVENT_TASK_FAILED, EVENT_STREAM_CANCELED}:
                    yield _sse_rpc(request_id, status_update_event(task, final=True))
                    emitted_final = True
                    continue
            task_id = str(emitter.task_id or "")
            if task_id and not emitted_final:
                try:
                    task = task_to_a2a_object(owned_task_row(task_id, tenant_id))
                    state = str((task.get("status") or {}).get("state") or "")
                    if is_terminal_a2a_state(state):
                        artifacts = task.get("artifacts") or []
                        if state == "completed" and artifacts and not emitted_artifact:
                            yield _sse_rpc(
                                request_id,
                                artifact_update_event(task, artifacts[0]),
                            )
                        yield _sse_rpc(request_id, status_update_event(task, final=True))
                except A2AError:
                    pass
        except asyncio.CancelledError:
            raise
        finally:
            if not runner.done():
                if emitter.terminal:
                    try:
                        await runner
                    except (asyncio.CancelledError, Exception):
                        pass
                else:
                    runner.cancel()
                    try:
                        await runner
                    except (asyncio.CancelledError, Exception):
                        pass
            if not emitter.closed:
                await emitter.close()

    return StreamingResponse(
        _generate(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


@rpc_router.post("")
async def a2a_jsonrpc(request: Request) -> Any:
    """Authenticated A2A JSON-RPC 2.0 endpoint."""
    _require_a2a_enabled()
    tenant = await require_tenant(
        authorization=request.headers.get("authorization"),
        x_api_key=request.headers.get("x-api-key"),
    )
    raw = await request.body()
    request_id: Any = None
    try:
        payload = parse_jsonrpc_body(raw)
        request_id, method, params = validate_jsonrpc_envelope(payload)
        annotate_a2a_span(method)
        if method not in SUPPORTED_METHODS:
            raise A2AError(
                JSONRPC_METHOD_NOT_FOUND,
                "Method not found",
                request_id=request_id,
            )

        if method in SEND_METHODS or method in STREAM_METHODS:
            _require_tenant_writer(tenant)
            extracted = extract_goal_from_a2a_params(params)
            _record_a2a_audit(tenant, method)
            if method in STREAM_METHODS:
                return await _stream_task(request, tenant, extracted, request_id)
            if extracted.get("blocking", True):
                task = await _run_blocking_task(tenant, extracted)
            else:
                task = await _run_nonblocking_task(tenant, extracted)
            _record_a2a_audit(tenant, method, task_id=str(task.get("id") or ""))
            return jsonrpc_result(request_id, task)

        if method in GET_METHODS:
            _require_permission(tenant, Permission.TASK_READ)
            if tenant.get("is_admin"):
                # Admin may read any task by id, matching GET /api/v1/tasks/{id}.
                task_id = _task_id_param(params)
                row = get_db().fetchone("SELECT * FROM tasks WHERE id=?", (task_id,))
                if not row:
                    raise A2AError(A2A_TASK_NOT_FOUND, "Task not found")
                from proagent_os.harness.a2a import load_task_row

                loaded = load_task_row(task_id)
                if loaded is None:
                    raise A2AError(A2A_TASK_NOT_FOUND, "Task not found")
                _record_a2a_audit(tenant, method, task_id=task_id)
                return jsonrpc_result(request_id, task_to_a2a_object(loaded))
            task_id = _task_id_param(params)
            row = owned_task_row(task_id, str(tenant["id"]))
            _record_a2a_audit(tenant, method, task_id=task_id)
            return jsonrpc_result(request_id, task_to_a2a_object(row))

        if method in CANCEL_METHODS:
            _require_tenant_writer(tenant)
            task_id = _task_id_param(params)
            task = _cancel_owned_task(tenant, task_id)
            _record_a2a_audit(tenant, method, task_id=task_id)
            return jsonrpc_result(request_id, task)

        raise A2AError(JSONRPC_METHOD_NOT_FOUND, "Method not found", request_id=request_id)
    except A2AError as exc:
        if exc.request_id is None:
            exc.request_id = request_id
        return _rpc_http_error(exc, request_id)
    except HTTPException:
        raise
    except Exception:
        logger.exception("a2a jsonrpc internal error")
        return JSONResponse(
            content=jsonrpc_error(request_id, JSONRPC_INTERNAL_ERROR, "Internal error")
        )
