from __future__ import annotations

import asyncio
import logging

from typing import Any, Optional

from fastapi import APIRouter, Header, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse

from proagent_os.auth import TenantDep, enforce
from proagent_os.config import get_settings
from proagent_os.db import get_db, loads
from proagent_os.harness.events import (
    EVENT_TASK_FAILED,
    EventEmitter,
    iter_sse_frames,
    sanitize_error_message,
)
from proagent_os.harness.audit import (
    EVENT_QUOTA_EXCEEDED,
    EVENT_TASK_CANCEL_REQUESTED,
    EVENT_TASK_CANCELED,
    EVENT_TASK_PAUSED,
    EVENT_TASK_REJECTED,
    EVENT_TASK_RESUMED,
    clamp_audit_limit,
    list_task_audit_events,
    record_principal_audit_event,
    resolve_audit_actor,
)
from proagent_os.harness.background import (
    BackgroundQueueFull,
    BackgroundRunnerClosed,
)
from proagent_os.harness.cancellation import (
    ACTIVE_STATUSES,
    MAX_CANCEL_REASON_CHARS,
    STATUS_AWAITING_HUMAN,
    STATUS_CANCELED,
    TERMINAL_STATUSES,
    cancel_awaiting_human_task,
    public_cancel_fields,
    request_task_cancellation,
)
from proagent_os.harness.idempotency import (
    IdempotencyConflict,
    IdempotencyKeyError,
    claim_idempotency_key,
    complete_idempotency_key,
    hash_create_request,
    public_idempotent_payload,
    release_idempotency_key,
    validate_idempotency_key,
)
from proagent_os.harness.quotas import TenantQuotaExceeded, check_tenant_quota
from proagent_os.harness.hitl import (
    APPROVAL_SCOPE_SESSION,
    HitlExecuteBlocked,
    HitlLeaseConflict,
    HitlLeaseLost,
    TaskHitlService,
    hitl_lease_is_active,
    public_approved_tools,
    public_execute_receipts,
    public_hitl_action_preview,
)
from proagent_os.harness.session_grants import (
    normalize_session_id,
    session_grants_enabled,
)
from proagent_os.harness.replay import TaskNotFound, build_replay_bundle
from proagent_os.harness.structured_output import (
    OutputSchemaError,
    normalize_schema_name,
    public_structured_output,
    validate_output_schema,
)
from proagent_os.models.schemas import (
    TaskCancel,
    TaskCreate,
    TaskHitlNote,
    TaskListItem,
    TaskPause,
    TaskRead,
)
from proagent_os.rbac import Permission
from proagent_os.services import get_services

router = APIRouter()
logger = logging.getLogger("proagent.tasks")


def _decode_task_row(row: dict) -> dict:
    row = dict(row)
    row["plan"] = loads(row.pop("plan_json", "[]"), [])
    row["trace"] = loads(row.pop("trace_json", "[]"), [])
    row["pending_action"] = loads(row.pop("pending_action_json", "{}"), {})
    row["hitl_checkpoint"] = loads(row.pop("hitl_checkpoint_json", "{}"), {})
    schema_raw = row.pop("output_schema_json", "") or ""
    row["output_schema"] = loads(schema_raw, None) if schema_raw else None
    name = row.get("output_schema_name") or ""
    row["output_schema_name"] = name or None
    structured_raw = row.pop("structured_output_json", "") or ""
    parsed = loads(structured_raw, None) if structured_raw else None
    row["structured_output"] = public_structured_output(parsed)
    parent_id = row.get("parent_task_id")
    row["parent_task_id"] = str(parent_id) if parent_id else None
    root_id = row.get("root_task_id")
    row["root_task_id"] = str(root_id) if root_id else None
    try:
        row["delegation_depth"] = int(row.get("delegation_depth") or 0)
    except (TypeError, ValueError):
        row["delegation_depth"] = 0
    valid_raw = row.get("structured_output_valid")
    if valid_raw is None or valid_raw == "":
        row["structured_output_valid"] = None
    else:
        row["structured_output_valid"] = bool(int(valid_raw))
    error = row.get("structured_output_error") or ""
    row["structured_output_error"] = error or None
    return row


def _get_owned_task(task_id: str, tenant: dict) -> dict:
    row = get_db().fetchone("SELECT * FROM tasks WHERE id=?", (task_id,))
    if not row:
        raise HTTPException(404, "task not found")
    if not tenant.get("is_admin") and row["tenant_id"] != tenant["id"]:
        raise HTTPException(404, "task not found")
    return row


def _with_execute_receipts(rows: list[dict]) -> list[dict]:
    """Attach safe execute-receipt summaries. One indexed read for the page.

    Scope is the task's own ``tenant_id`` (already enforced by the caller).
    This does not claim a receipt or invoke a tool.
    """
    keys = [(str(row["tenant_id"]), str(row["id"])) for row in rows]
    grouped = TaskHitlService().list_execute_receipts_many(keys)
    enriched: list[dict] = []
    for row in rows:
        item = dict(row)
        item["hitl_execute_receipts"] = public_execute_receipts(
            grouped.get(item["id"], [])
        )
        item["hitl_lease_active"] = hitl_lease_is_active(str(item["id"]))
        checkpoint = item.get("hitl_checkpoint")
        if not isinstance(checkpoint, dict):
            checkpoint = loads(item.get("hitl_checkpoint_json") or "{}", {})
        item["hitl_approved_tools"] = public_approved_tools(checkpoint)
        pending = item.get("pending_action")
        if not isinstance(pending, dict):
            pending = loads(item.get("pending_action_json") or "{}", {})
        item["hitl_action_preview"] = public_hitl_action_preview(
            pending,
            status=str(item.get("status") or ""),
        )
        parent_id = item.get("parent_task_id")
        item["parent_task_id"] = str(parent_id) if parent_id else None
        root_id = item.get("root_task_id")
        item["root_task_id"] = str(root_id) if root_id else None
        try:
            item["delegation_depth"] = int(item.get("delegation_depth") or 0)
        except (TypeError, ValueError):
            item["delegation_depth"] = 0
        item.pop("hitl_checkpoint_json", None)
        item.pop("pending_action_json", None)
        enriched.append(item)
    return enriched


def _audit_task_decide(
    action: str,
    tenant: dict,
    task_id: str,
    *,
    approval_scope: str | None = None,
) -> None:
    """Record who decided a HITL pause. Does not log the API key secret."""
    logger.info(
        "task_decide action=%s task_id=%s tenant_id=%s actor=%s role=%s "
        "auth_method=%s approval_scope=%s",
        action,
        task_id,
        tenant.get("id") or "",
        resolve_audit_actor(tenant),
        tenant.get("role") or "",
        tenant.get("auth_method") or "",
        approval_scope or "",
    )


def _require_task_writer(tenant: dict) -> None:
    if tenant.get("is_admin"):
        raise HTTPException(400, "Use a tenant API key to run tasks")
    enforce(tenant, Permission.TASK_WRITE)


def _normalized_create_session_id(body: TaskCreate) -> str:
    session_id = normalize_session_id(body.session_id) if body.session_id else ""
    if body.session_id and not session_id:
        raise HTTPException(422, "session_id is invalid")
    return session_id


def _normalized_output_schema(body: TaskCreate) -> tuple[dict | None, str | None]:
    if body.output_schema is None:
        if body.output_schema_name:
            raise HTTPException(422, "output_schema_name requires output_schema")
        return None, None
    try:
        schema = validate_output_schema(body.output_schema)
        name = normalize_schema_name(body.output_schema_name)
    except OutputSchemaError as exc:
        raise HTTPException(422, str(exc)) from None
    return schema, name


def _idempotency_headers(key: str, *, replayed: bool) -> dict[str, str]:
    return {
        "Idempotency-Key": key,
        "X-Idempotency-Replayed": "true" if replayed else "false",
    }


def _enforce_tenant_quota(tenant: dict) -> None:
    """Reject a new task when a configured daily/monthly quota is reached."""
    tenant_id = str(tenant.get("id") or "")
    try:
        check_tenant_quota(tenant_id)
    except TenantQuotaExceeded as exc:
        try:
            record_principal_audit_event(
                tenant,
                EVENT_QUOTA_EXCEEDED,
                tenant_id=tenant_id,
                details={
                    "window": exc.window,
                    "metric": exc.metric,
                    "limit": exc.limit,
                    "used": exc.used,
                },
            )
        except Exception:
            logger.exception(
                "audit quota.exceeded failed tenant_id=%s window=%s metric=%s",
                tenant_id,
                exc.window,
                exc.metric,
            )
        raise HTTPException(
            status_code=429,
            detail=exc.as_detail(),
            headers={"Retry-After": str(exc.retry_after_s)},
        ) from None


async def _submit_background_task(
    svc: Any,
    tenant_id: str,
    body: TaskCreate,
    *,
    session_id: Optional[str],
    output_schema: Optional[dict],
    output_schema_name: Optional[str],
    bypass_cache: bool = False,
) -> dict:
    try:
        return await svc.background.submit(
            tenant_id,
            body.input,
            conversation_id=body.conversation_id,
            session_id=session_id,
            output_schema=output_schema,
            output_schema_name=output_schema_name,
            bypass_cache=bypass_cache,
        )
    except BackgroundQueueFull as exc:
        raise HTTPException(429, exc.detail) from None
    except BackgroundRunnerClosed as exc:
        raise HTTPException(503, exc.detail) from None


def _wants_bypass_cache(body: TaskCreate, request: Request) -> bool:
    if bool(getattr(body, "bypass_cache", False)):
        return True
    header = str(request.headers.get("X-Bypass-Cache") or "").strip().lower()
    return header in {"1", "true", "yes", "on"}


def _task_response_with_cache_header(result: Any) -> Any:
    if not isinstance(result, dict):
        return result
    try:
        from proagent_os.harness.cache import cache_header_for_result

        status = cache_header_for_result(result)
    except Exception:
        status = None
    if not status:
        return result
    return JSONResponse(content=result, status_code=200, headers={"X-Cache": status})


@router.post("")
async def create_task(
    body: TaskCreate,
    tenant: TenantDep,
    request: Request,
    idempotency_key: Optional[str] = Header(default=None, alias="Idempotency-Key"),
) -> Any:
    _require_task_writer(tenant)
    svc = get_services()
    session_id = _normalized_create_session_id(body)
    output_schema, output_schema_name = _normalized_output_schema(body)
    stored_session_id = session_id or None
    bypass_cache = _wants_bypass_cache(body, request)
    # Header omitted: historical path, zero extra idempotency DB I/O.
    if idempotency_key is None:
        _enforce_tenant_quota(tenant)
        if body.background:
            accepted = await _submit_background_task(
                svc,
                str(tenant["id"]),
                body,
                session_id=stored_session_id,
                output_schema=output_schema,
                output_schema_name=output_schema_name,
                bypass_cache=bypass_cache,
            )
            return JSONResponse(content=accepted, status_code=202)
        result = await svc.orchestrator.run_task(
            tenant["id"],
            body.input,
            conversation_id=body.conversation_id,
            session_id=stored_session_id,
            output_schema=output_schema,
            output_schema_name=output_schema_name,
            bypass_cache=bypass_cache,
        )
        return _task_response_with_cache_header(result)

    try:
        key = validate_idempotency_key(idempotency_key)
    except IdempotencyKeyError as exc:
        raise HTTPException(422, str(exc)) from None

    tenant_id = str(tenant["id"])
    request_hash = hash_create_request(
        input_text=body.input,
        conversation_id=body.conversation_id,
        session_id=stored_session_id,
        output_schema=output_schema,
        output_schema_name=output_schema_name,
        background=bool(body.background),
    )
    try:
        claim = claim_idempotency_key(tenant_id, key, request_hash)
    except IdempotencyConflict as exc:
        raise HTTPException(409, exc.detail) from None

    if claim.replayed:
        return JSONResponse(
            content=claim.response or {},
            status_code=claim.http_status,
            headers=_idempotency_headers(key, replayed=True),
        )

    try:
        _enforce_tenant_quota(tenant)
    except HTTPException:
        release_idempotency_key(tenant_id, key)
        raise

    if body.background:
        try:
            accepted = await _submit_background_task(
                svc,
                tenant_id,
                body,
                session_id=stored_session_id,
                output_schema=output_schema,
                output_schema_name=output_schema_name,
                bypass_cache=bypass_cache,
            )
        except Exception:
            release_idempotency_key(tenant_id, key)
            raise
        public = public_idempotent_payload(accepted)
        complete_idempotency_key(
            tenant_id,
            key,
            task_id=str(public.get("task_id") or accepted.get("task_id") or ""),
            response=public,
            http_status=202,
        )
        return JSONResponse(
            content=public,
            status_code=202,
            headers=_idempotency_headers(key, replayed=False),
        )

    try:
        result = await svc.orchestrator.run_task(
            tenant_id,
            body.input,
            conversation_id=body.conversation_id,
            session_id=stored_session_id,
            output_schema=output_schema,
            output_schema_name=output_schema_name,
            bypass_cache=bypass_cache,
        )
    except Exception:
        release_idempotency_key(tenant_id, key)
        raise

    public = public_idempotent_payload(result)
    complete_idempotency_key(
        tenant_id,
        key,
        task_id=str(public.get("task_id") or result.get("task_id") or ""),
        response=public,
        http_status=200,
    )
    headers = _idempotency_headers(key, replayed=False)
    try:
        from proagent_os.harness.cache import cache_header_for_result

        cache_status = cache_header_for_result(result if isinstance(result, dict) else {})
        if cache_status:
            headers = dict(headers)
            headers["X-Cache"] = cache_status
    except Exception:
        pass
    return JSONResponse(
        content=public,
        status_code=200,
        headers=headers,
    )


@router.post("/stream")
async def stream_task(body: TaskCreate, tenant: TenantDep, request: Request) -> StreamingResponse:
    """Run a task and stream typed lifecycle events as ``text/event-stream``.

    Auth, RBAC, rate limiting, request schema, and ``session_id`` match
    ``POST /api/v1/tasks``. Optional ``output_schema`` is validated the same
    way. The stream always ends with ``task.completed``, ``hitl.paused``,
    ``task.canceled``, or ``task.failed``. Payloads are secret-redacted.
    """
    _require_task_writer(tenant)
    if body.background:
        raise HTTPException(422, "background=true is not supported on /tasks/stream")
    _enforce_tenant_quota(tenant)
    session_id = _normalized_create_session_id(body)
    output_schema, output_schema_name = _normalized_output_schema(body)
    settings = get_settings()
    emitter = EventEmitter(maxsize=settings.sse_queue_maxsize)
    heartbeat_s = float(settings.sse_heartbeat_s)
    tenant_id = str(tenant["id"])
    conversation_id = body.conversation_id
    input_text = body.input
    stored_session_id = session_id or None
    bypass_cache = _wants_bypass_cache(body, request)

    async def _run() -> None:
        try:
            await get_services().orchestrator.run_task(
                tenant_id,
                input_text,
                conversation_id=conversation_id,
                session_id=stored_session_id,
                event_sink=emitter,
                output_schema=output_schema,
                output_schema_name=output_schema_name,
                bypass_cache=bypass_cache,
            )
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.info(
                "task_stream_failed tenant_id=%s error=%s",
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
        try:
            async for frame in iter_sse_frames(emitter, heartbeat_s=heartbeat_s):
                if await request.is_disconnected():
                    break
                yield frame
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


@router.get("", response_model=list[TaskListItem])
def list_tasks(
    tenant: TenantDep,
    limit: int = 50,
    parent_task_id: Optional[str] = None,
    top_level_only: bool = False,
) -> list:
    """List tasks for this tenant. Admin sees every tenant.

    Each item includes ``hitl_execute_receipts``: tool name, fingerprint
    prefix, args hash, status, timestamps, and a capped observation and
    error. Raw arguments are omitted. ``hitl_lease_active`` is true while a
    worker holds an unexpired HITL run lease. ``hitl_approved_tools`` is the
    sorted list of tool names granted for this run (empty by default).
    ``hitl_action_preview`` is the redacted gated-tool dry-run, or ``null``
    when the task is not awaiting a gated tool. Same read access as this
    list. Requires ``task.read``.

    Optional ``parent_task_id`` returns only direct children of that task.
    Optional ``top_level_only=true`` returns tasks with no parent.
    """
    enforce(tenant, Permission.TASK_READ)
    tid = tenant["id"]
    clauses: list[str] = []
    params: list[Any] = []
    if not tenant.get("is_admin"):
        clauses.append("tenant_id=?")
        params.append(tid)
    parent_filter = str(parent_task_id or "").strip()
    if parent_filter:
        clauses.append("parent_task_id=?")
        params.append(parent_filter)
    elif top_level_only:
        clauses.append("(parent_task_id IS NULL OR parent_task_id='')")
    where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    params.append(limit)
    rows = get_db().fetchall(
        "SELECT id, tenant_id, status, input, pause_reason, hitl_decision, "
        "created_at, updated_at, hitl_checkpoint_json, pending_action_json, "
        "parent_task_id, root_task_id, delegation_depth FROM tasks "
        f"{where} ORDER BY created_at DESC LIMIT ?",
        tuple(params),
    )
    return _with_execute_receipts(rows)


@router.get("/{task_id}/children")
def list_task_children(task_id: str, tenant: TenantDep) -> dict:
    """List direct child tasks spawned by ``delegate_subagent``.

    Tenant-scoped. Requires ``task.read``. A missing parent, or a parent
    that belongs to another tenant, returns 404. Works with scoped API keys
    that include ``task.read``.
    """
    enforce(tenant, Permission.TASK_READ)
    row = _get_owned_task(task_id, tenant)
    children = get_db().fetchall(
        """
        SELECT id, tenant_id, status, input, parent_task_id, root_task_id,
               delegation_depth, created_at, updated_at, result
        FROM tasks
        WHERE tenant_id=? AND parent_task_id=?
        ORDER BY created_at ASC
        """,
        (str(row["tenant_id"]), str(row["id"])),
    )
    items = []
    for child in children:
        items.append(
            {
                "id": str(child["id"]),
                "tenant_id": str(child["tenant_id"]),
                "status": str(child.get("status") or ""),
                "input": str(child.get("input") or ""),
                "parent_task_id": str(child.get("parent_task_id") or "") or None,
                "root_task_id": str(child.get("root_task_id") or "") or None,
                "delegation_depth": int(child.get("delegation_depth") or 0),
                "created_at": str(child.get("created_at") or ""),
                "updated_at": str(child.get("updated_at") or ""),
                "result": str(child.get("result") or ""),
            }
        )
    return {
        "task_id": str(row["id"]),
        "tenant_id": str(row["tenant_id"]),
        "children": items,
    }


@router.get("/{task_id}", response_model=TaskRead)
def get_task(task_id: str, tenant: TenantDep) -> dict:
    """Return one task, including ``hitl_execute_receipts``.

    Same tenant scope as before: the owning tenant (operator or readonly)
    or the admin key. Another tenant receives 404. The receipt array is a
    summary (fingerprint prefix, tool name, status, timestamps, capped
    observation and error). It does not include raw arguments or secrets.
    ``hitl_lease_active`` is true while a worker holds an unexpired HITL run
    lease. ``hitl_approved_tools`` lists tool names granted for this run.
    ``hitl_action_preview`` is the redacted gated-tool dry-run, or ``null``.
    Requires ``task.read``.
    """
    enforce(tenant, Permission.TASK_READ)
    row = _get_owned_task(task_id, tenant)
    return _with_execute_receipts([_decode_task_row(row)])[0]


@router.get("/{task_id}/audit")
def get_task_audit(task_id: str, tenant: TenantDep, limit: int = 100) -> dict:
    """Return durable HITL audit events for one task, oldest first.

    Same tenant scope as ``GET /api/v1/tasks/{task_id}``: the owning tenant
    (including ``tenant_readonly``) or the admin key. A missing task and a
    non-admin cross-tenant read both return 404. Requires ``task.read``.
    Details are stored redacted; this read does not invoke tools or change
    task status.
    """
    enforce(tenant, Permission.TASK_READ)
    row = _get_owned_task(task_id, tenant)
    try:
        events = list_task_audit_events(
            str(row["tenant_id"]),
            str(row["id"]),
            is_admin=bool(tenant.get("is_admin")),
            limit=clamp_audit_limit(limit),
        )
    except TaskNotFound:
        raise HTTPException(404, "task not found") from None
    return {
        "task_id": str(row["id"]),
        "tenant_id": str(row["tenant_id"]),
        "events": events,
    }


@router.get("/{task_id}/replay")
def get_task_replay(task_id: str, tenant: TenantDep) -> dict:
    """Return a redacted, versioned replay bundle for one task.

    Same tenant scope as ``GET /api/v1/tasks/{task_id}``: the owning tenant
    (including ``tenant_readonly``) or the admin key. A missing task and a
    non-admin cross-tenant read both return 404. ``redact=True`` is always
    enforced so secrets never leave this route. Requires ``task.read``.
    This read does not invoke tools or change task status.
    """
    enforce(tenant, Permission.TASK_READ)
    row = _get_owned_task(task_id, tenant)
    tenant_id = None if tenant.get("is_admin") else str(tenant["id"])
    try:
        return build_replay_bundle(str(row["id"]), tenant_id=tenant_id, redact=True)
    except TaskNotFound:
        raise HTTPException(404, "task not found") from None


@router.post("/{task_id}/pause")
def pause_task(task_id: str, body: TaskPause, tenant: TenantDep) -> dict:
    """Explicit pause: running → awaiting_human. Reuses recommendation.decide RBAC."""
    if tenant.get("is_admin"):
        raise HTTPException(400, "Use a tenant API key")
    enforce(tenant, Permission.RECOMMENDATION_DECIDE)
    row = _get_owned_task(task_id, tenant)
    if row["tenant_id"] != tenant["id"]:
        raise HTTPException(404, "task not found")
    was_running = row["status"] == "running"
    try:
        paused = get_services().hitl.pause_task(
            tenant["id"],
            task_id,
            reason=body.reason,
            pending_action=body.pending_action,
            actor=tenant["id"],
        )
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from None
    if was_running and paused.get("status") == "awaiting_human":
        record_principal_audit_event(
            tenant,
            EVENT_TASK_PAUSED,
            tenant_id=str(tenant["id"]),
            task_id=task_id,
            details={"reason": paused.get("pause_reason") or body.reason, "manual": True},
        )
    return paused


@router.post("/{task_id}/resume")
async def resume_task(task_id: str, tenant: TenantDep, body: TaskHitlNote | None = None) -> dict:
    """Approve a paused run.

    Default (``PROAGENT_HITL_RESUME_CONTINUE=true``): when the orchestrator stored
    a checkpoint, re-enter the specialist loop with the human decision injected,
    then finish remaining plan steps (OpenAI / LangGraph shaped). If
    ``PROAGENT_HITL_EXECUTE_ON_APPROVE`` is also true (default) and the pause
    stored a gated-tool snapshot, that tool runs once through ToolRegistry
    (schema checked again) before the specialist continues. A durable execute
    receipt is written before that invoke. A second resume reuses a stored
    success or failure and does not invoke again. An in-flight (``started``)
    receipt returns 409 unless ``reexecute`` is true and the task is still
    ``awaiting_human``. If the task is already ``running`` and that receipt
    is ``succeeded`` or ``failed``, this same route re-injects the stored
    observation and finishes the open checkpoint. It does not invoke. A
    ``running`` task with a ``started`` receipt returns 409 even when
    ``reexecute`` is true. Without a checkpoint, or when the continue flag
    is false, marks ``completed`` (legacy stub) and does not run the tool.
    A live cross-process HITL lease on this task returns 409 until it expires.
    ``scope`` defaults to ``once`` (this invocation only). ``scope="run"``
    grants the paused gated tool for later calls in this same task, except
    builtin ``request_run_approval``, which always pauses again.
    ``scope="session"`` also records a TTL-bounded grant for later tasks that
    share this task's non-empty ``session_id``. A task with no ``session_id``
    cannot use ``scope="session"`` (HTTP 422).
    """
    if tenant.get("is_admin"):
        raise HTTPException(400, "Use a tenant API key")
    enforce(tenant, Permission.TASK_DECIDE)
    row = _get_owned_task(task_id, tenant)
    if row["tenant_id"] != tenant["id"]:
        raise HTTPException(404, "task not found")
    if str(row.get("status") or "") == STATUS_CANCELED:
        raise HTTPException(409, "task is canceled")
    note = (body.note if body else "") or ""
    reexecute = bool(body.reexecute) if body else False
    scope = body.scope if body else "once"
    grant_ttl_s = body.grant_ttl_s if body else None
    if scope == APPROVAL_SCOPE_SESSION:
        session_id = normalize_session_id(row.get("session_id"))
        if not session_id:
            raise HTTPException(
                422,
                "scope=session requires a non-empty session_id on the task",
            )
        if not session_grants_enabled():
            raise HTTPException(
                422,
                "session grants are disabled (PROAGENT_HITL_SESSION_GRANT_TTL_S=0)",
            )
    _audit_task_decide("resume", tenant, task_id, approval_scope=scope)
    try:
        resumed = await get_services().orchestrator.resume_after_hitl(
            tenant["id"],
            task_id,
            actor=tenant["id"],
            note=note,
            reexecute=reexecute,
            scope=scope,
            grant_ttl_s=grant_ttl_s,
            granted_by=resolve_audit_actor(tenant),
        )
    except HitlLeaseConflict as exc:
        raise HTTPException(409, str(exc)) from None
    except HitlLeaseLost as exc:
        raise HTTPException(409, str(exc)) from None
    except HitlExecuteBlocked as exc:
        raise HTTPException(409, str(exc)) from None
    except ValueError as exc:
        message = str(exc)
        if "scope=session" in message or "session grants are disabled" in message:
            raise HTTPException(422, message) from None
        raise HTTPException(400, message) from None
    except KeyError:
        raise HTTPException(404, "task not found") from None
    resume_details = {
        "approval_scope": scope,
        "reexecute": reexecute,
        "has_note": bool(note),
    }
    grant_expires_at = ""
    if isinstance(resumed, dict):
        grant_expires_at = str(resumed.get("grant_expires_at") or "")
    if scope == APPROVAL_SCOPE_SESSION and grant_expires_at:
        resume_details["grant_expires_at"] = grant_expires_at
    record_principal_audit_event(
        tenant,
        EVENT_TASK_RESUMED,
        tenant_id=str(tenant["id"]),
        task_id=task_id,
        details=resume_details,
    )
    return resumed


@router.post("/{task_id}/reject")
def reject_task(task_id: str, tenant: TenantDep, body: TaskHitlNote | None = None) -> dict:
    """Reject a paused run: awaiting_human → cancelled.

    Also cancels a ``running`` task that still has an open HITL checkpoint
    (force-cancel after a crash, or a ``started`` receipt while ``running``).
    A ``running`` task with no checkpoint is refused. Never continues the
    specialist loop and never executes a gated tool.
    A live cross-process HITL lease on this task returns 409 until it expires.
    """
    if tenant.get("is_admin"):
        raise HTTPException(400, "Use a tenant API key")
    enforce(tenant, Permission.TASK_DECIDE)
    row = _get_owned_task(task_id, tenant)
    if row["tenant_id"] != tenant["id"]:
        raise HTTPException(404, "task not found")
    if str(row.get("status") or "") == STATUS_CANCELED:
        raise HTTPException(409, "task is canceled")
    note = (body.note if body else "") or ""
    _audit_task_decide("reject", tenant, task_id)
    try:
        rejected = get_services().hitl.reject_task(
            tenant["id"], task_id, actor=tenant["id"], note=note
        )
    except HitlLeaseConflict as exc:
        raise HTTPException(409, str(exc)) from None
    except HitlLeaseLost as exc:
        raise HTTPException(409, str(exc)) from None
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from None
    record_principal_audit_event(
        tenant,
        EVENT_TASK_REJECTED,
        tenant_id=str(tenant["id"]),
        task_id=task_id,
        details={"has_note": bool(note)},
    )
    return rejected


def _normalize_cancel_reason(body: TaskCancel | None) -> str:
    raw = "" if body is None else body.reason
    if raw is None:
        raw = ""
    if not isinstance(raw, str):
        raise HTTPException(422, "reason must be a string")
    reason = raw.strip()
    if len(reason) > MAX_CANCEL_REASON_CHARS:
        raise HTTPException(422, "reason must be at most 500 characters")
    return reason


def _canceled_task_payload(row: dict, *, idempotent: bool = False) -> dict:
    payload = _with_execute_receipts([_decode_task_row(row)])[0]
    payload.update(public_cancel_fields(str(row["tenant_id"]), str(row["id"])))
    payload["canceled"] = True
    payload["status"] = STATUS_CANCELED
    payload["task_id"] = str(row["id"])
    if idempotent:
        payload["idempotent"] = True
    return payload


def _dispatch_canceled_webhook(tenant_id: str, task_id: str, payload: dict) -> None:
    try:
        from proagent_os.harness.webhooks import (
            EVENT_TASK_CANCELED as WEBHOOK_TASK_CANCELED,
            dispatch_task_lifecycle,
        )

        dispatch_task_lifecycle(
            tenant_id,
            WEBHOOK_TASK_CANCELED,
            payload,
            task_id=task_id,
            extra={
                "status": STATUS_CANCELED,
                "reason": payload.get("cancel_reason") or "",
                "canceled_at": payload.get("canceled_at") or "",
            },
        )
    except Exception:
        logger.exception(
            "webhook task.canceled dispatch failed tenant_id=%s task_id=%s",
            tenant_id,
            task_id,
        )


@router.post("/{task_id}/cancel")
def cancel_task(task_id: str, tenant: TenantDep, body: TaskCancel | None = None) -> dict:
    """Request cooperative cancellation of a task.

    ``awaiting_human`` transitions to ``canceled`` immediately and fences
    pending HITL state. Active runs, including ``queued`` background tasks,
    persist a cancel request and stop at the next planner / step / LLM /
    tool boundary (queued tasks stop before the orchestrator starts).
    Already ``canceled`` is idempotent HTTP 200. Other terminal statuses
    return HTTP 409.
    Requires ``task.write``. Cross-tenant or missing tasks return 404.
    """
    _require_task_writer(tenant)
    row = _get_owned_task(task_id, tenant)
    if row["tenant_id"] != tenant["id"]:
        raise HTTPException(404, "task not found")
    reason = _normalize_cancel_reason(body)
    status = str(row.get("status") or "")
    tenant_id = str(tenant["id"])
    actor = resolve_audit_actor(tenant)

    if status == STATUS_CANCELED:
        return _canceled_task_payload(row, idempotent=True)

    if status in TERMINAL_STATUSES:
        raise HTTPException(
            409,
            f"cannot cancel task in status {status!r}",
        )

    if status == STATUS_AWAITING_HUMAN:
        updated = cancel_awaiting_human_task(
            tenant_id,
            task_id,
            reason=reason,
            requested_by=actor,
        )
        if updated is None:
            row = _get_owned_task(task_id, tenant)
            status = str(row.get("status") or "")
            if status == STATUS_CANCELED:
                return _canceled_task_payload(row, idempotent=True)
            if status in TERMINAL_STATUSES:
                raise HTTPException(
                    409,
                    f"cannot cancel task in status {status!r}",
                )
            # Resume won the race and re-opened the task; fall through to
            # cooperative cancel of the now-active run.
        else:
            payload = _canceled_task_payload(updated)
            record_principal_audit_event(
                tenant,
                EVENT_TASK_CANCELED,
                tenant_id=tenant_id,
                task_id=task_id,
                details={
                    "reason": reason,
                    "canceled_at": payload.get("canceled_at") or "",
                    "immediate": True,
                },
            )
            _dispatch_canceled_webhook(tenant_id, task_id, payload)
            return payload

    if status not in ACTIVE_STATUSES and status != STATUS_AWAITING_HUMAN:
        # Unknown non-terminal status: still accept a cooperative request.
        pass

    record = request_task_cancellation(
        tenant_id,
        task_id,
        reason=reason,
        requested_by=actor,
    )
    created = bool(record.get("created"))
    # If the runner already finished between the status read and this write,
    # re-check and apply the terminal / canceled branches.
    latest = _get_owned_task(task_id, tenant)
    latest_status = str(latest.get("status") or "")
    if latest_status == STATUS_CANCELED:
        return _canceled_task_payload(latest, idempotent=not created)
    if latest_status in TERMINAL_STATUSES:
        raise HTTPException(
            409,
            f"cannot cancel task in status {latest_status!r}",
        )
    if latest_status == STATUS_AWAITING_HUMAN:
        updated = cancel_awaiting_human_task(
            tenant_id,
            task_id,
            reason=reason,
            requested_by=actor,
        )
        if updated is not None:
            payload = _canceled_task_payload(updated)
            record_principal_audit_event(
                tenant,
                EVENT_TASK_CANCELED,
                tenant_id=tenant_id,
                task_id=task_id,
                details={
                    "reason": reason,
                    "canceled_at": payload.get("canceled_at") or "",
                    "immediate": True,
                },
            )
            _dispatch_canceled_webhook(tenant_id, task_id, payload)
            return payload

    if created:
        record_principal_audit_event(
            tenant,
            EVENT_TASK_CANCEL_REQUESTED,
            tenant_id=tenant_id,
            task_id=task_id,
            details={"reason": reason, "status": latest_status},
        )
    current = _with_execute_receipts([_decode_task_row(latest)])[0]
    current.update(public_cancel_fields(tenant_id, task_id))
    current["cancel_requested"] = True
    current["task_id"] = task_id
    current["status"] = latest_status
    return current
