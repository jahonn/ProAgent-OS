"""Tenant event-trigger management and public HMAC ingest routes.

``/api/v1/triggers`` and ``/api/v1/hooks/{trigger_id}`` return HTTP 404 when
``PROAGENT_EVENT_TRIGGERS_ENABLED`` is false. Management reads require
``triggers.read``. Mutations require ``triggers.write``. Every management
endpoint also applies ``enforce_if_scoped``. Ingest authenticates with the
per-trigger HMAC-SHA256 signature and does not require a tenant API key.
Signing secrets are returned only on create and rotate.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import JSONResponse

from proagent_os.auth import TenantDep, enforce, enforce_if_scoped
from proagent_os.config import get_settings
from proagent_os.harness.audit import record_principal_audit_event
from proagent_os.models.schemas import EventTriggerCreate, EventTriggerUpdate
from proagent_os.proactive.event_triggers import (
    EventTriggerError,
    EventTriggerNotFound,
    audit_details_for_trigger,
    create_trigger,
    delete_trigger,
    event_triggers_enabled,
    get_trigger,
    ingest_signed_event,
    list_deliveries,
    list_triggers,
    rotate_trigger_secret,
    update_trigger,
)
from proagent_os.rbac import Permission

router = APIRouter()
hooks_router = APIRouter()

EVENT_TRIGGER_CREATED = "event_trigger.created"
EVENT_TRIGGER_UPDATED = "event_trigger.updated"
EVENT_TRIGGER_DELETED = "event_trigger.deleted"
EVENT_TRIGGER_SECRET_ROTATED = "event_trigger.secret_rotated"


def _require_enabled() -> None:
    if not event_triggers_enabled():
        raise HTTPException(404, "event triggers are disabled")


def _require_tenant(tenant: dict) -> str:
    if tenant.get("is_admin"):
        raise HTTPException(400, "Use a tenant API key")
    return str(tenant["id"])


def _require_reader(tenant: dict) -> str:
    _require_enabled()
    tenant_id = _require_tenant(tenant)
    enforce(tenant, Permission.TRIGGERS_READ)
    enforce_if_scoped(tenant, Permission.TRIGGERS_READ)
    return tenant_id


def _require_writer(tenant: dict) -> str:
    _require_enabled()
    tenant_id = _require_tenant(tenant)
    enforce(tenant, Permission.TRIGGERS_WRITE)
    enforce_if_scoped(tenant, Permission.TRIGGERS_WRITE)
    return tenant_id


def _raise_validation(exc: EventTriggerError) -> None:
    message = str(exc)
    status = 409 if "already exists" in message or "already has" in message else 422
    raise HTTPException(status, message) from exc


async def read_capped_body(request: Request, max_bytes: int) -> bytes:
    """Stream the request body and abort before buffering more than ``max_bytes``."""
    limit = max(1, int(max_bytes))
    content_length = request.headers.get("content-length")
    if content_length:
        try:
            declared = int(content_length)
        except ValueError:
            declared = -1
        if declared > limit:
            raise HTTPException(413, "webhook payload exceeds the configured size limit")
    chunks: list[bytes] = []
    total = 0
    async for chunk in request.stream():
        if not chunk:
            continue
        total += len(chunk)
        if total > limit:
            raise HTTPException(413, "webhook payload exceeds the configured size limit")
        chunks.append(chunk)
    return b"".join(chunks)


@router.get("")
def list_event_triggers(tenant: TenantDep) -> dict:
    tenant_id = _require_reader(tenant)
    try:
        triggers = list_triggers(tenant_id)
    except KeyError:
        raise HTTPException(404, "tenant not found") from None
    return {"tenant_id": tenant_id, "triggers": triggers}


@router.post("")
def create_event_trigger(body: EventTriggerCreate, tenant: TenantDep) -> dict:
    tenant_id = _require_writer(tenant)
    try:
        stored = create_trigger(
            tenant_id,
            name=body.name,
            prompt_template=body.prompt_template,
            description=body.description or "",
            enabled=True if body.enabled is None else bool(body.enabled),
            signing_secret=body.signing_secret,
            signature_header=body.signature_header,
            delivery_id_header=body.delivery_id_header,
            event_filters=body.event_filters,
            session_id_template=body.session_id_template,
            execution_mode=body.execution_mode,
            cooldown_seconds=body.cooldown_seconds,
        )
    except KeyError:
        raise HTTPException(404, "tenant not found") from None
    except EventTriggerError as exc:
        _raise_validation(exc)
        raise
    record_principal_audit_event(
        tenant,
        EVENT_TRIGGER_CREATED,
        tenant_id=tenant_id,
        details=audit_details_for_trigger(stored),
    )
    return stored


@router.get("/{trigger_id}")
def get_event_trigger(trigger_id: str, tenant: TenantDep) -> dict:
    tenant_id = _require_reader(tenant)
    try:
        return get_trigger(tenant_id, trigger_id)
    except EventTriggerNotFound:
        raise HTTPException(404, "event trigger not found") from None
    except KeyError:
        raise HTTPException(404, "tenant not found") from None


@router.patch("/{trigger_id}")
def patch_event_trigger(trigger_id: str, body: EventTriggerUpdate, tenant: TenantDep) -> dict:
    tenant_id = _require_writer(tenant)
    payload = body.model_dump(exclude_unset=True)
    try:
        stored = update_trigger(
            tenant_id,
            trigger_id,
            name=payload.get("name"),
            prompt_template=payload.get("prompt_template"),
            description=payload.get("description"),
            enabled=payload.get("enabled"),
            signature_header=payload.get("signature_header"),
            delivery_id_header=payload.get("delivery_id_header"),
            event_filters=payload.get("event_filters"),
            session_id_template=payload.get("session_id_template"),
            execution_mode=payload.get("execution_mode"),
            cooldown_seconds=payload.get("cooldown_seconds"),
            filters_provided="event_filters" in payload,
            session_template_provided="session_id_template" in payload,
            delivery_header_provided="delivery_id_header" in payload,
        )
    except EventTriggerNotFound:
        raise HTTPException(404, "event trigger not found") from None
    except KeyError:
        raise HTTPException(404, "tenant not found") from None
    except EventTriggerError as exc:
        _raise_validation(exc)
        raise
    record_principal_audit_event(
        tenant,
        EVENT_TRIGGER_UPDATED,
        tenant_id=tenant_id,
        details=audit_details_for_trigger(stored),
    )
    return stored


@router.post("/{trigger_id}/rotate-secret")
def rotate_event_trigger_secret(trigger_id: str, tenant: TenantDep) -> dict:
    tenant_id = _require_writer(tenant)
    try:
        stored = rotate_trigger_secret(tenant_id, trigger_id)
    except EventTriggerNotFound:
        raise HTTPException(404, "event trigger not found") from None
    except KeyError:
        raise HTTPException(404, "tenant not found") from None
    record_principal_audit_event(
        tenant,
        EVENT_TRIGGER_SECRET_ROTATED,
        tenant_id=tenant_id,
        details=audit_details_for_trigger(stored),
    )
    return stored


@router.delete("/{trigger_id}")
def remove_event_trigger(trigger_id: str, tenant: TenantDep) -> dict:
    tenant_id = _require_writer(tenant)
    previous: Optional[Dict[str, Any]] = None
    try:
        previous = get_trigger(tenant_id, trigger_id)
        deleted = delete_trigger(tenant_id, trigger_id)
    except EventTriggerNotFound:
        raise HTTPException(404, "event trigger not found") from None
    except KeyError:
        raise HTTPException(404, "tenant not found") from None
    if not deleted or previous is None:
        raise HTTPException(404, "event trigger not found")
    record_principal_audit_event(
        tenant,
        EVENT_TRIGGER_DELETED,
        tenant_id=tenant_id,
        details=audit_details_for_trigger(previous),
    )
    return {"tenant_id": tenant_id, "id": trigger_id, "deleted": True}


@router.get("/{trigger_id}/deliveries")
def list_event_trigger_deliveries(
    trigger_id: str,
    tenant: TenantDep,
    limit: int = Query(default=50, ge=1, le=200),
) -> dict:
    tenant_id = _require_reader(tenant)
    try:
        deliveries = list_deliveries(tenant_id, trigger_id, limit=limit)
    except EventTriggerNotFound:
        raise HTTPException(404, "event trigger not found") from None
    except KeyError:
        raise HTTPException(404, "tenant not found") from None
    return {"tenant_id": tenant_id, "trigger_id": trigger_id, "deliveries": deliveries}


@hooks_router.post("/{trigger_id}")
async def ingest_event_trigger(trigger_id: str, request: Request) -> JSONResponse:
    _require_enabled()
    max_bytes = int(get_settings().event_triggers_max_body_bytes)
    body = await read_capped_body(request, max_bytes)
    status, payload = await ingest_signed_event(
        trigger_id,
        body=body,
        headers=request.headers,
    )
    headers: Dict[str, str] = {}
    if status == 429:
        retry = payload.get("retry_after_s")
        headers["Retry-After"] = str(retry if retry else 1)
    return JSONResponse(status_code=status, content=payload, headers=headers)
