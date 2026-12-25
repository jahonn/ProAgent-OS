"""Per-tenant signed outbound lifecycle webhook management."""

from __future__ import annotations

import logging

from fastapi import APIRouter, HTTPException

from proagent_os.auth import TenantDep, enforce
from proagent_os.db import get_db
from proagent_os.harness.audit import record_principal_audit_event
from proagent_os.harness.webhooks import (
    WebhookError,
    clamp_delivery_limit,
    create_tenant_webhook,
    delete_tenant_webhook,
    get_tenant_webhook,
    list_tenant_webhooks,
    list_webhook_deliveries,
)
from proagent_os.models.schemas import TenantWebhookCreate
from proagent_os.rbac import Permission

router = APIRouter()
logger = logging.getLogger("proagent.webhooks")

EVENT_TENANT_WEBHOOK_CREATED = "tenant.webhook.created"
EVENT_TENANT_WEBHOOK_DELETED = "tenant.webhook.deleted"


def _require_tenant_scope(tenant_id: str, principal: dict) -> None:
    """404 when the tenant is missing or a non-admin key names another tenant."""
    found = get_db().fetchone("SELECT id FROM tenants WHERE id=?", (tenant_id,))
    if found is None:
        raise HTTPException(404, "tenant not found")
    if not principal.get("is_admin") and principal.get("id") != tenant_id:
        raise HTTPException(404, "tenant not found")


def _audit_details(row: dict) -> dict:
    return {
        "id": row.get("id"),
        "url": row.get("url"),
        "events": list(row.get("events") or []),
        "enabled": row.get("enabled"),
    }


@router.get("/{tenant_id}/webhooks")
def list_webhooks_route(tenant_id: str, tenant: TenantDep) -> dict:
    """Return this tenant's webhooks. The signing secret is omitted."""
    _require_tenant_scope(tenant_id, tenant)
    enforce(tenant, Permission.TENANT_POLICY_READ)
    try:
        webhooks = list_tenant_webhooks(tenant_id)
    except KeyError:
        raise HTTPException(404, "tenant not found") from None
    return {"tenant_id": tenant_id, "webhooks": webhooks}


@router.post("/{tenant_id}/webhooks")
def create_webhook_route(
    tenant_id: str, body: TenantWebhookCreate, tenant: TenantDep
) -> dict:
    """Register one webhook. The signing secret is returned only here."""
    _require_tenant_scope(tenant_id, tenant)
    enforce(tenant, Permission.TENANT_POLICY_WRITE)
    try:
        stored = create_tenant_webhook(
            tenant_id,
            url=body.url,
            events=body.events,
            secret=body.secret,
            enabled=body.enabled,
        )
    except KeyError:
        raise HTTPException(404, "tenant not found") from None
    except WebhookError as exc:
        raise HTTPException(422, str(exc)) from None
    logger.info(
        "tenant_webhook_registered tenant_id=%s webhook_id=%s enabled=%s",
        tenant_id,
        stored.get("id"),
        stored.get("enabled"),
    )
    record_principal_audit_event(
        tenant,
        EVENT_TENANT_WEBHOOK_CREATED,
        tenant_id=tenant_id,
        details=_audit_details(stored),
    )
    return stored


@router.get("/{tenant_id}/webhooks/{webhook_id}")
def get_webhook_route(tenant_id: str, webhook_id: str, tenant: TenantDep) -> dict:
    """Return one webhook. The signing secret is omitted."""
    _require_tenant_scope(tenant_id, tenant)
    enforce(tenant, Permission.TENANT_POLICY_READ)
    try:
        stored = get_tenant_webhook(tenant_id, webhook_id)
    except KeyError:
        raise HTTPException(404, "tenant not found") from None
    if stored is None:
        raise HTTPException(404, "webhook not found")
    return stored


@router.delete("/{tenant_id}/webhooks/{webhook_id}")
def delete_webhook_route(tenant_id: str, webhook_id: str, tenant: TenantDep) -> dict:
    """Remove one webhook and its delivery log. Missing rows return 404."""
    _require_tenant_scope(tenant_id, tenant)
    enforce(tenant, Permission.TENANT_POLICY_WRITE)
    previous = None
    try:
        previous = get_tenant_webhook(tenant_id, webhook_id)
        deleted = delete_tenant_webhook(tenant_id, webhook_id)
    except KeyError:
        raise HTTPException(404, "tenant not found") from None
    if not deleted or previous is None:
        raise HTTPException(404, "webhook not found")
    logger.info(
        "tenant_webhook_removed tenant_id=%s webhook_id=%s",
        tenant_id,
        webhook_id,
    )
    record_principal_audit_event(
        tenant,
        EVENT_TENANT_WEBHOOK_DELETED,
        tenant_id=tenant_id,
        details=_audit_details(previous),
    )
    return {"tenant_id": tenant_id, "id": webhook_id, "deleted": True}


@router.get("/{tenant_id}/webhooks/{webhook_id}/deliveries")
def list_webhook_deliveries_route(
    tenant_id: str,
    webhook_id: str,
    tenant: TenantDep,
    limit: int = 100,
) -> dict:
    """Return durable delivery attempts for one webhook, newest first."""
    _require_tenant_scope(tenant_id, tenant)
    enforce(tenant, Permission.TENANT_POLICY_READ)
    try:
        deliveries = list_webhook_deliveries(
            tenant_id,
            webhook_id,
            limit=clamp_delivery_limit(limit),
        )
    except KeyError:
        raise HTTPException(404, "webhook not found") from None
    return {
        "tenant_id": tenant_id,
        "webhook_id": webhook_id,
        "deliveries": deliveries,
    }
