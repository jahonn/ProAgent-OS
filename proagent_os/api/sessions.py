"""Session-wide HITL approval grant management.

``GET`` / ``DELETE /api/v1/sessions/{session_id}/approval-grants`` are scoped
to the caller's tenant. Grants never leak across tenants, even when two
tenants reuse the same ``session_id`` string.
"""

from __future__ import annotations

import logging
from typing import Optional

from fastapi import APIRouter, HTTPException, Query

from proagent_os.auth import TenantDep, enforce
from proagent_os.harness.audit import (
    EVENT_SESSION_GRANT_REVOKED,
    record_principal_audit_event,
)
from proagent_os.harness.session_grants import (
    list_active_session_grants,
    normalize_session_id,
    public_session_grant,
    revoke_session_grant,
)
from proagent_os.rbac import Permission

router = APIRouter()
logger = logging.getLogger("proagent.sessions")


def _require_session_id(session_id: str) -> str:
    normalized = normalize_session_id(session_id)
    if not normalized:
        raise HTTPException(422, "session_id is invalid")
    return normalized


def _require_tenant_key(tenant: dict) -> None:
    if tenant.get("is_admin"):
        raise HTTPException(400, "Use a tenant API key")


@router.get("/{session_id}/approval-grants")
def list_session_approval_grants(session_id: str, tenant: TenantDep) -> dict:
    """List active grants for ``(tenant_id, session_id)``.

    Requires ``task.decide``. A runner or readonly key receives 403.
    """
    _require_tenant_key(tenant)
    enforce(tenant, Permission.TASK_DECIDE)
    session = _require_session_id(session_id)
    grants = [
        public_session_grant(row)
        for row in list_active_session_grants(
            tenant_id=str(tenant["id"]),
            session_id=session,
        )
    ]
    return {
        "tenant_id": str(tenant["id"]),
        "session_id": session,
        "grants": grants,
    }


@router.delete("/{session_id}/approval-grants")
def revoke_session_approval_grants(
    session_id: str,
    tenant: TenantDep,
    tool_name: Optional[str] = Query(default=None),
) -> dict:
    """Revoke active grants for ``(tenant_id, session_id)``.

    Optional ``tool_name`` revokes one tool. Requires ``task.decide``.
    Writes ``session_grant.revoked`` to ``task_audit_events``.
    """
    _require_tenant_key(tenant)
    enforce(tenant, Permission.TASK_DECIDE)
    session = _require_session_id(session_id)
    revoked = revoke_session_grant(
        tenant_id=str(tenant["id"]),
        session_id=session,
        tool_name=tool_name,
    )
    record_principal_audit_event(
        tenant,
        EVENT_SESSION_GRANT_REVOKED,
        tenant_id=str(tenant["id"]),
        task_id="",
        details={
            "session_id": session,
            "tool_name": (tool_name or "").strip(),
            "revoked": revoked,
        },
    )
    remaining = [
        public_session_grant(row)
        for row in list_active_session_grants(
            tenant_id=str(tenant["id"]),
            session_id=session,
        )
    ]
    return {
        "tenant_id": str(tenant["id"]),
        "session_id": session,
        "revoked": revoked,
        "grants": remaining,
    }
