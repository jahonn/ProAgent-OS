"""Durable task and tenant HITL / policy audit log.

HITL lifecycle actions and tenant approval-policy changes used to live only
in process stdout. This module writes the same events to ``task_audit_events``
(migration ``0011``) so they can be queried per task and per tenant.

``details`` always pass through :func:`proagent_os.harness.replay.redact_secrets`
before they are stored. Raw tool arguments, API keys, and OIDC tokens are
never persisted. Existing structured logger lines stay in place; this table
is additive.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Mapping, Optional

from proagent_os.db import dumps, get_db, loads, new_id, utcnow

logger = logging.getLogger("proagent.audit")

DEFAULT_AUDIT_LIMIT = 100
MIN_AUDIT_LIMIT = 1
MAX_AUDIT_LIMIT = 500

EVENT_TASK_PAUSED = "task.paused"
EVENT_TASK_RESUMED = "task.resumed"
EVENT_TASK_REJECTED = "task.rejected"
EVENT_TASK_CANCEL_REQUESTED = "task.cancel_requested"
EVENT_TASK_CANCELED = "task.canceled"
EVENT_TASK_APPROVAL_BYPASSED = "task.approval_bypassed"
EVENT_SESSION_GRANT_REVOKED = "session_grant.revoked"
EVENT_TENANT_APPROVAL_POLICY_UPDATED = "tenant.approval_policy.updated"
EVENT_TENANT_APPROVAL_POLICY_DELETED = "tenant.approval_policy.deleted"
EVENT_TENANT_CONTEXT_POLICY_UPDATED = "tenant.context_policy.updated"
EVENT_TENANT_CONTEXT_POLICY_DELETED = "tenant.context_policy.deleted"
EVENT_TENANT_MCP_SERVER_UPDATED = "tenant.mcp_server.updated"
EVENT_TENANT_MCP_SERVER_DELETED = "tenant.mcp_server.deleted"
EVENT_QUOTA_UPDATED = "quota.updated"
EVENT_QUOTA_DELETED = "quota.deleted"
EVENT_QUOTA_EXCEEDED = "quota.exceeded"
EVENT_API_KEY_CREATED = "api_key.created"
EVENT_API_KEY_ROTATED = "api_key.rotated"
EVENT_API_KEY_REVOKED = "api_key.revoked"
EVENT_SCHEDULE_CREATED = "schedule.created"
EVENT_SCHEDULE_UPDATED = "schedule.updated"
EVENT_SCHEDULE_DELETED = "schedule.deleted"
EVENT_SCHEDULE_PAUSED = "schedule.paused"
EVENT_SCHEDULE_RESUMED = "schedule.resumed"
EVENT_SCHEDULE_TRIGGERED = "schedule.triggered"
EVENT_SCHEDULE_SKIPPED_OVERLAP = "schedule.skipped_overlap"
EVENT_SUBAGENT_DELEGATED = "subagent.delegated"
EVENT_SUBAGENT_COMPLETED = "subagent.completed"
EVENT_SUBAGENT_FAILED = "subagent.failed"
EVENT_SUBAGENT_REJECTED = "subagent.rejected"
EVENT_PROMPT_PROMOTED = "prompt.promoted"
EVENT_PROMPT_ROLLED_BACK = "prompt.rolled_back"
EVENT_PROMPT_CANARY_UPDATED = "prompt.canary_updated"
EVENT_PROMPT_DELETED = "prompt.deleted"
EVENT_PROMPT_RESOLVED = "prompt.resolved"
EVENT_TASK_FEEDBACK_RECORDED = "task.feedback.recorded"
EVENT_TASK_FEEDBACK_DELETED = "task.feedback.deleted"
EVENT_EVAL_SUITE_CREATED = "eval.suite.created"
EVENT_EVAL_SUITE_DELETED = "eval.suite.deleted"
EVENT_EVAL_CASE_CREATED = "eval.case.created"
EVENT_EVAL_CASE_DELETED = "eval.case.deleted"
EVENT_EVAL_CASES_IMPORTED = "eval.cases.imported"
EVENT_EVAL_RUN_STARTED = "eval.run.started"
EVENT_EVAL_RUN_COMPLETED = "eval.run.completed"
EVENT_MCP_SERVER_RPC = "mcp_server.rpc"
EVENT_CACHE_POLICY_UPDATED = "cache.policy.updated"
EVENT_CACHE_INVALIDATED = "cache.invalidated"
EVENT_CACHE_ENTRY_DELETED = "cache.entry.deleted"
EVENT_HTTP_TOOL_CREATED = "http_tool.created"
EVENT_HTTP_TOOL_UPDATED = "http_tool.updated"
EVENT_HTTP_TOOL_DELETED = "http_tool.deleted"
EVENT_HTTP_TOOL_IMPORTED = "http_tool.imported"
EVENT_TASK_BACKGROUND_REQUEUED = "task.background_requeued"
EVENT_TASK_BACKGROUND_FAILED_CLOSED = "task.background_failed_closed"
EVENT_TASK_BACKGROUND_RECOVERY_SKIPPED = "task.background_recovery_skipped"

# Argument objects must never land in the audit table, even if a caller
# accidentally includes them. Secret-like keys are handled by redact_secrets.
_DROPPED_DETAIL_KEYS = frozenset(
    {
        "arguments",
        "args",
        "raw_args",
        "raw_arguments",
        "gated_arguments",
        "pending_action",
        "api_key",
        "key_hash",
        "access_token",
        "refresh_token",
        "id_token",
        "oidc_token",
        "authorization",
    }
)


def resolve_audit_actor(principal: Optional[Mapping[str, Any]]) -> str:
    """Prefer OIDC ``sub``; API-key callers fall back to the tenant id."""
    if not principal:
        return ""
    return str(principal.get("sub") or principal.get("id") or "")


def clamp_audit_limit(limit: Any, *, default: int = DEFAULT_AUDIT_LIMIT) -> int:
    """Keep list queries inside ``1 <= limit <= 500``."""
    try:
        value = int(limit)
    except (TypeError, ValueError):
        value = default
    if value < MIN_AUDIT_LIMIT:
        return MIN_AUDIT_LIMIT
    if value > MAX_AUDIT_LIMIT:
        return MAX_AUDIT_LIMIT
    return value


def _redact_secrets(obj: Any) -> Any:
    # Lazy import: replay.build_replay_bundle reads this module.
    from proagent_os.harness.replay import redact_secrets

    return redact_secrets(obj)


def _task_not_found() -> Exception:
    from proagent_os.harness.replay import TaskNotFound

    return TaskNotFound("task not found")


def _safe_details(details: Any) -> Dict[str, Any]:
    """Redact secrets and drop raw argument / token fields before storage."""
    if details is None:
        payload: Any = {}
    elif isinstance(details, dict):
        payload = {
            key: value
            for key, value in details.items()
            if str(key).strip().lower().replace("-", "_") not in _DROPPED_DETAIL_KEYS
        }
    else:
        payload = {}
    redacted = _redact_secrets(payload)
    return redacted if isinstance(redacted, dict) else {}


def _public_event(row: Mapping[str, Any]) -> Dict[str, Any]:
    parsed = loads(str(row.get("details_json") or ""), {})
    details = parsed if isinstance(parsed, dict) else {}
    return {
        "id": str(row.get("id") or ""),
        "tenant_id": str(row.get("tenant_id") or ""),
        "task_id": str(row.get("task_id") or ""),
        "event_type": str(row.get("event_type") or ""),
        "actor": str(row.get("actor") or ""),
        "role": str(row.get("role") or ""),
        "auth_method": str(row.get("auth_method") or ""),
        "details": details,
        "created_at": str(row.get("created_at") or ""),
    }


def record_audit_event(
    tenant_id: str,
    event_type: str,
    *,
    task_id: str = "",
    actor: str = "",
    role: str = "",
    auth_method: str = "",
    details: Any = None,
    db: Any = None,
) -> Dict[str, Any]:
    """Insert one redacted audit row and return the public event dict."""
    store = db if db is not None else get_db()
    event_id = new_id("aud")
    created_at = utcnow()
    safe = _safe_details(details)
    try:
        from proagent_os.harness.dlp import scrub_audit_details

        scrubbed = scrub_audit_details(
            safe, tenant_id=str(tenant_id or ""), event_type=str(event_type or "")
        )
        if isinstance(scrubbed, dict):
            safe = scrubbed
    except Exception:
        logger.exception("dlp audit scrub failed tenant_id=%s", tenant_id)
    row = {
        "id": event_id,
        "tenant_id": str(tenant_id or ""),
        "task_id": str(task_id or ""),
        "event_type": str(event_type or ""),
        "actor": str(actor or ""),
        "role": str(role or ""),
        "auth_method": str(auth_method or ""),
        "details_json": dumps(safe),
        "created_at": created_at,
    }
    store.insert("task_audit_events", row)
    logger.info(
        "task_audit event_type=%s tenant_id=%s task_id=%s actor=%s role=%s auth_method=%s",
        row["event_type"],
        row["tenant_id"],
        row["task_id"],
        row["actor"],
        row["role"],
        row["auth_method"],
    )
    return _public_event(row)


def record_principal_audit_event(
    principal: Mapping[str, Any],
    event_type: str,
    *,
    tenant_id: str = "",
    task_id: str = "",
    details: Any = None,
    db: Any = None,
) -> Dict[str, Any]:
    """Record an event using actor / role / auth_method from the request principal."""
    owner = str(tenant_id or principal.get("id") or "")
    return record_audit_event(
        owner,
        event_type,
        task_id=task_id,
        actor=resolve_audit_actor(principal),
        role=str(principal.get("role") or ""),
        auth_method=str(principal.get("auth_method") or ""),
        details=details,
        db=db,
    )


def _require_owned_task(
    tenant_id: str,
    task_id: str,
    *,
    is_admin: bool,
    db: Any,
) -> Dict[str, Any]:
    row = db.fetchone("SELECT id, tenant_id FROM tasks WHERE id=?", (task_id,))
    if not row:
        raise _task_not_found()
    if not is_admin and str(row["tenant_id"]) != str(tenant_id):
        raise _task_not_found()
    return row


def list_task_audit_events(
    tenant_id: str,
    task_id: str,
    *,
    is_admin: bool = False,
    limit: int = DEFAULT_AUDIT_LIMIT,
    db: Any = None,
) -> List[Dict[str, Any]]:
    """Return task events oldest-first.

    Raises :class:`TaskNotFound` when the task is missing or belongs to
    another tenant and the caller is not admin, so the API can return 404.
    """
    store = db if db is not None else get_db()
    task = _require_owned_task(tenant_id, task_id, is_admin=is_admin, db=store)
    owner = str(task["tenant_id"])
    capped = clamp_audit_limit(limit)
    rows = store.fetchall(
        "SELECT * FROM task_audit_events WHERE tenant_id=? AND task_id=? "
        "ORDER BY created_at ASC, id ASC LIMIT ?",
        (owner, task_id, capped),
    )
    return [_public_event(row) for row in rows]


def list_tenant_audit_events(
    tenant_id: str,
    *,
    event_type: Optional[str] = None,
    limit: int = DEFAULT_AUDIT_LIMIT,
    db: Any = None,
) -> List[Dict[str, Any]]:
    """Return tenant events newest-first, optionally filtered by ``event_type``."""
    store = db if db is not None else get_db()
    capped = clamp_audit_limit(limit)
    kind = (event_type or "").strip()
    if kind:
        rows = store.fetchall(
            "SELECT * FROM task_audit_events WHERE tenant_id=? AND event_type=? "
            "ORDER BY created_at DESC, id DESC LIMIT ?",
            (tenant_id, kind, capped),
        )
    else:
        rows = store.fetchall(
            "SELECT * FROM task_audit_events WHERE tenant_id=? "
            "ORDER BY created_at DESC, id DESC LIMIT ?",
            (tenant_id, capped),
        )
    return [_public_event(row) for row in rows]
