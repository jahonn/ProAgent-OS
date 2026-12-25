"""Opt-in restart recovery for interrupted background tasks.

The in-process ``BackgroundTaskRunner`` queue does not survive a crash.
When ``PROAGENT_BG_RECOVERY_ENABLED`` is true, each background submission
is recorded in ``background_jobs`` (migration ``0033``) and FastAPI
lifespan reclaims leftover ``queued`` / ``running`` rows.

Resume only when it is safe:

* ``awaiting_human`` is left alone. HITL pause state is already durable.
* ``queued`` tasks that never entered the orchestrator are requeued.
* ``running`` tasks with no durable side-effect evidence (empty plan and
  trace, no HITL receipts, no usage ledger row, no assistant message) are
  reset to ``queued`` and requeued.
* ``running`` tasks with a finished HITL execute receipt and an open
  checkpoint stay ``running`` so ``POST .../resume`` can finish without a
  second invoke.
* Every other interrupted ``running`` task fails closed with an auditable
  reason. Mutating tool calls, a ``started`` execute receipt, and any
  other durable progress are not re-run.

A live lease whose owner process is still alive is skipped so a second
API process cannot steal in-flight work. Default remains off.
"""

from __future__ import annotations

import logging
import os
import socket
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional
from uuid import uuid4

from proagent_os.config import get_settings
from proagent_os.db import dumps, get_db, loads, utcnow
from proagent_os.harness.audit import (
    EVENT_TASK_BACKGROUND_FAILED_CLOSED,
    EVENT_TASK_BACKGROUND_RECOVERY_SKIPPED,
    EVENT_TASK_BACKGROUND_REQUEUED,
    EVENT_TASK_CANCELED,
    record_audit_event,
)
from proagent_os.harness.cancellation import (
    STATUS_CANCELED,
    is_cancel_requested,
    mark_task_canceled,
)
from proagent_os.harness.hitl import checkpoint_is_resumable

logger = logging.getLogger("proagent.background")

ACTION_REQUEUE = "requeue"
ACTION_FAIL_CLOSED = "fail_closed"
ACTION_SKIP_HITL = "skip_hitl"
ACTION_SKIP_AWAITING = "skip_awaiting_human"
ACTION_SKIP_LIVE = "skip_live_lease"
ACTION_SKIP_TERMINAL = "skip_terminal"
ACTION_CANCEL = "cancel"
ACTION_MARK_DONE = "mark_done"

JOB_QUEUED = "queued"
JOB_RUNNING = "running"
JOB_DONE = "done"
JOB_FAILED_CLOSED = "failed_closed"
JOB_SKIPPED_HITL = "skipped_hitl"
JOB_SKIPPED_LIVE = "skipped_live_lease"
JOB_CANCELED = "canceled"

TERMINAL_TASK_STATUSES = frozenset(
    {"completed", "failed", "canceled", "cancelled", "rejected"}
)
ACTIVE_JOB_STATUSES = frozenset({JOB_QUEUED, JOB_RUNNING})

FAIL_STARTED_RECEIPT = "interrupted_hitl_execute_started"
FAIL_SIDE_EFFECTS = "interrupted_running_side_effects"
FAIL_UNSAFE_PROGRESS = "interrupted_running_progress"
REQUEUE_QUEUED = "requeue_queued"
REQUEUE_NO_PROGRESS = "requeue_running_no_progress"


@dataclass(frozen=True)
class RecoveryDecision:
    action: str
    reason: str
    job_status: str
    task_status: str = ""


def recovery_enabled() -> bool:
    try:
        return bool(get_settings().bg_recovery_enabled)
    except Exception:
        return False


def recovery_lease_ttl_s() -> float:
    try:
        parsed = float(get_settings().bg_recovery_lease_ttl_s)
    except Exception:
        return 60.0
    if parsed != parsed or parsed < 1.0:
        return 60.0
    return parsed


def default_owner_id() -> str:
    host = socket.gethostname() or "unknown"
    return f"{host}:{os.getpid()}:{uuid4().hex}"


def owner_process_alive(owner_id: str) -> bool:
    """True when the owner pid still exists on this host.

    A remote hostname cannot be probed, so an unexpired remote lease is
    treated as live. An empty owner is not alive.
    """
    text = str(owner_id or "").strip()
    if not text:
        return False
    parts = text.split(":")
    if len(parts) < 2:
        return False
    host, pid_s = parts[0], parts[1]
    local = socket.gethostname() or "unknown"
    if host != local:
        return True
    try:
        pid = int(pid_s)
    except ValueError:
        return False
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    return True


def _parse_iso(raw: str) -> Optional[datetime]:
    text = str(raw or "").strip()
    if not text:
        return None
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def lease_is_live(job: Dict[str, Any], *, now: Optional[datetime] = None) -> bool:
    expires = _parse_iso(str(job.get("lease_expires_at") or ""))
    if expires is None:
        return False
    moment = now or datetime.now(timezone.utc)
    if expires <= moment:
        return False
    return owner_process_alive(str(job.get("owner_id") or ""))


def _json_empty(raw: Any) -> bool:
    if raw is None:
        return True
    if isinstance(raw, (list, dict)):
        return len(raw) == 0
    text = str(raw).strip()
    if not text or text in {"[]", "{}", "null"}:
        return True
    parsed = loads(text, default=None)
    if parsed is None:
        return False
    if isinstance(parsed, (list, dict)):
        return len(parsed) == 0
    return False


def _plan_started(task: Dict[str, Any]) -> bool:
    if "plan" in task:
        return not _json_empty(task.get("plan"))
    return not _json_empty(task.get("plan_json"))


def _trace_started(task: Dict[str, Any]) -> bool:
    if "trace" in task:
        return not _json_empty(task.get("trace"))
    return not _json_empty(task.get("trace_json"))


def _checkpoint_of(task: Dict[str, Any]) -> Dict[str, Any]:
    if isinstance(task.get("hitl_checkpoint"), dict):
        return dict(task.get("hitl_checkpoint") or {})
    parsed = loads(str(task.get("hitl_checkpoint_json") or ""), {})
    return parsed if isinstance(parsed, dict) else {}


def list_task_receipts(tenant_id: str, task_id: str) -> List[Dict[str, Any]]:
    return get_db().fetchall(
        "SELECT id, status, tool_name FROM hitl_execute_receipts "
        "WHERE tenant_id=? AND task_id=? ORDER BY created_at",
        (tenant_id, task_id),
    )


def _has_usage_row(tenant_id: str, task_id: str) -> bool:
    row = get_db().fetchone(
        "SELECT id FROM tenant_usage_ledger WHERE tenant_id=? AND task_id=? LIMIT 1",
        (tenant_id, task_id),
    )
    return row is not None


def _has_assistant_message(conversation_id: str, task_id: str) -> bool:
    if not conversation_id:
        return False
    rows = get_db().fetchall(
        "SELECT role, meta_json FROM messages WHERE conversation_id=?",
        (conversation_id,),
    )
    for row in rows:
        if str(row.get("role") or "") != "assistant":
            continue
        meta = loads(str(row.get("meta_json") or ""), {})
        if isinstance(meta, dict) and str(meta.get("task_id") or "") == task_id:
            return True
    return False


def hitl_lease_live(task_id: str, *, now: Optional[datetime] = None) -> bool:
    row = get_db().fetchone(
        "SELECT owner_id, expires_at FROM hitl_run_leases WHERE task_id=?",
        (task_id,),
    )
    if not row:
        return False
    expires = _parse_iso(str(row.get("expires_at") or ""))
    moment = now or datetime.now(timezone.utc)
    if expires is None or expires <= moment:
        return False
    return owner_process_alive(str(row.get("owner_id") or ""))


def classify_interrupted_task(
    task: Dict[str, Any],
    job: Dict[str, Any],
    *,
    receipts: Optional[List[Dict[str, Any]]] = None,
    current_owner_id: str = "",
) -> RecoveryDecision:
    """Decide how to treat one leftover background job after restart."""
    tenant_id = str(task.get("tenant_id") or job.get("tenant_id") or "")
    task_id = str(task.get("id") or job.get("task_id") or "")
    status = str(task.get("status") or "")
    job_owner = str(job.get("owner_id") or "")

    if lease_is_live(job) and job_owner and job_owner != current_owner_id:
        return RecoveryDecision(ACTION_SKIP_LIVE, "live_background_lease", JOB_SKIPPED_LIVE)
    if lease_is_live(job) and job_owner and job_owner == current_owner_id:
        return RecoveryDecision(ACTION_SKIP_LIVE, "owned_background_lease", JOB_SKIPPED_LIVE)

    if hitl_lease_live(task_id) and str(job.get("owner_id") or "") != current_owner_id:
        return RecoveryDecision(ACTION_SKIP_LIVE, "live_hitl_lease", JOB_SKIPPED_LIVE)

    if status in TERMINAL_TASK_STATUSES:
        job_status = JOB_CANCELED if status in {STATUS_CANCELED, "cancelled"} else JOB_DONE
        return RecoveryDecision(ACTION_MARK_DONE, f"task_already_{status}", job_status, status)

    if status == "awaiting_human":
        return RecoveryDecision(
            ACTION_SKIP_AWAITING, "awaiting_human_durable", JOB_DONE, status
        )

    if is_cancel_requested(tenant_id, task_id):
        return RecoveryDecision(ACTION_CANCEL, "cancel_requested", JOB_CANCELED, STATUS_CANCELED)

    receipt_rows = receipts if receipts is not None else list_task_receipts(tenant_id, task_id)
    receipt_statuses = {str(row.get("status") or "") for row in receipt_rows}

    if status == "queued":
        return RecoveryDecision(ACTION_REQUEUE, REQUEUE_QUEUED, JOB_QUEUED, "queued")

    if status != "running":
        return RecoveryDecision(
            ACTION_FAIL_CLOSED,
            f"interrupted_unexpected_status_{status or 'empty'}",
            JOB_FAILED_CLOSED,
            "failed",
        )

    if "started" in receipt_statuses:
        return RecoveryDecision(
            ACTION_FAIL_CLOSED, FAIL_STARTED_RECEIPT, JOB_FAILED_CLOSED, "failed"
        )

    checkpoint = _checkpoint_of(task)
    finished_receipt = bool(receipt_statuses & {"succeeded", "failed"})
    if finished_receipt and checkpoint_is_resumable(checkpoint):
        return RecoveryDecision(
            ACTION_SKIP_HITL,
            "hitl_receipt_finished_resume_required",
            JOB_SKIPPED_HITL,
            "running",
        )

    conversation_id = str(task.get("conversation_id") or job.get("conversation_id") or "")
    progressed = (
        _plan_started(task)
        or _trace_started(task)
        or bool(receipt_rows)
        or checkpoint_is_resumable(checkpoint)
        or _has_usage_row(tenant_id, task_id)
        or _has_assistant_message(conversation_id, task_id)
        or bool(str(task.get("result") or "").strip())
    )
    if progressed:
        reason = FAIL_SIDE_EFFECTS if receipt_rows or _trace_started(task) else FAIL_UNSAFE_PROGRESS
        return RecoveryDecision(ACTION_FAIL_CLOSED, reason, JOB_FAILED_CLOSED, "failed")

    return RecoveryDecision(ACTION_REQUEUE, REQUEUE_NO_PROGRESS, JOB_QUEUED, "queued")


def persist_background_job(
    *,
    task_id: str,
    tenant_id: str,
    conversation_id: str,
    input_text: str,
    session_id: Optional[str],
    output_schema: Optional[Dict[str, Any]],
    output_schema_name: Optional[str],
    bypass_cache: bool,
) -> None:
    now = utcnow()
    stored_schema = output_schema if isinstance(output_schema, dict) else None
    get_db().insert(
        "background_jobs",
        {
            "task_id": task_id,
            "tenant_id": tenant_id,
            "conversation_id": conversation_id or "",
            "input_text": input_text or "",
            "session_id": session_id or "",
            "output_schema_json": dumps(stored_schema) if stored_schema else "",
            "output_schema_name": (output_schema_name or "") if stored_schema else "",
            "bypass_cache": 1 if bypass_cache else 0,
            "status": JOB_QUEUED,
            "owner_id": "",
            "fence_token": 0,
            "lease_expires_at": "",
            "recovery_action": "",
            "recovery_reason": "",
            "created_at": now,
            "updated_at": now,
        },
    )


def update_background_job(task_id: str, fields: Dict[str, Any]) -> None:
    payload = dict(fields)
    payload["updated_at"] = utcnow()
    get_db().update("background_jobs", payload, "task_id=?", (task_id,))


def claim_background_job(task_id: str, owner_id: str, *, ttl_s: Optional[float] = None) -> int:
    """Take or refresh the run lease. Returns the fence token."""
    ttl = float(ttl_s if ttl_s is not None else recovery_lease_ttl_s())
    now = datetime.now(timezone.utc)
    expires = (now + timedelta(seconds=ttl)).isoformat()
    now_iso = now.isoformat()
    with get_db().connect() as conn:
        conn.execute("BEGIN IMMEDIATE")
        row = conn.execute(
            "SELECT owner_id, fence_token, lease_expires_at, status FROM background_jobs "
            "WHERE task_id=?",
            (task_id,),
        ).fetchone()
        if row is None:
            return 0
        current_owner = str(row["owner_id"] or "")
        fence = int(row["fence_token"] or 0)
        live = lease_is_live(
            {
                "owner_id": current_owner,
                "lease_expires_at": row["lease_expires_at"],
            }
        )
        if live and current_owner and current_owner != owner_id:
            return 0
        fence = fence + 1 if current_owner != owner_id else max(fence, 1)
        conn.execute(
            "UPDATE background_jobs SET status=?, owner_id=?, fence_token=?, "
            "lease_expires_at=?, updated_at=? WHERE task_id=?",
            (JOB_RUNNING, owner_id, fence, expires, now_iso, task_id),
        )
        return fence


def renew_background_job(task_id: str, owner_id: str, fence_token: int) -> bool:
    ttl = recovery_lease_ttl_s()
    expires = (datetime.now(timezone.utc) + timedelta(seconds=ttl)).isoformat()
    updated = get_db().update(
        "background_jobs",
        {"lease_expires_at": expires, "updated_at": utcnow()},
        "task_id=? AND owner_id=? AND fence_token=?",
        (task_id, owner_id, int(fence_token)),
    )
    return bool(updated)


def release_background_job(
    task_id: str,
    *,
    status: str,
    recovery_action: str = "",
    recovery_reason: str = "",
    owner_id: str = "",
    fence_token: int = 0,
) -> bool:
    """Release a job row. When owner/fence are set, only the holder may write."""
    payload = {
        "status": status,
        "lease_expires_at": "",
        "recovery_action": recovery_action,
        "recovery_reason": recovery_reason,
        "updated_at": utcnow(),
    }
    if owner_id:
        updated = get_db().update(
            "background_jobs",
            payload,
            "task_id=? AND owner_id=? AND fence_token=?",
            (task_id, owner_id, int(fence_token)),
        )
        return bool(updated)
    update_background_job(task_id, payload)
    return True


def list_interrupted_jobs() -> List[Dict[str, Any]]:
    return get_db().fetchall(
        "SELECT * FROM background_jobs WHERE status IN ('queued', 'running') "
        "ORDER BY created_at ASC"
    )


def load_task_row(tenant_id: str, task_id: str) -> Optional[Dict[str, Any]]:
    return get_db().fetchone(
        "SELECT * FROM tasks WHERE id=? AND tenant_id=?",
        (task_id, tenant_id),
    )


def fail_closed_task(tenant_id: str, task_id: str, *, reason: str) -> None:
    message = (
        "background recovery: interrupted run was not resumed because "
        f"repeating it could duplicate side effects ({reason})"
    )
    get_db().update(
        "tasks",
        {"status": "failed", "result": message, "updated_at": utcnow()},
        "id=? AND tenant_id=? AND status IN ('queued', 'running', 'pending', 'in_progress')",
        (task_id, tenant_id),
    )
    try:
        record_audit_event(
            tenant_id,
            EVENT_TASK_BACKGROUND_FAILED_CLOSED,
            task_id=task_id,
            actor="system",
            details={"reason": reason, "status": "failed"},
        )
    except Exception:
        logger.exception(
            "background recovery fail-closed audit failed tenant_id=%s task_id=%s",
            tenant_id,
            task_id,
        )
    try:
        from proagent_os.harness.webhooks import (
            EVENT_TASK_FAILED,
            dispatch_task_lifecycle,
        )

        dispatch_task_lifecycle(
            tenant_id,
            EVENT_TASK_FAILED,
            task_id=task_id,
            extra={"status": "failed", "reason": reason, "recovery": True},
        )
    except Exception:
        logger.exception(
            "background recovery fail-closed webhook failed tenant_id=%s task_id=%s",
            tenant_id,
            task_id,
        )
    _fail_closed_children(tenant_id, task_id, reason=reason)


def _fail_closed_children(tenant_id: str, parent_task_id: str, *, reason: str) -> None:
    children = get_db().fetchall(
        "SELECT id, status FROM tasks WHERE tenant_id=? AND parent_task_id=?",
        (tenant_id, parent_task_id),
    )
    child_reason = f"parent_{reason}"
    for child in children:
        child_id = str(child.get("id") or "")
        status = str(child.get("status") or "")
        if not child_id or status in TERMINAL_TASK_STATUSES or status == "awaiting_human":
            continue
        fail_closed_task(tenant_id, child_id, reason=child_reason)


def reset_task_to_queued(tenant_id: str, task_id: str) -> bool:
    updated = get_db().update(
        "tasks",
        {"status": "queued", "updated_at": utcnow()},
        "id=? AND tenant_id=? AND status IN ('queued', 'running')",
        (task_id, tenant_id),
    )
    return bool(updated)


def record_requeue(tenant_id: str, task_id: str, *, reason: str) -> None:
    try:
        record_audit_event(
            tenant_id,
            EVENT_TASK_BACKGROUND_REQUEUED,
            task_id=task_id,
            actor="system",
            details={"reason": reason},
        )
    except Exception:
        logger.exception(
            "background recovery requeue audit failed tenant_id=%s task_id=%s",
            tenant_id,
            task_id,
        )


def record_skip(tenant_id: str, task_id: str, *, action: str, reason: str) -> None:
    try:
        record_audit_event(
            tenant_id,
            EVENT_TASK_BACKGROUND_RECOVERY_SKIPPED,
            task_id=task_id,
            actor="system",
            details={"action": action, "reason": reason},
        )
    except Exception:
        logger.exception(
            "background recovery skip audit failed tenant_id=%s task_id=%s",
            tenant_id,
            task_id,
        )


def cancel_interrupted_task(tenant_id: str, task_id: str, *, reason: str) -> None:
    try:
        mark_task_canceled(tenant_id, task_id, reason=reason)
    except Exception:
        logger.exception(
            "background recovery cancel failed tenant_id=%s task_id=%s",
            tenant_id,
            task_id,
        )
        return
    try:
        record_audit_event(
            tenant_id,
            EVENT_TASK_CANCELED,
            task_id=task_id,
            actor="system",
            details={"reason": reason, "recovery": True},
        )
    except Exception:
        logger.exception(
            "background recovery cancel audit failed tenant_id=%s task_id=%s",
            tenant_id,
            task_id,
        )


def job_output_schema(job: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    parsed = loads(str(job.get("output_schema_json") or ""), None)
    return parsed if isinstance(parsed, dict) else None
