"""Cooperative task cancellation.

A cancel request is durable in ``task_cancellations`` (migration ``0018``)
and, in-process, an ``asyncio.Event`` keyed by ``(tenant_id, task_id)`` so a
running loop can notice immediately at the next safe boundary. Cross-process
cancels land in SQLite; the next boundary does one indexed lookup.

When no cancel has been requested, that lookup is the only extra DB work,
and only at planner / step / LLM / tool boundaries.
"""

from __future__ import annotations

import asyncio
import logging
import threading
from contextvars import ContextVar, Token
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

from proagent_os.db import dumps, get_db, loads, utcnow

logger = logging.getLogger("proagent.cancellation")

STATUS_CANCELED = "canceled"
STATUS_CANCELLED = "cancelled"
STATUS_RUNNING = "running"
STATUS_PENDING = "pending"
STATUS_IN_PROGRESS = "in_progress"
STATUS_QUEUED = "queued"
STATUS_AWAITING_HUMAN = "awaiting_human"
STATUS_COMPLETED = "completed"
STATUS_FAILED = "failed"
STATUS_REJECTED = "rejected"

ACTIVE_STATUSES = frozenset(
    {STATUS_RUNNING, STATUS_PENDING, STATUS_IN_PROGRESS, STATUS_QUEUED}
)
TERMINAL_STATUSES = frozenset(
    {
        STATUS_COMPLETED,
        STATUS_FAILED,
        STATUS_REJECTED,
        STATUS_CANCELLED,
        STATUS_CANCELED,
    }
)

MAX_CANCEL_REASON_CHARS = 500

CancelKey = Tuple[str, str]


class TaskCanceledError(Exception):
    """Raised at a cooperative boundary when a cancel has been requested."""

    def __init__(
        self,
        task_id: str,
        reason: str = "",
        canceled_at: str = "",
        *,
        tenant_id: str = "",
    ) -> None:
        self.task_id = str(task_id or "")
        self.reason = str(reason or "")
        self.canceled_at = str(canceled_at or "")
        self.tenant_id = str(tenant_id or "")
        detail = f"task {self.task_id} canceled"
        if self.reason:
            detail = f"{detail}: {self.reason}"
        super().__init__(detail)


class TaskCancelConflict(Exception):
    """Cancel refused because the task is already in a non-cancel terminal state."""

    def __init__(self, detail: str) -> None:
        self.detail = detail
        super().__init__(detail)


@dataclass
class _ActiveTask:
    thread_event: threading.Event
    async_event: Optional[asyncio.Event] = None
    loop: Optional[asyncio.AbstractEventLoop] = None


_registry_lock = threading.Lock()
_active: Dict[CancelKey, _ActiveTask] = {}

_cancel_scope: ContextVar[Optional[CancelKey]] = ContextVar(
    "proagent_cancel_scope", default=None
)


def bind_cancel_scope(tenant_id: str, task_id: str) -> Token[Optional[CancelKey]]:
    return _cancel_scope.set((str(tenant_id or ""), str(task_id or "")))


def unbind_cancel_scope(token: Token[Optional[CancelKey]]) -> None:
    _cancel_scope.reset(token)


def current_cancel_scope() -> Optional[CancelKey]:
    return _cancel_scope.get()


def reset_cancellation_registry() -> None:
    """Drop in-process signals. Used by tests between cases."""
    with _registry_lock:
        _active.clear()


def _key(tenant_id: str, task_id: str) -> CancelKey:
    return (str(tenant_id or ""), str(task_id or ""))


def _signal(active: _ActiveTask) -> None:
    active.thread_event.set()
    loop = active.loop
    event = active.async_event
    if event is None:
        return
    if loop is None:
        event.set()
        return
    try:
        running = asyncio.get_running_loop()
    except RuntimeError:
        running = None
    if running is loop:
        event.set()
        return
    try:
        loop.call_soon_threadsafe(event.set)
    except RuntimeError:
        event.set()


def register_active_task(tenant_id: str, task_id: str) -> asyncio.Event:
    """Record an in-flight run and return its wakeup event.

    If a durable cancel was already requested, the event is set before return.
    """
    key = _key(tenant_id, task_id)
    loop: Optional[asyncio.AbstractEventLoop]
    async_event: Optional[asyncio.Event]
    try:
        loop = asyncio.get_running_loop()
        async_event = asyncio.Event()
    except RuntimeError:
        loop = None
        async_event = None
    active = _ActiveTask(
        thread_event=threading.Event(),
        async_event=async_event,
        loop=loop,
    )
    with _registry_lock:
        _active[key] = active
    if _durable_cancel_requested(key[0], key[1]):
        _signal(active)
    return async_event if async_event is not None else asyncio.Event()


def unregister_active_task(tenant_id: str, task_id: str) -> None:
    key = _key(tenant_id, task_id)
    with _registry_lock:
        _active.pop(key, None)


def _active_task(tenant_id: str, task_id: str) -> Optional[_ActiveTask]:
    with _registry_lock:
        return _active.get(_key(tenant_id, task_id))


def get_cancellation_record(tenant_id: str, task_id: str) -> Optional[Dict[str, Any]]:
    """Return the durable cancel row, or ``None`` when none exists."""
    if not tenant_id or not task_id:
        return None
    return get_db().fetchone(
        """
        SELECT tenant_id, task_id, requested_at, canceled_at, reason, requested_by
        FROM task_cancellations
        WHERE tenant_id=? AND task_id=?
        """,
        (str(tenant_id), str(task_id)),
    )


def _durable_cancel_requested(tenant_id: str, task_id: str) -> bool:
    row = get_cancellation_record(tenant_id, task_id)
    return row is not None


def is_cancel_requested(tenant_id: str, task_id: str) -> bool:
    """True when this task has a cancel request.

    In-process: the wakeup event is checked first (no DB). Otherwise one
    indexed SQLite lookup covers a cancel issued by another process.
    """
    if not tenant_id or not task_id:
        return False
    active = _active_task(tenant_id, task_id)
    if active is not None and active.thread_event.is_set():
        return True
    if not _durable_cancel_requested(tenant_id, task_id):
        return False
    if active is not None:
        _signal(active)
    return True


def raise_if_canceled(tenant_id: str, task_id: str) -> None:
    """Raise :class:`TaskCanceledError` when a cancel has been requested."""
    if not is_cancel_requested(tenant_id, task_id):
        return
    record = get_cancellation_record(tenant_id, task_id) or {}
    canceled_at = str(record.get("canceled_at") or "") or utcnow()
    raise TaskCanceledError(
        str(task_id),
        reason=str(record.get("reason") or ""),
        canceled_at=canceled_at,
        tenant_id=str(tenant_id),
    )


def raise_if_current_canceled() -> None:
    """Boundary helper for the cancel scope bound to this run."""
    scope = current_cancel_scope()
    if scope is None:
        return
    tenant_id, task_id = scope
    if tenant_id and task_id:
        raise_if_canceled(tenant_id, task_id)


def request_task_cancellation(
    tenant_id: str,
    task_id: str,
    *,
    reason: str = "",
    requested_by: str = "",
) -> Dict[str, Any]:
    """Persist a cancel request and wake any in-process runner.

    Idempotent: a second request keeps the original ``requested_at`` / reason
    and still sets the in-process event.
    """
    tenant_id = str(tenant_id or "")
    task_id = str(task_id or "")
    now = utcnow()
    cleaned_reason = str(reason or "")
    actor = str(requested_by or "")
    db = get_db()
    existing = get_cancellation_record(tenant_id, task_id)
    created = False
    if existing is None:
        try:
            db.insert(
                "task_cancellations",
                {
                    "tenant_id": tenant_id,
                    "task_id": task_id,
                    "requested_at": now,
                    "canceled_at": "",
                    "reason": cleaned_reason,
                    "requested_by": actor,
                },
            )
            created = True
        except Exception:
            existing = get_cancellation_record(tenant_id, task_id)
            if existing is None:
                raise
    record = get_cancellation_record(tenant_id, task_id) or {
        "tenant_id": tenant_id,
        "task_id": task_id,
        "requested_at": now,
        "canceled_at": "",
        "reason": cleaned_reason,
        "requested_by": actor,
    }
    active = _active_task(tenant_id, task_id)
    if active is not None:
        _signal(active)
    _propagate_cancel_to_children(
        tenant_id, task_id, reason=cleaned_reason, requested_by=actor
    )
    record = dict(record)
    record["created"] = created
    return record


def _propagate_cancel_to_children(
    tenant_id: str,
    parent_task_id: str,
    *,
    reason: str = "",
    requested_by: str = "",
) -> None:
    """Cancel in-flight delegated children of ``parent_task_id``.

    Missing ``parent_task_id`` column (pre-0025) is a no-op. Nested children
    are reached because each child cancel walks its own descendants.
    """
    if not tenant_id or not parent_task_id:
        return
    db = get_db()
    try:
        rows = db.fetchall(
            """
            SELECT id, status FROM tasks
            WHERE tenant_id=? AND parent_task_id=?
            """,
            (str(tenant_id), str(parent_task_id)),
        )
    except Exception:
        return
    child_reason = reason or f"parent task {parent_task_id} canceled"
    for row in rows:
        child_id = str(row.get("id") or "")
        status = str(row.get("status") or "")
        if not child_id:
            continue
        if status in TERMINAL_STATUSES:
            continue
        try:
            if status == STATUS_AWAITING_HUMAN:
                cancel_awaiting_human_task(
                    tenant_id,
                    child_id,
                    reason=child_reason,
                    requested_by=requested_by,
                )
            else:
                request_task_cancellation(
                    tenant_id,
                    child_id,
                    reason=child_reason,
                    requested_by=requested_by,
                )
        except Exception:
            logger.exception(
                "failed to propagate cancel to child tenant_id=%s parent=%s child=%s",
                tenant_id,
                parent_task_id,
                child_id,
            )


def mark_task_canceled(
    tenant_id: str,
    task_id: str,
    *,
    reason: str = "",
    result: Optional[str] = None,
    trace: Any = None,
) -> Dict[str, Any]:
    """Persist ``tasks.status='canceled'`` and stamp ``canceled_at``.

    Clears pending HITL state so a later resume or reject cannot continue.
    Does not overwrite ``completed``, ``failed``, ``rejected``, or HITL
    ``cancelled``. Idempotent when the task is already ``canceled``.
    """
    tenant_id = str(tenant_id or "")
    task_id = str(task_id or "")
    db = get_db()
    now = utcnow()
    row = db.fetchone(
        "SELECT * FROM tasks WHERE id=? AND tenant_id=?",
        (task_id, tenant_id),
    )
    if row is None:
        raise KeyError("task not found")
    current = str(row.get("status") or "")
    record = get_cancellation_record(tenant_id, task_id)
    stored_reason = reason or (str(record.get("reason") or "") if record else "")
    if record is None:
        request_task_cancellation(
            tenant_id, task_id, reason=stored_reason, requested_by=""
        )
        record = get_cancellation_record(tenant_id, task_id)
    if current == STATUS_CANCELED:
        if record and not str(record.get("canceled_at") or ""):
            db.update(
                "task_cancellations",
                {"canceled_at": now},
                "tenant_id=? AND task_id=?",
                (tenant_id, task_id),
            )
        return db.fetchone("SELECT * FROM tasks WHERE id=?", (task_id,)) or row
    if current in {STATUS_COMPLETED, STATUS_FAILED, STATUS_REJECTED, STATUS_CANCELLED}:
        return row

    fields: Dict[str, Any] = {
        "status": STATUS_CANCELED,
        "pending_action_json": "{}",
        "hitl_checkpoint_json": "{}",
        "pause_reason": stored_reason or str(row.get("pause_reason") or ""),
        "updated_at": now,
    }
    if result is not None:
        fields["result"] = result
    elif not str(row.get("result") or "").strip():
        note = stored_reason.strip() or "canceled"
        fields["result"] = f"[canceled] {note}"
    if trace is not None:
        fields["trace_json"] = dumps(trace) if not isinstance(trace, str) else trace
    db.update(
        "tasks",
        fields,
        "id=? AND tenant_id=? AND status NOT IN (?, ?, ?, ?)",
        (
            task_id,
            tenant_id,
            STATUS_COMPLETED,
            STATUS_FAILED,
            STATUS_REJECTED,
            STATUS_CANCELLED,
        ),
    )
    canceled_at = now
    if record and str(record.get("canceled_at") or ""):
        canceled_at = str(record.get("canceled_at"))
    else:
        db.update(
            "task_cancellations",
            {"canceled_at": canceled_at},
            "tenant_id=? AND task_id=?",
            (tenant_id, task_id),
        )
    active = _active_task(tenant_id, task_id)
    if active is not None:
        _signal(active)
    updated = db.fetchone("SELECT * FROM tasks WHERE id=?", (task_id,))
    logger.info(
        "task_canceled tenant_id=%s task_id=%s reason=%s",
        tenant_id,
        task_id,
        stored_reason[:120],
    )
    return updated or row


def cancel_awaiting_human_task(
    tenant_id: str,
    task_id: str,
    *,
    reason: str = "",
    requested_by: str = "",
) -> Optional[Dict[str, Any]]:
    """Atomically move ``awaiting_human`` → ``canceled``.

    Returns the updated task row, or ``None`` when the status was no longer
    ``awaiting_human`` (caller should re-read and branch).
    """
    request_task_cancellation(
        tenant_id, task_id, reason=reason, requested_by=requested_by
    )
    db = get_db()
    now = utcnow()
    changed = db.update(
        "tasks",
        {
            "status": STATUS_CANCELED,
            "pending_action_json": "{}",
            "hitl_checkpoint_json": "{}",
            "pause_reason": reason or "",
            "updated_at": now,
            "result": f"[canceled] {reason.strip() or 'canceled'}",
        },
        "id=? AND tenant_id=? AND status=?",
        (task_id, tenant_id, STATUS_AWAITING_HUMAN),
    )
    if not changed:
        return None
    db.update(
        "task_cancellations",
        {"canceled_at": now},
        "tenant_id=? AND task_id=?",
        (tenant_id, task_id),
    )
    active = _active_task(tenant_id, task_id)
    if active is not None:
        _signal(active)
    return db.fetchone(
        "SELECT * FROM tasks WHERE id=? AND tenant_id=?",
        (task_id, tenant_id),
    )


def public_cancel_fields(tenant_id: str, task_id: str) -> Dict[str, Any]:
    """Flags attached to cancel API responses."""
    record = get_cancellation_record(tenant_id, task_id) or {}
    row = get_db().fetchone(
        "SELECT status FROM tasks WHERE id=? AND tenant_id=?",
        (task_id, tenant_id),
    )
    status = str((row or {}).get("status") or "")
    requested = bool(record)
    canceled = status == STATUS_CANCELED
    return {
        "cancel_requested": requested and not canceled,
        "canceled": canceled,
        "cancel_reason": str(record.get("reason") or ""),
        "cancel_requested_at": str(record.get("requested_at") or ""),
        "canceled_at": str(record.get("canceled_at") or ""),
    }


def decode_task_json_fields(row: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(row)
    if "plan_json" in out:
        out["plan"] = loads(out.pop("plan_json", "[]"), [])
    if "trace_json" in out:
        out["trace"] = loads(out.pop("trace_json", "[]"), [])
    if "pending_action_json" in out:
        out["pending_action"] = loads(out.pop("pending_action_json", "{}"), {})
    if "hitl_checkpoint_json" in out:
        out["hitl_checkpoint"] = loads(out.pop("hitl_checkpoint_json", "{}"), {})
    return out
