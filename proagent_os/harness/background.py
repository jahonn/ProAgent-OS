"""Bounded-concurrency background execution for ``POST /api/v1/tasks``.

``background: true`` pre-creates a ``tasks`` row as ``queued``, returns HTTP
202, and runs the orchestrator on the event loop under a semaphore. Default
``background: false`` never touches this module.
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field
from typing import Any, Dict, Optional

from proagent_os.config import get_settings
from proagent_os.db import dumps, get_db, new_id, utcnow
from proagent_os.harness.audit import EVENT_TASK_CANCELED, record_audit_event
from proagent_os.harness.cancellation import (
    STATUS_CANCELED,
    TaskCanceledError,
    mark_task_canceled,
    raise_if_canceled,
    register_active_task,
    request_task_cancellation,
    unregister_active_task,
)
from proagent_os.harness.events import sanitize_error_message

logger = logging.getLogger("proagent.background")

QUEUE_FULL_DETAIL = "background task queue is full"
RUNNER_CLOSED_DETAIL = "background task runner is shut down"

_FINALIZED_STATUSES = frozenset(
    {
        "completed",
        "failed",
        "canceled",
        "cancelled",
        "rejected",
        "awaiting_human",
    }
)


class BackgroundQueueFull(Exception):
    """Raised when queued + active background tasks are at ``max_queue``."""

    def __init__(self, detail: str = QUEUE_FULL_DETAIL) -> None:
        self.detail = detail
        super().__init__(detail)


class BackgroundRunnerClosed(Exception):
    """Raised when a submit arrives after ``shutdown``."""

    def __init__(self, detail: str = RUNNER_CLOSED_DETAIL) -> None:
        self.detail = detail
        super().__init__(detail)


@dataclass
class _BackgroundJob:
    tenant_id: str
    task_id: str
    conversation_id: str
    input_text: str
    session_id: Optional[str]
    output_schema: Optional[Dict[str, Any]]
    output_schema_name: Optional[str]
    bypass_cache: bool = False
    state: str = "queued"
    asyncio_task: Optional[asyncio.Task[Any]] = field(default=None, repr=False)


class BackgroundTaskRunner:
    """In-process queue of background orchestrator runs.

    ``max_concurrency`` bounds active ``orchestrator.run_task`` calls.
    ``max_queue`` bounds queued + active submissions. A full queue raises
    :class:`BackgroundQueueFull` before a new row is inserted.
    """

    def __init__(
        self,
        orchestrator: Any,
        *,
        max_concurrency: Optional[int] = None,
        max_queue: Optional[int] = None,
    ) -> None:
        settings = get_settings()
        self.orchestrator = orchestrator
        self.max_concurrency = int(
            max_concurrency
            if max_concurrency is not None
            else settings.bg_max_concurrency
        )
        self.max_queue = int(
            max_queue if max_queue is not None else settings.bg_max_queue
        )
        self._semaphore = asyncio.Semaphore(self.max_concurrency)
        self._jobs: Dict[str, _BackgroundJob] = {}
        self._lock = asyncio.Lock()
        self._idle = asyncio.Event()
        self._idle.set()
        self._closed = False

    def snapshot(self) -> Dict[str, int]:
        """Read-only counts for tests and operators."""
        queued = 0
        active = 0
        for job in self._jobs.values():
            if job.state == "active":
                active += 1
            else:
                queued += 1
        return {
            "active_count": active,
            "queued_count": queued,
            "max_concurrency": self.max_concurrency,
            "max_queue": self.max_queue,
        }

    async def submit(
        self,
        tenant_id: str,
        input_text: str,
        *,
        conversation_id: Optional[str] = None,
        session_id: Optional[str] = None,
        output_schema: Optional[Dict[str, Any]] = None,
        output_schema_name: Optional[str] = None,
        bypass_cache: bool = False,
    ) -> Dict[str, Any]:
        """Pre-create a queued task and schedule the orchestrator.

        Returns the HTTP 202 payload. The ``tasks`` row exists before this
        coroutine returns, so an immediate GET or cancel finds the task.
        """
        tenant_id = str(tenant_id or "")
        async with self._lock:
            if self._closed:
                raise BackgroundRunnerClosed()
            if len(self._jobs) >= self.max_queue:
                raise BackgroundQueueFull()
            stored_conversation_id = conversation_id
            if not stored_conversation_id:
                stored_conversation_id = self.orchestrator.memory.create_conversation(
                    tenant_id, title=str(input_text or "")[:80]
                )
            task_id = new_id("task")
            now = utcnow()
            stored_schema = output_schema if isinstance(output_schema, dict) else None
            stored_schema_name = (output_schema_name or "") if stored_schema else ""
            get_db().insert(
                "tasks",
                {
                    "id": task_id,
                    "tenant_id": tenant_id,
                    "conversation_id": stored_conversation_id,
                    "session_id": session_id or "",
                    "status": "queued",
                    "input": input_text,
                    "plan_json": "[]",
                    "result": "",
                    "trace_json": "[]",
                    "output_schema_json": dumps(stored_schema) if stored_schema else "",
                    "output_schema_name": stored_schema_name,
                    "structured_output_json": "",
                    "structured_output_valid": None,
                    "structured_output_error": "",
                    "created_at": now,
                    "updated_at": now,
                },
            )
            job = _BackgroundJob(
                tenant_id=tenant_id,
                task_id=task_id,
                conversation_id=str(stored_conversation_id),
                input_text=input_text,
                session_id=session_id,
                output_schema=stored_schema,
                output_schema_name=output_schema_name if stored_schema else None,
                bypass_cache=bool(bypass_cache),
            )
            self._jobs[task_id] = job
            self._idle.clear()
            runner = asyncio.create_task(
                self._run_job(job),
                name=f"proagent-bg-{task_id}",
            )
            job.asyncio_task = runner
            runner.add_done_callback(self._consume_task_result)

        return {
            "task_id": task_id,
            "id": task_id,
            "status": "queued",
            "background": True,
            "conversation_id": stored_conversation_id,
            "poll_url": f"/api/v1/tasks/{task_id}",
        }

    async def wait_idle(self, timeout_s: Optional[float] = None) -> None:
        """Wait until no background jobs are queued or active."""
        if timeout_s is None:
            await self._idle.wait()
            return
        await asyncio.wait_for(self._idle.wait(), timeout=float(timeout_s))

    async def shutdown(self, timeout_s: float = 10.0) -> None:
        """Cooperatively cancel in-flight work and drain the runner."""
        async with self._lock:
            self._closed = True
            jobs = list(self._jobs.values())
        for job in jobs:
            try:
                request_task_cancellation(
                    job.tenant_id,
                    job.task_id,
                    reason="server shutdown",
                    requested_by="system",
                )
            except Exception:
                logger.exception(
                    "background shutdown cancel request failed tenant_id=%s task_id=%s",
                    job.tenant_id,
                    job.task_id,
                )
        try:
            await self.wait_idle(timeout_s=timeout_s)
            return
        except asyncio.TimeoutError:
            logger.info(
                "background shutdown timed out after %ss; canceling remaining tasks",
                timeout_s,
            )
        pending = [
            job.asyncio_task
            for job in list(self._jobs.values())
            if job.asyncio_task is not None and not job.asyncio_task.done()
        ]
        for task in pending:
            task.cancel()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)
        for job in list(self._jobs.values()):
            self._ensure_canceled_or_failed(job, reason="server shutdown")
            self._drop_job(job.task_id)

    def abort(self) -> None:
        """Best-effort cancel of leftover tasks. Safe from sync test teardown."""
        self._closed = True
        for job in list(self._jobs.values()):
            task = job.asyncio_task
            if task is not None and not task.done():
                task.cancel()
            self._ensure_canceled_or_failed(job, reason="runner reset")
        self._jobs.clear()
        self._idle.set()

    def _consume_task_result(self, task: asyncio.Task[Any]) -> None:
        """Retrieve the task result so asyncio never logs a leaked exception."""
        try:
            task.result()
        except asyncio.CancelledError:
            return
        except Exception:
            logger.exception("background task finished with an unhandled exception")

    async def _acquire_slot(
        self,
        tenant_id: str,
        task_id: str,
        cancel_event: asyncio.Event,
    ) -> None:
        """Wait for a concurrency slot, aborting promptly on cancel.

        A queued waiter must not sit on the semaphore until a running task
        finishes: cancel while queued should persist ``canceled`` without
        invoking the LLM or tools.
        """
        raise_if_canceled(tenant_id, task_id)
        while True:
            if cancel_event.is_set():
                raise_if_canceled(tenant_id, task_id)
            try:
                await asyncio.wait_for(self._semaphore.acquire(), timeout=0.05)
                return
            except asyncio.TimeoutError:
                raise_if_canceled(tenant_id, task_id)

    async def _run_job(self, job: _BackgroundJob) -> None:
        cancel_event = register_active_task(job.tenant_id, job.task_id)
        acquired = False
        try:
            await self._acquire_slot(job.tenant_id, job.task_id, cancel_event)
            acquired = True
            job.state = "active"
            raise_if_canceled(job.tenant_id, job.task_id)
            await self.orchestrator.run_task(
                job.tenant_id,
                job.input_text,
                conversation_id=job.conversation_id,
                session_id=job.session_id,
                output_schema=job.output_schema,
                output_schema_name=job.output_schema_name,
                precreated_task_id=job.task_id,
                bypass_cache=bool(job.bypass_cache),
            )
        except TaskCanceledError as exc:
            await self._finalize_canceled(job, exc)
        except asyncio.CancelledError:
            try:
                request_task_cancellation(
                    job.tenant_id,
                    job.task_id,
                    reason="background task canceled",
                    requested_by="system",
                )
            except Exception:
                logger.exception(
                    "background cancel persist failed tenant_id=%s task_id=%s",
                    job.tenant_id,
                    job.task_id,
                )
            self._ensure_canceled_or_failed(job, reason="background task canceled")
            raise
        except Exception as exc:
            logger.info(
                "background_task_failed tenant_id=%s task_id=%s error=%s",
                job.tenant_id,
                job.task_id,
                sanitize_error_message(exc),
            )
            self._ensure_failed(job, exc)
        finally:
            if acquired:
                self._semaphore.release()
            unregister_active_task(job.tenant_id, job.task_id)
            self._drop_job(job.task_id)

    async def _finalize_canceled(
        self, job: _BackgroundJob, exc: TaskCanceledError
    ) -> None:
        reason = str(exc.reason or "")
        canceled_at = str(exc.canceled_at or "") or utcnow()
        prior = get_db().fetchone(
            "SELECT status FROM tasks WHERE id=? AND tenant_id=?",
            (job.task_id, job.tenant_id),
        )
        already = str((prior or {}).get("status") or "") == STATUS_CANCELED
        try:
            mark_task_canceled(job.tenant_id, job.task_id, reason=reason)
        except Exception:
            logger.exception(
                "background mark canceled failed tenant_id=%s task_id=%s",
                job.tenant_id,
                job.task_id,
            )
            return
        if already:
            return
        try:
            record_audit_event(
                job.tenant_id,
                EVENT_TASK_CANCELED,
                task_id=job.task_id,
                details={"reason": reason, "canceled_at": canceled_at},
            )
        except Exception:
            logger.exception(
                "background audit task.canceled failed tenant_id=%s task_id=%s",
                job.tenant_id,
                job.task_id,
            )
        try:
            from proagent_os.harness.webhooks import (
                EVENT_TASK_CANCELED as WEBHOOK_TASK_CANCELED,
                dispatch_task_lifecycle,
            )

            dispatch_task_lifecycle(
                job.tenant_id,
                WEBHOOK_TASK_CANCELED,
                task_id=job.task_id,
                extra={
                    "status": STATUS_CANCELED,
                    "reason": reason,
                    "canceled_at": canceled_at,
                },
            )
        except Exception:
            logger.exception(
                "background webhook task.canceled failed tenant_id=%s task_id=%s",
                job.tenant_id,
                job.task_id,
            )

    def _ensure_failed(self, job: _BackgroundJob, exc: BaseException) -> None:
        row = get_db().fetchone(
            "SELECT status FROM tasks WHERE id=? AND tenant_id=?",
            (job.task_id, job.tenant_id),
        )
        status = str((row or {}).get("status") or "")
        if status in _FINALIZED_STATUSES:
            return
        try:
            get_db().update(
                "tasks",
                {
                    "status": "failed",
                    "result": sanitize_error_message(exc),
                    "updated_at": utcnow(),
                },
                "id=? AND tenant_id=?",
                (job.task_id, job.tenant_id),
            )
        except Exception:
            logger.exception(
                "background failed-status persist failed tenant_id=%s task_id=%s",
                job.tenant_id,
                job.task_id,
            )

    def _ensure_canceled_or_failed(self, job: _BackgroundJob, *, reason: str) -> None:
        row = get_db().fetchone(
            "SELECT status FROM tasks WHERE id=? AND tenant_id=?",
            (job.task_id, job.tenant_id),
        )
        status = str((row or {}).get("status") or "")
        if status in _FINALIZED_STATUSES:
            return
        try:
            mark_task_canceled(job.tenant_id, job.task_id, reason=reason)
        except Exception:
            logger.exception(
                "background shutdown mark canceled failed tenant_id=%s task_id=%s",
                job.tenant_id,
                job.task_id,
            )

    def _drop_job(self, task_id: str) -> None:
        self._jobs.pop(task_id, None)
        if not self._jobs:
            self._idle.set()
