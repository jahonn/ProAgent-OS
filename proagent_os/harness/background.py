"""Bounded-concurrency background execution for ``POST /api/v1/tasks``.

``background: true`` pre-creates a ``tasks`` row as ``queued``, returns HTTP
202, and runs the orchestrator on the event loop under a semaphore. Default
``background: false`` never touches this module.

When ``PROAGENT_BG_RECOVERY_ENABLED`` is true, each submission is also
written to ``background_jobs`` so a restart can requeue safe work or fail
closed. Default remains off: no job rows and no startup scan.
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
    recovered: bool = False
    fence_token: int = 0
    state: str = "queued"
    asyncio_task: Optional[asyncio.Task[Any]] = field(default=None, repr=False)
    heartbeat_task: Optional[asyncio.Task[Any]] = field(default=None, repr=False)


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
        self._recovery_loop_task: Optional[asyncio.Task[Any]] = None
        self._owner_id = ""
        try:
            from proagent_os.harness.background_recovery import default_owner_id

            self._owner_id = default_owner_id()
        except Exception:
            self._owner_id = ""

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
            self._persist_job_if_enabled(
                task_id=task_id,
                tenant_id=tenant_id,
                conversation_id=str(stored_conversation_id),
                input_text=input_text,
                session_id=session_id,
                output_schema=stored_schema,
                output_schema_name=output_schema_name if stored_schema else None,
                bypass_cache=bool(bypass_cache),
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

    def _recovery_on(self) -> bool:
        try:
            from proagent_os.harness.background_recovery import recovery_enabled

            return recovery_enabled()
        except Exception:
            return False

    def _persist_job_if_enabled(
        self,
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
        if not self._recovery_on():
            return
        from proagent_os.harness.background_recovery import persist_background_job

        persist_background_job(
            task_id=task_id,
            tenant_id=tenant_id,
            conversation_id=conversation_id,
            input_text=input_text,
            session_id=session_id,
            output_schema=output_schema,
            output_schema_name=output_schema_name,
            bypass_cache=bypass_cache,
        )

    async def recover_interrupted(self) -> Dict[str, int]:
        """Reclaim leftover background jobs after a process restart.

        No-op when recovery is disabled. Safe to call from FastAPI lifespan.
        """
        counts = {
            "requeued": 0,
            "failed_closed": 0,
            "skipped": 0,
            "canceled": 0,
            "done": 0,
        }
        if not self._recovery_on():
            return counts
        from proagent_os.harness.background_recovery import (
            ACTION_CANCEL,
            ACTION_FAIL_CLOSED,
            ACTION_MARK_DONE,
            ACTION_REQUEUE,
            ACTION_SKIP_AWAITING,
            ACTION_SKIP_HITL,
            ACTION_SKIP_LIVE,
            cancel_interrupted_task,
            classify_interrupted_task,
            fail_closed_task,
            job_output_schema,
            list_interrupted_jobs,
            load_task_row,
            record_requeue,
            record_skip,
            release_background_job,
            reset_task_to_queued,
        )

        jobs = list_interrupted_jobs()
        for job_row in jobs:
            tenant_id = str(job_row.get("tenant_id") or "")
            task_id = str(job_row.get("task_id") or "")
            if task_id in self._jobs:
                counts["skipped"] += 1
                continue
            task = load_task_row(tenant_id, task_id)
            if task is None:
                release_background_job(
                    task_id,
                    status="done",
                    recovery_action=ACTION_MARK_DONE,
                    recovery_reason="task_missing",
                )
                counts["done"] += 1
                continue
            decision = classify_interrupted_task(
                task, job_row, current_owner_id=self._owner_id
            )
            if decision.action == ACTION_SKIP_LIVE:
                if str(job_row.get("recovery_reason") or "") != decision.reason:
                    record_skip(
                        tenant_id,
                        task_id,
                        action=decision.action,
                        reason=decision.reason,
                    )
                    try:
                        get_db().update(
                            "background_jobs",
                            {
                                "recovery_action": decision.action,
                                "recovery_reason": decision.reason,
                                "updated_at": utcnow(),
                            },
                            "task_id=?",
                            (task_id,),
                        )
                    except Exception:
                        logger.exception(
                            "background recovery skip marker failed tenant_id=%s task_id=%s",
                            tenant_id,
                            task_id,
                        )
                counts["skipped"] += 1
                continue
            if decision.action in {ACTION_MARK_DONE, ACTION_SKIP_AWAITING, ACTION_SKIP_HITL}:
                release_background_job(
                    task_id,
                    status=decision.job_status,
                    recovery_action=decision.action,
                    recovery_reason=decision.reason,
                )
                if decision.action != ACTION_MARK_DONE:
                    record_skip(
                        tenant_id,
                        task_id,
                        action=decision.action,
                        reason=decision.reason,
                    )
                    counts["skipped"] += 1
                else:
                    counts["done"] += 1
                continue
            if decision.action == ACTION_CANCEL:
                cancel_interrupted_task(tenant_id, task_id, reason=decision.reason)
                release_background_job(
                    task_id,
                    status=decision.job_status,
                    recovery_action=decision.action,
                    recovery_reason=decision.reason,
                )
                counts["canceled"] += 1
                continue
            if decision.action == ACTION_FAIL_CLOSED:
                fail_closed_task(tenant_id, task_id, reason=decision.reason)
                release_background_job(
                    task_id,
                    status=decision.job_status,
                    recovery_action=decision.action,
                    recovery_reason=decision.reason,
                )
                counts["failed_closed"] += 1
                continue
            if decision.action == ACTION_REQUEUE:
                if not reset_task_to_queued(tenant_id, task_id):
                    fail_closed_task(
                        tenant_id, task_id, reason="requeue_status_conflict"
                    )
                    release_background_job(
                        task_id,
                        status="failed_closed",
                        recovery_action=ACTION_FAIL_CLOSED,
                        recovery_reason="requeue_status_conflict",
                    )
                    counts["failed_closed"] += 1
                    continue
                record_requeue(tenant_id, task_id, reason=decision.reason)
                await self._enqueue_recovered_job(job_row, job_output_schema(job_row))
                counts["requeued"] += 1
        if counts["requeued"] or counts["failed_closed"] or counts["skipped"]:
            logger.info(
                "background_recovery requeued=%s failed_closed=%s skipped=%s "
                "canceled=%s done=%s",
                counts["requeued"],
                counts["failed_closed"],
                counts["skipped"],
                counts["canceled"],
                counts["done"],
            )
        return counts

    def start_recovery_loop(self) -> None:
        """Retry recovery after skipped leases expire. No-op when disabled."""
        if not self._recovery_on() or self._closed:
            return
        if self._recovery_loop_task is not None and not self._recovery_loop_task.done():
            return
        try:
            self._recovery_loop_task = asyncio.create_task(
                self._recovery_retry_loop(),
                name="proagent-bg-recovery-loop",
            )
        except Exception:
            logger.exception("background recovery loop start failed")

    async def stop_recovery_loop(self) -> None:
        task = self._recovery_loop_task
        self._recovery_loop_task = None
        if task is None or task.done():
            return
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            return
        except Exception:
            logger.exception("background recovery loop stop failed")

    async def _recovery_retry_loop(self) -> None:
        from proagent_os.harness.background_recovery import recovery_lease_ttl_s

        while not self._closed:
            interval = max(1.0, min(5.0, recovery_lease_ttl_s() / 3.0))
            await asyncio.sleep(interval)
            if self._closed or not self._recovery_on():
                return
            try:
                await self.recover_interrupted()
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception("background recovery retry failed")

    async def _enqueue_recovered_job(
        self,
        job_row: Dict[str, Any],
        output_schema: Optional[Dict[str, Any]],
    ) -> None:
        task_id = str(job_row.get("task_id") or "")
        async with self._lock:
            if self._closed or task_id in self._jobs:
                return
            schema_name = str(job_row.get("output_schema_name") or "") or None
            session_id = str(job_row.get("session_id") or "") or None
            job = _BackgroundJob(
                tenant_id=str(job_row.get("tenant_id") or ""),
                task_id=task_id,
                conversation_id=str(job_row.get("conversation_id") or ""),
                input_text=str(job_row.get("input_text") or ""),
                session_id=session_id,
                output_schema=output_schema,
                output_schema_name=schema_name if output_schema else None,
                bypass_cache=bool(int(job_row.get("bypass_cache") or 0)),
                recovered=True,
            )
            self._jobs[task_id] = job
            self._idle.clear()
            runner = asyncio.create_task(
                self._run_job(job),
                name=f"proagent-bg-recover-{task_id}",
            )
            job.asyncio_task = runner
            runner.add_done_callback(self._consume_task_result)

    async def wait_idle(self, timeout_s: Optional[float] = None) -> None:
        """Wait until no background jobs are queued or active."""
        if timeout_s is None:
            await self._idle.wait()
            return
        await asyncio.wait_for(self._idle.wait(), timeout=float(timeout_s))

    async def shutdown(self, timeout_s: float = 10.0) -> None:
        """Cooperatively cancel in-flight work and drain the runner."""
        await self.stop_recovery_loop()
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
        loop_task = self._recovery_loop_task
        self._recovery_loop_task = None
        if loop_task is not None and not loop_task.done():
            loop_task.cancel()
        for job in list(self._jobs.values()):
            task = job.asyncio_task
            if task is not None and not task.done():
                task.cancel()
            heartbeat = job.heartbeat_task
            if heartbeat is not None and not heartbeat.done():
                heartbeat.cancel()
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
        claimed = False
        try:
            await self._acquire_slot(job.tenant_id, job.task_id, cancel_event)
            acquired = True
            job.state = "active"
            raise_if_canceled(job.tenant_id, job.task_id)
            if self._recovery_on():
                claimed = self._claim_job_if_enabled(job)
                if not claimed:
                    logger.info(
                        "background lease claim refused tenant_id=%s task_id=%s",
                        job.tenant_id,
                        job.task_id,
                    )
                    return
            await self.orchestrator.run_task(
                job.tenant_id,
                job.input_text,
                conversation_id=job.conversation_id,
                session_id=job.session_id,
                output_schema=job.output_schema,
                output_schema_name=job.output_schema_name,
                precreated_task_id=job.task_id,
                bypass_cache=bool(job.bypass_cache),
                skip_duplicate_user_message=bool(job.recovered),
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
            self._stop_heartbeat(job)
            if claimed:
                self._release_job_if_enabled(job)
            if acquired:
                self._semaphore.release()
            unregister_active_task(job.tenant_id, job.task_id)
            self._drop_job(job.task_id)

    def _claim_job_if_enabled(self, job: _BackgroundJob) -> bool:
        if not self._recovery_on():
            return True
        from proagent_os.harness.background_recovery import (
            claim_background_job,
            recovery_lease_ttl_s,
            renew_background_job,
        )

        fence = claim_background_job(job.task_id, self._owner_id)
        job.fence_token = int(fence or 0)
        if job.fence_token <= 0:
            return False

        async def _beat() -> None:
            interval = max(0.5, recovery_lease_ttl_s() / 3.0)
            while True:
                await asyncio.sleep(interval)
                try:
                    renew_background_job(job.task_id, self._owner_id, job.fence_token)
                except Exception:
                    logger.exception(
                        "background lease renew failed tenant_id=%s task_id=%s",
                        job.tenant_id,
                        job.task_id,
                    )

        try:
            job.heartbeat_task = asyncio.create_task(
                _beat(), name=f"proagent-bg-lease-{job.task_id}"
            )
        except Exception:
            logger.exception(
                "background lease heartbeat start failed tenant_id=%s task_id=%s",
                job.tenant_id,
                job.task_id,
            )
        return True

    def _stop_heartbeat(self, job: _BackgroundJob) -> None:
        heartbeat = job.heartbeat_task
        job.heartbeat_task = None
        if heartbeat is not None and not heartbeat.done():
            heartbeat.cancel()

    def _release_job_if_enabled(self, job: _BackgroundJob) -> None:
        if not self._recovery_on():
            return
        from proagent_os.harness.background_recovery import (
            JOB_CANCELED,
            JOB_DONE,
            JOB_FAILED_CLOSED,
            release_background_job,
        )

        row = get_db().fetchone(
            "SELECT status FROM tasks WHERE id=? AND tenant_id=?",
            (job.task_id, job.tenant_id),
        )
        status = str((row or {}).get("status") or "")
        if status in {"canceled", "cancelled"}:
            job_status = JOB_CANCELED
        elif status == "failed":
            job_status = JOB_FAILED_CLOSED
        else:
            job_status = JOB_DONE
        try:
            release_background_job(
                job.task_id,
                status=job_status,
                owner_id=self._owner_id,
                fence_token=job.fence_token,
            )
        except Exception:
            logger.exception(
                "background job release failed tenant_id=%s task_id=%s",
                job.tenant_id,
                job.task_id,
            )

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
