"""Typed task-run events and SSE framing for live execution streams.

``Orchestrator`` accepts an optional event sink. When the sink is ``None``
(the default ``POST /api/v1/tasks`` path), emit helpers return immediately
and no queue or SSE formatting runs.

When streaming is requested, an :class:`EventEmitter` assigns monotonic
ids, redacts secrets with the replay helpers, and puts :class:`TaskEvent`
objects on a bounded ``asyncio.Queue``. The HTTP layer formats those
events as standard Server-Sent Events frames.
"""

from __future__ import annotations

import asyncio
import json
import logging
import threading
from contextvars import ContextVar, Token
from dataclasses import dataclass, field
from typing import Any, AsyncIterator, Dict, Mapping, Optional

from proagent_os.db import utcnow
from proagent_os.harness.replay import redact_secrets

logger = logging.getLogger("proagent.events")

EVENT_TASK_STARTED = "task.started"
EVENT_PLAN_CREATED = "plan.created"
EVENT_STEP_STARTED = "step.started"
EVENT_STEP_COMPLETED = "step.completed"
EVENT_TOOL_CALLED = "tool.called"
EVENT_GUARDRAIL_TRIGGERED = "guardrail.triggered"
EVENT_HITL_PAUSED = "hitl.paused"
EVENT_BUDGET_EXCEEDED = "budget.exceeded"
EVENT_TASK_COMPLETED = "task.completed"
EVENT_TASK_FAILED = "task.failed"
EVENT_TASK_CANCELED = "task.canceled"

TERMINAL_EVENTS = frozenset(
    {EVENT_TASK_COMPLETED, EVENT_HITL_PAUSED, EVENT_TASK_FAILED, EVENT_TASK_CANCELED}
)

DEFAULT_QUEUE_MAXSIZE = 256
DEFAULT_HEARTBEAT_S = 15.0
KEEPALIVE_FRAME = ": keepalive\n\n"

_SENTINEL = object()

_event_sink: ContextVar[Optional["EventEmitter"]] = ContextVar(
    "proagent_task_event_sink", default=None
)


@dataclass
class TaskEvent:
    """One lifecycle event for a task run."""

    id: int
    event: str
    task_id: str
    timestamp: str
    data: Dict[str, Any] = field(default_factory=dict)

    def payload(self) -> Dict[str, Any]:
        """JSON object written on the SSE ``data:`` line."""
        body = dict(self.data)
        body.setdefault("task_id", self.task_id)
        body.setdefault("timestamp", self.timestamp)
        return body


def current_event_sink() -> Optional["EventEmitter"]:
    """Return the sink bound to this run, or ``None`` when not streaming."""
    return _event_sink.get()


def bind_event_sink(sink: Optional["EventEmitter"]) -> Token[Optional["EventEmitter"]]:
    return _event_sink.set(sink)


def unbind_event_sink(token: Token[Optional["EventEmitter"]]) -> None:
    _event_sink.reset(token)


def streaming_enabled() -> bool:
    return current_event_sink() is not None


def sanitize_error_message(exc: BaseException) -> str:
    """Return a short, redacted error string with no traceback."""
    name = type(exc).__name__ or "Error"
    raw = str(exc) if str(exc) else name
    if "Traceback" in raw or "File \"" in raw:
        raw = name
    cleaned = redact_secrets(raw)
    text = cleaned if isinstance(cleaned, str) else name
    text = " ".join(text.split())
    if not text:
        text = name
    if len(text) > 400:
        text = text[:397] + "..."
    if text == name:
        return name
    return f"{name}: {text}"


def format_sse(event: TaskEvent) -> str:
    """Format one event as a standard SSE frame (id / event / data)."""
    data = json.dumps(
        event.payload(),
        ensure_ascii=False,
        separators=(",", ":"),
        default=str,
    )
    return f"id: {event.id}\nevent: {event.event}\ndata: {data}\n\n"


def _redact_payload(data: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    raw = dict(data or {})
    redacted = redact_secrets(raw)
    return redacted if isinstance(redacted, dict) else {"value": redacted}


class EventEmitter:
    """Async/sync-safe sink backed by a bounded ``asyncio.Queue``.

    Sequence ids start at 1 and increase by one per emitted event. Payloads
    are copied and passed through :func:`redact_secrets` before they enter
    the queue. A full queue applies backpressure on :meth:`emit`; the
    sync helper :meth:`emit_nowait` schedules a put when the queue is full
    so a sync HITL / budget path never drops a lifecycle event.
    """

    def __init__(
        self,
        task_id: str = "",
        *,
        maxsize: int = DEFAULT_QUEUE_MAXSIZE,
    ) -> None:
        self.task_id = str(task_id or "")
        size = int(maxsize) if maxsize else DEFAULT_QUEUE_MAXSIZE
        self._queue: asyncio.Queue[Any] = asyncio.Queue(maxsize=max(1, size))
        self._seq = 0
        self._closed = False
        self._terminal = False
        self._seq_lock = threading.Lock()
        self._pending: list[asyncio.Task[Any]] = []

    @property
    def terminal(self) -> bool:
        return self._terminal

    @property
    def closed(self) -> bool:
        return self._closed

    def set_task_id(self, task_id: str) -> None:
        if task_id:
            self.task_id = str(task_id)

    def _next_event(
        self,
        event: str,
        data: Optional[Mapping[str, Any]],
        *,
        task_id: Optional[str] = None,
    ) -> TaskEvent:
        with self._seq_lock:
            self._seq += 1
            seq = self._seq
        tid = str(task_id or self.task_id or "")
        if tid:
            self.task_id = tid
        payload = _redact_payload(data)
        if tid and "task_id" not in payload:
            payload["task_id"] = tid
        item = TaskEvent(
            id=seq,
            event=str(event),
            task_id=tid,
            timestamp=utcnow(),
            data=payload,
        )
        if item.event in TERMINAL_EVENTS:
            self._terminal = True
        return item

    async def emit(
        self,
        event: str,
        data: Optional[Mapping[str, Any]] = None,
        *,
        task_id: Optional[str] = None,
    ) -> Optional[TaskEvent]:
        """Enqueue one event. No-op after :meth:`close`."""
        if self._closed:
            return None
        item = self._next_event(event, data, task_id=task_id)
        await self._queue.put(item)
        return item

    def emit_nowait(
        self,
        event: str,
        data: Optional[Mapping[str, Any]] = None,
        *,
        task_id: Optional[str] = None,
    ) -> Optional[TaskEvent]:
        """Sync-safe emit for pause / budget paths that are not ``async``."""
        if self._closed:
            return None
        item = self._next_event(event, data, task_id=task_id)
        try:
            self._queue.put_nowait(item)
            return item
        except asyncio.QueueFull:
            try:
                loop = asyncio.get_running_loop()
            except RuntimeError:
                logger.warning("event queue full and no running loop; dropping %s", event)
                return item
            task = loop.create_task(self._queue.put(item))
            self._pending.append(task)

            def _done(done: asyncio.Task[Any]) -> None:
                if done in self._pending:
                    self._pending.remove(done)

            task.add_done_callback(_done)
            return item

    async def close(self) -> None:
        """Signal the consumer that no more events will arrive."""
        if self._closed:
            return
        self._closed = True
        pending = [task for task in self._pending if not task.done()]
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)
        await self._queue.put(_SENTINEL)

    async def get(self) -> Any:
        return await self._queue.get()

    def empty(self) -> bool:
        return self._queue.empty()


async def emit_task_event(
    event: str,
    data: Optional[Mapping[str, Any]] = None,
    *,
    task_id: Optional[str] = None,
) -> None:
    """Emit on the bound sink. Zero work when streaming is off."""
    sink = current_event_sink()
    if sink is None:
        return
    await sink.emit(event, data, task_id=task_id)


def emit_task_event_sync(
    event: str,
    data: Optional[Mapping[str, Any]] = None,
    *,
    task_id: Optional[str] = None,
) -> None:
    """Sync emit on the bound sink. Zero work when streaming is off."""
    sink = current_event_sink()
    if sink is None:
        return
    sink.emit_nowait(event, data, task_id=task_id)


async def iter_sse_frames(
    emitter: EventEmitter,
    *,
    heartbeat_s: float = DEFAULT_HEARTBEAT_S,
) -> AsyncIterator[str]:
    """Yield SSE frames until the emitter closes or a terminal event is sent.

    Idle periods longer than ``heartbeat_s`` produce a comment keepalive
    frame. ``heartbeat_s <= 0`` disables keepalives.
    """
    timeout = float(heartbeat_s) if heartbeat_s and heartbeat_s > 0 else None
    while True:
        try:
            if timeout is None:
                item = await emitter.get()
            else:
                item = await asyncio.wait_for(emitter.get(), timeout=timeout)
        except asyncio.TimeoutError:
            yield KEEPALIVE_FRAME
            continue
        if item is _SENTINEL:
            break
        if not isinstance(item, TaskEvent):
            continue
        yield format_sse(item)
        if item.event in TERMINAL_EVENTS:
            # Keep draining until close so the bounded queue cannot stall
            # the runner, but do not yield events after the terminal one.
            while True:
                leftover = await emitter.get()
                if leftover is _SENTINEL:
                    return
