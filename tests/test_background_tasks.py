"""Opt-in background async task execution (`background: true` → HTTP 202)."""

from __future__ import annotations

import asyncio
import json
import time
from typing import Any, Dict, List, Optional

import pytest
from fastapi.testclient import TestClient
from httpx import ASGITransport, AsyncClient

from proagent_os.config import Settings, get_settings
from proagent_os.db import get_db
from proagent_os.harness.webhooks import (
    WebhookSendResult,
    flush_webhook_deliveries,
    set_webhook_sender,
)
from proagent_os.llm.base import LLMMessage, LLMResponse
from proagent_os.llm.mock import MOCK_HITL_DEMO_MARKER
from proagent_os.main import create_app
from proagent_os.services import get_services, reset_services

ADMIN = {"Authorization": "Bearer test-admin-key"}
HITL_PROMPT = "Pause this run for human approval before continuing. " + MOCK_HITL_DEMO_MARKER
PUBLIC_URL = "https://8.8.8.8/hooks"

THREE_STEP_PLAN = {
    "steps": [
        {"id": "s1", "agent": "researcher", "goal": "First specialist step"},
        {"id": "s2", "agent": "analyst", "goal": "Second specialist step"},
        {"id": "s3", "agent": "researcher", "goal": "Third specialist step"},
    ],
    "summary": "three sequential steps",
}


def _headers(api_key: str, idempotency_key: str | None = None) -> dict:
    headers = {"Authorization": f"Bearer {api_key}"}
    if idempotency_key is not None:
        headers["Idempotency-Key"] = idempotency_key
    return headers


def _create_tenant(client: TestClient, name: str = "Background Co") -> dict:
    resp = client.post("/api/v1/tenants", headers=ADMIN, json={"name": name, "tone": "concise"})
    assert resp.status_code == 200, resp.text
    return resp.json()


def _task_row(task_id: str) -> dict:
    row = get_db().fetchone("SELECT * FROM tasks WHERE id=?", (task_id,))
    assert row is not None
    return row


def _task_count(tenant_id: str) -> int:
    row = get_db().fetchone(
        "SELECT COUNT(*) AS n FROM tasks WHERE tenant_id=?",
        (tenant_id,),
    )
    return int(row["n"] if row else 0)


def _wait_for_status(
    client: TestClient,
    headers: dict,
    task_id: str,
    wanted: set[str],
    *,
    timeout_s: float = 8.0,
) -> dict:
    deadline = time.monotonic() + timeout_s
    last: dict = {}
    while time.monotonic() < deadline:
        resp = client.get(f"/api/v1/tasks/{task_id}", headers=headers)
        assert resp.status_code == 200, resp.text
        last = resp.json()
        if str(last.get("status") or "") in wanted:
            return last
        time.sleep(0.05)
    raise AssertionError(f"task {task_id} stayed at {last.get('status')!r}, wanted {wanted}")


async def _await_status(
    client: AsyncClient,
    headers: dict,
    task_id: str,
    wanted: set[str],
    *,
    timeout_s: float = 8.0,
) -> dict:
    deadline = time.monotonic() + timeout_s
    last: dict = {}
    while time.monotonic() < deadline:
        resp = await client.get(f"/api/v1/tasks/{task_id}", headers=headers)
        assert resp.status_code == 200, resp.text
        last = resp.json()
        if str(last.get("status") or "") in wanted:
            return last
        await asyncio.sleep(0.05)
    raise AssertionError(f"task {task_id} stayed at {last.get('status')!r}, wanted {wanted}")


def _system_text(messages: List[LLMMessage]) -> str:
    for message in messages:
        if message.role == "system":
            return message.content or ""
    return ""


def _user_text(messages: List[LLMMessage]) -> str:
    return "\n".join((m.content or "") for m in messages if m.role == "user")


def _goal_from_user(user: str) -> str:
    for line in user.splitlines():
        if line.startswith("Your goal:"):
            return line.split(":", 1)[1].strip()
    return ""


class _BlockingPlanLLM:
    """Planner returns a fixed plan; the first specialist call blocks."""

    def __init__(self, plan: Dict[str, Any]) -> None:
        self.plan = plan
        self.started = asyncio.Event()
        self.release = asyncio.Event()
        self.planner_calls = 0
        self.specialist_calls: List[str] = []
        self.aggregator_calls = 0

    async def chat(
        self,
        messages: List[LLMMessage],
        *,
        temperature: float = 0.2,
        max_tokens: int = 2048,
        tools: Optional[List[Dict[str, Any]]] = None,
        tool_choice: Any = None,
    ) -> LLMResponse:
        del temperature, max_tokens, tool_choice
        system = _system_text(messages).lower()
        user = _user_text(messages)
        if "you are the planner" in system or (not tools and "available agents:" in user.lower()):
            self.planner_calls += 1
            return LLMResponse(content=json.dumps(self.plan), model="bg-block")
        if "aggregator" in system or "synthesize" in system:
            self.aggregator_calls += 1
            return LLMResponse(content="aggregated", model="bg-block")
        goal = _goal_from_user(user) or "step"
        self.specialist_calls.append(goal)
        if not self.started.is_set():
            self.started.set()
            await self.release.wait()
        return LLMResponse(content=f"done:{goal}", model="bg-block")


class RecordingSender:
    def __init__(self) -> None:
        self.calls: List[Dict[str, Any]] = []

    def __call__(
        self,
        url: str,
        body: bytes,
        headers: Any,
        timeout_s: float,
    ) -> WebhookSendResult:
        self.calls.append({"url": url, "body": body, "headers": dict(headers)})
        return WebhookSendResult(status_code=200, error="")


def test_bg_config_clamp_and_invalid_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    assert get_settings().bg_max_concurrency == 4
    assert get_settings().bg_max_queue == 64
    monkeypatch.setenv("PROAGENT_BG_MAX_CONCURRENCY", "0")
    get_settings.cache_clear()
    assert get_settings().bg_max_concurrency == 1
    monkeypatch.setenv("PROAGENT_BG_MAX_CONCURRENCY", "999")
    get_settings.cache_clear()
    assert get_settings().bg_max_concurrency == 64
    monkeypatch.setenv("PROAGENT_BG_MAX_CONCURRENCY", "not-a-number")
    get_settings.cache_clear()
    assert get_settings().bg_max_concurrency == 4
    monkeypatch.setenv("PROAGENT_BG_MAX_CONCURRENCY", "")
    get_settings.cache_clear()
    assert get_settings().bg_max_concurrency == 4
    monkeypatch.setenv("PROAGENT_BG_MAX_QUEUE", "0")
    get_settings.cache_clear()
    assert get_settings().bg_max_queue == 1
    monkeypatch.setenv("PROAGENT_BG_MAX_QUEUE", "5000")
    get_settings.cache_clear()
    assert get_settings().bg_max_queue == 1000
    monkeypatch.setenv("PROAGENT_BG_MAX_QUEUE", "nope")
    get_settings.cache_clear()
    assert get_settings().bg_max_queue == 64
    monkeypatch.setenv("PROAGENT_BG_MAX_QUEUE", "")
    get_settings.cache_clear()
    assert get_settings().bg_max_queue == 64
    assert Settings.model_fields["bg_max_concurrency"].default == 4
    assert Settings.model_fields["bg_max_queue"].default == 64


def test_default_background_false_stays_synchronous_200() -> None:
    with TestClient(create_app()) as client:
        tenant = _create_tenant(client, "Sync Default Co")
        headers = _headers(tenant["api_key"])
        resp = client.post(
            "/api/v1/tasks",
            headers=headers,
            json={"input": "Summarize conversion risks from the private KB"},
        )
        assert resp.status_code == 200, resp.text
        body = resp.json()
        assert body["status"] == "completed"
        assert body["task_id"]
        assert "background" not in body or body.get("background") is not True
        omitted = client.post(
            "/api/v1/tasks",
            headers=headers,
            json={
                "input": "Summarize conversion risks from the private KB",
                "background": False,
            },
        )
        assert omitted.status_code == 200, omitted.text
        assert omitted.json()["status"] == "completed"


def test_background_true_returns_202_and_get_completes() -> None:
    with TestClient(create_app()) as client:
        tenant = _create_tenant(client, "Background Poll Co")
        headers = _headers(tenant["api_key"])
        resp = client.post(
            "/api/v1/tasks",
            headers=headers,
            json={
                "input": "Summarize conversion risks from the private KB",
                "background": True,
            },
        )
        assert resp.status_code == 202, resp.text
        body = resp.json()
        assert body["task_id"]
        assert body["id"] == body["task_id"]
        assert body["status"] == "queued"
        assert body["background"] is True
        assert body["conversation_id"]
        assert body["poll_url"] == f"/api/v1/tasks/{body['task_id']}"
        immediate = client.get(body["poll_url"], headers=headers)
        assert immediate.status_code == 200, immediate.text
        assert immediate.json()["id"] == body["task_id"]
        finished = _wait_for_status(
            client, headers, body["task_id"], {"completed"}
        )
        assert finished["status"] == "completed"
        assert finished.get("result")
        assert _task_count(tenant["id"]) == 1


def test_background_idempotency_replays_202_and_conflicts_on_sync_flag(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with TestClient(create_app()) as client:
        tenant = _create_tenant(client, "Background Idem Co")
        calls = {"n": 0}
        original = get_services().orchestrator.run_task

        async def wrapped(*args: Any, **kwargs: Any) -> Any:
            calls["n"] += 1
            return await original(*args, **kwargs)

        monkeypatch.setattr(get_services().orchestrator, "run_task", wrapped)
        headers = _headers(tenant["api_key"], "bg-retry-key")
        payload = {
            "input": "Summarize conversion risks from the private KB",
            "background": True,
        }
        first = client.post("/api/v1/tasks", headers=headers, json=payload)
        assert first.status_code == 202, first.text
        assert first.headers.get("X-Idempotency-Replayed") == "false"
        task_id = first.json()["task_id"]
        second = client.post("/api/v1/tasks", headers=headers, json=payload)
        assert second.status_code == 202, second.text
        assert second.headers.get("X-Idempotency-Replayed") == "true"
        assert second.json()["task_id"] == task_id
        assert second.json() == first.json()
        conflict = client.post(
            "/api/v1/tasks",
            headers=headers,
            json={
                "input": "Summarize conversion risks from the private KB",
                "background": False,
            },
        )
        assert conflict.status_code == 409, conflict.text
        finished = _wait_for_status(client, _headers(tenant["api_key"]), task_id, {"completed"})
        assert finished["status"] == "completed"
        assert calls["n"] == 1
        assert _task_count(tenant["id"]) == 1


def test_background_hitl_pause_and_resume() -> None:
    with TestClient(create_app()) as client:
        tenant = _create_tenant(client, "Background HITL Co")
        headers = _headers(tenant["api_key"])
        started = client.post(
            "/api/v1/tasks",
            headers=headers,
            json={"input": HITL_PROMPT, "background": True},
        )
        assert started.status_code == 202, started.text
        task_id = started.json()["task_id"]
        paused = _wait_for_status(client, headers, task_id, {"awaiting_human"})
        assert paused["status"] == "awaiting_human"
        resumed = client.post(f"/api/v1/tasks/{task_id}/resume", headers=headers, json={})
        assert resumed.status_code == 200, resumed.text
        assert resumed.json()["status"] == "completed"


def test_background_completed_webhook() -> None:
    sender = RecordingSender()
    set_webhook_sender(sender)
    with TestClient(create_app()) as client:
        tenant = _create_tenant(client, "Background Webhook Co")
        headers = _headers(tenant["api_key"])
        hook = client.post(
            f"/api/v1/tenants/{tenant['id']}/webhooks",
            headers=headers,
            json={"url": PUBLIC_URL, "events": ["task.completed"]},
        )
        assert hook.status_code == 200, hook.text
        started = client.post(
            "/api/v1/tasks",
            headers=headers,
            json={
                "input": "Summarize conversion risks from the private KB",
                "background": True,
            },
        )
        assert started.status_code == 202, started.text
        _wait_for_status(client, headers, started.json()["task_id"], {"completed"})
        flush_webhook_deliveries(timeout_s=8.0)
        deliveries = client.get(
            f"/api/v1/tenants/{tenant['id']}/webhooks/{hook.json()['id']}/deliveries",
            headers=headers,
        )
        assert deliveries.status_code == 200, deliveries.text
        rows = deliveries.json()["deliveries"]
        completed_rows = [row for row in rows if row["event_type"] == "task.completed"]
        assert completed_rows
        assert completed_rows[0]["status"] == "delivered"
        assert sender.calls


def test_stream_rejects_background_true() -> None:
    with TestClient(create_app()) as client:
        tenant = _create_tenant(client, "Background Stream Co")
        resp = client.post(
            "/api/v1/tasks/stream",
            headers=_headers(tenant["api_key"]),
            json={
                "input": "Summarize conversion risks from the private KB",
                "background": True,
            },
        )
        assert resp.status_code == 422, resp.text
        assert resp.json()["detail"] == "background=true is not supported on /tasks/stream"


@pytest.mark.asyncio
async def test_cancel_queued_and_running_background_tasks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("PROAGENT_BG_MAX_CONCURRENCY", "1")
    get_settings.cache_clear()
    reset_services()
    llm = _BlockingPlanLLM(THREE_STEP_PLAN)
    get_services().orchestrator.llm = llm
    app = create_app()
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        tenant = (
            await client.post(
                "/api/v1/tenants",
                headers=ADMIN,
                json={"name": "Background Cancel Co", "tone": "concise"},
            )
        ).json()
        headers = _headers(tenant["api_key"])
        first = await client.post(
            "/api/v1/tasks",
            headers=headers,
            json={"input": "Run a three step plan", "background": True},
        )
        assert first.status_code == 202, first.text
        running_id = first.json()["task_id"]
        await asyncio.wait_for(llm.started.wait(), timeout=5.0)
        running = await client.get(f"/api/v1/tasks/{running_id}", headers=headers)
        assert running.status_code == 200, running.text
        assert running.json()["status"] in {"queued", "running"}

        second = await client.post(
            "/api/v1/tasks",
            headers=headers,
            json={"input": "Queued behind the first run", "background": True},
        )
        assert second.status_code == 202, second.text
        queued_id = second.json()["task_id"]
        queued = await client.get(f"/api/v1/tasks/{queued_id}", headers=headers)
        assert queued.status_code == 200, queued.text
        assert queued.json()["status"] == "queued"

        cancel_queued = await client.post(
            f"/api/v1/tasks/{queued_id}/cancel",
            headers=headers,
            json={"reason": "drop queued work"},
        )
        assert cancel_queued.status_code == 200, cancel_queued.text
        canceled_queued = await _await_status(
            client, headers, queued_id, {"canceled"}
        )
        assert canceled_queued["status"] == "canceled"
        assert llm.planner_calls == 1

        cancel_running = await client.post(
            f"/api/v1/tasks/{running_id}/cancel",
            headers=headers,
            json={"reason": "stop running work"},
        )
        assert cancel_running.status_code == 200, cancel_running.text
        llm.release.set()
        canceled_running = await _await_status(
            client, headers, running_id, {"canceled"}
        )
        assert canceled_running["status"] == "canceled"
        assert _task_row(queued_id)["status"] == "canceled"
        assert _task_row(running_id)["status"] == "canceled"


@pytest.mark.asyncio
async def test_bounded_concurrency_and_queue_full_429(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("PROAGENT_BG_MAX_CONCURRENCY", "1")
    monkeypatch.setenv("PROAGENT_BG_MAX_QUEUE", "2")
    get_settings.cache_clear()
    reset_services()
    llm = _BlockingPlanLLM(THREE_STEP_PLAN)
    get_services().orchestrator.llm = llm
    app = create_app()
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        tenant = (
            await client.post(
                "/api/v1/tenants",
                headers=ADMIN,
                json={"name": "Background Queue Co", "tone": "concise"},
            )
        ).json()
        headers = _headers(tenant["api_key"], "queue-full-key")
        first = await client.post(
            "/api/v1/tasks",
            headers=_headers(tenant["api_key"]),
            json={"input": "Run a three step plan", "background": True},
        )
        assert first.status_code == 202, first.text
        await asyncio.wait_for(llm.started.wait(), timeout=5.0)
        snap = get_services().background.snapshot()
        assert snap["max_concurrency"] == 1
        assert snap["max_queue"] == 2
        assert snap["active_count"] == 1
        second = await client.post(
            "/api/v1/tasks",
            headers=_headers(tenant["api_key"]),
            json={"input": "Second background task", "background": True},
        )
        assert second.status_code == 202, second.text
        snap = get_services().background.snapshot()
        assert snap["queued_count"] + snap["active_count"] == 2
        full = await client.post(
            "/api/v1/tasks",
            headers=headers,
            json={"input": "Third background task", "background": True},
        )
        assert full.status_code == 429, full.text
        assert full.json()["detail"] == "background task queue is full"
        retry = await client.post(
            "/api/v1/tasks",
            headers=headers,
            json={"input": "Third background task", "background": True},
        )
        assert retry.status_code == 429, retry.text
        llm.release.set()
        await get_services().background.wait_idle(timeout_s=8.0)
        accepted = await client.post(
            "/api/v1/tasks",
            headers=headers,
            json={"input": "Third background task", "background": True},
        )
        assert accepted.status_code == 202, accepted.text
        await get_services().background.wait_idle(timeout_s=8.0)
        assert _task_row(accepted.json()["task_id"])["status"] == "completed"


@pytest.mark.asyncio
async def test_background_runner_shutdown_cancels_inflight(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("PROAGENT_BG_MAX_CONCURRENCY", "1")
    get_settings.cache_clear()
    reset_services()
    llm = _BlockingPlanLLM(THREE_STEP_PLAN)
    get_services().orchestrator.llm = llm
    app = create_app()
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        tenant = (
            await client.post(
                "/api/v1/tenants",
                headers=ADMIN,
                json={"name": "Background Shutdown Co", "tone": "concise"},
            )
        ).json()
        headers = _headers(tenant["api_key"])
        started = await client.post(
            "/api/v1/tasks",
            headers=headers,
            json={"input": "Run a three step plan", "background": True},
        )
        assert started.status_code == 202, started.text
        task_id = started.json()["task_id"]
        await asyncio.wait_for(llm.started.wait(), timeout=5.0)
        shutdown = asyncio.create_task(
            get_services().background.shutdown(timeout_s=5.0)
        )
        await asyncio.sleep(0.05)
        llm.release.set()
        await asyncio.wait_for(shutdown, timeout=6.0)
        row = _task_row(task_id)
        assert row["status"] in {"canceled", "completed"}
        snap = get_services().background.snapshot()
        assert snap["active_count"] == 0
        assert snap["queued_count"] == 0
