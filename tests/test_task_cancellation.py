"""Cooperative task cancellation: API, HITL fence, SSE, webhooks, and audit."""

from __future__ import annotations

import asyncio
import json
from typing import Any, Dict, List, Optional

import pytest
from fastapi.testclient import TestClient
from httpx import ASGITransport, AsyncClient

from proagent_os.db import get_db, new_id, utcnow
from proagent_os.harness.cancellation import (
    TaskCanceledError,
    is_cancel_requested,
    raise_if_canceled,
    register_active_task,
    request_task_cancellation,
    unregister_active_task,
)
from proagent_os.harness.webhooks import (
    flush_webhook_deliveries,
    set_webhook_sender,
    WebhookSendResult,
)
from proagent_os.llm.base import LLMMessage, LLMResponse
from proagent_os.llm.mock import MOCK_HITL_DEMO_MARKER
from proagent_os.main import create_app
from proagent_os.migrations import apply_migrations
from proagent_os.rbac import set_tenant_role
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

DIAMOND_PLAN = {
    "steps": [
        {"id": "s1", "agent": "researcher", "goal": "Root work"},
        {
            "id": "s2",
            "agent": "researcher",
            "goal": "Left branch",
            "depends_on": ["s1"],
        },
        {
            "id": "s3",
            "agent": "analyst",
            "goal": "Right branch",
            "depends_on": ["s1"],
        },
        {
            "id": "s4",
            "agent": "analyst",
            "goal": "Join",
            "depends_on": ["s2", "s3"],
        },
    ],
    "summary": "diamond",
}


def _client() -> TestClient:
    return TestClient(create_app())


def _headers(api_key: str) -> dict:
    return {"Authorization": f"Bearer {api_key}"}


def _create_tenant(client: TestClient, name: str = "Cancel Co") -> dict:
    resp = client.post(
        "/api/v1/tenants",
        headers=ADMIN,
        json={"name": name, "tone": "concise"},
    )
    assert resp.status_code == 200, resp.text
    return resp.json()


def _pause_task(client: TestClient, headers: dict) -> str:
    started = client.post(
        "/api/v1/tasks",
        headers=headers,
        json={"input": HITL_PROMPT},
    )
    assert started.status_code == 200, started.text
    body = started.json()
    assert body["status"] == "awaiting_human"
    return body["task_id"]


def _task_row(task_id: str) -> dict:
    row = get_db().fetchone("SELECT * FROM tasks WHERE id=?", (task_id,))
    assert row is not None
    return row


def _audit_types(task_id: str) -> List[str]:
    rows = get_db().fetchall(
        "SELECT event_type FROM task_audit_events WHERE task_id=? ORDER BY created_at ASC",
        (task_id,),
    )
    return [str(row["event_type"]) for row in rows]


def _insert_terminal_task(tenant_id: str, status: str) -> str:
    task_id = new_id("task")
    now = utcnow()
    get_db().insert(
        "tasks",
        {
            "id": task_id,
            "tenant_id": tenant_id,
            "conversation_id": None,
            "session_id": "",
            "status": status,
            "input": "already finished",
            "plan_json": "[]",
            "result": "done",
            "trace_json": "[]",
            "created_at": now,
            "updated_at": now,
        },
    )
    return task_id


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
        self.tool_rounds = 0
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
            return LLMResponse(content=json.dumps(self.plan), model="cancel-block")
        if "aggregator" in system or "synthesize" in system:
            self.aggregator_calls += 1
            return LLMResponse(content="should not aggregate after cancel", model="cancel-block")
        goal = _goal_from_user(user) or "step"
        self.specialist_calls.append(goal)
        if tools:
            self.tool_rounds += 1
        if not self.started.is_set():
            self.started.set()
            await self.release.wait()
        return LLMResponse(content=f"done:{goal}", model="cancel-block")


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


def _install_sender(sender: RecordingSender) -> RecordingSender:
    set_webhook_sender(sender)
    return sender


def _register_webhook(client: TestClient, tenant: dict, events: List[str]) -> dict:
    resp = client.post(
        f"/api/v1/tenants/{tenant['id']}/webhooks",
        headers=_headers(tenant["api_key"]),
        json={"url": PUBLIC_URL, "events": events, "secret": "whsec_cancel_secret_value"},
    )
    assert resp.status_code == 200, resp.text
    return resp.json()


def _deliveries(client: TestClient, tenant: dict, webhook_id: str) -> list:
    flush_webhook_deliveries(timeout_s=8.0)
    resp = client.get(
        f"/api/v1/tenants/{tenant['id']}/webhooks/{webhook_id}/deliveries",
        headers=_headers(tenant["api_key"]),
    )
    assert resp.status_code == 200, resp.text
    return resp.json()["deliveries"]


def _parse_sse(raw: str) -> List[Dict[str, Any]]:
    events: List[Dict[str, Any]] = []
    for block in raw.replace("\r\n", "\n").split("\n\n"):
        if not block.strip():
            continue
        item: Dict[str, Any] = {"event": None, "data": None}
        data_lines: List[str] = []
        for line in block.split("\n"):
            if line.startswith("event:"):
                item["event"] = line.split(":", 1)[1].strip()
            elif line.startswith("data:"):
                data_lines.append(line.split(":", 1)[1].lstrip())
        if data_lines:
            item["data"] = json.loads("\n".join(data_lines))
        if item["event"]:
            events.append(item)
    return events


async def _wait_until(predicate, *, timeout_s: float = 5.0) -> None:
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout_s
    while loop.time() < deadline:
        if predicate():
            return
        await asyncio.sleep(0.02)
    raise AssertionError("condition not reached before timeout")


def test_migration_0018_schema_and_idempotency() -> None:
    db = get_db()
    cols = {row["name"]: row for row in db.fetchall("PRAGMA table_info(task_cancellations)")}
    assert set(cols) == {
        "tenant_id",
        "task_id",
        "requested_at",
        "canceled_at",
        "reason",
        "requested_by",
    }
    assert cols["tenant_id"]["pk"] == 1
    assert cols["task_id"]["pk"] == 2
    assert cols["requested_at"]["notnull"] == 1
    indexes = {row["name"] for row in db.fetchall("PRAGMA index_list(task_cancellations)")}
    assert "idx_task_cancellations_task" in indexes
    versions = [
        row["version"]
        for row in db.fetchall("SELECT version FROM schema_migrations ORDER BY version")
    ]
    assert versions[-1] == 26
    assert (
        db.fetchone("SELECT name FROM schema_migrations WHERE version=18")["name"]
        == "0018_task_cancellation"
    )
    with db.connect() as conn:
        again = apply_migrations(conn)
    assert again == []


def test_cancel_awaiting_human_fences_hitl_resume_and_reject() -> None:
    with _client() as client:
        tenant = _create_tenant(client, "HITL Cancel Co")
        headers = _headers(tenant["api_key"])
        task_id = _pause_task(client, headers)
        canceled = client.post(
            f"/api/v1/tasks/{task_id}/cancel",
            headers=headers,
            json={"reason": "  operator stop  "},
        )
        assert canceled.status_code == 200, canceled.text
        body = canceled.json()
        assert body["status"] == "canceled"
        assert body["canceled"] is True
        assert body.get("idempotent") is not True
        row = _task_row(task_id)
        assert row["status"] == "canceled"
        assert row["pending_action_json"] in {"{}", ""}
        assert row["hitl_checkpoint_json"] in {"{}", ""}
        record = get_db().fetchone(
            "SELECT reason, canceled_at FROM task_cancellations WHERE task_id=?",
            (task_id,),
        )
        assert record is not None
        assert record["reason"] == "operator stop"
        assert record["canceled_at"]
        resume = client.post(f"/api/v1/tasks/{task_id}/resume", headers=headers, json={})
        assert resume.status_code == 409, resume.text
        reject = client.post(f"/api/v1/tasks/{task_id}/reject", headers=headers, json={})
        assert reject.status_code == 409, reject.text
        assert _task_row(task_id)["status"] == "canceled"


def test_idempotent_repeat_cancel_and_audit() -> None:
    with _client() as client:
        tenant = _create_tenant(client, "Idem Cancel Co")
        headers = _headers(tenant["api_key"])
        task_id = _pause_task(client, headers)
        first = client.post(f"/api/v1/tasks/{task_id}/cancel", headers=headers, json={})
        assert first.status_code == 200, first.text
        second = client.post(
            f"/api/v1/tasks/{task_id}/cancel",
            headers=headers,
            json={"reason": "again"},
        )
        assert second.status_code == 200, second.text
        assert second.json()["status"] == "canceled"
        assert second.json()["canceled"] is True
        assert second.json()["idempotent"] is True
        types = _audit_types(task_id)
        assert types.count("task.canceled") == 1
        assert "task.cancel_requested" not in types


def test_cancel_completed_and_failed_conflict() -> None:
    with _client() as client:
        tenant = _create_tenant(client, "Terminal Cancel Co")
        headers = _headers(tenant["api_key"])
        ran = client.post(
            "/api/v1/tasks",
            headers=headers,
            json={"input": "Summarize conversion risks from the private KB"},
        )
        assert ran.status_code == 200, ran.text
        assert ran.json()["status"] == "completed"
        completed_id = ran.json()["task_id"]
        conflict = client.post(
            f"/api/v1/tasks/{completed_id}/cancel",
            headers=headers,
            json={},
        )
        assert conflict.status_code == 409, conflict.text
        failed_id = _insert_terminal_task(tenant["id"], "failed")
        failed = client.post(
            f"/api/v1/tasks/{failed_id}/cancel",
            headers=headers,
            json={},
        )
        assert failed.status_code == 409, failed.text
        rejected_id = _insert_terminal_task(tenant["id"], "cancelled")
        rejected = client.post(
            f"/api/v1/tasks/{rejected_id}/cancel",
            headers=headers,
            json={},
        )
        assert rejected.status_code == 409, rejected.text


def test_cancel_reason_length_validation() -> None:
    with _client() as client:
        tenant = _create_tenant(client, "Reason Cancel Co")
        headers = _headers(tenant["api_key"])
        task_id = _pause_task(client, headers)
        too_long = client.post(
            f"/api/v1/tasks/{task_id}/cancel",
            headers=headers,
            json={"reason": "x" * 501},
        )
        assert too_long.status_code == 422, too_long.text
        assert _task_row(task_id)["status"] == "awaiting_human"
        ok = client.post(
            f"/api/v1/tasks/{task_id}/cancel",
            headers=headers,
            json={"reason": "x" * 500},
        )
        assert ok.status_code == 200, ok.text
        assert ok.json()["status"] == "canceled"


def test_cancel_cross_tenant_404_and_rbac() -> None:
    with _client() as client:
        owner = _create_tenant(client, "Owner Cancel Co")
        other = _create_tenant(client, "Other Cancel Co")
        owner_headers = _headers(owner["api_key"])
        task_id = _pause_task(client, owner_headers)
        missing = client.post(
            "/api/v1/tasks/task_missing/cancel",
            headers=owner_headers,
            json={},
        )
        assert missing.status_code == 404, missing.text
        crossed = client.post(
            f"/api/v1/tasks/{task_id}/cancel",
            headers=_headers(other["api_key"]),
            json={},
        )
        assert crossed.status_code == 404, crossed.text
        admin = client.post(
            f"/api/v1/tasks/{task_id}/cancel",
            headers=ADMIN,
            json={},
        )
        assert admin.status_code == 400, admin.text
        set_tenant_role(owner["id"], "tenant_readonly")
        readonly = client.post(
            f"/api/v1/tasks/{task_id}/cancel",
            headers=owner_headers,
            json={},
        )
        assert readonly.status_code == 403, readonly.text
        set_tenant_role(owner["id"], "tenant_approver")
        approver = client.post(
            f"/api/v1/tasks/{task_id}/cancel",
            headers=owner_headers,
            json={},
        )
        assert approver.status_code == 403, approver.text
        set_tenant_role(owner["id"], "tenant_runner")
        runner = client.post(
            f"/api/v1/tasks/{task_id}/cancel",
            headers=owner_headers,
            json={},
        )
        assert runner.status_code == 200, runner.text
        assert runner.json()["status"] == "canceled"


def test_webhook_task_canceled_and_idempotent_repeat_does_not_refire() -> None:
    sender = _install_sender(RecordingSender())
    with _client() as client:
        tenant = _create_tenant(client, "Webhook Cancel Co")
        headers = _headers(tenant["api_key"])
        hook = _register_webhook(client, tenant, ["task.canceled"])
        task_id = _pause_task(client, headers)
        canceled = client.post(
            f"/api/v1/tasks/{task_id}/cancel",
            headers=headers,
            json={"reason": "stop"},
        )
        assert canceled.status_code == 200, canceled.text
        rows = _deliveries(client, tenant, hook["id"])
        canceled_rows = [row for row in rows if row["event_type"] == "task.canceled"]
        assert len(canceled_rows) == 1
        assert canceled_rows[0]["status"] == "delivered"
        assert sender.calls
        payload = json.loads(sender.calls[-1]["body"].decode("utf-8"))
        assert payload["type"] == "task.canceled"
        repeat = client.post(f"/api/v1/tasks/{task_id}/cancel", headers=headers, json={})
        assert repeat.status_code == 200, repeat.text
        assert repeat.json()["idempotent"] is True
        rows_after = _deliveries(client, tenant, hook["id"])
        assert len([row for row in rows_after if row["event_type"] == "task.canceled"]) == 1


@pytest.mark.asyncio
async def test_cooperative_cancel_stops_remaining_steps_and_tools() -> None:
    llm = _BlockingPlanLLM(THREE_STEP_PLAN)
    reset_services()
    get_services().orchestrator.llm = llm
    app = create_app()
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        tenant_resp = await client.post(
            "/api/v1/tenants",
            headers=ADMIN,
            json={"name": "Inflight Cancel Co", "tone": "concise"},
        )
        tenant = tenant_resp.json()
        headers = _headers(tenant["api_key"])
        run = asyncio.create_task(
            client.post(
                "/api/v1/tasks",
                headers=headers,
                json={"input": "Run a three step plan"},
            )
        )
        await asyncio.wait_for(llm.started.wait(), timeout=5.0)
        await _wait_until(
            lambda: get_db().fetchone(
                "SELECT id FROM tasks WHERE tenant_id=? AND status='running'",
                (tenant["id"],),
            )
            is not None
        )
        task_id = get_db().fetchone(
            "SELECT id FROM tasks WHERE tenant_id=?",
            (tenant["id"],),
        )["id"]
        cancel = await client.post(
            f"/api/v1/tasks/{task_id}/cancel",
            headers=headers,
            json={"reason": "halt remaining work"},
        )
        assert cancel.status_code == 200, cancel.text
        assert cancel.json()["cancel_requested"] is True
        llm.release.set()
        finished = await asyncio.wait_for(run, timeout=8.0)
        assert finished.status_code == 200, finished.text
        body = finished.json()
        assert body["status"] == "canceled"
        assert body["canceled"] is True
        row = _task_row(task_id)
        assert row["status"] == "canceled"
        assert llm.specialist_calls == ["First specialist step"]
        assert llm.aggregator_calls == 0
        assert "task.cancel_requested" in _audit_types(task_id)
        assert "task.canceled" in _audit_types(task_id)


@pytest.mark.asyncio
async def test_cooperative_cancel_stops_later_dag_wave(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PROAGENT_DAG_MAX_CONCURRENCY", "2")
    from proagent_os.config import get_settings

    get_settings.cache_clear()
    reset_services()
    llm = _BlockingPlanLLM(DIAMOND_PLAN)
    get_services().orchestrator.llm = llm
    app = create_app()
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        tenant = (
            await client.post(
                "/api/v1/tenants",
                headers=ADMIN,
                json={"name": "DAG Cancel Co", "tone": "concise"},
            )
        ).json()
        headers = _headers(tenant["api_key"])
        run = asyncio.create_task(
            client.post(
                "/api/v1/tasks",
                headers=headers,
                json={"input": "Run a diamond DAG"},
            )
        )
        await asyncio.wait_for(llm.started.wait(), timeout=5.0)
        await _wait_until(
            lambda: get_db().fetchone(
                "SELECT id FROM tasks WHERE tenant_id=?",
                (tenant["id"],),
            )
            is not None
        )
        task_id = get_db().fetchone(
            "SELECT id FROM tasks WHERE tenant_id=?",
            (tenant["id"],),
        )["id"]
        cancel = await client.post(
            f"/api/v1/tasks/{task_id}/cancel",
            headers=headers,
            json={"reason": "stop dag"},
        )
        assert cancel.status_code == 200, cancel.text
        llm.release.set()
        finished = await asyncio.wait_for(run, timeout=8.0)
        assert finished.status_code == 200, finished.text
        assert finished.json()["status"] == "canceled"
        assert _task_row(task_id)["status"] == "canceled"
        assert "Join" not in llm.specialist_calls
        assert llm.aggregator_calls == 0


@pytest.mark.asyncio
async def test_sse_stream_emits_terminal_task_canceled() -> None:
    llm = _BlockingPlanLLM(THREE_STEP_PLAN)
    reset_services()
    get_services().orchestrator.llm = llm
    app = create_app()
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        tenant = (
            await client.post(
                "/api/v1/tenants",
                headers=ADMIN,
                json={"name": "SSE Cancel Co", "tone": "concise"},
            )
        ).json()
        headers = _headers(tenant["api_key"])

        async def _collect() -> str:
            chunks: List[str] = []
            async with client.stream(
                "POST",
                "/api/v1/tasks/stream",
                headers=headers,
                json={"input": "Stream then cancel"},
            ) as resp:
                assert resp.status_code == 200
                async for piece in resp.aiter_text():
                    chunks.append(piece)
            return "".join(chunks)

        stream = asyncio.create_task(_collect())
        await asyncio.wait_for(llm.started.wait(), timeout=5.0)
        await _wait_until(
            lambda: get_db().fetchone(
                "SELECT id FROM tasks WHERE tenant_id=?",
                (tenant["id"],),
            )
            is not None
        )
        task_id = get_db().fetchone(
            "SELECT id FROM tasks WHERE tenant_id=?",
            (tenant["id"],),
        )["id"]
        cancel = await client.post(
            f"/api/v1/tasks/{task_id}/cancel",
            headers=headers,
            json={"reason": "stop stream"},
        )
        assert cancel.status_code == 200, cancel.text
        llm.release.set()
        raw = await asyncio.wait_for(stream, timeout=8.0)
        events = _parse_sse(raw)
        assert events, raw
        assert events[-1]["event"] == "task.canceled"
        assert events[-1]["data"]["status"] == "canceled"
        assert events[-1]["data"]["task_id"] == task_id
        assert _task_row(task_id)["status"] == "canceled"


def test_cancellation_helpers_registry_and_raise() -> None:
    with _client() as client:
        tenant = _create_tenant(client, "Helper Cancel Co")
        headers = _headers(tenant["api_key"])
        task_id = _pause_task(client, headers)
        register_active_task(tenant["id"], task_id)
        try:
            assert is_cancel_requested(tenant["id"], task_id) is False
            request_task_cancellation(
                tenant["id"], task_id, reason="helper", requested_by="tester"
            )
            assert is_cancel_requested(tenant["id"], task_id) is True
            with pytest.raises(TaskCanceledError) as caught:
                raise_if_canceled(tenant["id"], task_id)
            assert caught.value.task_id == task_id
            assert caught.value.reason == "helper"
        finally:
            unregister_active_task(tenant["id"], task_id)
