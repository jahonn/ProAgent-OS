"""Real-time SSE task execution streaming."""

from __future__ import annotations

import asyncio
import json
from typing import Any, Dict, List, Optional

import pytest
from fastapi.testclient import TestClient

from proagent_os.config import get_settings
from proagent_os.harness.events import (
    EventEmitter,
    format_sse,
    iter_sse_frames,
    sanitize_error_message,
)
from proagent_os.llm.base import LLMMessage, LLMResponse
from proagent_os.llm.mock import MOCK_HITL_DEMO_MARKER
from proagent_os.main import create_app
from proagent_os.rbac import Role, set_tenant_role
from proagent_os.services import get_services, reset_services

ADMIN = {"Authorization": "Bearer test-admin-key"}
HITL_PROMPT = "Pause this run for human approval before continuing. " + MOCK_HITL_DEMO_MARKER
SECRET = "sk-ssestreamsecret99"
BEARER = "Bearer tok_sse_stream_secret"

FANIN_PLAN = {
    "steps": [
        {"id": "s1", "agent": "researcher", "goal": "Fetch alpha"},
        {"id": "s2", "agent": "researcher", "goal": "Fetch beta"},
        {
            "id": "s3",
            "agent": "analyst",
            "goal": "Merge alpha and beta",
            "depends_on": ["s1", "s2"],
        },
    ],
    "summary": "fan-in",
}


def _client() -> TestClient:
    return TestClient(create_app())


def _create_tenant(client: TestClient, name: str = "SSE Co") -> dict:
    resp = client.post("/api/v1/tenants", headers=ADMIN, json={"name": name, "tone": "concise"})
    assert resp.status_code == 200, resp.text
    return resp.json()


def _headers(api_key: str) -> dict:
    return {"Authorization": f"Bearer {api_key}"}


def _parse_sse(raw: str) -> List[Dict[str, Any]]:
    events: List[Dict[str, Any]] = []
    blocks = raw.replace("\r\n", "\n").split("\n\n")
    for block in blocks:
        if not block.strip():
            continue
        lines = block.split("\n")
        if all(line.startswith(":") or not line.strip() for line in lines):
            continue
        item: Dict[str, Any] = {"id": None, "event": None, "data": None, "raw": block}
        data_lines: List[str] = []
        id_count = 0
        event_count = 0
        for line in lines:
            if line.startswith(":"):
                continue
            if line.startswith("id:"):
                id_count += 1
                item["id"] = int(line.split(":", 1)[1].strip())
            elif line.startswith("event:"):
                event_count += 1
                item["event"] = line.split(":", 1)[1].strip()
            elif line.startswith("data:"):
                data_lines.append(line.split(":", 1)[1].lstrip())
        assert id_count == 1, f"interleaved or missing id in frame: {block!r}"
        assert event_count == 1, f"interleaved or missing event in frame: {block!r}"
        assert data_lines, f"missing data in frame: {block!r}"
        item["data"] = json.loads("\n".join(data_lines))
        events.append(item)
    return events


def _read_stream(client: TestClient, headers: dict, payload: dict) -> tuple[Any, str, List[Dict[str, Any]]]:
    with client.stream("POST", "/api/v1/tasks/stream", headers=headers, json=payload) as resp:
        body = "".join(resp.iter_text())
        events = _parse_sse(body) if resp.status_code == 200 else []
        return resp, body, events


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


class _FanInLLM:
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
        if tools:
            goal = _goal_from_user(user)
            await asyncio.sleep(0.02)
            return LLMResponse(content=f"done:{goal}", model="sse-fanin")
        if "aggregator" in system or "synthesize" in system:
            return LLMResponse(content="aggregated fan-in", model="sse-fanin")
        return LLMResponse(content=json.dumps(FANIN_PLAN), model="sse-fanin")


class _BoomLLM:
    async def chat(self, messages: List[LLMMessage], **kwargs: Any) -> LLMResponse:
        del messages, kwargs
        raise RuntimeError(f"planner exploded {SECRET}\nTraceback (most recent call last):\n  File boom.py")


def test_stream_mock_lifecycle_matches_persisted_task():
    client = _client()
    tenant = _create_tenant(client)
    headers = _headers(tenant["api_key"])
    resp, body, events = _read_stream(
        client,
        headers,
        {"input": "Summarize conversion risks from the private KB", "session_id": "sess_sse_1"},
    )
    assert resp.status_code == 200, body
    assert "text/event-stream" in (resp.headers.get("content-type") or "")
    assert resp.headers.get("cache-control") == "no-cache"
    assert resp.headers.get("x-accel-buffering") == "no"
    assert events, body
    ids = [item["id"] for item in events]
    assert ids == list(range(1, len(ids) + 1))
    names = [item["event"] for item in events]
    assert names[0] == "task.started"
    assert "plan.created" in names
    assert "step.started" in names
    assert "step.completed" in names
    assert names[-1] == "task.completed"
    started = events[0]["data"]
    assert started["tenant_id"] == tenant["id"]
    assert started["session_id"] == "sess_sse_1"
    task_id = started["task_id"]
    plan = next(item for item in events if item["event"] == "plan.created")
    assert plan["data"]["step_count"] >= 1
    assert plan["data"]["replan_round"] == 0
    assert isinstance(plan["data"]["waves"], list)
    completed = events[-1]["data"]
    assert completed["task_id"] == task_id
    assert completed["status"] == "completed"
    assert completed.get("answer") or completed.get("result")
    detail = client.get(f"/api/v1/tasks/{task_id}", headers=headers)
    assert detail.status_code == 200, detail.text
    row = detail.json()
    assert row["id"] == task_id
    assert row["status"] == "completed"
    assert row["session_id"] == "sess_sse_1"
    assert row["result"]


def test_stream_auth_and_rbac_match_create_task():
    client = _client()
    tenant = _create_tenant(client, "SSE Auth Co")
    payload = {"input": "hello"}
    missing = client.post("/api/v1/tasks/stream", json=payload)
    assert missing.status_code == 401
    invalid = client.post(
        "/api/v1/tasks/stream",
        headers=_headers("pk_not_a_real_key"),
        json=payload,
    )
    assert invalid.status_code == 401
    admin = client.post("/api/v1/tasks/stream", headers=ADMIN, json=payload)
    assert admin.status_code == 400
    set_tenant_role(tenant["id"], Role.TENANT_READONLY.value)
    readonly = client.post(
        "/api/v1/tasks/stream",
        headers=_headers(tenant["api_key"]),
        json=payload,
    )
    assert readonly.status_code == 403
    create_readonly = client.post(
        "/api/v1/tasks",
        headers=_headers(tenant["api_key"]),
        json=payload,
    )
    assert create_readonly.status_code == 403


def test_stream_hitl_pause_is_terminal():
    client = _client()
    tenant = _create_tenant(client, "SSE HITL Co")
    headers = _headers(tenant["api_key"])
    resp, body, events = _read_stream(client, headers, {"input": HITL_PROMPT})
    assert resp.status_code == 200, body
    names = [item["event"] for item in events]
    assert names[0] == "task.started"
    assert "hitl.paused" in names
    assert names[-1] == "hitl.paused"
    assert "task.completed" not in names
    paused = events[-1]["data"]
    assert paused["tool"] == "request_run_approval"
    assert paused["task_id"]
    preview = paused.get("preview")
    assert isinstance(preview, dict)
    assert preview.get("summary")
    detail = client.get(f"/api/v1/tasks/{paused['task_id']}", headers=headers)
    assert detail.status_code == 200
    assert detail.json()["status"] == "awaiting_human"
    tool_events = [item for item in events if item["event"] == "tool.called"]
    assert any(item["data"].get("hitl_paused") is True for item in tool_events)


def test_stream_guardrail_deny_emits_rule_and_reason(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("PROAGENT_TOOL_DENY_PATTERNS", "clock")
    client = _client()
    tenant = _create_tenant(client, "SSE Guard Co")
    headers = _headers(tenant["api_key"])
    resp, body, events = _read_stream(
        client,
        headers,
        {"input": "Summarize conversion risks from the private KB"},
    )
    assert resp.status_code == 200, body
    triggered = [item for item in events if item["event"] == "guardrail.triggered"]
    assert triggered, body
    deny = triggered[0]["data"]
    assert deny["tool"] == "clock"
    assert deny["action"] == "deny"
    assert deny.get("rule")
    assert deny.get("reason")
    assert events[-1]["event"] == "task.completed"


def test_stream_parallel_dag_waves_emit_complete_frames(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("PROAGENT_DAG_MAX_CONCURRENCY", "2")
    get_settings.cache_clear()
    reset_services()
    svc = get_services()
    svc.orchestrator.llm = _FanInLLM()
    svc.orchestrator.dag_max_concurrency = 2
    client = _client()
    tenant = _create_tenant(client, "SSE DAG Co")
    headers = _headers(tenant["api_key"])
    resp, body, events = _read_stream(client, headers, {"input": "Run the fan-in plan"})
    assert resp.status_code == 200, body
    assert events[-1]["event"] == "task.completed"
    started = [item for item in events if item["event"] == "step.started"]
    finished = [item for item in events if item["event"] == "step.completed"]
    assert len(started) == 3
    assert len(finished) == 3
    started_ids = {item["data"]["step_id"] for item in started}
    assert started_ids == {"s1", "s2", "s3"}
    parallel = [
        item
        for item in started
        if item["data"].get("parallel_wave_size", 1) > 1
    ]
    assert parallel
    ids = [item["id"] for item in events]
    assert ids == sorted(ids)
    assert len(ids) == len(set(ids))


def test_stream_redacts_secrets_in_payloads():
    client = _client()
    tenant = _create_tenant(client, "SSE Secret Co")
    headers = _headers(tenant["api_key"])
    prompt = f"Look up {SECRET} and {BEARER} in the private KB"
    resp, body, events = _read_stream(client, headers, {"input": prompt})
    assert resp.status_code == 200, body
    assert SECRET not in body
    assert "tok_sse_stream_secret" not in body
    encoded = json.dumps(events, ensure_ascii=False)
    assert SECRET not in encoded
    assert BEARER not in encoded
    assert events[-1]["event"] == "task.completed"


def test_non_streaming_create_task_unchanged():
    client = _client()
    tenant = _create_tenant(client, "SSE Compat Co")
    headers = _headers(tenant["api_key"])
    created = client.post(
        "/api/v1/tasks",
        headers=headers,
        json={"input": "Summarize conversion risks from the private KB"},
    )
    assert created.status_code == 200, created.text
    assert "application/json" in (created.headers.get("content-type") or "")
    body = created.json()
    assert body["status"] == "completed"
    assert body["task_id"]
    assert "result" in body
    assert "plan" in body
    assert "trace" in body
    detail = client.get(f"/api/v1/tasks/{body['task_id']}", headers=headers)
    assert detail.status_code == 200
    assert detail.json()["status"] == "completed"


def test_stream_failure_emits_sanitized_task_failed():
    client = _client()
    tenant = _create_tenant(client, "SSE Fail Co")
    headers = _headers(tenant["api_key"])
    svc = get_services()
    svc.orchestrator.llm = _BoomLLM()
    resp, body, events = _read_stream(client, headers, {"input": "this will fail"})
    assert resp.status_code == 200, body
    assert events[-1]["event"] == "task.failed"
    error = events[-1]["data"]["error"]
    assert SECRET not in error
    assert "Traceback" not in error
    assert "RuntimeError" in error


@pytest.mark.asyncio
async def test_sse_heartbeat_and_redaction_helpers():
    emitter = EventEmitter("task_hb", maxsize=8)
    await emitter.emit(
        "task.started",
        {"api_key": SECRET, "note": BEARER, "tenant_id": "ten_x"},
        task_id="task_hb",
    )

    async def _close_later() -> None:
        await asyncio.sleep(0.12)
        await emitter.emit("task.completed", {"status": "completed", "answer": "ok"})
        await emitter.close()

    closer = asyncio.create_task(_close_later())
    frames: List[str] = []
    async for frame in iter_sse_frames(emitter, heartbeat_s=0.05):
        frames.append(frame)
    await closer
    joined = "".join(frames)
    assert ": keepalive" in joined
    assert SECRET not in joined
    assert "tok_sse_stream_secret" not in joined
    events = _parse_sse(joined)
    assert events[0]["event"] == "task.started"
    assert events[0]["data"]["api_key"] == "[redacted]"
    assert events[-1]["event"] == "task.completed"
    sanitized = sanitize_error_message(RuntimeError(f"boom {SECRET}\nTraceback\nFile x"))
    assert SECRET not in sanitized
    assert "Traceback" not in sanitized


@pytest.mark.asyncio
async def test_event_emitter_monotonic_ids_and_zero_sink_noop():
    emitter = EventEmitter(maxsize=4)
    first = await emitter.emit("task.started", {"tenant_id": "ten"})
    second = await emitter.emit("plan.created", {"step_count": 2, "replan_round": 0, "waves": [[0], [1]]})
    assert first is not None and second is not None
    assert first.id == 1
    assert second.id == 2
    text = format_sse(first)
    assert text.startswith("id: 1\n")
    assert "event: task.started\n" in text
    assert text.endswith("\n\n")
    await emitter.close()
