"""Run-scoped HITL tool approval grants (`scope: once | run`)."""

from __future__ import annotations

import json
import logging
import time
from typing import Any, Dict, List, Optional

import pytest
from fastapi.testclient import TestClient

from proagent_os.config import get_settings
from proagent_os.db import get_db, loads, new_id, utcnow
from proagent_os.harness.hitl import (
    STATUS_AWAITING_HUMAN,
    STATUS_COMPLETED,
    STATUS_RUNNING,
    TaskHitlService,
    grant_run_approval,
    normalize_approved_tools,
    public_approved_tools,
)
from proagent_os.llm.base import LLMMessage, LLMResponse, ToolCall
from proagent_os.main import create_app
from proagent_os.oidc import InvalidToken, set_token_verifier
from proagent_os.services import get_services, reset_services

ADMIN = {"Authorization": "Bearer test-admin-key"}


def _headers(api_key: str) -> dict:
    return {"Authorization": f"Bearer {api_key}"}


def _client() -> TestClient:
    return TestClient(create_app())


def _create_tenant(client: TestClient, name: str) -> dict:
    resp = client.post(
        "/api/v1/tenants",
        headers=ADMIN,
        json={"name": name, "tone": "concise"},
    )
    assert resp.status_code == 200, resp.text
    return resp.json()


def _tenant_row(api_key: str) -> str:
    tid = new_id("ten")
    get_db().insert(
        "tenants",
        {
            "id": tid,
            "name": "Run Grant Co",
            "api_key": api_key,
            "goals": "",
            "constraints": "",
            "tone": "professional",
            "created_at": utcnow(),
            "key_status": "active",
        },
    )
    return tid


def _seed_running_task(tenant_id: str) -> str:
    task_id = new_id("task")
    now = utcnow()
    get_db().insert(
        "tasks",
        {
            "id": task_id,
            "tenant_id": tenant_id,
            "conversation_id": None,
            "status": STATUS_RUNNING,
            "input": "Need human confirm",
            "plan_json": "[]",
            "result": "",
            "trace_json": "[]",
            "created_at": now,
            "updated_at": now,
            "pause_reason": "",
            "pending_action_json": "{}",
            "hitl_decision": "",
            "hitl_decided_at": "",
            "hitl_checkpoint_json": "{}",
        },
    )
    return task_id


def _spy_run(tool) -> List[Dict[str, Any]]:
    calls: List[Dict[str, Any]] = []
    original = tool.run

    async def wrapped(arguments, ctx):
        calls.append(
            {
                "arguments": dict(arguments) if isinstance(arguments, dict) else arguments,
                "task_id": getattr(ctx, "task_id", None),
            }
        )
        return await original(arguments, ctx)

    tool.run = wrapped
    return calls


def _tool_result_count(messages: List[LLMMessage], name: str) -> int:
    count = 0
    for message in messages:
        if message.role == "tool" and (message.name or "") == name:
            count += 1
    return count


class _RepeatToolLLM:
    """Planner → analyst calls ``tool_name`` until ``times`` observations exist."""

    def __init__(
        self,
        tool_name: str,
        arguments: Dict[str, Any],
        *,
        times: int = 2,
        call_prefix: str = "tc_repeat",
    ) -> None:
        self.tool_name = tool_name
        self.arguments = arguments
        self.times = times
        self.call_prefix = call_prefix
        self.tool_turns = 0

    async def chat(
        self,
        messages: List[LLMMessage],
        tools: Optional[List[Dict[str, Any]]] = None,
        tool_choice: Any = None,
    ) -> LLMResponse:
        if not tools:
            user = ""
            for message in messages:
                if message.role == "user" and message.content:
                    user = message.content
                    break
            if "Specialist results" in user:
                return LLMResponse(content="Final after repeated tool.", model="scripted")
            return LLMResponse(
                content=json.dumps(
                    {
                        "steps": [
                            {
                                "agent": "analyst",
                                "goal": "repeat gated tool",
                                "tools": [self.tool_name],
                            }
                        ],
                        "summary": "repeat",
                    }
                ),
                model="scripted",
            )
        seen = _tool_result_count(messages, self.tool_name)
        if seen >= self.times:
            return LLMResponse(content="Finished repeated tool calls.", model="scripted")
        self.tool_turns += 1
        return LLMResponse(
            content=None,
            model="scripted",
            tool_calls=[
                ToolCall(
                    id=f"{self.call_prefix}_{self.tool_turns}",
                    name=self.tool_name,
                    arguments=self.arguments,
                    raw_arguments="",
                )
            ],
        )


class _TwoToolLLM:
    """First call ``first``, then ``second``, then finish."""

    def __init__(
        self,
        first: str,
        first_args: Dict[str, Any],
        second: str,
        second_args: Dict[str, Any],
    ) -> None:
        self.first = first
        self.first_args = first_args
        self.second = second
        self.second_args = second_args
        self.turns = 0

    async def chat(
        self,
        messages: List[LLMMessage],
        tools: Optional[List[Dict[str, Any]]] = None,
        tool_choice: Any = None,
    ) -> LLMResponse:
        if not tools:
            user = ""
            for message in messages:
                if message.role == "user" and message.content:
                    user = message.content
                    break
            if "Specialist results" in user:
                return LLMResponse(content="Final after two tools.", model="scripted")
            return LLMResponse(
                content=json.dumps(
                    {
                        "steps": [
                            {
                                "agent": "analyst",
                                "goal": "two gated tools",
                                "tools": [self.first, self.second],
                            }
                        ],
                        "summary": "two",
                    }
                ),
                model="scripted",
            )
        self.turns += 1
        if _tool_result_count(messages, self.first) == 0:
            name, args, call_id = self.first, self.first_args, "tc_first"
        elif _tool_result_count(messages, self.second) == 0:
            name, args, call_id = self.second, self.second_args, "tc_second"
        else:
            return LLMResponse(content="Both tools finished.", model="scripted")
        return LLMResponse(
            content=None,
            model="scripted",
            tool_calls=[
                ToolCall(id=call_id, name=name, arguments=args, raw_arguments="")
            ],
        )


def _enable_clock_gate(monkeypatch: pytest.MonkeyPatch, *extra: str) -> Any:
    names = ",".join(("clock",) + extra)
    monkeypatch.setenv("PROAGENT_TOOL_APPROVAL_REQUIRED", names)
    get_settings.cache_clear()
    return reset_services()


def test_normalize_and_grant_helpers_drop_request_run_approval() -> None:
    assert normalize_approved_tools(
        ["clock", "clock", "request_run_approval", "kb_search", "!!!"]
    ) == ["clock", "kb_search"]
    granted = grant_run_approval(
        [],
        pending={
            "v": 1,
            "kind": "gated_tool",
            "tool": "request_run_approval",
            "tool_call_id": "tc1",
            "arguments": {"reason": "gate"},
            "proposed": {},
        },
        checkpoint={"tool_name": "request_run_approval"},
        scope="run",
    )
    assert granted == []
    manual = grant_run_approval(
        ["clock"],
        pending={"note": "manual"},
        checkpoint={},
        scope="run",
    )
    assert manual == ["clock"]
    assert public_approved_tools({"approved_tools": ["kb_search", "clock"]}) == [
        "clock",
        "kb_search",
    ]


@pytest.mark.asyncio
async def test_default_scope_once_pauses_second_clock_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    svc = _enable_clock_gate(monkeypatch)
    try:
        tid = _tenant_row("pk_grant_once")
        clock = svc.tools.get("clock")
        runs = _spy_run(clock)
        svc.orchestrator.llm = _RepeatToolLLM("clock", {}, times=2)
        paused = await svc.orchestrator.run_task(tid, "What time is it twice")
        assert paused["status"] == STATUS_AWAITING_HUMAN
        assert paused["pending_action"]["tool"] == "clock"
        assert runs == []

        with _client() as client:
            headers = _headers("pk_grant_once")
            resumed = client.post(
                f"/api/v1/tasks/{paused['task_id']}/resume",
                headers=headers,
                json={"note": "once"},
            )
            assert resumed.status_code == 200, resumed.text
            body = resumed.json()
            assert body["status"] == STATUS_AWAITING_HUMAN
            detail = client.get(f"/api/v1/tasks/{paused['task_id']}", headers=headers)
            assert detail.status_code == 200, detail.text
            payload = detail.json()
            assert payload["status"] == STATUS_AWAITING_HUMAN
            assert payload["pending_action"]["tool"] == "clock"
            assert payload["hitl_approved_tools"] == []
            listed = client.get("/api/v1/tasks", headers=headers)
            assert listed.status_code == 200, listed.text
            match = next(item for item in listed.json() if item["id"] == paused["task_id"])
            assert match["hitl_approved_tools"] == []
        assert len(runs) == 1
        receipts = TaskHitlService().list_execute_receipts(tid, paused["task_id"])
        assert len(receipts) == 1
        assert receipts[0]["tool_name"] == "clock"
        assert receipts[0]["status"] == "succeeded"
    finally:
        svc.tools.close()


@pytest.mark.asyncio
async def test_scope_run_lets_later_clock_call_skip_pause(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    svc = _enable_clock_gate(monkeypatch)
    try:
        tid = _tenant_row("pk_grant_run")
        clock = svc.tools.get("clock")
        runs = _spy_run(clock)
        svc.orchestrator.llm = _RepeatToolLLM("clock", {}, times=2)
        paused = await svc.orchestrator.run_task(tid, "What time is it twice")
        assert paused["status"] == STATUS_AWAITING_HUMAN
        assert runs == []

        with _client() as client:
            headers = _headers("pk_grant_run")
            resumed = client.post(
                f"/api/v1/tasks/{paused['task_id']}/resume",
                headers=headers,
                json={"scope": "run", "note": "same tool for this run"},
            )
            assert resumed.status_code == 200, resumed.text
            body = resumed.json()
            assert body["status"] == STATUS_COMPLETED
            detail = client.get(f"/api/v1/tasks/{paused['task_id']}", headers=headers)
            assert detail.status_code == 200, detail.text
            payload = detail.json()
            assert payload["hitl_approved_tools"] == ["clock"]
            listed = client.get("/api/v1/tasks", headers=headers)
            match = next(item for item in listed.json() if item["id"] == paused["task_id"])
            assert match["hitl_approved_tools"] == ["clock"]
            replay = client.get(
                f"/api/v1/tasks/{paused['task_id']}/replay", headers=headers
            )
            assert replay.status_code == 200, replay.text
            bundle = replay.json()
            assert bundle["summary"]["hitl_approved_tools"] == ["clock"]
            assert bundle["task"]["hitl_approved_tools"] == ["clock"]
        assert len(runs) == 2
        receipts = TaskHitlService().list_execute_receipts(tid, paused["task_id"])
        assert len(receipts) == 1
        assert receipts[0]["status"] == "succeeded"
        observed = loads(receipts[0]["observation_json"], {})
        assert observed["ok"] is True
        assert "utc" in observed["output"]
        row = get_db().fetchone(
            "SELECT trace_json, hitl_checkpoint_json FROM tasks WHERE id=?",
            (paused["task_id"],),
        )
        trace = loads(row["trace_json"], [])
        bypassed = [
            event
            for event in trace
            if event.get("name") == "clock" and event.get("approval_bypassed") == "run_grant"
        ]
        assert len(bypassed) == 1
        checkpoint = loads(row["hitl_checkpoint_json"], {})
        assert checkpoint.get("approved_tools") == ["clock"]
        assert "arguments" not in checkpoint
    finally:
        svc.tools.close()


@pytest.mark.asyncio
async def test_run_grant_does_not_cover_a_different_gated_tool(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    svc = _enable_clock_gate(monkeypatch, "kb_search")
    try:
        tid = _tenant_row("pk_grant_other_tool")
        svc.orchestrator.llm = _TwoToolLLM(
            "clock",
            {},
            "kb_search",
            {"query": "hours"},
        )
        paused = await svc.orchestrator.run_task(tid, "Time then search")
        assert paused["status"] == STATUS_AWAITING_HUMAN
        assert paused["pending_action"]["tool"] == "clock"

        with _client() as client:
            headers = _headers("pk_grant_other_tool")
            resumed = client.post(
                f"/api/v1/tasks/{paused['task_id']}/resume",
                headers=headers,
                json={"scope": "run"},
            )
            assert resumed.status_code == 200, resumed.text
            body = resumed.json()
            assert body["status"] == STATUS_AWAITING_HUMAN
            detail = client.get(f"/api/v1/tasks/{paused['task_id']}", headers=headers)
            payload = detail.json()
            assert payload["pending_action"]["tool"] == "kb_search"
            assert payload["hitl_approved_tools"] == ["clock"]
            checkpoint = payload["hitl_checkpoint"]
            assert checkpoint.get("approved_tools") == ["clock"]
            assert checkpoint.get("tool_name") == "kb_search"
    finally:
        svc.tools.close()


@pytest.mark.asyncio
async def test_run_grant_does_not_leak_across_tasks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    svc = _enable_clock_gate(monkeypatch)
    try:
        tid = _tenant_row("pk_grant_task_iso")
        svc.orchestrator.llm = _RepeatToolLLM("clock", {}, times=1)
        first = await svc.orchestrator.run_task(tid, "First clock")
        assert first["status"] == STATUS_AWAITING_HUMAN
        with _client() as client:
            headers = _headers("pk_grant_task_iso")
            resumed = client.post(
                f"/api/v1/tasks/{first['task_id']}/resume",
                headers=headers,
                json={"scope": "run"},
            )
            assert resumed.status_code == 200, resumed.text
            assert resumed.json()["status"] == STATUS_COMPLETED
            first_get = client.get(f"/api/v1/tasks/{first['task_id']}", headers=headers)
            assert first_get.json()["hitl_approved_tools"] == ["clock"]

        svc.orchestrator.llm = _RepeatToolLLM("clock", {}, times=1, call_prefix="tc_task2")
        second = await svc.orchestrator.run_task(tid, "Second clock")
        assert second["status"] == STATUS_AWAITING_HUMAN
        assert second["pending_action"]["tool"] == "clock"
        with _client() as client:
            headers = _headers("pk_grant_task_iso")
            detail = client.get(f"/api/v1/tasks/{second['task_id']}", headers=headers)
            assert detail.json()["hitl_approved_tools"] == []
            assert detail.json()["status"] == STATUS_AWAITING_HUMAN
    finally:
        svc.tools.close()


@pytest.mark.asyncio
async def test_request_run_approval_never_gets_a_run_grant(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("PROAGENT_TOOL_APPROVAL_REQUIRED", "")
    get_settings.cache_clear()
    svc = reset_services()
    try:
        tid = _tenant_row("pk_grant_builtin")
        approval = svc.tools.get("request_run_approval")
        runs = _spy_run(approval)
        svc.orchestrator.llm = _RepeatToolLLM(
            "request_run_approval",
            {"reason": "Confirm again", "action": {"kind": "demo"}},
            times=2,
        )
        paused = await svc.orchestrator.run_task(tid, "Need two confirms")
        assert paused["status"] == STATUS_AWAITING_HUMAN
        assert paused["pending_action"]["tool"] == "request_run_approval"
        assert runs == []

        with _client() as client:
            headers = _headers("pk_grant_builtin")
            resumed = client.post(
                f"/api/v1/tasks/{paused['task_id']}/resume",
                headers=headers,
                json={"scope": "run"},
            )
            assert resumed.status_code == 200, resumed.text
            body = resumed.json()
            assert body["status"] == STATUS_AWAITING_HUMAN
            detail = client.get(f"/api/v1/tasks/{paused['task_id']}", headers=headers)
            payload = detail.json()
            assert payload["pending_action"]["tool"] == "request_run_approval"
            assert payload["hitl_approved_tools"] == []
            checkpoint = payload.get("hitl_checkpoint") or {}
            assert "request_run_approval" not in (checkpoint.get("approved_tools") or [])
            assert checkpoint.get("approved_tools") in (None, [])
        assert len(runs) == 1
    finally:
        svc.tools.close()


def test_manual_pause_ignores_scope_run() -> None:
    with _client() as client:
        created = _create_tenant(client, "Manual Pause Grant")
        headers = _headers(created["api_key"])
        task_id = _seed_running_task(created["id"])
        paused = client.post(
            f"/api/v1/tasks/{task_id}/pause",
            headers=headers,
            json={"reason": "operator hold", "pending_action": {"note": "manual"}},
        )
        assert paused.status_code == 200, paused.text
        resumed = client.post(
            f"/api/v1/tasks/{task_id}/resume",
            headers=headers,
            json={"scope": "run"},
        )
        assert resumed.status_code == 200, resumed.text
        detail = client.get(f"/api/v1/tasks/{task_id}", headers=headers)
        assert detail.status_code == 200, detail.text
        assert detail.json()["hitl_approved_tools"] == []
        checkpoint = detail.json().get("hitl_checkpoint") or {}
        assert public_approved_tools(checkpoint) == []


def test_invalid_scope_returns_422_and_audit_records_scope(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    svc = _enable_clock_gate(monkeypatch)
    try:
        with _client() as client:
            created = _create_tenant(client, "Scope Validate Co")
            headers = _headers(created["api_key"])
            svc.orchestrator.llm = _RepeatToolLLM("clock", {}, times=1)
            started = client.post(
                "/api/v1/tasks",
                headers=headers,
                json={"input": "Need the time"},
            )
            assert started.status_code == 200, started.text
            task_id = started.json()["task_id"]
            assert started.json()["status"] == STATUS_AWAITING_HUMAN

            bad = client.post(
                f"/api/v1/tasks/{task_id}/resume",
                headers=headers,
                json={"scope": "forever"},
            )
            assert bad.status_code == 422, bad.text
            still = client.get(f"/api/v1/tasks/{task_id}", headers=headers)
            assert still.json()["status"] == STATUS_AWAITING_HUMAN

            with caplog.at_level(logging.INFO, logger="proagent.tasks"):
                resumed = client.post(
                    f"/api/v1/tasks/{task_id}/resume",
                    headers=headers,
                    json={"scope": "run"},
                )
            assert resumed.status_code == 200, resumed.text
            logs = [
                rec.getMessage()
                for rec in caplog.records
                if "task_decide" in rec.getMessage()
            ]
            assert any("approval_scope=run" in msg for msg in logs)
            assert any(f"actor={created['id']}" in msg for msg in logs)
    finally:
        svc.tools.close()


def test_audit_prefers_oidc_sub_and_records_scope(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    issuer = "https://idp.example/realms/proagent"
    audience = "proagent-os"
    monkeypatch.setenv("PROAGENT_TOOL_APPROVAL_REQUIRED", "clock")
    monkeypatch.setenv("PROAGENT_AUTH_MODE", "oidc")
    monkeypatch.setenv("PROAGENT_OIDC_ISSUER", issuer)
    monkeypatch.setenv("PROAGENT_OIDC_AUDIENCE", audience)
    monkeypatch.setenv("PROAGENT_OIDC_CLIENT_ID", "proagent-os")
    get_settings.cache_clear()
    svc = reset_services()
    try:
        with _client() as client:
            created = _create_tenant(client, "OIDC Scope Co")
            headers = _headers(created["api_key"])
            svc.orchestrator.llm = _RepeatToolLLM("clock", {}, times=1)
            started = client.post(
                "/api/v1/tasks",
                headers=headers,
                json={"input": "Need the time"},
            )
            assert started.status_code == 200, started.text
            task_id = started.json()["task_id"]
            sub = "user-approver-blair"
            token = "mock.oidc.grant"
            set_token_verifier(
                _ClaimVerifier(
                    token,
                    {
                        "iss": issuer,
                        "aud": audience,
                        "sub": sub,
                        "role": "tenant_operator",
                        "tenant_id": created["id"],
                        "exp": time.time() + 3600,
                    },
                )
            )
            with caplog.at_level(logging.INFO, logger="proagent.tasks"):
                resumed = client.post(
                    f"/api/v1/tasks/{task_id}/resume",
                    headers={"Authorization": f"Bearer {token}"},
                    json={"scope": "run", "note": "oidc"},
                )
            assert resumed.status_code == 200, resumed.text
            logs = [
                rec.getMessage()
                for rec in caplog.records
                if "task_decide" in rec.getMessage()
            ]
            assert any(
                f"actor={sub}" in msg
                and f"tenant_id={created['id']}" in msg
                and "approval_scope=run" in msg
                for msg in logs
            )
            assert all(f"actor={created['id']}" not in msg for msg in logs)
    finally:
        svc.tools.close()


class _ClaimVerifier:
    def __init__(self, token: str, claims: dict) -> None:
        self.token = token
        self.claims = claims

    def verify(self, token: str) -> dict:
        if token != self.token:
            raise InvalidToken("mock verifier rejected the token")
        return self.claims
