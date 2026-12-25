"""Session-wide HITL tool approval grants (`scope: once | run | session`)."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional

import pytest
from fastapi.testclient import TestClient

from proagent_os.config import get_settings
from proagent_os.db import get_db, new_id, utcnow
from proagent_os.harness.audit import (
    EVENT_SESSION_GRANT_REVOKED,
    EVENT_TASK_RESUMED,
)
from proagent_os.harness.guardrails import GuardrailDecision, GuardrailEngine, ToolGuardrailContext
from proagent_os.harness.hitl import STATUS_AWAITING_HUMAN, STATUS_COMPLETED
from proagent_os.harness.session_grants import (
    grant_session_tool,
    has_active_session_grant,
    list_active_session_grants,
    resolve_session_grant_ttl_s,
    revoke_session_grant,
)
from proagent_os.llm.base import LLMMessage, LLMResponse, ToolCall
from proagent_os.main import create_app
from proagent_os.rbac import Role
from proagent_os.services import get_services, reset_services

ADMIN = {"Authorization": "Bearer test-admin-key"}
SESSION_A = "sess_alpha"
SESSION_B = "sess_beta"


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


def _set_role(client: TestClient, tenant_id: str, role: str) -> None:
    updated = client.put(
        f"/api/v1/tenants/{tenant_id}/role",
        headers=ADMIN,
        json={"role": role},
    )
    assert updated.status_code == 200, updated.text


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
        times: int = 1,
        call_prefix: str = "tc_session",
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
        del tool_choice
        if not tools:
            user = ""
            for message in messages:
                if message.role == "user" and message.content:
                    user = message.content
                    break
            if "Specialist results" in user:
                return LLMResponse(content="Final after session tool.", model="scripted")
            return LLMResponse(
                content=json.dumps(
                    {
                        "steps": [
                            {
                                "agent": "analyst",
                                "goal": "session gated tool",
                                "tools": [self.tool_name],
                            }
                        ],
                        "summary": "session",
                    }
                ),
                model="scripted",
            )
        seen = _tool_result_count(messages, self.tool_name)
        if seen >= self.times:
            return LLMResponse(content="Finished session tool calls.", model="scripted")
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


def _enable_clock_gate(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setenv("PROAGENT_TOOL_APPROVAL_REQUIRED", "clock")
    get_settings.cache_clear()
    return reset_services()


def _start_clock_task(
    client: TestClient,
    headers: dict,
    svc: Any,
    *,
    session_id: Optional[str],
    times: int = 1,
) -> dict:
    svc.orchestrator.llm = _RepeatToolLLM("clock", {}, times=times)
    payload: Dict[str, Any] = {"input": "Need the time"}
    if session_id is not None:
        payload["session_id"] = session_id
    started = client.post("/api/v1/tasks", headers=headers, json=payload)
    assert started.status_code == 200, started.text
    return started.json()


def _audit_events(tenant_id: str, *, event_type: Optional[str] = None) -> List[dict]:
    if event_type:
        return get_db().fetchall(
            "SELECT * FROM task_audit_events WHERE tenant_id=? AND event_type=? "
            "ORDER BY created_at ASC, id ASC",
            (tenant_id, event_type),
        )
    return get_db().fetchall(
        "SELECT * FROM task_audit_events WHERE tenant_id=? ORDER BY created_at ASC, id ASC",
        (tenant_id,),
    )


def test_session_grant_helpers_isolate_tenant_and_session() -> None:
    tid_a = new_id("ten")
    tid_b = new_id("ten")
    now = utcnow()
    for tid, key in ((tid_a, "pk_sg_a"), (tid_b, "pk_sg_b")):
        get_db().insert(
            "tenants",
            {
                "id": tid,
                "name": "Grant Co",
                "api_key": key,
                "goals": "",
                "constraints": "",
                "tone": "professional",
                "created_at": now,
                "key_status": "active",
            },
        )
    stored = grant_session_tool(
        tenant_id=tid_a,
        session_id=SESSION_A,
        tool_name="clock",
        granted_by="approver",
        source_task_id="task_1",
        ttl_s=3600,
    )
    assert stored is not None
    assert stored["tool_name"] == "clock"
    assert has_active_session_grant(
        tenant_id=tid_a, session_id=SESSION_A, tool_name="clock"
    )
    assert not has_active_session_grant(
        tenant_id=tid_b, session_id=SESSION_A, tool_name="clock"
    )
    assert not has_active_session_grant(
        tenant_id=tid_a, session_id=SESSION_B, tool_name="clock"
    )
    assert not has_active_session_grant(
        tenant_id=tid_a, session_id="", tool_name="clock"
    )
    assert list_active_session_grants(tenant_id=tid_a, session_id=SESSION_A)
    assert grant_session_tool(
        tenant_id=tid_a,
        session_id="",
        tool_name="clock",
        granted_by="approver",
        source_task_id="task_1",
    ) is None
    assert resolve_session_grant_ttl_s(10) == 60
    assert resolve_session_grant_ttl_s(999999) == 86400


@pytest.mark.asyncio
async def test_scope_session_covers_later_task_in_same_session(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    svc = _enable_clock_gate(monkeypatch)
    try:
        with _client() as client:
            created = _create_tenant(client, "Session Grant Co")
            headers = _headers(created["api_key"])
            first = _start_clock_task(
                client, headers, svc, session_id=SESSION_A, times=2
            )
            assert first["status"] == STATUS_AWAITING_HUMAN
            resumed = client.post(
                f"/api/v1/tasks/{first['task_id']}/resume",
                headers=headers,
                json={"scope": "session", "note": "same session"},
            )
            assert resumed.status_code == 200, resumed.text
            assert resumed.json()["status"] == STATUS_COMPLETED
            listed = client.get(
                f"/api/v1/sessions/{SESSION_A}/approval-grants",
                headers=headers,
            )
            assert listed.status_code == 200, listed.text
            grants = listed.json()["grants"]
            assert len(grants) == 1
            assert grants[0]["tool_name"] == "clock"
            assert grants[0]["source_task_id"] == first["task_id"]
            assert grants[0]["granted_by"] == created["id"]
            assert grants[0]["expires_at"]

            second = _start_clock_task(
                client, headers, svc, session_id=SESSION_A, times=1
            )
            assert second["status"] == STATUS_COMPLETED
            detail = client.get(f"/api/v1/tasks/{second['task_id']}", headers=headers)
            assert detail.status_code == 200, detail.text
            trace = detail.json()["trace"]
            bypassed = [
                event
                for event in trace
                if event.get("name") == "clock"
                and event.get("approval_bypassed") == "session_grant"
            ]
            assert bypassed
    finally:
        svc.tools.close()


@pytest.mark.asyncio
async def test_session_grant_does_not_cross_session_or_tenant(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    svc = _enable_clock_gate(monkeypatch)
    try:
        with _client() as client:
            tenant_a = _create_tenant(client, "Tenant A")
            tenant_b = _create_tenant(client, "Tenant B")
            headers_a = _headers(tenant_a["api_key"])
            headers_b = _headers(tenant_b["api_key"])
            first = _start_clock_task(
                client, headers_a, svc, session_id=SESSION_A, times=1
            )
            resumed = client.post(
                f"/api/v1/tasks/{first['task_id']}/resume",
                headers=headers_a,
                json={"scope": "session"},
            )
            assert resumed.status_code == 200, resumed.text
            assert resumed.json()["status"] == STATUS_COMPLETED

            other_session = _start_clock_task(
                client, headers_a, svc, session_id=SESSION_B, times=1
            )
            assert other_session["status"] == STATUS_AWAITING_HUMAN

            other_tenant = _start_clock_task(
                client, headers_b, svc, session_id=SESSION_A, times=1
            )
            assert other_tenant["status"] == STATUS_AWAITING_HUMAN

            no_session = _start_clock_task(
                client, headers_a, svc, session_id=None, times=1
            )
            assert no_session["status"] == STATUS_AWAITING_HUMAN
    finally:
        svc.tools.close()


@pytest.mark.asyncio
async def test_scope_session_without_session_id_is_422(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    svc = _enable_clock_gate(monkeypatch)
    try:
        with _client() as client:
            created = _create_tenant(client, "No Session Co")
            headers = _headers(created["api_key"])
            paused = _start_clock_task(
                client, headers, svc, session_id=None, times=1
            )
            assert paused["status"] == STATUS_AWAITING_HUMAN
            denied = client.post(
                f"/api/v1/tasks/{paused['task_id']}/resume",
                headers=headers,
                json={"scope": "session"},
            )
            assert denied.status_code == 422, denied.text
            still = client.get(f"/api/v1/tasks/{paused['task_id']}", headers=headers)
            assert still.json()["status"] == STATUS_AWAITING_HUMAN
            bad_scope = client.post(
                f"/api/v1/tasks/{paused['task_id']}/resume",
                headers=headers,
                json={"scope": "forever"},
            )
            assert bad_scope.status_code == 422, bad_scope.text
    finally:
        svc.tools.close()


@pytest.mark.asyncio
async def test_expired_session_grant_pauses_again(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    svc = _enable_clock_gate(monkeypatch)
    try:
        with _client() as client:
            created = _create_tenant(client, "TTL Co")
            headers = _headers(created["api_key"])
            first = _start_clock_task(
                client, headers, svc, session_id=SESSION_A, times=1
            )
            resumed = client.post(
                f"/api/v1/tasks/{first['task_id']}/resume",
                headers=headers,
                json={"scope": "session", "grant_ttl_s": 60},
            )
            assert resumed.status_code == 200, resumed.text
            past = (datetime.now(timezone.utc) - timedelta(seconds=5)).isoformat()
            get_db().execute(
                "UPDATE session_tool_grants SET expires_at=? WHERE tenant_id=? AND session_id=?",
                (past, created["id"], SESSION_A),
            )
            assert not has_active_session_grant(
                tenant_id=created["id"], session_id=SESSION_A, tool_name="clock"
            )
            second = _start_clock_task(
                client, headers, svc, session_id=SESSION_A, times=1
            )
            assert second["status"] == STATUS_AWAITING_HUMAN
    finally:
        svc.tools.close()


@pytest.mark.asyncio
async def test_list_and_revoke_session_grants_with_rbac(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    svc = _enable_clock_gate(monkeypatch)
    try:
        with _client() as client:
            created = _create_tenant(client, "Revoke Co")
            headers = _headers(created["api_key"])
            first = _start_clock_task(
                client, headers, svc, session_id=SESSION_A, times=1
            )
            resumed = client.post(
                f"/api/v1/tasks/{first['task_id']}/resume",
                headers=headers,
                json={"scope": "session"},
            )
            assert resumed.status_code == 200, resumed.text
            grant_session_tool(
                tenant_id=created["id"],
                session_id=SESSION_A,
                tool_name="kb_search",
                granted_by=created["id"],
                source_task_id=first["task_id"],
                ttl_s=3600,
            )

            listed = client.get(
                f"/api/v1/sessions/{SESSION_A}/approval-grants",
                headers=headers,
            )
            assert listed.status_code == 200, listed.text
            names = sorted(item["tool_name"] for item in listed.json()["grants"])
            assert names == ["clock", "kb_search"]

            _set_role(client, created["id"], Role.TENANT_RUNNER.value)
            denied_get = client.get(
                f"/api/v1/sessions/{SESSION_A}/approval-grants",
                headers=headers,
            )
            assert denied_get.status_code == 403, denied_get.text
            denied_del = client.delete(
                f"/api/v1/sessions/{SESSION_A}/approval-grants",
                headers=headers,
            )
            assert denied_del.status_code == 403, denied_del.text

            _set_role(client, created["id"], Role.TENANT_APPROVER.value)
            one = client.delete(
                f"/api/v1/sessions/{SESSION_A}/approval-grants",
                headers=headers,
                params={"tool_name": "kb_search"},
            )
            assert one.status_code == 200, one.text
            assert one.json()["revoked"] == 1
            remaining = [item["tool_name"] for item in one.json()["grants"]]
            assert remaining == ["clock"]

            _set_role(client, created["id"], Role.TENANT_OPERATOR.value)
            still_covered = _start_clock_task(
                client, headers, svc, session_id=SESSION_A, times=1
            )
            assert still_covered["status"] == STATUS_COMPLETED

            all_revoked = client.delete(
                f"/api/v1/sessions/{SESSION_A}/approval-grants",
                headers=headers,
            )
            assert all_revoked.status_code == 200, all_revoked.text
            assert all_revoked.json()["revoked"] >= 1
            assert all_revoked.json()["grants"] == []

            paused_again = _start_clock_task(
                client, headers, svc, session_id=SESSION_A, times=1
            )
            assert paused_again["status"] == STATUS_AWAITING_HUMAN

            revoked_events = _audit_events(
                created["id"], event_type=EVENT_SESSION_GRANT_REVOKED
            )
            assert len(revoked_events) >= 2
    finally:
        svc.tools.close()


@pytest.mark.asyncio
async def test_pre_tool_deny_still_blocks_despite_session_grant(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    svc = _enable_clock_gate(monkeypatch)
    try:
        with _client() as client:
            created = _create_tenant(client, "Deny Co")
            headers = _headers(created["api_key"])
            first = _start_clock_task(
                client, headers, svc, session_id=SESSION_A, times=1
            )
            resumed = client.post(
                f"/api/v1/tasks/{first['task_id']}/resume",
                headers=headers,
                json={"scope": "session"},
            )
            assert resumed.status_code == 200, resumed.text

            def deny_clock(ctx: ToolGuardrailContext) -> GuardrailDecision:
                if ctx.tool_name == "clock":
                    return GuardrailDecision(
                        action="deny",
                        rule="deny_clock",
                        reason="blocked in test",
                    )
                return GuardrailDecision(action="allow")

            svc.orchestrator.guardrails = GuardrailEngine(pre_tool=[deny_clock])
            clock = svc.tools.get("clock")
            runs: List[Dict[str, Any]] = []
            original = clock.run

            async def wrapped(arguments, ctx):
                runs.append(dict(arguments) if isinstance(arguments, dict) else arguments)
                return await original(arguments, ctx)

            clock.run = wrapped
            second = _start_clock_task(
                client, headers, svc, session_id=SESSION_A, times=1
            )
            assert second["status"] == STATUS_COMPLETED
            assert runs == []
            detail = client.get(f"/api/v1/tasks/{second['task_id']}", headers=headers)
            trace = detail.json()["trace"]
            denied = [
                event
                for event in trace
                if event.get("name") == "clock"
                and event.get("error") == "blocked_by_guardrail"
            ]
            assert denied
    finally:
        svc.tools.close()


@pytest.mark.asyncio
async def test_audit_records_session_scope_and_revoke(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    svc = _enable_clock_gate(monkeypatch)
    try:
        with _client() as client:
            created = _create_tenant(client, "Audit Session Co")
            headers = _headers(created["api_key"])
            first = _start_clock_task(
                client, headers, svc, session_id=SESSION_A, times=1
            )
            resumed = client.post(
                f"/api/v1/tasks/{first['task_id']}/resume",
                headers=headers,
                json={"scope": "session"},
            )
            assert resumed.status_code == 200, resumed.text
            resumed_events = _audit_events(created["id"], event_type=EVENT_TASK_RESUMED)
            assert resumed_events
            details = json.loads(resumed_events[-1]["details_json"])
            assert details["approval_scope"] == "session"
            assert details.get("grant_expires_at")

            deleted = client.delete(
                f"/api/v1/sessions/{SESSION_A}/approval-grants",
                headers=headers,
            )
            assert deleted.status_code == 200, deleted.text
            revoked = _audit_events(
                created["id"], event_type=EVENT_SESSION_GRANT_REVOKED
            )
            assert revoked
            revoke_details = json.loads(revoked[-1]["details_json"])
            assert revoke_details["session_id"] == SESSION_A
    finally:
        svc.tools.close()


def test_revoke_helper_returns_count() -> None:
    tid = new_id("ten")
    get_db().insert(
        "tenants",
        {
            "id": tid,
            "name": "Revoke Helper",
            "api_key": "pk_revoke_helper",
            "goals": "",
            "constraints": "",
            "tone": "professional",
            "created_at": utcnow(),
            "key_status": "active",
        },
    )
    grant_session_tool(
        tenant_id=tid,
        session_id=SESSION_A,
        tool_name="clock",
        granted_by=tid,
        source_task_id="task_x",
        ttl_s=3600,
    )
    assert revoke_session_grant(tenant_id=tid, session_id=SESSION_A, tool_name="clock") == 1
    assert revoke_session_grant(tenant_id=tid, session_id=SESSION_A, tool_name="clock") == 0
    assert not has_active_session_grant(
        tenant_id=tid, session_id=SESSION_A, tool_name="clock"
    )
