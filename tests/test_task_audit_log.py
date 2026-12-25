"""Durable task and tenant HITL / policy audit log."""

from __future__ import annotations

import json
import time
from typing import Any, Dict, List, Optional

import pytest
from fastapi.testclient import TestClient

from proagent_os.config import get_settings
from proagent_os.db import dumps, get_db, new_id, utcnow
from proagent_os.harness.audit import (
    EVENT_TASK_APPROVAL_BYPASSED,
    EVENT_TASK_PAUSED,
    EVENT_TASK_REJECTED,
    EVENT_TASK_RESUMED,
    EVENT_TENANT_APPROVAL_POLICY_DELETED,
    EVENT_TENANT_APPROVAL_POLICY_UPDATED,
    clamp_audit_limit,
    list_task_audit_events,
    list_tenant_audit_events,
    record_audit_event,
    resolve_audit_actor,
)
from proagent_os.harness.hitl import STATUS_AWAITING_HUMAN, STATUS_RUNNING
from proagent_os.harness.replay import TaskNotFound, build_replay_bundle, redact_secrets
from proagent_os.llm.base import LLMMessage, LLMResponse, ToolCall
from proagent_os.llm.mock import MOCK_HITL_DEMO_MARKER
from proagent_os.main import create_app
from proagent_os.migrations import apply_migrations
from proagent_os.oidc import InvalidToken, set_token_verifier
from proagent_os.rbac import Role, set_tenant_role
from proagent_os.services import get_services, reset_services

ADMIN = {"Authorization": "Bearer test-admin-key"}
HITL_PROMPT = "Pause this run for human approval before continuing. " + MOCK_HITL_DEMO_MARKER


def _client() -> TestClient:
    return TestClient(create_app())


def _headers(api_key: str) -> dict:
    return {"Authorization": f"Bearer {api_key}"}


def _create_tenant(client: TestClient, name: str) -> dict:
    resp = client.post(
        "/api/v1/tenants",
        headers=ADMIN,
        json={"name": name, "tone": "concise"},
    )
    assert resp.status_code == 200, resp.text
    return resp.json()


def _insert_tenant(api_key: str, name: str = "Audit Co") -> str:
    tid = new_id("ten")
    get_db().insert(
        "tenants",
        {
            "id": tid,
            "name": name,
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


def _events_for_task(task_id: str) -> List[Dict[str, Any]]:
    return get_db().fetchall(
        "SELECT * FROM task_audit_events WHERE task_id=? ORDER BY created_at ASC, id ASC",
        (task_id,),
    )


def _tool_result_count(messages: List[LLMMessage], name: str) -> int:
    count = 0
    for message in messages:
        if message.role == "tool" and (message.name or "") == name:
            count += 1
    return count


class _RepeatToolLLM:
    def __init__(self, tool_name: str, arguments: Dict[str, Any], *, times: int = 2) -> None:
        self.tool_name = tool_name
        self.arguments = arguments
        self.times = times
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
                    id=f"tc_repeat_{self.tool_turns}",
                    name=self.tool_name,
                    arguments=self.arguments,
                    raw_arguments="",
                )
            ],
        )


def test_migration_creates_audit_table_and_is_idempotent():
    db = get_db()
    names = {row["name"] for row in db.fetchall("SELECT name FROM sqlite_master")}
    assert "task_audit_events" in names
    assert "idx_task_audit_events_tenant_created" in names
    assert "idx_task_audit_events_task_created" in names
    cols = {row["name"]: row for row in db.fetchall("PRAGMA table_info(task_audit_events)")}
    assert set(cols) == {
        "id",
        "tenant_id",
        "task_id",
        "event_type",
        "actor",
        "role",
        "auth_method",
        "details_json",
        "created_at",
    }
    assert cols["task_id"]["dflt_value"] in {"''", ""}
    versions = [
        row["version"]
        for row in db.fetchall("SELECT version FROM schema_migrations ORDER BY version")
    ]
    assert versions[-1] == 13
    with db.connect() as conn:
        again = apply_migrations(conn)
    assert again == []
    assert (
        get_db().fetchone(
            "SELECT name FROM schema_migrations WHERE version=11"
        )["name"]
        == "0011_task_audit_log"
    )
    assert (
        get_db().fetchone(
            "SELECT name FROM schema_migrations WHERE version=12"
        )["name"]
        == "0012_tenant_context_policies"
    )


def test_clamp_limit_and_actor_resolution():
    assert clamp_audit_limit(100) == 100
    assert clamp_audit_limit(0) == 1
    assert clamp_audit_limit(999) == 500
    assert clamp_audit_limit("nope") == 100
    assert resolve_audit_actor({"sub": "user-1", "id": "ten_x"}) == "user-1"
    assert resolve_audit_actor({"id": "ten_x"}) == "ten_x"
    assert resolve_audit_actor({}) == ""


def test_record_redacts_secrets_and_drops_raw_arguments():
    tid = _insert_tenant("pk_audit_redact")
    event = record_audit_event(
        tid,
        EVENT_TASK_PAUSED,
        task_id="task_redact",
        actor="ops",
        details={
            "reason": "confirm Bearer tok_secret_value",
            "api_key": "sk-livekeyvalue99",
            "arguments": {"token": "should-not-store", "q": "secret"},
            "note": "sk-abcdefghijklmnopqrstuvwxyz",
        },
    )
    encoded = dumps(event)
    stored = get_db().fetchone(
        "SELECT details_json FROM task_audit_events WHERE id=?", (event["id"],)
    )
    raw = stored["details_json"]
    assert "sk-livekeyvalue99" not in encoded
    assert "sk-livekeyvalue99" not in raw
    assert "Bearer tok_secret_value" not in raw
    assert "sk-abcdefghijklmnopqrstuvwxyz" not in raw
    assert "should-not-store" not in raw
    assert "arguments" not in event["details"]
    assert event["details"]["reason"] == "confirm [redacted]"
    assert event["details"]["note"] == "[redacted]"
    assert redact_secrets({"api_key": "sk-livekeyvalue99"})["api_key"] == "[redacted]"


def test_manual_pause_resume_once_and_reject_write_rows():
    client = _client()
    tenant = _create_tenant(client, "Manual Audit Co")
    headers = _headers(tenant["api_key"])
    task_id = _seed_running_task(tenant["id"])

    paused = client.post(
        f"/api/v1/tasks/{task_id}/pause",
        headers=headers,
        json={
            "reason": "Need confirm",
            "pending_action": {"kind": "publish", "token": "sk-shouldredact1"},
        },
    )
    assert paused.status_code == 200, paused.text
    pause_rows = [row for row in _events_for_task(task_id) if row["event_type"] == EVENT_TASK_PAUSED]
    assert len(pause_rows) == 1
    pause_details = json.loads(pause_rows[0]["details_json"])
    assert pause_details["manual"] is True
    assert pause_details["reason"] == "Need confirm"
    assert "pending_action" not in pause_details
    assert "sk-shouldredact1" not in pause_rows[0]["details_json"]
    assert pause_rows[0]["actor"] == tenant["id"]
    assert pause_rows[0]["auth_method"] == "api_key"

    resumed = client.post(
        f"/api/v1/tasks/{task_id}/resume",
        headers=headers,
        json={"note": "ship it", "scope": "once"},
    )
    assert resumed.status_code == 200, resumed.text
    resume_rows = [
        row for row in _events_for_task(task_id) if row["event_type"] == EVENT_TASK_RESUMED
    ]
    assert len(resume_rows) == 1
    resume_details = json.loads(resume_rows[0]["details_json"])
    assert resume_details == {
        "approval_scope": "once",
        "reexecute": False,
        "has_note": True,
    }
    assert "ship it" not in resume_rows[0]["details_json"]

    task_id2 = _seed_running_task(tenant["id"])
    assert (
        client.post(
            f"/api/v1/tasks/{task_id2}/pause",
            headers=headers,
            json={"reason": "nope"},
        ).status_code
        == 200
    )
    rejected = client.post(
        f"/api/v1/tasks/{task_id2}/reject",
        headers=headers,
        json={"note": "cancel"},
    )
    assert rejected.status_code == 200, rejected.text
    reject_rows = [
        row for row in _events_for_task(task_id2) if row["event_type"] == EVENT_TASK_REJECTED
    ]
    assert len(reject_rows) == 1
    assert json.loads(reject_rows[0]["details_json"]) == {"has_note": True}


@pytest.mark.asyncio
async def test_gated_pause_resume_run_and_bypass_write_rows(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("PROAGENT_TOOL_APPROVAL_REQUIRED", "clock")
    get_settings.cache_clear()
    svc = reset_services()
    try:
        tid = _insert_tenant("pk_audit_gate")
        secret_args = {"api_key": "sk-clocksecret99", "authorization": "Bearer tok_clock"}
        svc.orchestrator.llm = _RepeatToolLLM("clock", secret_args, times=2)
        paused = await svc.orchestrator.run_task(tid, "What time is it twice")
        assert paused["status"] == STATUS_AWAITING_HUMAN
        task_id = paused["task_id"]
        client = _client()
        headers = _headers("pk_audit_gate")
        pause_rows = [
            row for row in _events_for_task(task_id) if row["event_type"] == EVENT_TASK_PAUSED
        ]
        assert len(pause_rows) == 1
        pause_details = json.loads(pause_rows[0]["details_json"])
        assert pause_details["tool"] == "clock"
        assert "reason" in pause_details
        assert "arguments" not in pause_details
        encoded_pause = pause_rows[0]["details_json"]
        assert "sk-clocksecret99" not in encoded_pause
        assert "Bearer tok_clock" not in encoded_pause

        resumed = client.post(
            f"/api/v1/tasks/{task_id}/resume",
            headers=headers,
            json={"scope": "run", "note": "same tool for this run"},
        )
        assert resumed.status_code == 200, resumed.text
        types = [row["event_type"] for row in _events_for_task(task_id)]
        assert EVENT_TASK_RESUMED in types
        resume_details = json.loads(
            next(
                row["details_json"]
                for row in _events_for_task(task_id)
                if row["event_type"] == EVENT_TASK_RESUMED
            )
        )
        assert resume_details["approval_scope"] == "run"
        bypass_rows = [
            row
            for row in _events_for_task(task_id)
            if row["event_type"] == EVENT_TASK_APPROVAL_BYPASSED
        ]
        assert len(bypass_rows) == 1
        bypass_details = json.loads(bypass_rows[0]["details_json"])
        assert bypass_details == {"tool": "clock", "grant_scope": "run"}
        assert "sk-clocksecret99" not in bypass_rows[0]["details_json"]
    finally:
        svc.tools.close()


def test_gated_hitl_demo_pause_records_tool_without_arguments():
    client = _client()
    tenant = _create_tenant(client, "Demo Audit Co")
    headers = _headers(tenant["api_key"])
    paused = client.post("/api/v1/tasks", headers=headers, json={"input": HITL_PROMPT})
    assert paused.status_code == 200, paused.text
    assert paused.json()["status"] == STATUS_AWAITING_HUMAN
    task_id = paused.json()["task_id"]
    rows = _events_for_task(task_id)
    assert any(row["event_type"] == EVENT_TASK_PAUSED for row in rows)
    details = json.loads(
        next(row["details_json"] for row in rows if row["event_type"] == EVENT_TASK_PAUSED)
    )
    assert details["tool"] == "request_run_approval"
    assert "arguments" not in details
    bundle = build_replay_bundle(task_id, tenant_id=tenant["id"], redact=True)
    assert bundle["schema_version"] == "1.0"
    assert isinstance(bundle["audit_events"], list)
    assert any(item["event_type"] == EVENT_TASK_PAUSED for item in bundle["audit_events"])


def test_tenant_policy_update_and_delete_write_rows():
    client = _client()
    tenant = _create_tenant(client, "Policy Audit Co")
    headers = _headers(tenant["api_key"])
    path = f"/api/v1/tenants/{tenant['id']}/approval-policy"
    saved = client.put(path, headers=headers, json={"mode": "merge", "patterns": ["clock"]})
    assert saved.status_code == 200, saved.text
    deleted = client.delete(path, headers=headers)
    assert deleted.status_code == 200, deleted.text

    listed = client.get(
        f"/api/v1/tenants/{tenant['id']}/audit",
        headers=headers,
    )
    assert listed.status_code == 200, listed.text
    events = listed.json()["events"]
    types = [item["event_type"] for item in events]
    assert EVENT_TENANT_APPROVAL_POLICY_DELETED in types
    assert EVENT_TENANT_APPROVAL_POLICY_UPDATED in types
    updated = next(
        item for item in events if item["event_type"] == EVENT_TENANT_APPROVAL_POLICY_UPDATED
    )
    assert updated["task_id"] == ""
    assert updated["details"]["mode"] == "merge"
    assert updated["details"]["patterns"] == ["clock"]
    removed = next(
        item for item in events if item["event_type"] == EVENT_TENANT_APPROVAL_POLICY_DELETED
    )
    assert removed["details"]["mode"] == "merge"
    assert removed["details"]["patterns"] == ["clock"]
    # Newest first.
    assert events[0]["event_type"] == EVENT_TENANT_APPROVAL_POLICY_DELETED


def test_oidc_sub_is_recorded_as_actor(monkeypatch: pytest.MonkeyPatch):
    issuer = "https://idp.example/realms/proagent"
    audience = "proagent-os"
    client = _client()
    tenant = _create_tenant(client, "OIDC Audit Co")
    headers = _headers(tenant["api_key"])
    task_id = _seed_running_task(tenant["id"])
    paused = client.post(
        f"/api/v1/tasks/{task_id}/pause",
        headers=headers,
        json={"reason": "oidc later"},
    )
    assert paused.status_code == 200, paused.text

    monkeypatch.setenv("PROAGENT_AUTH_MODE", "oidc")
    monkeypatch.setenv("PROAGENT_OIDC_ISSUER", issuer)
    monkeypatch.setenv("PROAGENT_OIDC_AUDIENCE", audience)
    monkeypatch.setenv("PROAGENT_OIDC_CLIENT_ID", "proagent-os")
    get_settings.cache_clear()
    sub = "user-approver-casey"
    token = "mock.oidc.audit"

    class _ClaimVerifier:
        def verify(self, got: str) -> dict:
            if got != token:
                raise InvalidToken("mock verifier rejected the token")
            return {
                "iss": issuer,
                "aud": audience,
                "sub": sub,
                "role": "tenant_operator",
                "tenant_id": tenant["id"],
                "exp": time.time() + 3600,
            }

    set_token_verifier(_ClaimVerifier())
    resumed = client.post(
        f"/api/v1/tasks/{task_id}/resume",
        headers={"Authorization": f"Bearer {token}"},
        json={"note": "oidc"},
    )
    assert resumed.status_code == 200, resumed.text
    resume_rows = [
        row for row in _events_for_task(task_id) if row["event_type"] == EVENT_TASK_RESUMED
    ]
    assert resume_rows
    assert resume_rows[0]["actor"] == sub
    assert resume_rows[0]["actor"] != tenant["id"]
    assert resume_rows[0]["auth_method"] == "oidc"


def test_audit_read_rbac_cross_tenant_and_filters():
    client = _client()
    owner = _create_tenant(client, "Owner Audit Co")
    stranger = _create_tenant(client, "Stranger Audit Co")
    owner_headers = _headers(owner["api_key"])
    stranger_headers = _headers(stranger["api_key"])
    task_id = _seed_running_task(owner["id"])
    assert (
        client.post(
            f"/api/v1/tasks/{task_id}/pause",
            headers=owner_headers,
            json={"reason": "one"},
        ).status_code
        == 200
    )
    record_audit_event(
        owner["id"],
        EVENT_TASK_PAUSED,
        task_id=task_id,
        details={"reason": "two", "manual": True},
    )
    record_audit_event(
        owner["id"],
        EVENT_TENANT_APPROVAL_POLICY_UPDATED,
        details={"mode": "merge", "patterns": ["clock"]},
    )

    own = client.get(f"/api/v1/tasks/{task_id}/audit", headers=owner_headers)
    assert own.status_code == 200, own.text
    body = own.json()
    assert body["task_id"] == task_id
    assert body["tenant_id"] == owner["id"]
    assert [item["details"].get("reason") for item in body["events"]] == ["one", "two"]

    limited = client.get(
        f"/api/v1/tasks/{task_id}/audit?limit=1",
        headers=owner_headers,
    )
    assert limited.status_code == 200
    assert len(limited.json()["events"]) == 1
    assert limited.json()["events"][0]["details"]["reason"] == "one"

    readonly_id = owner["id"]
    set_tenant_role(readonly_id, Role.TENANT_READONLY.value)
    readable = client.get(f"/api/v1/tasks/{task_id}/audit", headers=owner_headers)
    assert readable.status_code == 200, readable.text
    set_tenant_role(readonly_id, Role.TENANT_OPERATOR.value)

    cross = client.get(f"/api/v1/tasks/{task_id}/audit", headers=stranger_headers)
    assert cross.status_code == 404
    missing = client.get("/api/v1/tasks/task_missing/audit", headers=owner_headers)
    assert missing.status_code == 404
    unauth = client.get(f"/api/v1/tasks/{task_id}/audit")
    assert unauth.status_code == 401

    admin = client.get(f"/api/v1/tasks/{task_id}/audit", headers=ADMIN)
    assert admin.status_code == 200, admin.text
    assert admin.json()["task_id"] == task_id

    tenant_list = client.get(
        f"/api/v1/tenants/{owner['id']}/audit?event_type={EVENT_TASK_PAUSED}&limit=1",
        headers=owner_headers,
    )
    assert tenant_list.status_code == 200, tenant_list.text
    filtered = tenant_list.json()["events"]
    assert len(filtered) == 1
    assert filtered[0]["event_type"] == EVENT_TASK_PAUSED
    assert filtered[0]["details"]["reason"] == "two"

    cross_tenant = client.get(
        f"/api/v1/tenants/{owner['id']}/audit",
        headers=stranger_headers,
    )
    assert cross_tenant.status_code == 404
    missing_tenant = client.get("/api/v1/tenants/ten_missing/audit", headers=ADMIN)
    assert missing_tenant.status_code == 404
    admin_tenant = client.get(f"/api/v1/tenants/{owner['id']}/audit", headers=ADMIN)
    assert admin_tenant.status_code == 200, admin_tenant.text

    with pytest.raises(TaskNotFound):
        list_task_audit_events(stranger["id"], task_id, is_admin=False)
    owned = list_task_audit_events(owner["id"], task_id, is_admin=False)
    assert owned[0]["created_at"] <= owned[-1]["created_at"]
    newest = list_tenant_audit_events(owner["id"], limit=500)
    assert newest[0]["created_at"] >= newest[-1]["created_at"]
