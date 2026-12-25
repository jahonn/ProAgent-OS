"""Per-tenant HITL tool and MCP approval policy overrides."""

from __future__ import annotations

import json
import logging
import time
from typing import Any, Dict, List, Optional

import pytest
from fastapi.testclient import TestClient

from proagent_os.config import get_settings
from proagent_os.db import get_db, loads
from proagent_os.harness.hitl import STATUS_AWAITING_HUMAN, TaskHitlService
from proagent_os.llm.base import LLMMessage, LLMResponse, ToolCall
from proagent_os.main import create_app
from proagent_os.oidc import InvalidToken, set_token_verifier
from proagent_os.professional.tools.approval import (
    current_global_approval_policy,
    delete_tenant_approval_policy,
    get_tenant_approval_policy,
    normalize_approval_patterns,
    parse_tool_approval_required,
    resolve_tool_approval_policy,
    upsert_tenant_approval_policy,
)
from proagent_os.rbac import Permission, Role, has_permission, set_tenant_role
from proagent_os.services import get_services, reset_services

ADMIN = {"Authorization": "Bearer test-admin-key"}


def _client() -> TestClient:
    return TestClient(create_app())


def _headers(api_key: str) -> dict:
    return {"Authorization": f"Bearer {api_key}"}


def _create(client: TestClient, name: str) -> dict:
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


class _ScriptedToolLLM:
    """Planner → one analyst tool call → text after approval or observation."""

    def __init__(self, tool_name: str, arguments: Dict[str, Any], *, call_id: str = "tc_gate") -> None:
        self.tool_name = tool_name
        self.arguments = arguments
        self.call_id = call_id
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
                return LLMResponse(content="Final after tenant policy.", model="scripted")
            return LLMResponse(
                content=json.dumps(
                    {
                        "steps": [
                            {
                                "agent": "analyst",
                                "goal": "call tool",
                                "tools": [self.tool_name],
                            }
                        ],
                        "summary": "gate",
                    }
                ),
                model="scripted",
            )
        self.tool_turns += 1
        joined = " ".join((m.content or "") for m in messages if isinstance(m.content, str))
        if "A human approved the pending action" in joined:
            return LLMResponse(content="Continued after approval.", model="scripted")
        if self.tool_turns == 1:
            return LLMResponse(
                content=None,
                model="scripted",
                tool_calls=[
                    ToolCall(
                        id=self.call_id,
                        name=self.tool_name,
                        arguments=self.arguments,
                        raw_arguments="",
                    )
                ],
            )
        return LLMResponse(content="Direct tool finished.", model="scripted")


def test_policy_resolution_no_override_merge_replace_and_empty_replace(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("PROAGENT_TOOL_APPROVAL_REQUIRED", "http_fetch")
    get_settings.cache_clear()
    reset_services()

    with _client() as client:
        tenant = _create(client, "Resolve Co")
        tid = tenant["id"]
        global_policy = current_global_approval_policy()
        assert global_policy.matches("http_fetch") is True
        assert global_policy.matches("clock") is False

        none = resolve_tool_approval_policy(global_policy, tid)
        assert none is global_policy
        assert none.matches("http_fetch") is True
        assert none.matches("clock") is False
        assert get_tenant_approval_policy(tid) is None

        upsert_tenant_approval_policy(
            tid, mode="merge", patterns=[" clock ", "mcp_*"], updated_by="ops"
        )
        merged = resolve_tool_approval_policy(global_policy, tid)
        assert merged.matches("http_fetch") is True
        assert merged.matches("clock") is True
        assert merged.matches("mcp_fake_ping") is True
        stored = get_tenant_approval_policy(tid)
        assert stored is not None
        assert stored["mode"] == "merge"
        assert stored["patterns"] == ["clock", "mcp_*"]
        assert stored["updated_by"] == "ops"

        upsert_tenant_approval_policy(
            tid, mode="replace", patterns=["clock"], updated_by="admin"
        )
        replaced = resolve_tool_approval_policy(global_policy, tid)
        assert replaced.matches("clock") is True
        assert replaced.matches("http_fetch") is False

        upsert_tenant_approval_policy(tid, mode="replace", patterns=[], updated_by="admin")
        emptied = resolve_tool_approval_policy(global_policy, tid)
        assert emptied.is_empty
        assert emptied.matches("http_fetch") is False
        assert emptied.matches("clock") is False

        assert delete_tenant_approval_policy(tid) is True
        restored = resolve_tool_approval_policy(global_policy, tid)
        assert restored.matches("http_fetch") is True
        assert restored.matches("clock") is False


def test_pattern_normalization_and_validation() -> None:
    assert normalize_approval_patterns([" clock ", "clock", "mcp_*"]) == ["clock", "mcp_*"]
    assert normalize_approval_patterns([]) == []
    with pytest.raises(ValueError, match="list of strings"):
        normalize_approval_patterns("clock")
    with pytest.raises(ValueError, match="non-empty"):
        normalize_approval_patterns(["clock", "  "])
    with pytest.raises(ValueError, match="non-empty"):
        normalize_approval_patterns([1])
    with pytest.raises(ValueError, match="usable"):
        normalize_approval_patterns(["http fetch"])
    with pytest.raises(ValueError, match="usable"):
        normalize_approval_patterns(["mcp:billing_*"])
    with pytest.raises(ValueError, match="100"):
        normalize_approval_patterns([f"tool_{i}" for i in range(101)])
    with pytest.raises(ValueError, match="128"):
        normalize_approval_patterns(["a" * 129])


def test_policy_write_permission_is_operator_or_admin() -> None:
    assert has_permission("tenant_operator", Permission.TENANT_POLICY_WRITE)
    assert has_permission("admin", Permission.TENANT_POLICY_WRITE)
    assert not has_permission("tenant_runner", Permission.TENANT_POLICY_WRITE)
    assert not has_permission("tenant_approver", Permission.TENANT_POLICY_WRITE)
    assert not has_permission("tenant_readonly", Permission.TENANT_POLICY_WRITE)
    assert has_permission("tenant_runner", Permission.TENANT_POLICY_READ)
    assert has_permission("tenant_readonly", Permission.TENANT_POLICY_READ)


def test_api_get_put_delete_and_effective_patterns(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PROAGENT_TOOL_APPROVAL_REQUIRED", "http_fetch")
    get_settings.cache_clear()
    reset_services()
    with _client() as client:
        created = _create(client, "Policy API Co")
        headers = _headers(created["api_key"])
        path = f"/api/v1/tenants/{created['id']}/approval-policy"

        empty = client.get(path, headers=headers)
        assert empty.status_code == 200, empty.text
        body = empty.json()
        assert body["override"] is None
        assert body["global_patterns"] == ["http_fetch"]
        assert body["effective_patterns"] == ["http_fetch"]

        saved = client.put(
            path,
            headers=headers,
            json={"mode": "merge", "patterns": ["clock", " mcp_* "]},
        )
        assert saved.status_code == 200, saved.text
        merged = saved.json()
        assert merged["override"]["mode"] == "merge"
        assert merged["patterns"] == ["clock", "mcp_*"]
        assert merged["effective_patterns"] == ["clock", "http_fetch", "mcp_*"]
        assert merged["updated_by"] == created["id"]

        denied_replace = client.put(
            path,
            headers=headers,
            json={"mode": "replace", "patterns": []},
        )
        assert denied_replace.status_code == 403, denied_replace.text
        assert "replace requires admin" in denied_replace.json()["detail"]

        admin_get = client.get(path, headers=ADMIN)
        assert admin_get.status_code == 200, admin_get.text
        assert admin_get.json()["patterns"] == ["clock", "mcp_*"]

        replaced = client.put(
            path,
            headers=ADMIN,
            json={"mode": "replace", "patterns": ["clock"]},
        )
        assert replaced.status_code == 200, replaced.text
        assert replaced.json()["effective_patterns"] == ["clock"]
        assert replaced.json()["global_patterns"] == ["http_fetch"]

        deleted = client.delete(path, headers=headers)
        assert deleted.status_code == 200, deleted.text
        assert deleted.json()["override"] is None
        assert deleted.json()["effective_patterns"] == ["http_fetch"]


def test_api_rbac_cross_tenant_missing_and_validation() -> None:
    with _client() as client:
        owner = _create(client, "Owner Policy Co")
        stranger = _create(client, "Stranger Policy Co")
        owner_headers = _headers(owner["api_key"])
        stranger_headers = _headers(stranger["api_key"])
        path = f"/api/v1/tenants/{owner['id']}/approval-policy"

        missing = client.get("/api/v1/tenants/ten_missing/approval-policy", headers=ADMIN)
        assert missing.status_code == 404

        cross_get = client.get(path, headers=stranger_headers)
        assert cross_get.status_code == 404
        cross_put = client.put(
            path,
            headers=stranger_headers,
            json={"mode": "merge", "patterns": ["clock"]},
        )
        assert cross_put.status_code == 404
        cross_delete = client.delete(path, headers=stranger_headers)
        assert cross_delete.status_code == 404

        for role in (
            Role.TENANT_RUNNER.value,
            Role.TENANT_APPROVER.value,
            Role.TENANT_READONLY.value,
        ):
            _set_role(client, owner["id"], role)
            denied_put = client.put(
                path,
                headers=owner_headers,
                json={"mode": "merge", "patterns": ["clock"]},
            )
            assert denied_put.status_code == 403, denied_put.text
            denied_delete = client.delete(path, headers=owner_headers)
            assert denied_delete.status_code == 403, denied_delete.text
            readable = client.get(path, headers=owner_headers)
            assert readable.status_code == 200, readable.text

        _set_role(client, owner["id"], Role.TENANT_OPERATOR.value)
        bad_mode = client.put(
            path,
            headers=owner_headers,
            json={"mode": "override", "patterns": ["clock"]},
        )
        assert bad_mode.status_code == 422
        empty_token = client.put(
            path,
            headers=owner_headers,
            json={"mode": "merge", "patterns": ["clock", ""]},
        )
        assert empty_token.status_code == 422
        invalid = client.put(
            path,
            headers=owner_headers,
            json={"mode": "merge", "patterns": ["http fetch"]},
        )
        assert invalid.status_code == 422
        too_many = client.put(
            path,
            headers=owner_headers,
            json={"mode": "merge", "patterns": [f"tool_{i}" for i in range(101)]},
        )
        assert too_many.status_code == 422


def test_audit_log_prefers_oidc_sub_over_tenant_id(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    issuer = "https://idp.example/realms/proagent"
    audience = "proagent-os"
    with _client() as client:
        created = _create(client, "Policy Audit Co")
        headers = _headers(created["api_key"])
        path = f"/api/v1/tenants/{created['id']}/approval-policy"
        with caplog.at_level(logging.INFO, logger="proagent.tenants"):
            saved = client.put(
                path,
                headers=headers,
                json={"mode": "merge", "patterns": ["clock"]},
            )
        assert saved.status_code == 200, saved.text
        api_logs = [
            rec.getMessage()
            for rec in caplog.records
            if "tenant_approval_policy_updated" in rec.getMessage()
        ]
        assert any(
            f"actor={created['id']}" in msg and f"tenant_id={created['id']}" in msg
            for msg in api_logs
        )

    monkeypatch.setenv("PROAGENT_AUTH_MODE", "oidc")
    monkeypatch.setenv("PROAGENT_OIDC_ISSUER", issuer)
    monkeypatch.setenv("PROAGENT_OIDC_AUDIENCE", audience)
    monkeypatch.setenv("PROAGENT_OIDC_CLIENT_ID", "proagent-os")
    get_settings.cache_clear()
    sub = "user-policy-alice"
    token = "mock.oidc.policy"

    class _ClaimVerifier:
        def verify(self, got: str) -> dict:
            if got != token:
                raise InvalidToken("mock verifier rejected the token")
            return {
                "iss": issuer,
                "aud": audience,
                "sub": sub,
                "role": "tenant_operator",
                "tenant_id": created["id"],
                "exp": time.time() + 3600,
            }

    with _client() as client:
        set_token_verifier(_ClaimVerifier())
        caplog.clear()
        with caplog.at_level(logging.INFO, logger="proagent.tenants"):
            saved = client.put(
                path,
                headers={"Authorization": f"Bearer {token}"},
                json={"mode": "merge", "patterns": ["clock", "file_read"]},
            )
        assert saved.status_code == 200, saved.text
        oidc_logs = [
            rec.getMessage()
            for rec in caplog.records
            if "tenant_approval_policy_updated" in rec.getMessage()
        ]
        assert any(
            f"actor={sub}" in msg and f"tenant_id={created['id']}" in msg for msg in oidc_logs
        )
        assert all(f"actor={created['id']}" not in msg for msg in oidc_logs)
        assert saved.json()["updated_by"] == sub


@pytest.mark.asyncio
async def test_multi_tenant_clock_pause_resume_and_ungated_peer() -> None:
    svc = reset_services()
    try:
        clock = svc.tools.get("clock")
        approval = svc.tools.get("request_run_approval")
        assert clock is not None and clock.requires_human_approval is False
        assert getattr(clock, "requires_human_approval_base", False) is False
        assert approval is not None and approval.requires_human_approval is True
        assert getattr(approval, "requires_human_approval_base", False) is True

        with _client() as client:
            tenant_a = _create(client, "Gated Tenant A")
            tenant_b = _create(client, "Open Tenant B")
            saved = client.put(
                f"/api/v1/tenants/{tenant_a['id']}/approval-policy",
                headers=_headers(tenant_a["api_key"]),
                json={"mode": "merge", "patterns": ["clock"]},
            )
            assert saved.status_code == 200, saved.text

            svc.orchestrator.llm = _ScriptedToolLLM("clock", {})
            paused = await svc.orchestrator.run_task(tenant_a["id"], "What time is it")
            assert paused["status"] == STATUS_AWAITING_HUMAN
            assert paused["pending_action"]["tool"] == "clock"
            assert TaskHitlService().list_execute_receipts(tenant_a["id"], paused["task_id"]) == []

            svc.orchestrator.llm = _ScriptedToolLLM("clock", {})
            finished = await svc.orchestrator.run_task(tenant_b["id"], "What time is it")
            assert finished["status"] == "completed"
            tool_rows = [e for e in finished["trace"] if e.get("phase") == "tool"]
            assert tool_rows
            assert tool_rows[0]["name"] == "clock"
            assert tool_rows[0]["ok"] is True
            assert tool_rows[0].get("hitl_pause") is not True
            assert TaskHitlService().list_execute_receipts(tenant_b["id"], finished["task_id"]) == []

            _set_role(client, tenant_a["id"], Role.TENANT_APPROVER.value)
            resumed = client.post(
                f"/api/v1/tasks/{paused['task_id']}/resume",
                headers=_headers(tenant_a["api_key"]),
                json={"note": "clock ok"},
            )
            assert resumed.status_code == 200, resumed.text
            body = resumed.json()
            assert body["status"] == "completed"
            assert body.get("gated_tool_executed") is True
            receipts = TaskHitlService().list_execute_receipts(tenant_a["id"], paused["task_id"])
            assert len(receipts) == 1
            assert receipts[0]["status"] == "succeeded"
            assert receipts[0]["tool_name"] == "clock"
            observed = loads(receipts[0]["observation_json"], {})
            assert observed["ok"] is True
            assert "utc" in observed["output"]
    finally:
        svc.tools.close()


@pytest.mark.asyncio
async def test_replace_empty_drops_global_gate_but_keeps_builtin(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("PROAGENT_TOOL_APPROVAL_REQUIRED", "clock")
    get_settings.cache_clear()
    svc = reset_services()
    try:
        clock = svc.tools.get("clock")
        assert clock is not None and clock.requires_human_approval is True
        assert getattr(clock, "requires_human_approval_base", False) is False

        with _client() as client:
            tenant = _create(client, "Dev Replace Co")
            replaced = client.put(
                f"/api/v1/tenants/{tenant['id']}/approval-policy",
                headers=ADMIN,
                json={"mode": "replace", "patterns": []},
            )
            assert replaced.status_code == 200, replaced.text
            assert replaced.json()["effective_patterns"] == []

            svc.orchestrator.llm = _ScriptedToolLLM("clock", {})
            finished = await svc.orchestrator.run_task(tenant["id"], "Clock without a gate")
            assert finished["status"] == "completed"
            tool_rows = [e for e in finished["trace"] if e.get("phase") == "tool"]
            assert tool_rows[0]["name"] == "clock"
            assert tool_rows[0].get("hitl_pause") is not True

            svc.orchestrator.llm = _ScriptedToolLLM(
                "request_run_approval",
                {"reason": "Confirm", "action": {"kind": "demo"}},
            )
            paused = await svc.orchestrator.run_task(tenant["id"], "Need confirm")
            assert paused["status"] == STATUS_AWAITING_HUMAN
            assert paused["pending_action"]["tool"] == "request_run_approval"
    finally:
        svc.tools.close()


def test_global_parse_still_skips_invalid_tokens() -> None:
    skipped = parse_tool_approval_required("!!!, clock")
    assert skipped.matches("clock") is True
    assert get_services().tools.get("clock") is not None
