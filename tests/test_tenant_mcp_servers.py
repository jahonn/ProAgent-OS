"""Per-tenant Streamable HTTP MCP servers, isolated sessions, and HITL."""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

import httpx
import pytest
from fastapi.testclient import TestClient

from proagent_os.config import get_settings
from proagent_os.db import get_db
from proagent_os.harness.audit import (
    EVENT_TENANT_MCP_SERVER_DELETED,
    EVENT_TENANT_MCP_SERVER_UPDATED,
    list_tenant_audit_events,
)
from proagent_os.harness.hitl import STATUS_AWAITING_HUMAN, TaskHitlService
from proagent_os.llm.base import LLMMessage, LLMResponse, ToolCall
from proagent_os.main import create_app
from proagent_os.migrations import apply_migrations
from proagent_os.professional.tools.tenant_mcp import (
    close_tenant_mcp_manager,
    get_tenant_mcp_server,
    list_tenant_mcp_servers,
    resolve_tenant_mcp_tools,
    upsert_tenant_mcp_server,
)
from proagent_os.rbac import Role
from proagent_os.services import get_services, reset_services

ADMIN = {"Authorization": "Bearer test-admin-key"}
PUBLIC_URL = "https://8.8.8.8/mcp"
SECRET_TOKEN = "super-secret-bearer-token-xyz"
AUTH_ENV = "TENANT_MCP_NOTES_TOKEN"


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


def _jsonrpc_result(msg_id: Any, result: Dict[str, Any]) -> Dict[str, Any]:
    return {"jsonrpc": "2.0", "id": msg_id, "result": result}


class FakeStreamableHttp:
    """In-memory MCP Streamable HTTP endpoint for MockTransport."""

    def __init__(self, *, fail: bool = False, tool_name: str = "ping") -> None:
        self.fail = fail
        self.tool_name = tool_name
        self.requests: List[httpx.Request] = []
        self.calls: List[str] = []

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if self.fail:
            raise httpx.ConnectError("tenant mcp down", request=request)
        if request.method == "DELETE":
            return httpx.Response(405)
        payload = json.loads(request.content.decode("utf-8") or "{}")
        method = payload.get("method")
        if method == "notifications/initialized":
            return httpx.Response(202)
        msg_id = payload.get("id")
        if method == "initialize":
            return httpx.Response(
                200,
                headers={"MCP-Session-Id": "sess-tenant-1", "Content-Type": "application/json"},
                json=_jsonrpc_result(
                    msg_id,
                    {
                        "protocolVersion": "2025-11-25",
                        "capabilities": {"tools": {}},
                        "serverInfo": {"name": "fake-tenant", "version": "0.0.1"},
                    },
                ),
            )
        if method == "tools/list":
            return httpx.Response(
                200,
                headers={"Content-Type": "application/json"},
                json=_jsonrpc_result(
                    msg_id,
                    {
                        "tools": [
                            {
                                "name": self.tool_name,
                                "description": "Return pong.",
                                "inputSchema": {
                                    "type": "object",
                                    "properties": {},
                                    "additionalProperties": False,
                                },
                            }
                        ]
                    },
                ),
            )
        if method == "tools/call":
            params = payload.get("params") if isinstance(payload.get("params"), dict) else {}
            self.calls.append(str(params.get("name") or ""))
            return httpx.Response(
                200,
                headers={"Content-Type": "application/json"},
                json=_jsonrpc_result(
                    msg_id,
                    {"content": [{"type": "text", "text": "pong-tenant"}], "isError": False},
                ),
            )
        return httpx.Response(
            200,
            json={"jsonrpc": "2.0", "id": msg_id, "error": {"code": -32601, "message": "missing"}},
        )


class _ScriptedToolLLM:
    """Planner → one analyst tool call → text after approval or observation."""

    def __init__(self, tool_name: str, arguments: Dict[str, Any], *, call_id: str = "tc_mcp") -> None:
        self.tool_name = tool_name
        self.arguments = arguments
        self.call_id = call_id
        self.tool_turns = 0
        self.seen_tool_names: List[str] = []

    async def chat(
        self,
        messages: List[LLMMessage],
        tools: Optional[List[Dict[str, Any]]] = None,
        tool_choice: Any = None,
    ) -> LLMResponse:
        if tools:
            for item in tools:
                fn = item.get("function") if isinstance(item, dict) else None
                if isinstance(fn, dict) and fn.get("name"):
                    self.seen_tool_names.append(str(fn["name"]))
        if not tools:
            user = ""
            for message in messages:
                if message.role == "user" and message.content:
                    user = message.content
                    break
            if "Specialist results" in user:
                return LLMResponse(content="Final after tenant MCP.", model="scripted")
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
                        "summary": "mcp",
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


def _put_server(client: TestClient, tenant: dict, name: str = "notes", **overrides: Any) -> dict:
    body = {"url": PUBLIC_URL, **overrides}
    resp = client.put(
        f"/api/v1/tenants/{tenant['id']}/mcp-servers/{name}",
        headers=_headers(tenant["api_key"]),
        json=body,
    )
    return resp


def test_migration_0013_schema_and_idempotency() -> None:
    db = get_db()
    names = {row["name"] for row in db.fetchall("SELECT name FROM sqlite_master")}
    assert "tenant_mcp_servers" in names
    cols = {row["name"]: row for row in db.fetchall("PRAGMA table_info(tenant_mcp_servers)")}
    assert set(cols) == {
        "tenant_id",
        "name",
        "url",
        "enabled",
        "tool_prefix",
        "require_approval",
        "approval_tools_json",
        "timeout_s",
        "auth_env_var",
        "headers_json",
        "updated_at",
        "updated_by",
    }
    assert cols["tenant_id"]["pk"] == 1
    assert cols["name"]["pk"] == 2
    assert cols["url"]["notnull"] == 1
    versions = [
        row["version"]
        for row in db.fetchall("SELECT version FROM schema_migrations ORDER BY version")
    ]
    assert versions[-1] == 27
    assert (
        db.fetchone("SELECT name FROM schema_migrations WHERE version=13")["name"]
        == "0013_tenant_mcp_servers"
    )
    with db.connect() as conn:
        again = apply_migrations(conn)
    assert again == []


def test_crud_api_rbac_cross_tenant_and_secret_redaction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(AUTH_ENV, SECRET_TOKEN)
    get_settings.cache_clear()
    with _client() as client:
        owner = _create(client, "MCP Owner Co")
        stranger = _create(client, "MCP Stranger Co")
        owner_headers = _headers(owner["api_key"])
        stranger_headers = _headers(stranger["api_key"])
        path = f"/api/v1/tenants/{owner['id']}/mcp-servers"
        put_path = f"{path}/notes"

        empty = client.get(path, headers=owner_headers)
        assert empty.status_code == 200, empty.text
        assert empty.json() == {"tenant_id": owner["id"], "servers": []}

        saved = client.put(
            put_path,
            headers=owner_headers,
            json={
                "url": PUBLIC_URL,
                "auth_env_var": AUTH_ENV,
                "headers": {
                    "Authorization": f"Bearer {SECRET_TOKEN}",
                    "X-Trace": "ok",
                },
                "require_approval": False,
                "timeout_s": 12.5,
            },
        )
        assert saved.status_code == 200, saved.text
        body = saved.json()
        assert body["name"] == "notes"
        assert body["url"] == PUBLIC_URL
        assert body["auth_env_var"] == AUTH_ENV
        assert body["headers"]["Authorization"] == "[redacted]"
        assert body["headers"]["X-Trace"] == "ok"
        assert SECRET_TOKEN not in saved.text
        assert body["effective_tool_prefix"] == "mcp_notes_"

        listed = client.get(path, headers=owner_headers)
        assert listed.status_code == 200
        servers = listed.json()["servers"]
        assert len(servers) == 1
        assert servers[0]["headers"]["Authorization"] == "[redacted]"
        assert SECRET_TOKEN not in listed.text

        events = list_tenant_audit_events(
            owner["id"], event_type=EVENT_TENANT_MCP_SERVER_UPDATED
        )
        assert events
        details = events[0]["details"]
        assert details["name"] == "notes"
        assert details["auth_env_var"] == AUTH_ENV
        assert details["headers"]["Authorization"] == "[redacted]"
        blob = json.dumps(events)
        assert SECRET_TOKEN not in blob

        missing = client.get("/api/v1/tenants/ten_missing/mcp-servers", headers=ADMIN)
        assert missing.status_code == 404
        cross_get = client.get(path, headers=stranger_headers)
        assert cross_get.status_code == 404
        cross_put = client.put(put_path, headers=stranger_headers, json={"url": PUBLIC_URL})
        assert cross_put.status_code == 404
        cross_delete = client.delete(put_path, headers=stranger_headers)
        assert cross_delete.status_code == 404

        _set_role(client, owner["id"], Role.TENANT_READONLY.value)
        readable = client.get(path, headers=owner_headers)
        assert readable.status_code == 200, readable.text
        denied_put = client.put(put_path, headers=owner_headers, json={"url": PUBLIC_URL})
        assert denied_put.status_code == 403, denied_put.text
        denied_delete = client.delete(put_path, headers=owner_headers)
        assert denied_delete.status_code == 403, denied_delete.text

        _set_role(client, owner["id"], Role.TENANT_OPERATOR.value)
        deleted = client.delete(put_path, headers=owner_headers)
        assert deleted.status_code == 200, deleted.text
        assert deleted.json()["deleted"] is True
        gone = client.delete(put_path, headers=owner_headers)
        assert gone.status_code == 404
        deleted_events = list_tenant_audit_events(
            owner["id"], event_type=EVENT_TENANT_MCP_SERVER_DELETED
        )
        assert deleted_events
        assert deleted_events[0]["details"]["name"] == "notes"
        assert SECRET_TOKEN not in json.dumps(deleted_events)


def test_ssrf_and_stdio_rejected_on_put() -> None:
    with _client() as client:
        tenant = _create(client, "MCP SSRF Co")
        headers = _headers(tenant["api_key"])
        path = f"/api/v1/tenants/{tenant['id']}/mcp-servers/notes"
        for url in (
            "http://127.0.0.1:9/mcp",
            "http://169.254.169.254/latest/meta-data",
            "http://10.0.0.1/mcp",
            "stdio://local",
            "file:///tmp/mcp.sock",
        ):
            blocked = client.put(path, headers=headers, json={"url": url})
            assert blocked.status_code == 422, blocked.text
        bad_name = client.put(
            f"/api/v1/tenants/{tenant['id']}/mcp-servers/bad name",
            headers=headers,
            json={"url": PUBLIC_URL},
        )
        assert bad_name.status_code == 422
        bad_env = client.put(
            path,
            headers=headers,
            json={"url": PUBLIC_URL, "auth_env_var": "not-valid"},
        )
        assert bad_env.status_code == 422
        bad_timeout = client.put(
            path,
            headers=headers,
            json={"url": PUBLIC_URL, "timeout_s": 0.5},
        )
        assert bad_timeout.status_code == 422
        hop = client.put(
            path,
            headers=headers,
            json={"url": PUBLIC_URL, "headers": {"Host": "evil.example"}},
        )
        assert hop.status_code == 422
        extra = client.put(
            path,
            headers=headers,
            json={"url": PUBLIC_URL, "command": "python", "transport": "stdio"},
        )
        assert extra.status_code == 422


def test_helpers_validate_and_never_return_env_values(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(AUTH_ENV, SECRET_TOKEN)
    with _client() as client:
        tenant = _create(client, "MCP Helper Co")
        stored = upsert_tenant_mcp_server(
            tenant["id"],
            "notes",
            url=PUBLIC_URL,
            auth_env_var=AUTH_ENV,
            headers={"Authorization": f"Bearer {SECRET_TOKEN}"},
            updated_by="ops",
        )
        assert stored["auth_env_var"] == AUTH_ENV
        assert stored["headers"]["Authorization"] == "[redacted]"
        assert SECRET_TOKEN not in json.dumps(stored)
        listed = list_tenant_mcp_servers(tenant["id"])
        assert listed[0]["name"] == "notes"
        fetched = get_tenant_mcp_server(tenant["id"], "notes")
        assert fetched is not None
        assert SECRET_TOKEN not in json.dumps(fetched)
        with pytest.raises(KeyError):
            list_tenant_mcp_servers("ten_missing")


@pytest.mark.asyncio
async def test_tenant_isolation_and_global_registry_untouched(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = FakeStreamableHttp()
    monkeypatch.setattr(
        "proagent_os.professional.tools.mcp_client._TEST_HTTP_TRANSPORT",
        httpx.MockTransport(fake.handler),
    )
    svc = reset_services()
    try:
        assert svc.tools.get("mcp_notes_ping") is None
        with _client() as client:
            tenant_a = _create(client, "MCP Tenant A")
            tenant_b = _create(client, "MCP Tenant B")
            saved = _put_server(client, tenant_a)
            assert saved.status_code == 200, saved.text

            overlay_a = resolve_tenant_mcp_tools(tenant_a["id"], svc.tools)
            overlay_b = resolve_tenant_mcp_tools(tenant_b["id"], svc.tools)
            assert overlay_a.get("mcp_notes_ping") is not None
            assert overlay_b.get("mcp_notes_ping") is None
            assert overlay_b is svc.tools
            assert svc.tools.get("mcp_notes_ping") is None

            llm_a = _ScriptedToolLLM("mcp_notes_ping", {})
            svc.orchestrator.llm = llm_a
            finished = await svc.orchestrator.run_task(tenant_a["id"], "Ping tenant MCP")
            assert finished["status"] == "completed"
            tool_rows = [e for e in finished["trace"] if e.get("phase") == "tool"]
            assert tool_rows
            assert tool_rows[0]["name"] == "mcp_notes_ping"
            assert tool_rows[0]["ok"] is True
            assert "mcp_notes_ping" in llm_a.seen_tool_names
            assert fake.calls == ["ping"]
            assert svc.tools.get("mcp_notes_ping") is None

            llm_b = _ScriptedToolLLM("mcp_notes_ping", {})
            svc.orchestrator.llm = llm_b
            other = await svc.orchestrator.run_task(tenant_b["id"], "Ping tenant MCP")
            assert other["status"] == "completed"
            other_tools = [e for e in other["trace"] if e.get("phase") == "tool"]
            assert other_tools
            assert other_tools[0]["name"] == "mcp_notes_ping"
            assert other_tools[0]["ok"] is False
            assert "not allowed" in (other_tools[0].get("error") or "")
            assert "mcp_notes_ping" not in llm_b.seen_tool_names
            assert fake.calls == ["ping"]
            assert svc.tools.get("mcp_notes_ping") is None
    finally:
        close_tenant_mcp_manager()
        svc.tools.close()


@pytest.mark.asyncio
async def test_hitl_gating_and_resume_executes_tenant_mcp_tool(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = FakeStreamableHttp()
    monkeypatch.setattr(
        "proagent_os.professional.tools.mcp_client._TEST_HTTP_TRANSPORT",
        httpx.MockTransport(fake.handler),
    )
    svc = reset_services()
    try:
        with _client() as client:
            tenant = _create(client, "MCP HITL Co")
            saved = _put_server(client, tenant, require_approval=True)
            assert saved.status_code == 200, saved.text
            assert saved.json()["require_approval"] is True

            svc.orchestrator.llm = _ScriptedToolLLM("mcp_notes_ping", {})
            paused = await svc.orchestrator.run_task(tenant["id"], "Approve tenant MCP")
            assert paused["status"] == STATUS_AWAITING_HUMAN
            assert paused["pending_action"]["tool"] == "mcp_notes_ping"
            preview = paused["pending_action"].get("preview") or {}
            assert preview.get("source") == "tool"
            assert fake.calls == []
            assert TaskHitlService().list_execute_receipts(tenant["id"], paused["task_id"]) == []

            resumed = client.post(
                f"/api/v1/tasks/{paused['task_id']}/resume",
                headers=_headers(tenant["api_key"]),
                json={"note": "mcp ok"},
            )
            assert resumed.status_code == 200, resumed.text
            body = resumed.json()
            assert body["status"] == "completed"
            assert body.get("gated_tool_executed") is True
            receipts = TaskHitlService().list_execute_receipts(tenant["id"], paused["task_id"])
            assert len(receipts) == 1
            assert receipts[0]["status"] == "succeeded"
            assert receipts[0]["tool_name"] == "mcp_notes_ping"
            assert fake.calls == ["ping"]
            assert svc.tools.get("mcp_notes_ping") is None
    finally:
        close_tenant_mcp_manager()
        svc.tools.close()


@pytest.mark.asyncio
async def test_unreachable_server_degrades_without_crashing_run(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = FakeStreamableHttp(fail=True)
    monkeypatch.setattr(
        "proagent_os.professional.tools.mcp_client._TEST_HTTP_TRANSPORT",
        httpx.MockTransport(fake.handler),
    )
    svc = reset_services()
    try:
        with _client() as client:
            tenant = _create(client, "MCP Down Co")
            saved = _put_server(client, tenant)
            assert saved.status_code == 200, saved.text
            svc.orchestrator.llm = _ScriptedToolLLM("clock", {})
            finished = await svc.orchestrator.run_task(tenant["id"], "Clock despite MCP down")
            assert finished["status"] == "completed"
            tool_rows = [e for e in finished["trace"] if e.get("phase") == "tool"]
            assert tool_rows[0]["name"] == "clock"
            assert tool_rows[0]["ok"] is True
            overlay = resolve_tenant_mcp_tools(tenant["id"], svc.tools)
            assert overlay.get("mcp_notes_ping") is None
            assert svc.tools.get("clock") is not None
    finally:
        close_tenant_mcp_manager()
        svc.tools.close()


def test_no_servers_means_zero_overlay() -> None:
    svc = get_services()
    with _client() as client:
        tenant = _create(client, "MCP Empty Co")
        overlay = resolve_tenant_mcp_tools(tenant["id"], svc.tools)
        assert overlay is svc.tools
        assert overlay.get("mcp_notes_ping") is None
