"""MCP Streamable HTTP server: handshake, tools, resources, RBAC, isolation."""

from __future__ import annotations

import json
import time
from typing import Any, Dict, Optional

import pytest
from fastapi.testclient import TestClient

from proagent_os.config import get_settings
from proagent_os.llm.mock import MOCK_HITL_DEMO_MARKER
from proagent_os.main import create_app

ADMIN = {"Authorization": "Bearer test-admin-key"}
HITL_PROMPT = "Pause this run for human approval before continuing. " + MOCK_HITL_DEMO_MARKER


def _enable_mcp_server(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PROAGENT_MCP_SERVER_ENABLED", "true")
    get_settings.cache_clear()


def _client() -> TestClient:
    return TestClient(create_app())


def _create_tenant(client: TestClient, name: str = "MCP Co") -> dict:
    resp = client.post("/api/v1/tenants", headers=ADMIN, json={"name": name, "tone": "concise"})
    assert resp.status_code == 200, resp.text
    return resp.json()


def _auth(api_key: str) -> dict:
    return {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}


def _rpc(method: str, params: Optional[dict] = None, *, rpc_id: Any = 1) -> dict:
    return {"jsonrpc": "2.0", "id": rpc_id, "method": method, "params": params or {}}


def _post_rpc(client: TestClient, api_key: str, body: Any) -> Any:
    if isinstance(body, (dict, list)):
        return client.post("/api/v1/mcp", headers=_auth(api_key), json=body)
    return client.post("/api/v1/mcp", headers=_auth(api_key), content=body)


def _tool_payload(resp) -> Dict[str, Any]:
    body = resp.json()
    assert "result" in body, body
    result = body["result"]
    content = result["content"][0]["text"]
    parsed = json.loads(content)
    assert isinstance(parsed, dict)
    parsed["_isError"] = bool(result.get("isError"))
    return parsed


def _call_tool(client: TestClient, api_key: str, name: str, arguments: Optional[dict] = None):
    return _post_rpc(
        client,
        api_key,
        _rpc("tools/call", {"name": name, "arguments": arguments or {}}),
    )


def test_mcp_server_disabled_by_default_returns_404():
    with _client() as client:
        denied = client.post("/api/v1/mcp", json=_rpc("ping"))
        assert denied.status_code == 404


def test_unauthenticated_request_returns_401(monkeypatch: pytest.MonkeyPatch):
    _enable_mcp_server(monkeypatch)
    with _client() as client:
        missing = client.post("/api/v1/mcp", json=_rpc("ping"))
        assert missing.status_code == 401
        bad = client.post(
            "/api/v1/mcp",
            headers={"Authorization": "Bearer not-a-key"},
            json=_rpc("ping"),
        )
        assert bad.status_code == 401


def test_initialize_notification_and_ping(monkeypatch: pytest.MonkeyPatch):
    _enable_mcp_server(monkeypatch)
    with _client() as client:
        tenant = _create_tenant(client)
        key = tenant["api_key"]
        init = _post_rpc(
            client,
            key,
            _rpc(
                "initialize",
                {
                    "protocolVersion": "2024-11-05",
                    "capabilities": {},
                    "clientInfo": {"name": "test-client", "version": "0.0.1"},
                },
            ),
        )
        assert init.status_code == 200, init.text
        result = init.json()["result"]
        assert result["protocolVersion"] == "2025-03-26"
        assert result["serverInfo"]["name"] == "proagent-os"
        assert result["serverInfo"]["version"] == "0.1.1"
        assert result["capabilities"]["tools"]["listChanged"] is False
        assert result["capabilities"]["resources"]["listChanged"] is False

        note = client.post(
            "/api/v1/mcp",
            headers=_auth(key),
            json={"jsonrpc": "2.0", "method": "notifications/initialized"},
        )
        assert note.status_code == 202
        assert note.content == b""

        ping = _post_rpc(client, key, _rpc("ping"))
        assert ping.status_code == 200, ping.text
        assert ping.json()["result"] == {}


def test_tools_list_schema_and_scoped_key_filtering(monkeypatch: pytest.MonkeyPatch):
    _enable_mcp_server(monkeypatch)
    with _client() as client:
        tenant = _create_tenant(client)
        listed = _post_rpc(client, tenant["api_key"], _rpc("tools/list"))
        assert listed.status_code == 200, listed.text
        tools = listed.json()["result"]["tools"]
        names = {tool["name"] for tool in tools}
        assert names == {
            "proagent_run_task",
            "proagent_get_task",
            "proagent_search_kb",
            "proagent_list_skills",
            "proagent_recall_memory",
            "proagent_save_memory",
        }
        for tool in tools:
            schema = tool["inputSchema"]
            assert schema["type"] == "object"
            assert "properties" in schema
            assert tool["description"]

        reader = client.post(
            "/api/v1/tenants/me/keys",
            headers=_auth(tenant["api_key"]),
            json={"name": "reader", "scopes": ["task.read"]},
        )
        assert reader.status_code == 200, reader.text
        reader_key = reader.json()["api_key"]
        filtered = _post_rpc(client, reader_key, _rpc("tools/list"))
        reader_names = {tool["name"] for tool in filtered.json()["result"]["tools"]}
        assert "proagent_run_task" not in reader_names
        assert "proagent_save_memory" not in reader_names
        assert "proagent_get_task" in reader_names
        assert "proagent_search_kb" in reader_names
        assert "proagent_list_skills" in reader_names
        assert "proagent_recall_memory" in reader_names


def test_run_task_blocking_nonblocking_and_hitl(monkeypatch: pytest.MonkeyPatch):
    _enable_mcp_server(monkeypatch)
    with _client() as client:
        tenant = _create_tenant(client)
        key = tenant["api_key"]

        blocked = _call_tool(
            client,
            key,
            "proagent_run_task",
            {"goal": "Summarize conversion risks"},
        )
        assert blocked.status_code == 200, blocked.text
        payload = _tool_payload(blocked)
        assert payload["_isError"] is False
        assert payload["task_id"]
        assert payload["status"] == "completed"
        assert payload["result"]

        accepted = _call_tool(
            client,
            key,
            "proagent_run_task",
            {"goal": "Summarize conversion risks", "blocking": False},
        )
        queued = _tool_payload(accepted)
        assert queued["task_id"]
        assert queued["status"] in {"queued", "running", "pending", "completed"}
        deadline = time.monotonic() + 8.0
        final = queued
        while time.monotonic() < deadline:
            poll = _call_tool(client, key, "proagent_get_task", {"task_id": queued["task_id"]})
            final = _tool_payload(poll)
            if final["status"] in {"completed", "failed", "awaiting_human"}:
                break
            time.sleep(0.05)
        assert final["status"] == "completed"

        paused = _call_tool(client, key, "proagent_run_task", {"goal": HITL_PROMPT})
        hitl = _tool_payload(paused)
        assert hitl["status"] == "awaiting_human"
        assert hitl["awaiting_human"] is True
        dumped = json.dumps(hitl)
        assert "sk-" not in dumped
        preview = hitl.get("hitl_action_preview")
        if preview is not None:
            assert "arguments" not in json.dumps(preview)


def test_get_task_cross_tenant_isolation(monkeypatch: pytest.MonkeyPatch):
    _enable_mcp_server(monkeypatch)
    with _client() as client:
        tenant_a = _create_tenant(client, "Tenant A")
        tenant_b = _create_tenant(client, "Tenant B")
        created = _tool_payload(
            _call_tool(
                client,
                tenant_a["api_key"],
                "proagent_run_task",
                {"goal": "Summarize conversion risks", "blocking": False},
            )
        )
        task_id = created["task_id"]
        own = _tool_payload(
            _call_tool(client, tenant_a["api_key"], "proagent_get_task", {"task_id": task_id})
        )
        assert own["task_id"] == task_id
        assert own["_isError"] is False

        cross = _call_tool(
            client, tenant_b["api_key"], "proagent_get_task", {"task_id": task_id}
        )
        body = cross.json()
        if "error" in body:
            assert body["error"]["code"] in {-32001, -32602, -32003}
            assert task_id not in json.dumps(body.get("error"))
        else:
            payload = _tool_payload(cross)
            assert payload["_isError"] is True
            assert payload.get("error")
            assert tenant_a["id"] not in json.dumps(payload)


def test_search_kb_list_skills_and_memories(monkeypatch: pytest.MonkeyPatch):
    _enable_mcp_server(monkeypatch)
    with _client() as client:
        tenant = _create_tenant(client)
        key = tenant["api_key"]
        ingested = client.post(
            "/api/v1/kb/ingest/text",
            headers=_auth(key),
            json={
                "title": "Refund policy",
                "content": "Customers may request a refund within 30 days of purchase.",
                "source": "manual",
                "tags": ["policy"],
            },
        )
        assert ingested.status_code == 200, ingested.text

        search = _tool_payload(
            _call_tool(
                client,
                key,
                "proagent_search_kb",
                {"query": "refund within 30 days", "limit": 3, "tags": ["policy"]},
            )
        )
        assert search["_isError"] is False
        assert search["hits"]
        assert search["hits"][0]["snippet"]
        assert search["hits"][0]["doc_id"]

        skills = _tool_payload(_call_tool(client, key, "proagent_list_skills"))
        assert skills["skills"]
        assert skills["skills"][0]["name"]
        assert "description" in skills["skills"][0]
        assert isinstance(skills["skills"][0]["tags"], list)

        saved = _tool_payload(
            _call_tool(
                client,
                key,
                "proagent_save_memory",
                {
                    "content": "Prefers concise weekly conversion summaries.",
                    "kind": "preference",
                    "tags": ["reporting"],
                    "importance": 0.8,
                },
            )
        )
        assert saved["_isError"] is False
        assert saved["id"]
        assert "concise weekly" in saved["content"]

        recalled = _tool_payload(
            _call_tool(
                client,
                key,
                "proagent_recall_memory",
                {"query": "weekly conversion", "limit": 5},
            )
        )
        assert recalled["memories"]
        listed = _tool_payload(
            _call_tool(client, key, "proagent_recall_memory", {"limit": 10})
        )
        assert listed["memories"]


def test_resources_list_and_read_including_cross_tenant(monkeypatch: pytest.MonkeyPatch):
    _enable_mcp_server(monkeypatch)
    with _client() as client:
        tenant_a = _create_tenant(client, "KB A")
        tenant_b = _create_tenant(client, "KB B")
        ingested = client.post(
            "/api/v1/kb/ingest/text",
            headers=_auth(tenant_a["api_key"]),
            json={
                "title": "Runbook A",
                "content": "Restart the payments worker after a 5xx spike.",
                "source": "manual",
            },
        )
        assert ingested.status_code == 200, ingested.text
        doc_id = ingested.json()["document_id"]

        listed = _post_rpc(client, tenant_a["api_key"], _rpc("resources/list"))
        uris = {item["uri"] for item in listed.json()["result"]["resources"]}
        assert "proagent://skills" in uris
        assert "proagent://kb/documents" in uris

        skills = _post_rpc(
            client,
            tenant_a["api_key"],
            _rpc("resources/read", {"uri": "proagent://skills"}),
        )
        skill_text = skills.json()["result"]["contents"][0]["text"]
        catalog = json.loads(skill_text)
        assert catalog["skills"]

        docs = _post_rpc(
            client,
            tenant_a["api_key"],
            _rpc("resources/read", {"uri": "proagent://kb/documents"}),
        )
        documents = json.loads(docs.json()["result"]["contents"][0]["text"])["documents"]
        assert any(item["id"] == doc_id for item in documents)

        own = _post_rpc(
            client,
            tenant_a["api_key"],
            _rpc("resources/read", {"uri": f"proagent://kb/documents/{doc_id}"}),
        )
        own_doc = json.loads(own.json()["result"]["contents"][0]["text"])
        assert own_doc["id"] == doc_id
        assert "payments worker" in own_doc["content"]

        cross = _post_rpc(
            client,
            tenant_b["api_key"],
            _rpc("resources/read", {"uri": f"proagent://kb/documents/{doc_id}"}),
        )
        assert "error" in cross.json()
        assert cross.json()["error"]["code"] in {-32001, -32602}
        assert "payments worker" not in cross.text
        assert tenant_a["id"] not in cross.text


def test_scoped_key_cannot_call_write_tools(monkeypatch: pytest.MonkeyPatch):
    _enable_mcp_server(monkeypatch)
    with _client() as client:
        tenant = _create_tenant(client)
        reader = client.post(
            "/api/v1/tenants/me/keys",
            headers=_auth(tenant["api_key"]),
            json={"name": "reader", "scopes": ["task.read"]},
        )
        reader_key = reader.json()["api_key"]

        denied_run = _call_tool(
            client, reader_key, "proagent_run_task", {"goal": "Summarize conversion risks"}
        )
        body = denied_run.json()
        if "error" in body:
            assert body["error"]["code"] in {-32003, -32603}
        else:
            assert body["result"]["isError"] is True

        denied_save = _call_tool(
            client,
            reader_key,
            "proagent_save_memory",
            {"content": "should not persist"},
        )
        save_body = denied_save.json()
        if "error" in save_body:
            assert save_body["error"]["code"] in {-32003, -32603}
        else:
            assert save_body["result"]["isError"] is True

        allowed = _tool_payload(_call_tool(client, reader_key, "proagent_list_skills"))
        assert allowed["_isError"] is False
        assert allowed["skills"]


def test_kb_resource_read_applies_outbound_dlp(monkeypatch: pytest.MonkeyPatch):
    _enable_mcp_server(monkeypatch)
    email = "alice.dlp@example.com"
    with _client() as client:
        tenant = _create_tenant(client, "DLP KB Co")
        key = tenant["api_key"]
        ingested = client.post(
            "/api/v1/kb/ingest/text",
            headers=_auth(key),
            json={
                "title": "Contact sheet",
                "content": f"Escalate billing questions to {email} today",
                "source": "manual",
            },
        )
        assert ingested.status_code == 200, ingested.text
        doc_id = ingested.json()["document_id"]

        policy = client.put(
            "/api/v1/dlp/policy",
            headers=_auth(key),
            json={
                "enabled": True,
                "mode": "redact",
                "detectors": ["email"],
                "scopes": ["tool_output"],
            },
        )
        assert policy.status_code == 200, policy.text

        listed = _post_rpc(
            client,
            key,
            _rpc("resources/read", {"uri": "proagent://kb/documents"}),
        )
        assert listed.status_code == 200, listed.text
        assert email not in listed.text

        read = _post_rpc(
            client,
            key,
            _rpc("resources/read", {"uri": f"proagent://kb/documents/{doc_id}"}),
        )
        assert read.status_code == 200, read.text
        assert "error" not in read.json()
        assert email not in read.text
        document = json.loads(read.json()["result"]["contents"][0]["text"])
        assert document["id"] == doc_id
        assert email not in document["content"]

        blocked_policy = client.put(
            "/api/v1/dlp/policy",
            headers=_auth(key),
            json={
                "enabled": True,
                "mode": "block",
                "detectors": ["email"],
                "scopes": ["tool_output"],
            },
        )
        assert blocked_policy.status_code == 200, blocked_policy.text
        blocked = _post_rpc(
            client,
            key,
            _rpc("resources/read", {"uri": f"proagent://kb/documents/{doc_id}"}),
        )
        assert blocked.status_code == 200, blocked.text
        assert email not in blocked.text
        assert "error" in blocked.json()
        assert blocked.json()["error"]["message"] == "DLP blocked this request"


def test_jsonrpc_error_cases(monkeypatch: pytest.MonkeyPatch):
    _enable_mcp_server(monkeypatch)
    with _client() as client:
        tenant = _create_tenant(client)
        key = tenant["api_key"]

        parsed = _post_rpc(client, key, "{not-json")
        assert parsed.status_code == 200, parsed.text
        assert parsed.json()["error"]["code"] == -32700

        invalid = _post_rpc(client, key, {"jsonrpc": "1.0", "id": 1, "method": "ping"})
        assert invalid.json()["error"]["code"] == -32600

        missing_method = _post_rpc(client, key, {"jsonrpc": "2.0", "id": 2})
        assert missing_method.json()["error"]["code"] == -32600

        unknown = _post_rpc(client, key, _rpc("tools/unknown"))
        assert unknown.json()["error"]["code"] == -32601

        missing_goal = _call_tool(client, key, "proagent_run_task", {})
        assert missing_goal.json()["error"]["code"] == -32602

        missing_name = _post_rpc(client, key, _rpc("tools/call", {"arguments": {}}))
        assert missing_name.json()["error"]["code"] == -32602

        missing_uri = _post_rpc(client, key, _rpc("resources/read", {}))
        assert missing_uri.json()["error"]["code"] == -32602
