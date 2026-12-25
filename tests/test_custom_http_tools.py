"""Opt-in per-tenant custom HTTP tools, SSRF guards, and OpenAPI import."""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

import httpx
import pytest
from fastapi.testclient import TestClient

from proagent_os.config import get_settings
from proagent_os.db import get_db
from proagent_os.harness.dlp import invalidate_policy_cache, upsert_policy
from proagent_os.harness.hitl import STATUS_AWAITING_HUMAN, TaskHitlService
from proagent_os.llm.base import LLMMessage, LLMResponse, ToolCall
from proagent_os.main import create_app
from proagent_os.migrations import apply_migrations
from proagent_os.professional.tools import http_tools as http_tools_mod
from proagent_os.professional.tools.base import ToolContext
from proagent_os.professional.tools.http_tools import (
    CustomHttpTool,
    bind_request,
    create_http_tool,
    resolve_tenant_http_tools,
)
from proagent_os.rbac import Role
from proagent_os.services import get_services, reset_services

ADMIN = {"Authorization": "Bearer test-admin-key"}
PUBLIC_BASE = "https://8.8.8.8"
SECRET_VALUE = "super-secret-http-token-xyz"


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


def _enable(monkeypatch: pytest.MonkeyPatch, **extra: str) -> None:
    monkeypatch.setenv("PROAGENT_CUSTOM_HTTP_TOOLS_ENABLED", "true")
    for key, value in extra.items():
        monkeypatch.setenv(key, value)
    get_settings.cache_clear()


def _tool_body(**overrides: Any) -> Dict[str, Any]:
    body = {
        "name": "weather",
        "description": "Lookup weather",
        "method": "GET",
        "url_template": f"{PUBLIC_BASE}/weather/{{city}}",
        "parameters_schema": {
            "type": "object",
            "properties": {
                "city": {"type": "string"},
                "units": {"type": "string"},
            },
            "required": ["city"],
            "additionalProperties": False,
        },
        "param_locations": {"city": "path", "units": "query"},
    }
    body.update(overrides)
    return body


class _Recorder:
    def __init__(self, *, status: int = 200, body: bytes = b'{"ok":true}', redirect: bool = False) -> None:
        self.status = 302 if redirect else status
        self.body = body
        self.redirect = redirect
        self.requests: List[httpx.Request] = []

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        headers = {"Location": "https://8.8.8.8/elsewhere"} if self.redirect else {}
        return httpx.Response(self.status, headers=headers, content=self.body)


class _ScriptedToolLLM:
    def __init__(self, tool_name: str, arguments: Dict[str, Any]) -> None:
        self.tool_name = tool_name
        self.arguments = arguments
        self.tool_turns = 0
        self.seen_tool_names: List[str] = []
        self.call_id = "call_http_1"

    async def chat(
        self,
        messages: List[LLMMessage],
        tools: Optional[List[Dict[str, Any]]] = None,
        tool_choice: Any = None,
    ) -> LLMResponse:
        del tool_choice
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
                return LLMResponse(content="Final after custom HTTP.", model="scripted")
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
                        "summary": "http",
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


def test_migration_0031_schema_and_idempotency() -> None:
    db = get_db()
    names = {row["name"] for row in db.fetchall("SELECT name FROM sqlite_master")}
    assert "tenant_http_tools" in names
    cols = {row["name"] for row in db.fetchall("PRAGMA table_info(tenant_http_tools)")}
    assert cols == {
        "id",
        "tenant_id",
        "name",
        "description",
        "method",
        "url_template",
        "headers_json",
        "secret_headers_json",
        "parameters_schema_json",
        "param_locations_json",
        "timeout_seconds",
        "requires_approval",
        "enabled",
        "created_at",
        "updated_at",
    }
    versions = [
        row["version"]
        for row in db.fetchall("SELECT version FROM schema_migrations ORDER BY version")
    ]
    assert versions[-1] == 33
    assert (
        db.fetchone("SELECT name FROM schema_migrations WHERE version=31")["name"]
        == "0031_custom_http_tools"
    )
    with db.connect() as conn:
        again = apply_migrations(conn)
    assert again == []


def test_default_off_returns_404_and_does_not_overlay() -> None:
    with _client() as client:
        tenant = _create(client, "HTTP Off Co")
        headers = _headers(tenant["api_key"])
        listed = client.get("/api/v1/tools/http", headers=headers)
        assert listed.status_code == 404
        created = client.post("/api/v1/tools/http", headers=headers, json=_tool_body())
        assert created.status_code == 404
        imported = client.post(
            "/api/v1/tools/http/import-openapi",
            headers=headers,
            json={"spec": {"openapi": "3.0.0", "paths": {"/x": {"get": {"operationId": "x"}}}}},
        )
        assert imported.status_code == 404
    svc = get_services()
    overlay = resolve_tenant_http_tools(tenant["id"], svc.tools)
    assert overlay is svc.tools
    assert overlay.get("http_weather") is None


def test_crud_isolation_secret_redaction_and_patch_preserve(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _enable(monkeypatch)
    with _client() as client:
        owner = _create(client, "HTTP Owner Co")
        stranger = _create(client, "HTTP Stranger Co")
        headers = _headers(owner["api_key"])
        stranger_headers = _headers(stranger["api_key"])

        empty = client.get("/api/v1/tools/http", headers=headers)
        assert empty.status_code == 200, empty.text
        assert empty.json()["tools"] == []

        created = client.post(
            "/api/v1/tools/http",
            headers=headers,
            json=_tool_body(
                headers={"X-Trace": "ok"},
                secret_headers={"Authorization": f"Bearer {SECRET_VALUE}"},
            ),
        )
        assert created.status_code == 200, created.text
        body = created.json()
        tool_id = body["id"]
        assert body["name"] == "weather"
        assert body["registry_name"] == "http_weather"
        assert body["secret_header_names"] == ["Authorization"]
        assert "secret_headers" not in body
        assert SECRET_VALUE not in created.text
        assert body["requires_approval"] is False

        listed = client.get("/api/v1/tools/http", headers=headers)
        assert listed.status_code == 200
        assert SECRET_VALUE not in listed.text
        assert listed.json()["tools"][0]["secret_header_names"] == ["Authorization"]

        fetched = client.get(f"/api/v1/tools/http/{tool_id}", headers=headers)
        assert fetched.status_code == 200
        assert SECRET_VALUE not in fetched.text

        patched = client.patch(
            f"/api/v1/tools/http/{tool_id}",
            headers=headers,
            json={"description": "Updated weather"},
        )
        assert patched.status_code == 200, patched.text
        assert patched.json()["description"] == "Updated weather"
        assert patched.json()["secret_header_names"] == ["Authorization"]
        row = get_db().fetchone(
            "SELECT secret_headers_json FROM tenant_http_tools WHERE id=?",
            (tool_id,),
        )
        assert SECRET_VALUE in str(row["secret_headers_json"])

        isolated = client.get("/api/v1/tools/http", headers=stranger_headers)
        assert isolated.status_code == 200
        assert isolated.json()["tools"] == []
        cross = client.get(f"/api/v1/tools/http/{tool_id}", headers=stranger_headers)
        assert cross.status_code == 404
        cross_patch = client.patch(
            f"/api/v1/tools/http/{tool_id}",
            headers=stranger_headers,
            json={"description": "nope"},
        )
        assert cross_patch.status_code == 404

        deleted = client.delete(f"/api/v1/tools/http/{tool_id}", headers=headers)
        assert deleted.status_code == 200
        missing = client.get(f"/api/v1/tools/http/{tool_id}", headers=headers)
        assert missing.status_code == 404


def test_rbac_and_scoped_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    _enable(monkeypatch)
    with _client() as client:
        tenant = _create(client, "HTTP RBAC Co")
        headers = _headers(tenant["api_key"])
        assert client.get("/api/v1/tools/http", headers=ADMIN).status_code == 400

        created = client.post("/api/v1/tools/http", headers=headers, json=_tool_body())
        assert created.status_code == 200, created.text

        reader = client.post(
            "/api/v1/tenants/me/keys",
            headers=headers,
            json={"name": "http-reader", "scopes": ["http_tools.read"]},
        )
        assert reader.status_code == 200, reader.text
        reader_headers = _headers(reader.json()["api_key"])
        assert client.get("/api/v1/tools/http", headers=reader_headers).status_code == 200
        denied = client.post("/api/v1/tools/http", headers=reader_headers, json=_tool_body(name="other"))
        assert denied.status_code == 403

        writer = client.post(
            "/api/v1/tenants/me/keys",
            headers=headers,
            json={"name": "http-writer", "scopes": ["http_tools.read", "http_tools.write"]},
        )
        writer_headers = _headers(writer.json()["api_key"])
        written = client.post(
            "/api/v1/tools/http",
            headers=writer_headers,
            json=_tool_body(name="forecast"),
        )
        assert written.status_code == 200, written.text

        no_scope = client.post(
            "/api/v1/tenants/me/keys",
            headers=headers,
            json={"name": "task-only", "scopes": ["task.read"]},
        )
        no_headers = _headers(no_scope.json()["api_key"])
        assert client.get("/api/v1/tools/http", headers=no_headers).status_code == 403

        role = client.put(
            f"/api/v1/tenants/{tenant['id']}/role",
            headers=ADMIN,
            json={"role": Role.TENANT_READONLY.value},
        )
        assert role.status_code == 200
        assert client.get("/api/v1/tools/http", headers=headers).status_code == 200
        assert (
            client.post("/api/v1/tools/http", headers=headers, json=_tool_body(name="blocked")).status_code
            == 403
        )


@pytest.mark.asyncio
async def test_ssrf_scheme_redirect_and_path_traversal(monkeypatch: pytest.MonkeyPatch) -> None:
    _enable(monkeypatch)
    recorder = _Recorder(redirect=True)
    monkeypatch.setattr(http_tools_mod, "_TEST_HTTP_TRANSPORT", httpx.MockTransport(recorder.handler))
    with _client() as client:
        tenant = _create(client, "HTTP SSRF Co")
        headers = _headers(tenant["api_key"])
        for url in (
            "https://127.0.0.1/latest",
            "https://169.254.169.254/latest/meta-data",
            "https://10.0.0.1/internal",
            "https://192.168.1.9/internal",
            "http://8.8.8.8/weather",
        ):
            blocked = client.post(
                "/api/v1/tools/http",
                headers=headers,
                json=_tool_body(url_template=url, parameters_schema={"type": "object", "properties": {}}),
            )
            assert blocked.status_code == 422, blocked.text

        created = client.post(
            "/api/v1/tools/http",
            headers=headers,
            json=_tool_body(),
        )
        assert created.status_code == 200, created.text
        row = get_db().fetchone(
            "SELECT * FROM tenant_http_tools WHERE id=?",
            (created.json()["id"],),
        )
        tool = CustomHttpTool(row)

        traversal = await tool.run({"city": "../etc"}, ToolContext(tenant_id=tenant["id"]))
        assert traversal.ok is False
        assert "path parameters" in (traversal.error or "")
        slash = await tool.run({"city": "a/b"}, ToolContext(tenant_id=tenant["id"]))
        assert slash.ok is False
        redirected = await tool.run({"city": "paris"}, ToolContext(tenant_id=tenant["id"]))
        assert redirected.ok is False
        assert "redirects are disabled" in (redirected.error or "")


@pytest.mark.asyncio
async def test_parameter_binding_and_response_truncation(monkeypatch: pytest.MonkeyPatch) -> None:
    _enable(monkeypatch, PROAGENT_CUSTOM_HTTP_TOOLS_MAX_RESPONSE_BYTES="256")
    recorder = _Recorder(body=("x" * 300).encode("utf-8"))
    monkeypatch.setattr(http_tools_mod, "_TEST_HTTP_TRANSPORT", httpx.MockTransport(recorder.handler))
    with _client() as client:
        tenant = _create(client, "HTTP Bind Co")
        stored = create_http_tool(
            tenant["id"],
            name="lookup",
            method="POST",
            url_template=f"{PUBLIC_BASE}/items/{{item_id}}",
            parameters_schema={
                "type": "object",
                "properties": {
                    "item_id": {"type": "string"},
                    "q": {"type": "string"},
                    "note": {"type": "string"},
                    "x_token": {"type": "string"},
                },
                "required": ["item_id"],
            },
            param_locations={"item_id": "path", "q": "query", "note": "body", "x_token": "header"},
            secret_headers={"Authorization": f"Bearer {SECRET_VALUE}"},
            requires_approval=False,
        )
        row = get_db().fetchone("SELECT * FROM tenant_http_tools WHERE id=?", (stored["id"],))
        method, url, headers, body = bind_request(
            row,
            {"item_id": "abc", "q": "one", "note": "hello", "x_token": "hdr"},
        )
        assert method == "POST"
        assert url.startswith(f"{PUBLIC_BASE}/items/abc")
        assert "q=one" in url
        assert body == {"note": "hello"}
        assert headers["x_token"] == "hdr"
        assert headers["Authorization"] == f"Bearer {SECRET_VALUE}"

        tool = CustomHttpTool(row)
        result = await tool.run(
            {"item_id": "abc", "q": "one", "note": "hello", "x_token": "hdr"},
            ToolContext(tenant_id=tenant["id"]),
        )
        assert result.ok is True
        assert result.output["truncated"] is True
        assert result.output["text"].endswith("...[truncated]")
        assert recorder.requests
        sent = recorder.requests[0]
        assert sent.method == "POST"
        assert "abc" in str(sent.url)
        assert SECRET_VALUE not in json.dumps(result.output)


@pytest.mark.asyncio
async def test_dlp_scrubs_outbound_non_secret_headers(monkeypatch: pytest.MonkeyPatch) -> None:
    _enable(monkeypatch)
    recorder = _Recorder(body=b'{"ok":true}')
    monkeypatch.setattr(http_tools_mod, "_TEST_HTTP_TRANSPORT", httpx.MockTransport(recorder.handler))
    email = "alice.dlp@example.com"
    with _client() as client:
        tenant = _create(client, "HTTP DLP Co")
        upsert_policy(tenant["id"], enabled=True, mode="redact")
        invalidate_policy_cache()
        stored = create_http_tool(
            tenant["id"],
            name="notify",
            method="POST",
            url_template=f"{PUBLIC_BASE}/notify",
            headers={"X-User": email},
            secret_headers={"Authorization": f"Bearer {SECRET_VALUE}"},
            parameters_schema={"type": "object", "properties": {}},
            requires_approval=False,
        )
        row = get_db().fetchone("SELECT * FROM tenant_http_tools WHERE id=?", (stored["id"],))
        result = await CustomHttpTool(row).run({}, ToolContext(tenant_id=tenant["id"]))
        assert result.ok is True
        assert recorder.requests
        sent = recorder.requests[0]
        assert email not in str(sent.headers.get("X-User") or "")
        assert sent.headers.get("Authorization") == f"Bearer {SECRET_VALUE}"


@pytest.mark.asyncio
async def test_openapi_root_array_body_is_sent_unwrapped(monkeypatch: pytest.MonkeyPatch) -> None:
    _enable(monkeypatch)
    recorder = _Recorder(body=b'{"ok":true}')
    monkeypatch.setattr(http_tools_mod, "_TEST_HTTP_TRANSPORT", httpx.MockTransport(recorder.handler))
    spec = {
        "openapi": "3.0.3",
        "servers": [{"url": PUBLIC_BASE}],
        "paths": {
            "/bulk": {
                "post": {
                    "operationId": "bulkCreate",
                    "requestBody": {
                        "required": True,
                        "content": {
                            "application/json": {
                                "schema": {
                                    "type": "array",
                                    "items": {"type": "string"},
                                }
                            }
                        },
                    },
                }
            }
        },
    }
    with _client() as client:
        tenant = _create(client, "HTTP Array Body Co")
        headers = _headers(tenant["api_key"])
        imported = client.post(
            "/api/v1/tools/http/import-openapi",
            headers=headers,
            json={"spec": spec},
        )
        assert imported.status_code == 200, imported.text
        created = imported.json()["created"][0]
        assert created["param_locations"]["body"] == "body"
        row = get_db().fetchone("SELECT * FROM tenant_http_tools WHERE id=?", (created["id"],))
        method, url, _hdrs, body = bind_request(row, {"body": ["a", "b"]})
        assert method == "POST"
        assert body == ["a", "b"]
        result = await CustomHttpTool(row).run(
            {"body": ["a", "b"]},
            ToolContext(tenant_id=tenant["id"]),
        )
        assert result.ok is True
        assert recorder.requests
        assert json.loads(recorder.requests[0].content.decode("utf-8")) == ["a", "b"]


@pytest.mark.asyncio
async def test_agent_get_and_hitl_post(monkeypatch: pytest.MonkeyPatch) -> None:
    _enable(monkeypatch)
    recorder = _Recorder(body=b'{"temp":21}')
    monkeypatch.setattr(http_tools_mod, "_TEST_HTTP_TRANSPORT", httpx.MockTransport(recorder.handler))
    svc = reset_services()
    try:
        with _client() as client:
            tenant = _create(client, "HTTP Agent Co")
            headers = _headers(tenant["api_key"])
            created = client.post("/api/v1/tools/http", headers=headers, json=_tool_body())
            assert created.status_code == 200, created.text

            overlay = resolve_tenant_http_tools(tenant["id"], svc.tools)
            assert overlay.get("http_weather") is not None
            assert svc.tools.get("http_weather") is None

            svc.orchestrator.llm = _ScriptedToolLLM("http_weather", {"city": "paris"})
            finished = await svc.orchestrator.run_task(tenant["id"], "Lookup weather")
            assert finished["status"] == "completed"
            tool_rows = [e for e in finished["trace"] if e.get("phase") == "tool"]
            assert tool_rows
            assert tool_rows[0]["name"] == "http_weather"
            assert tool_rows[0]["ok"] is True
            assert "http_weather" in svc.orchestrator.llm.seen_tool_names
            assert recorder.requests
            assert recorder.requests[0].method == "GET"

            post = client.post(
                "/api/v1/tools/http",
                headers=headers,
                json=_tool_body(
                    name="create_ticket",
                    method="POST",
                    url_template=f"{PUBLIC_BASE}/tickets",
                    parameters_schema={
                        "type": "object",
                        "properties": {"title": {"type": "string"}},
                        "required": ["title"],
                    },
                    param_locations={"title": "body"},
                ),
            )
            assert post.status_code == 200, post.text
            assert post.json()["requires_approval"] is True
            recorder.requests.clear()
            svc.orchestrator.llm = _ScriptedToolLLM("http_create_ticket", {"title": "outage"})
            paused = await svc.orchestrator.run_task(tenant["id"], "Create ticket")
            assert paused["status"] == STATUS_AWAITING_HUMAN
            assert paused["pending_action"]["tool"] == "http_create_ticket"
            assert recorder.requests == []
            resumed = client.post(
                f"/api/v1/tasks/{paused['task_id']}/resume",
                headers=headers,
                json={"note": "ok"},
            )
            assert resumed.status_code == 200, resumed.text
            body = resumed.json()
            assert body["status"] == "completed"
            assert body.get("gated_tool_executed") is True
            receipts = TaskHitlService().list_execute_receipts(tenant["id"], paused["task_id"])
            assert len(receipts) == 1
            assert receipts[0]["tool_name"] == "http_create_ticket"
            assert recorder.requests
            assert recorder.requests[0].method == "POST"
    finally:
        svc.tools.close()


def test_openapi_yaml_json_dry_run_and_overwrite(monkeypatch: pytest.MonkeyPatch) -> None:
    _enable(monkeypatch)
    spec_obj = {
        "openapi": "3.0.3",
        "servers": [{"url": PUBLIC_BASE}],
        "paths": {
            "/pets/{pet_id}": {
                "get": {
                    "operationId": "getPet",
                    "summary": "Fetch a pet",
                    "parameters": [
                        {
                            "name": "pet_id",
                            "in": "path",
                            "required": True,
                            "schema": {"type": "string"},
                        }
                    ],
                },
                "post": {
                    "operationId": "updatePet",
                    "requestBody": {
                        "required": True,
                        "content": {
                            "application/json": {
                                "schema": {
                                    "type": "object",
                                    "properties": {"name": {"type": "string"}},
                                    "required": ["name"],
                                }
                            }
                        },
                    },
                },
            }
        },
    }
    yaml_spec = """
openapi: 3.1.0
servers:
  - url: https://8.8.8.8
paths:
  /status:
    get:
      operationId: getStatus
      summary: Status
"""
    with _client() as client:
        tenant = _create(client, "HTTP OpenAPI Co")
        headers = _headers(tenant["api_key"])
        dry = client.post(
            "/api/v1/tools/http/import-openapi",
            headers=headers,
            json={"spec": spec_obj, "dry_run": True, "name_prefix": "acme"},
        )
        assert dry.status_code == 200, dry.text
        dry_body = dry.json()
        assert dry_body["dry_run"] is True
        names = {item["name"] for item in dry_body["tools"]}
        assert "acme_getpet" in names
        assert "acme_updatepet" in names
        listed = client.get("/api/v1/tools/http", headers=headers)
        assert listed.json()["tools"] == []

        imported = client.post(
            "/api/v1/tools/http/import-openapi",
            headers=headers,
            json={"spec": spec_obj, "name_prefix": "acme"},
        )
        assert imported.status_code == 200, imported.text
        created_names = {item["name"] for item in imported.json()["created"]}
        assert created_names == {"acme_getpet", "acme_updatepet"}
        tools = {item["name"]: item for item in client.get("/api/v1/tools/http", headers=headers).json()["tools"]}
        assert tools["acme_getpet"]["requires_approval"] is False
        assert tools["acme_updatepet"]["requires_approval"] is True
        assert tools["acme_getpet"]["param_locations"]["pet_id"] == "path"

        again = client.post(
            "/api/v1/tools/http/import-openapi",
            headers=headers,
            json={"spec": spec_obj, "name_prefix": "acme"},
        )
        assert again.status_code == 200
        assert again.json()["created"] == []
        assert again.json()["skipped"]

        overwritten = client.post(
            "/api/v1/tools/http/import-openapi",
            headers=headers,
            json={"spec": spec_obj, "name_prefix": "acme", "overwrite": True},
        )
        assert overwritten.status_code == 200, overwritten.text
        assert len(overwritten.json()["created"]) == 2

        yaml_import = client.post(
            "/api/v1/tools/http/import-openapi",
            headers=headers,
            json={"spec": yaml_spec},
        )
        assert yaml_import.status_code == 200, yaml_import.text
        yaml_names = {item["name"] for item in yaml_import.json()["created"]}
        assert "getstatus" in yaml_names
