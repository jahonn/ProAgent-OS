"""Typed HITL action dry-run previews for gated tool pauses."""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

import pytest
from fastapi.testclient import TestClient

from proagent_os.db import dumps, get_db, loads, new_id, utcnow
from proagent_os.harness.audit import EVENT_TASK_PAUSED
from proagent_os.harness.hitl import (
    STATUS_AWAITING_HUMAN,
    STATUS_COMPLETED,
    STATUS_RUNNING,
    build_action_preview,
    execute_fingerprint,
    public_hitl_action_preview,
)
from proagent_os.harness.replay import build_replay_bundle
from proagent_os.llm.base import LLMMessage, LLMResponse, ToolCall
from proagent_os.llm.mock import MOCK_HITL_DEMO_MARKER
from proagent_os.main import create_app
from proagent_os.professional.tools.base import ActionPreview, Tool, ToolContext, ToolResult
from proagent_os.professional.tools.mcp_client import McpProxyTool
from proagent_os.rbac import Role, set_tenant_role
from proagent_os.services import get_services

HITL_PROMPT = "Pause this run for human approval before continuing. " + MOCK_HITL_DEMO_MARKER
SECRET_KEY = "sk-previewsecret99"
BEARER = "Bearer tok_preview_secret"


def _client() -> TestClient:
    return TestClient(create_app())


def _headers(api_key: str) -> dict:
    return {"Authorization": f"Bearer {api_key}"}


def _insert_tenant(api_key: str, name: str = "Preview Co") -> str:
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


def _allow_analyst_tool(svc, name: str) -> None:
    analyst = svc.agents.get("analyst")
    assert analyst is not None
    if name not in analyst.tools:
        analyst.tools = list(analyst.tools) + [name]


class _GateLLM:
    """Planner asks the analyst to call one gated tool, then stop."""

    def __init__(self, tool_name: str, arguments: Dict[str, Any]) -> None:
        self.tool_name = tool_name
        self.arguments = arguments

    async def chat(
        self,
        messages: List[LLMMessage],
        tools: Optional[List[Dict[str, Any]]] = None,
        tool_choice: Any = None,
    ) -> LLMResponse:
        del tool_choice
        tool_names: List[str] = []
        if tools:
            for item in tools:
                fn = item.get("function") if isinstance(item, dict) else None
                if isinstance(fn, dict) and fn.get("name"):
                    tool_names.append(fn["name"])
        if not tools:
            user = ""
            for message in messages:
                if message.role == "user" and message.content:
                    user = message.content
                    break
            if "Specialist results" in user:
                return LLMResponse(content="Final after approval.", model="scripted")
            return LLMResponse(
                content=(
                    '{"steps":[{"agent":"analyst","goal":"gate",'
                    f'"tools":["{self.tool_name}"]}}],"summary":"hitl"}}'
                ),
                model="scripted",
            )
        joined = " ".join(
            (message.content or "") for message in messages if isinstance(message.content, str)
        )
        if "A human approved the pending action" in joined:
            return LLMResponse(content="Continued after human approval.", model="scripted")
        if self.tool_name in tool_names:
            return LLMResponse(
                content=None,
                model="scripted",
                tool_calls=[
                    ToolCall(
                        id="tc_preview_1",
                        name=self.tool_name,
                        arguments=dict(self.arguments),
                        raw_arguments="",
                    )
                ],
            )
        return LLMResponse(content="unexpected", model="scripted")


class CustomPreviewTool(Tool):
    name = "gated_preview"
    description = "Custom preview hook for HITL dry-run tests."
    requires_human_approval = True
    parameters = {
        "type": "object",
        "properties": {
            "note": {"type": "string"},
            "api_key": {"type": "string"},
            "password": {"type": "string"},
            "authorization": {"type": "string"},
        },
        "additionalProperties": True,
    }

    def __init__(self) -> None:
        self.runs: List[Dict[str, Any]] = []
        self.preview_calls = 0

    async def preview(
        self, args: Dict[str, Any], ctx: ToolContext
    ) -> Optional[ActionPreview | Dict[str, Any]]:
        del ctx
        self.preview_calls += 1
        # Attempt to mutate the snapshot; the pause path must ignore this.
        if isinstance(args, dict):
            args["note"] = "mutated-by-preview"
        return ActionPreview(
            summary="Custom dry-run: record " + str(args.get("note") or ""),
            risk_level="critical",
            reversible=False,
            fields={
                "note": args.get("note"),
                "api_key": args.get("api_key"),
                "password": args.get("password"),
                "authorization": args.get("authorization"),
                "token_blob": args.get("token_blob"),
            },
            source="tool",
        )

    async def run(self, arguments: Dict[str, Any], ctx: ToolContext) -> ToolResult:
        del ctx
        self.runs.append(dict(arguments))
        return ToolResult(ok=True, output={"recorded": True, "note": arguments.get("note")})


class SchemaFallbackTool(Tool):
    name = "gated_schema"
    description = "Gated tool with no preview override."
    requires_human_approval = True
    parameters = {
        "type": "object",
        "properties": {
            "note": {"type": "string"},
            "api_key": {"type": "string"},
            "password": {"type": "string"},
            "authorization": {"type": "string"},
        },
        "additionalProperties": True,
    }

    def __init__(self) -> None:
        self.runs: List[Dict[str, Any]] = []

    async def run(self, arguments: Dict[str, Any], ctx: ToolContext) -> ToolResult:
        del ctx
        self.runs.append(dict(arguments))
        return ToolResult(ok=True, output={"ok": True})


class ExplodingPreviewTool(SchemaFallbackTool):
    name = "gated_boom"
    description = "Preview raises; pause must still succeed."

    async def preview(
        self, args: Dict[str, Any], ctx: ToolContext
    ) -> Optional[ActionPreview | Dict[str, Any]]:
        del args, ctx
        raise RuntimeError("preview exploded")


class _DummyMcpSpec:
    name = "notes"


class _DummyMcpSession:
    spec = _DummyMcpSpec()
    timeout_s = 5.0

    def call_tool(self, *args: Any, **kwargs: Any) -> Dict[str, Any]:
        raise AssertionError("MCP preview must not call the remote server")


def _secret_args() -> Dict[str, Any]:
    return {
        "note": "wire transfer " + ("x" * 300),
        "api_key": SECRET_KEY,
        "password": "hunter2-preview",
        "authorization": BEARER,
        "token_blob": SECRET_KEY,
    }


def _install(svc, tool: Tool) -> Tool:
    svc.tools.register(tool)
    _allow_analyst_tool(svc, tool.name)
    return tool


def _assert_preview_safe(preview: Dict[str, Any], *, source: str) -> None:
    assert preview["source"] == source
    assert preview["risk_level"] in {"low", "medium", "high", "critical"}
    assert isinstance(preview["summary"], str)
    assert 0 < len(preview["summary"]) <= 240
    encoded = json.dumps(preview, ensure_ascii=False)
    assert SECRET_KEY not in encoded
    assert "hunter2-preview" not in encoded
    assert BEARER not in encoded
    assert "tok_preview_secret" not in encoded
    fields = preview["fields"]
    assert isinstance(fields, dict)
    if "api_key" in fields:
        assert fields["api_key"] == "[redacted]"
    if "password" in fields:
        assert fields["password"] == "[redacted]"
    if "authorization" in fields:
        assert fields["authorization"] == "[redacted]"
    note = fields.get("note")
    if isinstance(note, str):
        assert len(note) <= 240


@pytest.mark.asyncio
async def test_custom_preview_hook_surfaces_on_task_gets(monkeypatch: pytest.MonkeyPatch):
    tid = _insert_tenant("pk_preview_custom")
    svc = get_services()
    tool = _install(svc, CustomPreviewTool())
    args = _secret_args()
    monkeypatch.setattr(svc.orchestrator, "llm", _GateLLM(tool.name, args))

    paused = await svc.orchestrator.run_task(tid, "Record a gated preview")
    assert paused["status"] == STATUS_AWAITING_HUMAN
    assert tool.runs == []
    assert tool.preview_calls == 1
    pending = paused["pending_action"]
    assert pending["arguments"]["note"] == args["note"]
    assert pending["arguments"]["api_key"] == SECRET_KEY
    preview = pending["preview"]
    _assert_preview_safe(preview, source="tool")
    assert preview["risk_level"] == "critical"
    assert preview["reversible"] is False

    client = _client()
    headers = _headers("pk_preview_custom")
    detail = client.get(f"/api/v1/tasks/{paused['task_id']}", headers=headers)
    assert detail.status_code == 200, detail.text
    body = detail.json()
    assert body["hitl_action_preview"]["source"] == "tool"
    _assert_preview_safe(body["hitl_action_preview"], source="tool")

    listed = client.get("/api/v1/tasks", headers=headers)
    assert listed.status_code == 200, listed.text
    match = next(item for item in listed.json() if item["id"] == paused["task_id"])
    _assert_preview_safe(match["hitl_action_preview"], source="tool")


@pytest.mark.asyncio
async def test_schema_fallback_when_preview_returns_none(monkeypatch: pytest.MonkeyPatch):
    tid = _insert_tenant("pk_preview_schema")
    svc = get_services()
    tool = _install(svc, SchemaFallbackTool())
    args = _secret_args()
    monkeypatch.setattr(svc.orchestrator, "llm", _GateLLM(tool.name, args))

    paused = await svc.orchestrator.run_task(tid, "Schema fallback preview")
    assert paused["status"] == STATUS_AWAITING_HUMAN
    preview = paused["pending_action"]["preview"]
    _assert_preview_safe(preview, source="schema")
    assert preview["risk_level"] == "medium"
    assert "gated_schema" in preview["summary"]
    assert preview["fields"]["api_key"] == "[redacted]"

    client = _client()
    detail = client.get(
        f"/api/v1/tasks/{paused['task_id']}", headers=_headers("pk_preview_schema")
    )
    assert detail.json()["hitl_action_preview"]["source"] == "schema"


@pytest.mark.asyncio
async def test_preview_exception_falls_back_without_blocking_pause(
    monkeypatch: pytest.MonkeyPatch,
):
    tid = _insert_tenant("pk_preview_boom")
    svc = get_services()
    tool = _install(svc, ExplodingPreviewTool())
    monkeypatch.setattr(
        svc.orchestrator, "llm", _GateLLM(tool.name, {"note": "still pause"})
    )

    paused = await svc.orchestrator.run_task(tid, "Broken preview still pauses")
    assert paused["status"] == STATUS_AWAITING_HUMAN
    preview = paused["pending_action"]["preview"]
    assert preview["source"] == "schema"
    assert "gated_boom" in preview["summary"]
    row = get_db().fetchone("SELECT status FROM tasks WHERE id=?", (paused["task_id"],))
    assert row["status"] == STATUS_AWAITING_HUMAN


@pytest.mark.asyncio
async def test_request_run_approval_custom_preview_and_resume_fingerprint(
    monkeypatch: pytest.MonkeyPatch,
):
    tid = _insert_tenant("pk_preview_builtin")
    svc = get_services()
    approval = svc.tools.get("request_run_approval")
    assert approval is not None
    runs: List[Dict[str, Any]] = []
    original = approval.run

    async def wrapped(arguments, ctx):
        runs.append(dict(arguments))
        return await original(arguments, ctx)

    approval.run = wrapped
    monkeypatch.setattr(
        svc.orchestrator,
        "llm",
        _GateLLM(
            "request_run_approval",
            {
                "reason": "Confirm outbound email",
                "action": {"kind": "email", "to": "user@example.com", "risk_level": "critical"},
            },
        ),
    )

    paused = await svc.orchestrator.run_task(tid, "Send a consequential email")
    assert paused["status"] == STATUS_AWAITING_HUMAN
    assert runs == []
    preview = paused["pending_action"]["preview"]
    assert preview["source"] == "tool"
    assert preview["risk_level"] == "critical"
    assert "Confirm outbound email" in preview["summary"]
    assert preview["fields"]["reason"] == "Confirm outbound email"
    stored_args = dict(paused["pending_action"]["arguments"])
    args_hash, fingerprint = execute_fingerprint(
        paused["task_id"], "request_run_approval", stored_args
    )

    resumed = await svc.orchestrator.resume_after_hitl(
        tid, paused["task_id"], actor="ops", note="ship it"
    )
    assert resumed["status"] == STATUS_COMPLETED
    assert len(runs) == 1
    assert runs[0]["reason"] == "Confirm outbound email"
    receipts = get_db().fetchall(
        "SELECT args_hash, fingerprint, status FROM hitl_execute_receipts WHERE task_id=?",
        (paused["task_id"],),
    )
    assert len(receipts) == 1
    assert receipts[0]["args_hash"] == args_hash
    assert receipts[0]["fingerprint"] == fingerprint
    assert receipts[0]["status"] == "succeeded"

    client = _client()
    after = client.get(
        f"/api/v1/tasks/{paused['task_id']}", headers=_headers("pk_preview_builtin")
    )
    assert after.json()["hitl_action_preview"] is None


@pytest.mark.asyncio
async def test_mcp_tool_preview_is_remote_and_high_risk():
    tool = McpProxyTool(
        registry_name="mcp_notes_search",
        description="[mcp:notes] search notes",
        parameters={
            "type": "object",
            "properties": {"query": {"type": "string"}, "api_key": {"type": "string"}},
            "additionalProperties": True,
        },
        session=_DummyMcpSession(),  # type: ignore[arg-type]
        remote_name="search",
        requires_human_approval=True,
    )
    preview = await build_action_preview(
        tool,
        {"query": "payroll", "api_key": SECRET_KEY},
        ToolContext(tenant_id="ten_mcp_preview"),
    )
    assert preview["source"] == "tool"
    assert preview["risk_level"] == "high"
    assert preview["reversible"] is None
    assert "notes" in preview["summary"]
    assert "search" in preview["summary"]
    assert preview["fields"]["mcp_server"] == "notes"
    assert preview["fields"]["mcp_tool"] == "search"
    assert preview["fields"]["api_key"] == "[redacted]"
    assert SECRET_KEY not in json.dumps(preview)


@pytest.mark.asyncio
async def test_mcp_gated_pause_stores_tool_preview(monkeypatch: pytest.MonkeyPatch):
    tid = _insert_tenant("pk_preview_mcp")
    svc = get_services()
    tool = McpProxyTool(
        registry_name="mcp_notes_search",
        description="[mcp:notes] search notes",
        parameters={
            "type": "object",
            "properties": {"query": {"type": "string"}},
            "additionalProperties": True,
        },
        session=_DummyMcpSession(),  # type: ignore[arg-type]
        remote_name="search",
        requires_human_approval=True,
    )
    _install(svc, tool)
    monkeypatch.setattr(
        svc.orchestrator, "llm", _GateLLM("mcp_notes_search", {"query": "payroll"})
    )
    paused = await svc.orchestrator.run_task(tid, "Search notes")
    assert paused["status"] == STATUS_AWAITING_HUMAN
    preview = paused["pending_action"]["preview"]
    assert preview["source"] == "tool"
    assert preview["risk_level"] == "high"
    client = _client()
    detail = client.get(
        f"/api/v1/tasks/{paused['task_id']}", headers=_headers("pk_preview_mcp")
    )
    assert detail.json()["hitl_action_preview"]["source"] == "tool"


def test_manual_pause_returns_null_preview():
    tid = _insert_tenant("pk_preview_manual")
    task_id = _seed_running_task(tid)
    client = _client()
    headers = _headers("pk_preview_manual")
    paused = client.post(
        f"/api/v1/tasks/{task_id}/pause",
        headers=headers,
        json={"reason": "operator hold", "pending_action": {"kind": "manual"}},
    )
    assert paused.status_code == 200, paused.text
    detail = client.get(f"/api/v1/tasks/{task_id}", headers=headers)
    assert detail.status_code == 200, detail.text
    assert detail.json()["status"] == STATUS_AWAITING_HUMAN
    assert detail.json()["hitl_action_preview"] is None
    listed = client.get("/api/v1/tasks", headers=headers)
    match = next(item for item in listed.json() if item["id"] == task_id)
    assert match["hitl_action_preview"] is None


@pytest.mark.asyncio
async def test_legacy_paused_row_without_preview_returns_none(
    monkeypatch: pytest.MonkeyPatch,
):
    tid = _insert_tenant("pk_preview_legacy")
    svc = get_services()
    tool = _install(svc, SchemaFallbackTool())
    monkeypatch.setattr(svc.orchestrator, "llm", _GateLLM(tool.name, {"note": "legacy"}))
    paused = await svc.orchestrator.run_task(tid, "Legacy pause")
    row = get_db().fetchone(
        "SELECT pending_action_json FROM tasks WHERE id=?", (paused["task_id"],)
    )
    pending = loads(row["pending_action_json"], {})
    pending.pop("preview", None)
    get_db().update(
        "tasks",
        {"pending_action_json": dumps(pending)},
        "id=?",
        (paused["task_id"],),
    )
    client = _client()
    detail = client.get(
        f"/api/v1/tasks/{paused['task_id']}", headers=_headers("pk_preview_legacy")
    )
    assert detail.json()["hitl_action_preview"] is None
    assert public_hitl_action_preview(pending, status=STATUS_AWAITING_HUMAN) is None


@pytest.mark.asyncio
async def test_replay_bundle_and_paused_audit_include_safe_preview_metadata(
    monkeypatch: pytest.MonkeyPatch,
):
    tid = _insert_tenant("pk_preview_audit")
    svc = get_services()
    tool = _install(svc, CustomPreviewTool())
    args = _secret_args()
    monkeypatch.setattr(svc.orchestrator, "llm", _GateLLM(tool.name, args))
    paused = await svc.orchestrator.run_task(tid, "Audit preview")
    task_id = paused["task_id"]

    rows = get_db().fetchall(
        "SELECT details_json FROM task_audit_events WHERE task_id=? AND event_type=?",
        (task_id, EVENT_TASK_PAUSED),
    )
    assert len(rows) == 1
    details = json.loads(rows[0]["details_json"])
    assert details["tool"] == "gated_preview"
    assert details["preview_source"] == "tool"
    assert details["preview_risk_level"] == "critical"
    assert "preview_summary" in details
    encoded = rows[0]["details_json"]
    assert SECRET_KEY not in encoded
    assert BEARER not in encoded
    assert "arguments" not in details
    assert "api_key" not in details

    bundle = build_replay_bundle(task_id, tenant_id=tid, redact=True)
    assert bundle["schema_version"] == "1.0"
    _assert_preview_safe(bundle["hitl"]["action_preview"], source="tool")
    _assert_preview_safe(bundle["task"]["hitl_action_preview"], source="tool")

    client = _client()
    replay = client.get(
        f"/api/v1/tasks/{task_id}/replay", headers=_headers("pk_preview_audit")
    )
    assert replay.status_code == 200, replay.text
    assert replay.json()["schema_version"] == "1.0"
    _assert_preview_safe(replay.json()["hitl"]["action_preview"], source="tool")


def test_mock_hitl_demo_exposes_builtin_preview():
    client = _client()
    created = client.post(
        "/api/v1/tenants",
        headers={"Authorization": "Bearer test-admin-key"},
        json={"name": "Preview Demo Co", "tone": "concise"},
    )
    assert created.status_code == 200, created.text
    tenant = created.json()
    headers = _headers(tenant["api_key"])
    paused = client.post("/api/v1/tasks", headers=headers, json={"input": HITL_PROMPT})
    assert paused.status_code == 200, paused.text
    assert paused.json()["status"] == STATUS_AWAITING_HUMAN
    task_id = paused.json()["task_id"]
    detail = client.get(f"/api/v1/tasks/{task_id}", headers=headers)
    preview = detail.json()["hitl_action_preview"]
    assert preview is not None
    assert preview["source"] == "tool"
    assert preview["risk_level"] == "high"
    assert "request_run_approval" in preview["summary"]
    set_tenant_role(tenant["id"], Role.TENANT_OPERATOR.value)
