"""Opt-in per-tool and MCP approval policy. Offline mock LLM, local MCP stub."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import pytest
from fastapi.testclient import TestClient

from proagent_os.config import get_settings
from proagent_os.db import get_db, loads, new_id, utcnow
from proagent_os.harness.hitl import STATUS_AWAITING_HUMAN, STATUS_CANCELLED, TaskHitlService
from proagent_os.llm.base import LLMMessage, LLMResponse, ToolCall
from proagent_os.main import create_app
from proagent_os.professional.tools.approval import parse_tool_approval_required
from proagent_os.professional.tools.base import ToolContext
from proagent_os.professional.tools.builtins import build_tool_registry
from proagent_os.rbac import Role, set_tenant_role
from proagent_os.services import get_services, reset_services

FAKE_SERVER = Path(__file__).resolve().parent / "fixtures" / "mcp_fake_server.py"
_MCP_MODULE = "proagent_os.professional.tools.mcp_client"


def _fake_server(**extra: object) -> dict:
    spec = {
        "name": "fake",
        "command": sys.executable,
        "args": [str(FAKE_SERVER)],
        "env": {"PROAGENT_MCP_FAKE_MARK": "marked"},
    }
    spec.update(extra)
    return spec


def _tenant(api_key: str) -> str:
    tid = new_id("ten")
    get_db().insert(
        "tenants",
        {
            "id": tid,
            "name": "Approval Co",
            "api_key": api_key,
            "goals": "",
            "constraints": "",
            "tone": "professional",
            "created_at": utcnow(),
            "key_status": "active",
        },
    )
    return tid


def _allow_mcp_tools(svc, *names: str) -> None:
    analyst = svc.agents.get("analyst")
    assert analyst is not None
    tools = list(analyst.tools)
    for name in names:
        if name not in tools:
            tools.append(name)
    analyst.tools = tools


def _enable_mcp(monkeypatch: pytest.MonkeyPatch, servers: list) -> None:
    monkeypatch.setenv("PROAGENT_MCP_ENABLED", "true")
    monkeypatch.setenv("PROAGENT_MCP_CALL_TIMEOUT_S", "5")
    monkeypatch.setenv("PROAGENT_MCP_SERVERS", json.dumps(servers))
    get_settings.cache_clear()


class _ScriptedToolLLM:
    """Planner → one analyst tool call → text after approval or observation."""

    def __init__(
        self,
        tool_name: str,
        arguments: Dict[str, Any],
        *,
        call_id: str = "tc_gate",
        first_invalid: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.tool_name = tool_name
        self.arguments = arguments
        self.call_id = call_id
        self.first_invalid = first_invalid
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
                return LLMResponse(content="Final after tool policy.", model="scripted")
            return LLMResponse(
                content=json.dumps(
                    {
                        "steps": [
                            {
                                "agent": "analyst",
                                "goal": "call remote",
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
        if self.first_invalid is not None and self.tool_turns == 1:
            return LLMResponse(
                content=None,
                model="scripted",
                tool_calls=[
                    ToolCall(
                        id="tc_bad",
                        name=self.tool_name,
                        arguments=self.first_invalid,
                        raw_arguments="",
                    )
                ],
            )
        if self.first_invalid is not None:
            return LLMResponse(content="Stopped after schema observation.", model="scripted")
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


async def _ping_count(svc) -> str:
    result = await svc.tools.invoke("mcp_fake_ping", {}, ToolContext(tenant_id="ten_count"))
    assert result.ok is True
    return str(result.output["text"])


def test_parse_tool_approval_required_tokens() -> None:
    empty = parse_tool_approval_required("")
    assert empty.is_empty
    assert empty.matches("clock") is False

    policy = parse_tool_approval_required(" http_fetch, mcp_*, *, !!!, mcp_fake_ping ")
    assert policy.match_all is True
    assert policy.matches("clock") is True

    named = parse_tool_approval_required("http_fetch,mcp_fake_ping,mcp_*")
    assert named.match_all is False
    assert named.matches("http_fetch") is True
    assert named.matches("mcp_fake_ping") is True
    assert named.matches("mcp_notes_search") is True
    assert named.matches("clock") is False
    assert named.matches("file_read") is False

    skipped = parse_tool_approval_required("!!!, *foo, http fetch, clock")
    assert skipped.matches("clock") is True
    assert skipped.matches("http_fetch") is False


def test_default_policy_off_keeps_mock_and_skips_mcp_adapter(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sys.modules.pop(_MCP_MODULE, None)
    monkeypatch.setenv("PROAGENT_MCP_ENABLED", "false")
    monkeypatch.setenv("PROAGENT_MCP_SERVERS", json.dumps([_fake_server(require_approval=True)]))
    monkeypatch.setenv("PROAGENT_TOOL_APPROVAL_REQUIRED", "")
    get_settings.cache_clear()
    registry = build_tool_registry()
    try:
        assert _MCP_MODULE not in sys.modules
        assert registry.get("mcp_fake_ping") is None
        clock = registry.get("clock")
        fetch = registry.get("http_fetch")
        approval = registry.get("request_run_approval")
        assert clock is not None and clock.requires_human_approval is False
        assert fetch is not None and fetch.requires_human_approval is False
        assert approval is not None and approval.requires_human_approval is True
    finally:
        registry.close()


def test_invalid_global_tokens_do_not_crash_startup(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PROAGENT_TOOL_APPROVAL_REQUIRED", "!!!, http fetch, *foo")
    get_settings.cache_clear()
    svc = reset_services()
    try:
        clock = svc.tools.get("clock")
        assert clock is not None
        assert clock.requires_human_approval is False
        approval = svc.tools.get("request_run_approval")
        assert approval is not None and approval.requires_human_approval is True
    finally:
        svc.tools.close()


def test_invalid_mcp_approval_config_skips_that_server(monkeypatch: pytest.MonkeyPatch) -> None:
    _enable_mcp(
        monkeypatch,
        [
            _fake_server(name="badflag", require_approval="yes"),
            _fake_server(name="badlist", approval_tools="ping"),
            _fake_server(approval_tools=["ping"]),
        ],
    )
    registry = build_tool_registry()
    try:
        assert registry.get("clock") is not None
        assert registry.get("mcp_badflag_ping") is None
        assert registry.get("mcp_badlist_ping") is None
        ping = registry.get("mcp_fake_ping")
        echo = registry.get("mcp_fake_echo")
        assert ping is not None and ping.requires_human_approval is True
        assert echo is not None and echo.requires_human_approval is False
    finally:
        registry.close()


@pytest.mark.asyncio
async def test_global_knob_gates_registered_mcp_tool(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PROAGENT_TOOL_APPROVAL_REQUIRED", "mcp_fake_ping")
    _enable_mcp(monkeypatch, [_fake_server()])
    svc = reset_services()
    try:
        ping = svc.tools.get("mcp_fake_ping")
        echo = svc.tools.get("mcp_fake_echo")
        assert ping is not None and ping.requires_human_approval is True
        assert echo is not None and echo.requires_human_approval is False
        _allow_mcp_tools(svc, "mcp_fake_ping", "mcp_fake_echo")
        tid = _tenant("pk_approval_global")
        svc.orchestrator.llm = _ScriptedToolLLM("mcp_fake_ping", {"note": "gate"})
        paused = await svc.orchestrator.run_task(tid, "Ping the MCP server")
        assert paused["status"] == STATUS_AWAITING_HUMAN
        assert paused["pending_action"]["tool"] == "mcp_fake_ping"
        assert paused["pending_action"]["arguments"] == {"note": "gate"}
        assert TaskHitlService().list_execute_receipts(tid, paused["task_id"]) == []
        # First tools/call on this process: pause did not invoke ping.
        assert await _ping_count(svc) == "pong:1:marked"
    finally:
        svc.tools.close()


@pytest.mark.asyncio
async def test_per_server_approval_tools_pause_resume_once_and_reuse(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _enable_mcp(monkeypatch, [_fake_server(approval_tools=["ping"])])
    svc = reset_services()
    try:
        ping = svc.tools.get("mcp_fake_ping")
        echo = svc.tools.get("mcp_fake_echo")
        assert ping is not None and ping.requires_human_approval is True
        assert echo is not None and echo.requires_human_approval is False
        _allow_mcp_tools(svc, "mcp_fake_ping", "mcp_fake_echo")

        tid = _tenant("pk_approval_mcp")
        svc.orchestrator.llm = _ScriptedToolLLM("mcp_fake_ping", {"note": "once"})
        paused = await svc.orchestrator.run_task(tid, "Ping after approval")
        assert paused["status"] == STATUS_AWAITING_HUMAN
        assert paused["pending_action"]["kind"] == "gated_tool"
        assert paused["pending_action"]["arguments"] == {"note": "once"}
        assert TaskHitlService().list_execute_receipts(tid, paused["task_id"]) == []

        resumed = await svc.orchestrator.resume_after_hitl(
            tid, paused["task_id"], actor="ops", note="run ping"
        )
        assert resumed["status"] == "completed"
        assert resumed.get("gated_tool_executed") is True
        assert resumed.get("gated_tool") == "mcp_fake_ping"
        receipts = TaskHitlService().list_execute_receipts(tid, paused["task_id"])
        assert len(receipts) == 1
        assert receipts[0]["status"] == "succeeded"
        assert receipts[0]["tool_name"] == "mcp_fake_ping"
        observed = loads(receipts[0]["observation_json"], {})
        assert observed["ok"] is True
        assert observed["output"]["text"] == "pong:1:marked:once"
        executed = [e for e in resumed["trace"] if e.get("hitl_executed") is True]
        assert len(executed) == 1
        assert executed[0]["name"] == "mcp_fake_ping"
        assert executed[0].get("hitl_receipt") == "recorded"

        # Crash window: receipt stored, task still awaiting_human. Second resume
        # reuses the observation and does not call the server again.
        tid2 = _tenant("pk_approval_mcp_reuse")
        svc.orchestrator.llm = _ScriptedToolLLM("mcp_fake_ping", {"note": "reuse"})
        paused2 = await svc.orchestrator.run_task(tid2, "Ping again")
        assert paused2["status"] == STATUS_AWAITING_HUMAN

        real_resume = TaskHitlService.resume_task

        def crash_after_success(self, tenant_id, task_id, *, actor="", note="", reopen=False):
            if reopen:
                raise RuntimeError("synthetic crash after gated MCP success")
            return real_resume(self, tenant_id, task_id, actor=actor, note=note, reopen=reopen)

        monkeypatch.setattr(TaskHitlService, "resume_task", crash_after_success)
        with pytest.raises(RuntimeError, match="synthetic crash after gated MCP success"):
            await svc.orchestrator.resume_after_hitl(tid2, paused2["task_id"], actor="ops")
        crashed = svc.hitl.get_task(tid2, paused2["task_id"])
        assert crashed["status"] == STATUS_AWAITING_HUMAN
        first = TaskHitlService().list_execute_receipts(tid2, paused2["task_id"])
        assert len(first) == 1
        assert first[0]["status"] == "succeeded"
        assert loads(first[0]["observation_json"], {})["output"]["text"] == "pong:2:marked:reuse"

        monkeypatch.setattr(TaskHitlService, "resume_task", real_resume)
        reused = await svc.orchestrator.resume_after_hitl(
            tid2, paused2["task_id"], actor="ops", note="again"
        )
        assert reused["status"] == "completed"
        assert reused.get("gated_tool_executed") is True
        reused_rows = [
            e
            for e in reused["trace"]
            if e.get("phase") == "tool" and e.get("hitl_receipt") == "reused"
        ]
        assert len(reused_rows) == 1
        again = TaskHitlService().list_execute_receipts(tid2, paused2["task_id"])
        assert len(again) == 1
        assert again[0]["id"] == first[0]["id"]
        # Two approved pings only. A third tools/call would be pong:3.
        assert await _ping_count(svc) == "pong:3:marked"
    finally:
        svc.tools.close()


@pytest.mark.asyncio
async def test_reject_never_executes_gated_mcp_tool(monkeypatch: pytest.MonkeyPatch) -> None:
    _enable_mcp(monkeypatch, [_fake_server(require_approval=True)])
    svc = reset_services()
    try:
        ping = svc.tools.get("mcp_fake_ping")
        echo = svc.tools.get("mcp_fake_echo")
        assert ping is not None and ping.requires_human_approval is True
        assert echo is not None and echo.requires_human_approval is True
        _allow_mcp_tools(svc, "mcp_fake_ping")
        tid = _tenant("pk_approval_reject")
        svc.orchestrator.llm = _ScriptedToolLLM("mcp_fake_ping", {})
        paused = await svc.orchestrator.run_task(tid, "Ping")
        assert paused["status"] == STATUS_AWAITING_HUMAN

        rejected = svc.hitl.reject_task(tid, paused["task_id"], actor="ops", note="no")
        assert rejected["status"] == STATUS_CANCELLED
        assert TaskHitlService().list_execute_receipts(tid, paused["task_id"]) == []
        assert await _ping_count(svc) == "pong:1:marked"
    finally:
        svc.tools.close()


@pytest.mark.asyncio
async def test_schema_invalid_gated_mcp_args_do_not_pause(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _enable_mcp(monkeypatch, [_fake_server(approval_tools=["echo"])])
    svc = reset_services()
    try:
        echo = svc.tools.get("mcp_fake_echo")
        ping = svc.tools.get("mcp_fake_ping")
        assert echo is not None and echo.requires_human_approval is True
        assert ping is not None and ping.requires_human_approval is False
        _allow_mcp_tools(svc, "mcp_fake_echo", "mcp_fake_ping")
        tid = _tenant("pk_approval_schema")
        svc.orchestrator.llm = _ScriptedToolLLM(
            "mcp_fake_echo",
            {"text": "ok"},
            first_invalid={},
        )
        result = await svc.orchestrator.run_task(tid, "Echo without text")
        assert result["status"] == "completed"
        row = get_db().fetchone("SELECT status FROM tasks WHERE id=?", (result["task_id"],))
        assert row["status"] == "completed"
        tool_rows = [e for e in result["trace"] if e.get("phase") == "tool"]
        assert tool_rows
        assert tool_rows[0]["name"] == "mcp_fake_echo"
        assert tool_rows[0]["ok"] is False
        assert tool_rows[0].get("schema_validation_failed") is True
        assert tool_rows[0].get("hitl_pause") is not True
        assert TaskHitlService().list_execute_receipts(tid, result["task_id"]) == []
        # Invalid gated call never reached the server; ping is the first tools/call.
        assert await _ping_count(svc) == "pong:1:marked"
        echoed = await svc.tools.invoke(
            "mcp_fake_echo", {"text": "after"}, ToolContext(tenant_id=tid)
        )
        assert echoed.ok is True
        assert echoed.output["text"] == "after"
    finally:
        svc.tools.close()


@pytest.mark.asyncio
async def test_non_gated_mcp_tool_on_same_server_runs_directly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _enable_mcp(monkeypatch, [_fake_server(approval_tools=["ping"])])
    svc = reset_services()
    try:
        _allow_mcp_tools(svc, "mcp_fake_ping", "mcp_fake_echo")
        tid = _tenant("pk_approval_echo")
        svc.orchestrator.llm = _ScriptedToolLLM("mcp_fake_echo", {"text": "hello-mcp"})
        result = await svc.orchestrator.run_task(tid, "Echo without a gate")
        assert result["status"] == "completed"
        tool_rows = [e for e in result["trace"] if e.get("phase") == "tool"]
        assert tool_rows[0]["name"] == "mcp_fake_echo"
        assert tool_rows[0]["ok"] is True
        assert "hello-mcp" in (tool_rows[0].get("output_preview") or "")
        assert TaskHitlService().list_execute_receipts(tid, result["task_id"]) == []
        # Echo was the first tools/call; ping is the second.
        assert await _ping_count(svc) == "pong:2:marked"
    finally:
        svc.tools.close()


@pytest.mark.asyncio
async def test_api_resume_and_reject_gated_mcp_tool(monkeypatch: pytest.MonkeyPatch) -> None:
    _enable_mcp(monkeypatch, [_fake_server(approval_tools=["ping"])])
    svc = reset_services()
    try:
        _allow_mcp_tools(svc, "mcp_fake_ping")
        tid = _tenant("pk_approval_api")
        set_tenant_role(tid, Role.TENANT_OPERATOR.value)
        svc.orchestrator.llm = _ScriptedToolLLM("mcp_fake_ping", {"note": "api"})
        paused = await svc.orchestrator.run_task(tid, "Ping via API")
        assert paused["status"] == STATUS_AWAITING_HUMAN

        app = create_app()
        client = TestClient(app)
        headers = {"Authorization": "Bearer pk_approval_api"}
        resumed = client.post(
            f"/api/v1/tasks/{paused['task_id']}/resume",
            headers=headers,
            json={"note": "ok"},
        )
        assert resumed.status_code == 200, resumed.text
        body = resumed.json()
        assert body["status"] == "completed"
        assert body.get("gated_tool_executed") is True
        receipts = TaskHitlService().list_execute_receipts(tid, paused["task_id"])
        assert len(receipts) == 1
        assert receipts[0]["status"] == "succeeded"
        assert loads(receipts[0]["observation_json"], {})["output"]["text"] == "pong:1:marked:api"

        svc.orchestrator.llm = _ScriptedToolLLM("mcp_fake_ping", {"note": "nope"})
        paused2 = await svc.orchestrator.run_task(tid, "Ping then reject")
        assert paused2["status"] == STATUS_AWAITING_HUMAN
        rejected = client.post(
            f"/api/v1/tasks/{paused2['task_id']}/reject",
            headers=headers,
            json={"note": "stop"},
        )
        assert rejected.status_code == 200, rejected.text
        assert rejected.json()["status"] == STATUS_CANCELLED
        assert TaskHitlService().list_execute_receipts(tid, paused2["task_id"]) == []
        # Resume ran ping once; reject did not. Next ping is the second call.
        assert await _ping_count(svc) == "pong:2:marked"
    finally:
        svc.tools.close()


@pytest.mark.asyncio
async def test_global_knob_can_gate_a_builtin(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PROAGENT_TOOL_APPROVAL_REQUIRED", "clock")
    get_settings.cache_clear()
    svc = reset_services()
    try:
        clock = svc.tools.get("clock")
        assert clock is not None and clock.requires_human_approval is True
        analyst = svc.agents.get("analyst")
        assert analyst is not None
        tid = _tenant("pk_approval_clock")
        svc.orchestrator.llm = _ScriptedToolLLM("clock", {})
        paused = await svc.orchestrator.run_task(tid, "What time is it")
        assert paused["status"] == STATUS_AWAITING_HUMAN
        assert paused["pending_action"]["tool"] == "clock"
        resumed = await svc.orchestrator.resume_after_hitl(tid, paused["task_id"], actor="ops")
        assert resumed["status"] == "completed"
        assert resumed.get("gated_tool_executed") is True
        receipts = TaskHitlService().list_execute_receipts(tid, paused["task_id"])
        assert len(receipts) == 1
        assert receipts[0]["tool_name"] == "clock"
        observed = loads(receipts[0]["observation_json"], {})
        assert observed["ok"] is True
        assert "utc" in observed["output"]
    finally:
        svc.tools.close()


@pytest.mark.asyncio
async def test_request_run_approval_still_pauses_with_policy_off() -> None:
    svc = get_services()
    approval = svc.tools.get("request_run_approval")
    assert approval is not None and approval.requires_human_approval is True
    tid = _tenant("pk_approval_builtin")
    svc.orchestrator.llm = _ScriptedToolLLM(
        "request_run_approval",
        {"reason": "Confirm", "action": {"kind": "demo"}},
    )
    paused = await svc.orchestrator.run_task(tid, "Need confirm")
    assert paused["status"] == STATUS_AWAITING_HUMAN
    assert paused["pending_action"]["tool"] == "request_run_approval"
    assert paused["pause_reason"] == "Confirm"
    resumed = await svc.orchestrator.resume_after_hitl(tid, paused["task_id"], actor="ops")
    assert resumed["status"] == "completed"
    assert resumed.get("gated_tool") == "request_run_approval"
    receipts = TaskHitlService().list_execute_receipts(tid, paused["task_id"])
    assert len(receipts) == 1
    observed = loads(receipts[0]["observation_json"], {})
    assert observed["output"]["side_effect"] == "approval_recorded"
