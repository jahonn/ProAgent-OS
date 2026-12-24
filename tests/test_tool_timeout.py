"""Per-tool execution timeouts on ToolRegistry.invoke. Offline mock LLM."""

from __future__ import annotations

import asyncio
import time
from typing import Any, Dict, List, Optional

import pytest

from proagent_os.config import get_settings
from proagent_os.db import get_db, loads, new_id, utcnow
from proagent_os.harness.hitl import STATUS_AWAITING_HUMAN, STATUS_COMPLETED, TaskHitlService
from proagent_os.llm.base import LLMMessage, LLMResponse, ToolCall
from proagent_os.professional.tools.base import Tool, ToolContext, ToolRegistry, ToolResult
from proagent_os.professional.tools.builtins import build_builtin_registry
from proagent_os.professional.tools.timeout import parse_tool_timeouts, resolve_tool_timeout_s
from proagent_os.services import get_services, reset_services


class SlowTool(Tool):
    name = "slow_tool"
    description = "Sleep, then return. Used only in timeout tests."
    parameters = {"type": "object", "properties": {}}

    def __init__(self, delay_s: float = 0.4, *, timeout_s: Optional[float] = None) -> None:
        self.delay_s = delay_s
        self.timeout_s = timeout_s
        self.runs = 0
        self.cancelled = 0

    async def run(self, arguments: Dict[str, Any], ctx: ToolContext) -> ToolResult:
        self.runs += 1
        try:
            await asyncio.sleep(self.delay_s)
        except asyncio.CancelledError:
            self.cancelled += 1
            raise
        return ToolResult(ok=True, output={"slept": self.delay_s})


class GatedSlowTool(SlowTool):
    name = "gated_slow"
    description = "Slow tool that pauses for human approval."
    requires_human_approval = True
    parameters = {
        "type": "object",
        "properties": {"entry": {"type": "string"}},
        "required": ["entry"],
        "additionalProperties": False,
    }


def _tenant(api_key: str) -> str:
    tid = new_id("ten")
    get_db().insert(
        "tenants",
        {
            "id": tid,
            "name": "Timeout Co",
            "api_key": api_key,
            "goals": "",
            "constraints": "",
            "tone": "professional",
            "created_at": utcnow(),
            "key_status": "active",
        },
    )
    return tid


def _allow_analyst_tool(svc, name: str) -> None:
    analyst = svc.agents.get("analyst")
    assert analyst is not None
    if name not in analyst.tools:
        analyst.tools = list(analyst.tools) + [name]


class _SlowSpecialistLLM:
    """Planner → analyst calls slow_tool → text after the observation."""

    def __init__(self, tool_name: str = "slow_tool") -> None:
        self.tool_name = tool_name
        self.saw_timeout = False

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
                return LLMResponse(content="Finished after the tool observation.", model="scripted")
            return LLMResponse(
                content=(
                    '{"steps":[{"agent":"analyst","goal":"wait","tools":["'
                    + self.tool_name
                    + '"]}],"summary":"timeout"}'
                ),
                model="scripted",
            )
        joined = " ".join((m.content or "") for m in messages if isinstance(m.content, str))
        if "tool_timeout" in joined:
            self.saw_timeout = True
            return LLMResponse(content="The tool timed out; finishing cleanly.", model="scripted")
        if "A human approved the pending action" in joined:
            if "tool_timeout" in joined:
                self.saw_timeout = True
            return LLMResponse(content="Approved path finished after the observation.", model="scripted")
        return LLMResponse(
            content=None,
            model="scripted",
            tool_calls=[
                ToolCall(
                    id="tc_slow",
                    name=self.tool_name,
                    arguments={"entry": "deposit"} if self.tool_name == "gated_slow" else {},
                    raw_arguments="",
                )
            ],
        )


def test_default_timeout_settings_leave_mock_path_unchanged():
    settings = get_settings()
    assert settings.tool_timeout_s == 30.0
    assert settings.tool_timeouts == ""
    registry = build_builtin_registry()
    clock = registry.get("clock")
    assert clock is not None
    assert clock.timeout_s is None
    assert registry.effective_timeout_s(clock) == 30.0


@pytest.mark.asyncio
async def test_default_timeout_does_not_break_fast_builtin():
    registry = build_builtin_registry()
    result = await registry.invoke("clock", {}, ToolContext(tenant_id="t1"))
    assert result.ok is True
    assert isinstance(result.output, dict)
    assert "utc" in result.output


@pytest.mark.asyncio
async def test_slow_tool_exceeding_registry_default_returns_timeout_observation():
    registry = ToolRegistry(strict_schema=True, default_timeout_s=0.05, timeout_overrides={})
    tool = SlowTool(delay_s=0.4)
    registry.register(tool)
    started = time.perf_counter()
    result = await registry.invoke("slow_tool", {}, ToolContext(tenant_id="t1"))
    elapsed = time.perf_counter() - started
    assert elapsed < 0.3
    assert result.ok is False
    assert result.output == {"tool": "slow_tool", "error": "tool_timeout", "timeout_s": 0.05}
    assert result.error == "Tool 'slow_tool' timed out after 0.05s"
    assert tool.runs == 1
    assert tool.cancelled == 1


@pytest.mark.asyncio
async def test_per_tool_timeout_s_allows_slow_tool_under_tight_registry_default():
    registry = ToolRegistry(strict_schema=True, default_timeout_s=0.05, timeout_overrides={})
    tool = SlowTool(delay_s=0.12, timeout_s=1.0)
    registry.register(tool)
    result = await registry.invoke("slow_tool", {}, ToolContext(tenant_id="t1"))
    assert result.ok is True
    assert result.output == {"slept": 0.12}
    assert tool.cancelled == 0


@pytest.mark.asyncio
async def test_tighter_per_tool_timeout_s_fires_before_registry_default():
    registry = ToolRegistry(strict_schema=True, default_timeout_s=2.0, timeout_overrides={})
    tool = SlowTool(delay_s=0.4, timeout_s=0.05)
    registry.register(tool)
    started = time.perf_counter()
    result = await registry.invoke("slow_tool", {}, ToolContext(tenant_id="t1"))
    elapsed = time.perf_counter() - started
    assert elapsed < 0.3
    assert result.ok is False
    assert result.output["error"] == "tool_timeout"
    assert result.output["timeout_s"] == 0.05


@pytest.mark.asyncio
async def test_operator_override_beats_tool_timeout_s(monkeypatch):
    monkeypatch.setenv("PROAGENT_TOOL_TIMEOUT_S", "2")
    monkeypatch.setenv("PROAGENT_TOOL_TIMEOUTS", "slow_tool=0.05")
    get_settings.cache_clear()
    registry = build_builtin_registry()
    tool = SlowTool(delay_s=0.4, timeout_s=1.0)
    registry.register(tool)
    started = time.perf_counter()
    result = await registry.invoke("slow_tool", {}, ToolContext(tenant_id="t1"))
    elapsed = time.perf_counter() - started
    assert elapsed < 0.3
    assert result.ok is False
    assert result.output == {"tool": "slow_tool", "error": "tool_timeout", "timeout_s": 0.05}


@pytest.mark.asyncio
async def test_json_operator_override_can_allow_a_slow_tool(monkeypatch):
    monkeypatch.setenv("PROAGENT_TOOL_TIMEOUT_S", "0.05")
    monkeypatch.setenv("PROAGENT_TOOL_TIMEOUTS", '{"slow_tool": 1}')
    get_settings.cache_clear()
    registry = build_builtin_registry()
    tool = SlowTool(delay_s=0.12)
    registry.register(tool)
    result = await registry.invoke("slow_tool", {}, ToolContext(tenant_id="t1"))
    assert result.ok is True
    assert result.output == {"slept": 0.12}


def test_invalid_tool_timeouts_are_skipped_without_crashing_startup(monkeypatch, caplog):
    monkeypatch.setenv("PROAGENT_TOOL_TIMEOUTS", "!!!, slow_tool=nope, ok_tool=4, =3, bad name=2")
    get_settings.cache_clear()
    with caplog.at_level("WARNING"):
        parsed = parse_tool_timeouts(get_settings().tool_timeouts)
        registry = build_builtin_registry()
    assert parsed == {"ok_tool": 4.0}
    clock = registry.get("clock")
    assert clock is not None
    assert registry.effective_timeout_s(clock) == 30.0
    assert any("PROAGENT_TOOL_TIMEOUTS" in rec.message for rec in caplog.records)

    monkeypatch.setenv("PROAGENT_TOOL_TIMEOUTS", "{not json")
    get_settings.cache_clear()
    assert parse_tool_timeouts(get_settings().tool_timeouts) == {}
    registry = build_builtin_registry()
    assert registry.get("clock") is not None


def test_invalid_default_timeout_falls_back_without_crashing(monkeypatch):
    monkeypatch.setenv("PROAGENT_TOOL_TIMEOUT_S", "not-a-number")
    get_settings.cache_clear()
    assert get_settings().tool_timeout_s == 30.0
    registry = build_builtin_registry()
    clock = registry.get("clock")
    assert clock is not None
    assert registry.effective_timeout_s(clock) == 30.0


def test_resolution_order_and_zero_disables():
    assert resolve_tool_timeout_s("clock", default_timeout_s=30.0) == 30.0
    assert resolve_tool_timeout_s("clock", tool_timeout_s=5.0, default_timeout_s=30.0) == 5.0
    assert (
        resolve_tool_timeout_s(
            "clock",
            tool_timeout_s=5.0,
            default_timeout_s=30.0,
            overrides={"clock": 1.5},
        )
        == 1.5
    )
    assert resolve_tool_timeout_s("clock", default_timeout_s=0) is None
    assert resolve_tool_timeout_s("clock", tool_timeout_s=0, default_timeout_s=30.0) is None
    assert (
        resolve_tool_timeout_s(
            "clock",
            tool_timeout_s=5.0,
            default_timeout_s=30.0,
            overrides={"clock": 0},
        )
        is None
    )
    assert resolve_tool_timeout_s("clock", default_timeout_s=999) == 300.0


@pytest.mark.asyncio
async def test_timeout_disabled_allows_slow_tool_to_complete():
    registry = ToolRegistry(strict_schema=True, default_timeout_s=0, timeout_overrides={})
    tool = SlowTool(delay_s=0.08)
    registry.register(tool)
    result = await registry.invoke("slow_tool", {}, ToolContext(tenant_id="t1"))
    assert result.ok is True
    assert result.output == {"slept": 0.08}
    assert tool.cancelled == 0


@pytest.mark.asyncio
async def test_cancelled_error_is_not_reported_as_timeout():
    registry = ToolRegistry(strict_schema=True, default_timeout_s=2.0, timeout_overrides={})
    tool = SlowTool(delay_s=1.0)
    registry.register(tool)

    async def _invoke() -> ToolResult:
        return await registry.invoke("slow_tool", {}, ToolContext(tenant_id="t1"))

    task = asyncio.create_task(_invoke())
    await asyncio.sleep(0.05)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert tool.cancelled == 1


@pytest.mark.asyncio
async def test_specialist_loop_sees_timeout_observation_and_finishes(monkeypatch):
    monkeypatch.setenv("PROAGENT_TOOL_TIMEOUT_S", "0.05")
    get_settings.cache_clear()
    reset_services()
    tid = _tenant("pk_timeout_loop")
    svc = get_services()
    tool = SlowTool(delay_s=0.4)
    svc.tools.register(tool)
    _allow_analyst_tool(svc, "slow_tool")
    llm = _SlowSpecialistLLM("slow_tool")
    monkeypatch.setattr(svc.orchestrator, "llm", llm)

    result = await svc.orchestrator.run_task(tid, "Call the slow tool")
    assert result["status"] == STATUS_COMPLETED
    assert llm.saw_timeout is True
    assert tool.runs == 1
    timeout_rows = [
        row
        for row in result["trace"]
        if row.get("phase") == "tool" and row.get("name") == "slow_tool"
    ]
    assert len(timeout_rows) == 1
    assert timeout_rows[0]["ok"] is False
    assert "timed out" in str(timeout_rows[0].get("error") or "")
    row = get_db().fetchone("SELECT status FROM tasks WHERE id=?", (result["task_id"],))
    assert row["status"] == STATUS_COMPLETED


@pytest.mark.asyncio
async def test_hitl_resume_timeout_records_failed_receipt_and_retry_reuses(monkeypatch):
    monkeypatch.setenv("PROAGENT_TOOL_TIMEOUT_S", "0.05")
    get_settings.cache_clear()
    reset_services()
    tid = _tenant("pk_timeout_hitl")
    svc = get_services()
    tool = GatedSlowTool(delay_s=0.4)
    svc.tools.register(tool)
    _allow_analyst_tool(svc, "gated_slow")
    llm = _SlowSpecialistLLM("gated_slow")
    monkeypatch.setattr(svc.orchestrator, "llm", llm)

    paused = await svc.orchestrator.run_task(tid, "Approve the slow gated tool")
    assert paused["status"] == STATUS_AWAITING_HUMAN
    assert tool.runs == 0

    real_resume = TaskHitlService.resume_task

    def crash_after_timeout(self, tenant_id, task_id, *, actor="", note="", reopen=False):
        if reopen:
            raise RuntimeError("synthetic crash after timed-out gated tool")
        return real_resume(self, tenant_id, task_id, actor=actor, note=note, reopen=reopen)

    monkeypatch.setattr(TaskHitlService, "resume_task", crash_after_timeout)
    with pytest.raises(RuntimeError, match="timed-out gated tool"):
        await svc.orchestrator.resume_after_hitl(tid, paused["task_id"], actor="ops")

    assert tool.runs == 1
    crashed = svc.hitl.get_task(tid, paused["task_id"])
    assert crashed["status"] == STATUS_AWAITING_HUMAN
    receipts = TaskHitlService().list_execute_receipts(tid, paused["task_id"])
    assert len(receipts) == 1
    assert receipts[0]["status"] == "failed"
    assert receipts[0]["status"] != "started"
    observed = loads(receipts[0]["observation_json"], {})
    assert observed["ok"] is False
    assert observed["output"]["error"] == "tool_timeout"
    assert observed["output"]["tool"] == "gated_slow"
    assert "timed out" in str(observed.get("error") or receipts[0].get("error") or "")

    monkeypatch.setattr(TaskHitlService, "resume_task", real_resume)
    resumed = await svc.orchestrator.resume_after_hitl(
        tid, paused["task_id"], actor="ops", note="retry"
    )
    assert resumed["status"] == STATUS_COMPLETED
    assert tool.runs == 1
    reused = [
        event
        for event in resumed["trace"]
        if event.get("phase") == "tool" and event.get("hitl_receipt") == "reused"
    ]
    assert len(reused) == 1
    assert reused[0]["name"] == "gated_slow"
    again = TaskHitlService().list_execute_receipts(tid, paused["task_id"])
    assert len(again) == 1
    assert again[0]["id"] == receipts[0]["id"]
    assert again[0]["status"] == "failed"


@pytest.mark.asyncio
async def test_hitl_resume_timeout_finishes_receipt_and_completes(monkeypatch):
    monkeypatch.setenv("PROAGENT_TOOL_TIMEOUT_S", "0.05")
    get_settings.cache_clear()
    reset_services()
    tid = _tenant("pk_timeout_hitl_ok")
    svc = get_services()
    tool = GatedSlowTool(delay_s=0.4)
    svc.tools.register(tool)
    _allow_analyst_tool(svc, "gated_slow")
    llm = _SlowSpecialistLLM("gated_slow")
    monkeypatch.setattr(svc.orchestrator, "llm", llm)

    paused = await svc.orchestrator.run_task(tid, "Approve the slow gated tool")
    assert paused["status"] == STATUS_AWAITING_HUMAN
    resumed = await svc.orchestrator.resume_after_hitl(
        tid, paused["task_id"], actor="ops", note="go"
    )
    assert resumed["status"] == STATUS_COMPLETED
    assert tool.runs == 1
    receipts = TaskHitlService().list_execute_receipts(tid, paused["task_id"])
    assert len(receipts) == 1
    assert receipts[0]["status"] == "failed"
    observed = loads(receipts[0]["observation_json"], {})
    assert observed["output"]["error"] == "tool_timeout"
