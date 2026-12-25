"""Opt-in per-tool, per-tenant rate limits on ToolRegistry.invoke. Offline mock LLM."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import pytest

from proagent_os.config import get_settings
from proagent_os.db import get_db, loads, new_id, utcnow
from proagent_os.harness.hitl import STATUS_AWAITING_HUMAN, STATUS_COMPLETED, TaskHitlService
from proagent_os.llm.base import LLMMessage, LLMResponse, ToolCall
from proagent_os.professional.tools.base import Tool, ToolContext, ToolRegistry, ToolResult
from proagent_os.professional.tools.builtins import build_builtin_registry
from proagent_os.professional.tools.rate_limit import (
    RateLimitRule,
    SlidingWindowRateLimiter,
    parse_tool_rate_limits,
    resolve_tool_rate_limit,
)
from proagent_os.services import get_services, reset_services


class FakeClock:
    def __init__(self, start: float = 1_000.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class CountingTool(Tool):
    name = "counting_tool"
    description = "Count successful runs. Used only in rate-limit tests."
    parameters = {
        "type": "object",
        "properties": {"label": {"type": "string"}},
        "required": ["label"],
        "additionalProperties": False,
    }

    def __init__(self, *, rate_limit: Optional[RateLimitRule] = None) -> None:
        self.rate_limit = rate_limit
        self.runs = 0

    async def run(self, arguments: Dict[str, Any], ctx: ToolContext) -> ToolResult:
        self.runs += 1
        return ToolResult(ok=True, output={"runs": self.runs, "label": arguments.get("label")})


class PrefixedTool(CountingTool):
    name = "mcp_counting"


class GatedCountingTool(CountingTool):
    name = "gated_counting"
    description = "Counting tool that pauses for human approval."
    requires_human_approval = True


def _registry(
    *,
    clock: Optional[FakeClock] = None,
    policy: str = "",
    max_tracked_keys: int = 4096,
    default_timeout_s: float = 0,
) -> ToolRegistry:
    limiter = SlidingWindowRateLimiter(
        clock=clock or FakeClock(),
        max_tracked_keys=max_tracked_keys,
    )
    return ToolRegistry(
        strict_schema=True,
        default_timeout_s=default_timeout_s,
        timeout_overrides={},
        rate_limit_policy=parse_tool_rate_limits(policy),
        rate_limiter=limiter,
    )


def _tenant(api_key: str) -> str:
    tid = new_id("ten")
    get_db().insert(
        "tenants",
        {
            "id": tid,
            "name": "Rate Limit Co",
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


class _CountingSpecialistLLM:
    """Planner → analyst calls counting_tool → text after the observation."""

    def __init__(self, tool_name: str = "counting_tool") -> None:
        self.tool_name = tool_name
        self.saw_rate_limited = False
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
                return LLMResponse(content="Finished after the tool observation.", model="scripted")
            return LLMResponse(
                content=(
                    '{"steps":[{"agent":"analyst","goal":"count","tools":["'
                    + self.tool_name
                    + '"]}],"summary":"rate-limit"}'
                ),
                model="scripted",
            )
        self.tool_turns += 1
        joined = " ".join((m.content or "") for m in messages if isinstance(m.content, str))
        if "tool_rate_limited" in joined:
            self.saw_rate_limited = True
            return LLMResponse(content="The tool was rate limited; finishing cleanly.", model="scripted")
        if "A human approved the pending action" in joined:
            if "tool_rate_limited" in joined:
                self.saw_rate_limited = True
            return LLMResponse(content="Approved path finished after the observation.", model="scripted")
        return LLMResponse(
            content=None,
            model="scripted",
            tool_calls=[
                ToolCall(
                    id="tc_count",
                    name=self.tool_name,
                    arguments={"label": "one"},
                    raw_arguments="",
                )
            ],
        )


def test_default_rate_limit_settings_leave_mock_path_unchanged():
    settings = get_settings()
    assert settings.tool_rate_limits == ""
    registry = build_builtin_registry()
    clock = registry.get("clock")
    assert clock is not None
    assert clock.rate_limit is None
    assert registry.effective_rate_limit(clock) is None


def test_parse_json_compact_glob_star_and_off():
    compact = parse_tool_rate_limits("web_fetch=10/60,mcp_*=30/60,*=5/10")
    assert compact.exact["web_fetch"] == RateLimitRule(max_calls=10, window_s=60.0)
    assert compact.prefixes[0] == ("mcp_", RateLimitRule(max_calls=30, window_s=60.0))
    assert compact.match_all_set is True
    assert compact.match_all == RateLimitRule(max_calls=5, window_s=10.0)

    payload = parse_tool_rate_limits(
        '{"web_fetch": "10/60", "mcp_*": {"max_calls": 30, "window_s": 60}, "clock": "off", "file_read": 0}'
    )
    assert payload.exact["web_fetch"] == RateLimitRule(max_calls=10, window_s=60.0)
    assert payload.prefixes[0][1] == RateLimitRule(max_calls=30, window_s=60.0)
    assert payload.exact["clock"] is None
    assert payload.exact["file_read"] is None


def test_invalid_rate_limit_entries_are_skipped_without_crashing_startup(monkeypatch, caplog):
    monkeypatch.setenv(
        "PROAGENT_TOOL_RATE_LIMITS",
        "!!!, counting_tool=nope, ok_tool=2/5, =3/1, bad name=1/1, mcp_*=4/8",
    )
    get_settings.cache_clear()
    with caplog.at_level("WARNING"):
        parsed = parse_tool_rate_limits(get_settings().tool_rate_limits)
        registry = build_builtin_registry()
    assert parsed.exact == {"ok_tool": RateLimitRule(max_calls=2, window_s=5.0)}
    assert parsed.prefixes == (("mcp_", RateLimitRule(max_calls=4, window_s=8.0)),)
    clock = registry.get("clock")
    assert clock is not None
    assert registry.effective_rate_limit(clock) is None
    assert any("PROAGENT_TOOL_RATE_LIMITS" in rec.message for rec in caplog.records)

    monkeypatch.setenv("PROAGENT_TOOL_RATE_LIMITS", "{not json")
    get_settings.cache_clear()
    assert parse_tool_rate_limits(get_settings().tool_rate_limits).is_empty
    registry = build_builtin_registry()
    assert registry.get("clock") is not None


def test_resolution_precedence_exact_longest_glob_star_then_tool_default():
    tool_default = RateLimitRule(max_calls=9, window_s=9.0)
    policy = parse_tool_rate_limits(
        "*=1/10,mcp_*=2/10,mcp_counting=3/10,counting_tool=off"
    )
    assert (
        resolve_tool_rate_limit(
            "mcp_counting",
            tool_rate_limit=tool_default,
            policy=policy,
        )
        == RateLimitRule(max_calls=3, window_s=10.0)
    )
    longer = parse_tool_rate_limits("mcp_*=2/10,mcp_count*=4/10,*=1/10")
    assert resolve_tool_rate_limit("mcp_counting", policy=longer) == RateLimitRule(
        max_calls=4, window_s=10.0
    )
    assert resolve_tool_rate_limit("mcp_other", policy=longer) == RateLimitRule(
        max_calls=2, window_s=10.0
    )
    assert resolve_tool_rate_limit("clock", policy=longer) == RateLimitRule(
        max_calls=1, window_s=10.0
    )
    assert (
        resolve_tool_rate_limit(
            "counting_tool",
            tool_rate_limit=tool_default,
            policy=policy,
        )
        is None
    )
    empty = parse_tool_rate_limits("")
    assert (
        resolve_tool_rate_limit(
            "counting_tool",
            tool_rate_limit=tool_default,
            policy=empty,
        )
        == tool_default
    )


@pytest.mark.asyncio
async def test_per_tenant_isolation_does_not_block_another_tenant():
    clock = FakeClock()
    registry = _registry(clock=clock, policy="counting_tool=1/60")
    tool = CountingTool()
    registry.register(tool)

    first = await registry.invoke(
        "counting_tool", {"label": "a"}, ToolContext(tenant_id="tenant_a")
    )
    blocked = await registry.invoke(
        "counting_tool", {"label": "a2"}, ToolContext(tenant_id="tenant_a")
    )
    other = await registry.invoke(
        "counting_tool", {"label": "b"}, ToolContext(tenant_id="tenant_b")
    )
    assert first.ok is True
    assert blocked.ok is False
    assert blocked.output["error"] == "tool_rate_limited"
    assert blocked.output["limit"] == 1
    assert blocked.output["window_s"] == 60.0
    assert "retry_after_s" in blocked.output
    assert blocked.error is not None and "rate limited" in blocked.error
    assert other.ok is True
    assert tool.runs == 2


@pytest.mark.asyncio
async def test_window_expiry_allows_calls_again():
    clock = FakeClock()
    registry = _registry(clock=clock, policy="counting_tool=1/10")
    tool = CountingTool()
    registry.register(tool)
    ctx = ToolContext(tenant_id="tenant_a")

    assert (await registry.invoke("counting_tool", {"label": "a"}, ctx)).ok is True
    denied = await registry.invoke("counting_tool", {"label": "b"}, ctx)
    assert denied.ok is False
    assert denied.output["error"] == "tool_rate_limited"
    clock.advance(10.0)
    again = await registry.invoke("counting_tool", {"label": "c"}, ctx)
    assert again.ok is True
    assert tool.runs == 2


@pytest.mark.asyncio
async def test_schema_validation_failure_does_not_consume_quota():
    clock = FakeClock()
    registry = _registry(clock=clock, policy="counting_tool=1/60")
    tool = CountingTool()
    registry.register(tool)
    ctx = ToolContext(tenant_id="tenant_a")

    bad = await registry.invoke("counting_tool", {}, ctx)
    assert bad.ok is False
    assert isinstance(bad.output, dict)
    assert bad.output.get("error") == "schema_validation_failed"
    assert tool.runs == 0

    good = await registry.invoke("counting_tool", {"label": "ok"}, ctx)
    assert good.ok is True
    assert tool.runs == 1
    denied = await registry.invoke("counting_tool", {"label": "later"}, ctx)
    assert denied.ok is False
    assert denied.output["error"] == "tool_rate_limited"


@pytest.mark.asyncio
async def test_tool_rate_limit_default_and_operator_off(monkeypatch):
    clock = FakeClock()
    registry = _registry(clock=clock, policy="")
    tool = CountingTool(rate_limit=RateLimitRule(max_calls=1, window_s=30.0))
    registry.register(tool)
    ctx = ToolContext(tenant_id="tenant_a")
    assert (await registry.invoke("counting_tool", {"label": "a"}, ctx)).ok is True
    denied = await registry.invoke("counting_tool", {"label": "b"}, ctx)
    assert denied.ok is False

    monkeypatch.setenv("PROAGENT_TOOL_RATE_LIMITS", "counting_tool=off")
    get_settings.cache_clear()
    opened = ToolRegistry(
        strict_schema=True,
        default_timeout_s=0,
        timeout_overrides={},
        rate_limiter=SlidingWindowRateLimiter(clock=clock),
    )
    opened.register(CountingTool(rate_limit=RateLimitRule(max_calls=1, window_s=30.0)))
    assert (await opened.invoke("counting_tool", {"label": "a"}, ctx)).ok is True
    assert (await opened.invoke("counting_tool", {"label": "b"}, ctx)).ok is True


@pytest.mark.asyncio
async def test_rate_limit_is_checked_before_timeout_budget():
    clock = FakeClock()
    registry = ToolRegistry(
        strict_schema=True,
        default_timeout_s=30,
        timeout_overrides={},
        rate_limit_policy=parse_tool_rate_limits("counting_tool=1/60"),
        rate_limiter=SlidingWindowRateLimiter(clock=clock),
    )
    tool = CountingTool()
    registry.register(tool)
    ctx = ToolContext(tenant_id="tenant_a")
    assert (await registry.invoke("counting_tool", {"label": "a"}, ctx)).ok is True
    denied_ctx = ToolContext(tenant_id="tenant_a")
    denied = await registry.invoke("counting_tool", {"label": "b"}, denied_ctx)
    assert denied.ok is False
    assert denied.output["error"] == "tool_rate_limited"
    assert "_invoke_deadline_monotonic" not in denied_ctx.extras
    assert tool.runs == 1


@pytest.mark.asyncio
async def test_memory_pruning_bounds_tracked_keys():
    clock = FakeClock()
    limiter = SlidingWindowRateLimiter(clock=clock, max_tracked_keys=4)
    registry = ToolRegistry(
        strict_schema=True,
        default_timeout_s=0,
        timeout_overrides={},
        rate_limit_policy=parse_tool_rate_limits("counting_tool=5/10"),
        rate_limiter=limiter,
    )
    registry.register(CountingTool())
    for i in range(12):
        result = await registry.invoke(
            "counting_tool",
            {"label": f"t{i}"},
            ToolContext(tenant_id=f"tenant_{i}"),
        )
        assert result.ok is True
        assert limiter.tracked_keys() <= 4
    clock.advance(11.0)
    limiter.prune()
    assert limiter.tracked_keys() == 0


@pytest.mark.asyncio
async def test_specialist_loop_sees_rate_limited_observation_and_finishes(monkeypatch):
    monkeypatch.setenv("PROAGENT_TOOL_RATE_LIMITS", "counting_tool=1/60")
    get_settings.cache_clear()
    reset_services()
    tid = _tenant("pk_rate_limit_loop")
    svc = get_services()
    tool = CountingTool()
    svc.tools.register(tool)
    _allow_analyst_tool(svc, "counting_tool")
    # Consume the tenant's only slot before the specialist runs.
    primed = await svc.tools.invoke(
        "counting_tool", {"label": "prime"}, ToolContext(tenant_id=tid)
    )
    assert primed.ok is True
    llm = _CountingSpecialistLLM("counting_tool")
    monkeypatch.setattr(svc.orchestrator, "llm", llm)

    result = await svc.orchestrator.run_task(tid, "Call the counting tool")
    assert result["status"] == STATUS_COMPLETED
    assert llm.saw_rate_limited is True
    assert tool.runs == 1
    limited_rows = [
        row
        for row in result["trace"]
        if row.get("phase") == "tool" and row.get("name") == "counting_tool"
    ]
    assert len(limited_rows) == 1
    assert limited_rows[0]["ok"] is False
    assert limited_rows[0].get("tool_rate_limited") is True
    assert "rate limited" in str(limited_rows[0].get("error") or "")
    row = get_db().fetchone("SELECT status FROM tasks WHERE id=?", (result["task_id"],))
    assert row["status"] == STATUS_COMPLETED


@pytest.mark.asyncio
async def test_hitl_pause_does_not_consume_quota_and_rate_limit_marks_failed(monkeypatch):
    monkeypatch.setenv("PROAGENT_TOOL_RATE_LIMITS", "gated_counting=1/60")
    get_settings.cache_clear()
    reset_services()
    tid = _tenant("pk_rate_limit_hitl")
    svc = get_services()
    tool = GatedCountingTool()
    svc.tools.register(tool)
    _allow_analyst_tool(svc, "gated_counting")
    llm = _CountingSpecialistLLM("gated_counting")
    monkeypatch.setattr(svc.orchestrator, "llm", llm)

    paused = await svc.orchestrator.run_task(tid, "Approve the gated counting tool")
    assert paused["status"] == STATUS_AWAITING_HUMAN
    assert tool.runs == 0
    assert TaskHitlService().list_execute_receipts(tid, paused["task_id"]) == []

    # Pause did not invoke, so the tenant still has quota. Fill it with a
    # direct registry call, then approve: invoke is rate limited and run
    # never starts.
    primed = await svc.tools.invoke(
        "gated_counting", {"label": "prime"}, ToolContext(tenant_id=tid)
    )
    assert primed.ok is True
    assert tool.runs == 1

    resumed = await svc.orchestrator.resume_after_hitl(tid, paused["task_id"], actor="ops")
    assert resumed["status"] == STATUS_COMPLETED
    assert resumed.get("gated_tool_executed") is False
    assert tool.runs == 1
    receipts = TaskHitlService().list_execute_receipts(tid, paused["task_id"])
    assert len(receipts) == 1
    assert receipts[0]["status"] == "failed"
    observed = loads(receipts[0]["observation_json"], {})
    assert observed["ok"] is False
    assert observed["output"]["error"] == "tool_rate_limited"
    tool_rows = [
        row
        for row in resumed["trace"]
        if row.get("phase") == "tool" and row.get("name") == "gated_counting"
    ]
    executed = [row for row in tool_rows if row.get("hitl_executed") is True]
    assert executed == []
    limited = [row for row in tool_rows if row.get("tool_rate_limited") is True]
    assert limited
    assert llm.saw_rate_limited is True
