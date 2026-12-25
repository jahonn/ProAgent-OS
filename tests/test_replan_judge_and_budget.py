"""Opt-in LLM sufficiency judge and per-run token/cost budgets."""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

import pytest

from proagent_os.config import Settings, get_settings
from proagent_os.db import get_db, new_id, utcnow
from proagent_os.harness.budget import (
    COST_BUDGET_EXCEEDED,
    TOKEN_BUDGET_EXCEEDED,
    RunBudget,
)
from proagent_os.harness.loop import LoopPhase, assert_known_phases
from proagent_os.harness.replan import parse_sufficiency_output, should_replan
from proagent_os.llm.base import LLMMessage, LLMResponse
from proagent_os.llm.mock import MockLLMProvider
from proagent_os.metering import estimate_llm_cost_usd, llm_token_quantity, llm_usage_breakdown
from proagent_os.services import get_services, reset_services


def _use(monkeypatch: pytest.MonkeyPatch, **env: str) -> None:
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    get_settings.cache_clear()
    reset_services()


def _tenant() -> str:
    tid = new_id("ten")
    get_db().insert(
        "tenants",
        {
            "id": tid,
            "name": "Judge Budget Co",
            "api_key": "pk_judge_budget",
            "goals": "Test judge and budget",
            "constraints": "",
            "tone": "professional",
            "created_at": utcnow(),
        },
    )
    return tid


def _system_text(messages: List[LLMMessage]) -> str:
    for message in messages:
        if message.role == "system":
            return (message.content or "").lower()
    return ""


def _joined(messages: List[LLMMessage]) -> str:
    return "\n".join((m.content or "") for m in messages)


class _ScriptedJudgeLLM:
    """Mock planner/specialists plus a scripted sufficiency judge."""

    def __init__(
        self,
        verdicts: List[Any],
        *,
        usage: Optional[Dict[str, Any]] = None,
        inner: Optional[MockLLMProvider] = None,
    ) -> None:
        self.inner = inner or MockLLMProvider()
        self.verdicts = list(verdicts)
        self.usage = usage
        self.judge_calls = 0
        self.chat_calls = 0
        self.hint_blobs: List[str] = []

    async def chat(
        self,
        messages: List[LLMMessage],
        *,
        temperature: float = 0.2,
        max_tokens: int = 2048,
        tools: Optional[List[Dict[str, Any]]] = None,
        tool_choice: Any = None,
    ) -> LLMResponse:
        self.chat_calls += 1
        if "you are a sufficiency judge" in _system_text(messages):
            self.judge_calls += 1
            verdict = self.verdicts.pop(0) if self.verdicts else {
                "sufficient": True,
                "reason": "scripted default sufficient",
                "follow_up_hint": "",
            }
            if isinstance(verdict, Exception):
                raise verdict
            content = verdict if isinstance(verdict, str) else json.dumps(verdict)
            resp = LLMResponse(content=content, model="scripted-replan-judge")
        else:
            blob = _joined(messages)
            if "Follow-up hint" in blob:
                self.hint_blobs.append(blob)
            resp = await self.inner.chat(
                messages,
                temperature=temperature,
                max_tokens=max_tokens,
                tools=tools,
                tool_choice=tool_choice,
            )
        if self.usage:
            resp.usage = dict(self.usage)
        return resp


class _UsageLLM:
    """Wrap the mock provider and stamp a usage block on every call."""

    def __init__(self, usage: Dict[str, Any]) -> None:
        self.inner = MockLLMProvider()
        self.usage = dict(usage)
        self.chat_calls = 0
        self.specialist_tool_rounds = 0

    async def chat(
        self,
        messages: List[LLMMessage],
        *,
        temperature: float = 0.2,
        max_tokens: int = 2048,
        tools: Optional[List[Dict[str, Any]]] = None,
        tool_choice: Any = None,
    ) -> LLMResponse:
        self.chat_calls += 1
        if tools:
            self.specialist_tool_rounds += 1
        resp = await self.inner.chat(
            messages,
            temperature=temperature,
            max_tokens=max_tokens,
            tools=tools,
            tool_choice=tool_choice,
        )
        resp.usage = dict(self.usage)
        return resp


def test_default_settings_keep_heuristic_and_unlimited_budgets():
    settings = Settings()
    assert settings.replan_judge == "heuristic"
    assert settings.run_max_tokens == 0
    assert settings.run_max_cost_usd == 0.0
    cached = get_settings()
    assert cached.replan_judge == "heuristic"
    assert cached.run_max_tokens == 0
    assert cached.run_max_cost_usd == 0.0


def test_invalid_replan_judge_falls_back_to_heuristic(monkeypatch: pytest.MonkeyPatch, caplog):
    monkeypatch.setenv("PROAGENT_REPLAN_JUDGE", "oracle")
    get_settings.cache_clear()
    with caplog.at_level("WARNING"):
        settings = Settings()
    assert settings.replan_judge == "heuristic"
    assert any("falling back to heuristic" in rec.message for rec in caplog.records)


def test_run_budget_record_exceeded_and_snapshot():
    budget = RunBudget(max_tokens=10, max_cost_usd=0.5)
    assert budget.exceeded() is None
    budget.record(4, 3, 0.1)
    snap = budget.snapshot()
    assert snap["used_tokens"] == 7
    assert snap["used_cost_usd"] == 0.1
    assert snap["exceeded"] is False
    assert snap["reason"] is None
    budget.record(2, 2, 0.0)
    assert budget.exceeded() == TOKEN_BUDGET_EXCEEDED
    cost_budget = RunBudget(max_tokens=0, max_cost_usd=0.05)
    cost_budget.record(1, 1, 0.05)
    assert cost_budget.exceeded() == COST_BUDGET_EXCEEDED
    unlimited = RunBudget()
    unlimited.record(1000, 1000, 9.0)
    assert unlimited.exceeded() is None


def test_usage_breakdown_matches_metering_quantity():
    resp = LLMResponse(
        content="abcd" * 8,
        usage={"prompt_tokens": 3, "completion_tokens": 5, "total_tokens": 8},
    )
    breakdown = llm_usage_breakdown(resp)
    assert breakdown["total_tokens"] == llm_token_quantity(resp)
    assert breakdown["prompt_tokens"] == 3
    assert breakdown["completion_tokens"] == 5
    cost = estimate_llm_cost_usd(3, 5, usage={"cost_usd": 0.012})
    assert cost == 0.012
    estimated = estimate_llm_cost_usd(1_000_000, 1_000_000)
    assert estimated == pytest.approx(0.75)


def test_parse_sufficiency_output_tolerates_fences_and_extra_text():
    fenced = '```json\n{"sufficient": false, "reason": "need prices", "follow_up_hint": "fetch quotes"}\n```'
    verdict = parse_sufficiency_output(fenced)
    assert verdict.sufficient is False
    assert verdict.reason == "need prices"
    assert verdict.follow_up_hint == "fetch quotes"
    wrapped = 'Sure.\n{"sufficient": true, "reason": "enough", "follow_up_hint": ""}\nThanks'
    ok = parse_sufficiency_output(wrapped)
    assert ok.sufficient is True


@pytest.mark.asyncio
async def test_default_mock_run_skips_judge_and_budget_metadata(monkeypatch: pytest.MonkeyPatch):
    _use(
        monkeypatch,
        PROAGENT_REPLAN_ENABLED="false",
        PROAGENT_REPLAN_JUDGE="heuristic",
        PROAGENT_RUN_MAX_TOKENS="0",
        PROAGENT_RUN_MAX_COST_USD="0",
    )
    tid = _tenant()
    svc = get_services()
    svc.kb.ingest_text(tid, "manual", "Product", "Conversion is 1.8 percent.")
    llm = _ScriptedJudgeLLM(
        [{"sufficient": False, "reason": "should not be called", "follow_up_hint": "nope"}]
    )
    svc.orchestrator.llm = llm
    result = await svc.orchestrator.run_task(tid, "Why is conversion low?")
    assert result["status"] == "completed"
    assert llm.judge_calls == 0
    assert "budget" not in result
    assert not any(t.get("phase") == LoopPhase.BUDGET.value for t in result["trace"])
    assert not any(t.get("judge") for t in result["trace"] if t.get("phase") == "replan")
    assert assert_known_phases(result["trace"]) is None
    ok, reason = should_replan(
        {"steps": [{"agent": "researcher"}]},
        [{"agent": "researcher", "goal": "g", "result": "useful findings"}],
        enabled=True,
        attempt=0,
        max_replans=1,
    )
    assert ok is False
    assert reason == "sufficient"


@pytest.mark.asyncio
async def test_llm_judge_insufficient_then_sufficient_records_hint(
    monkeypatch: pytest.MonkeyPatch,
):
    _use(
        monkeypatch,
        PROAGENT_REPLAN_ENABLED="true",
        PROAGENT_REPLAN_JUDGE="llm",
        PROAGENT_REPLAN_MAX="2",
        PROAGENT_REPLAN_FORCE="false",
    )
    tid = _tenant()
    svc = get_services()
    svc.kb.ingest_text(tid, "manual", "Product", "Conversion is 1.8 percent.")
    llm = _ScriptedJudgeLLM(
        [
            {
                "sufficient": False,
                "reason": "Need competitor pricing before answering.",
                "follow_up_hint": "Look up competitor pricing and conversion benchmarks.",
            },
            {
                "sufficient": True,
                "reason": "Observations now cover the request.",
                "follow_up_hint": "",
            },
        ]
    )
    svc.orchestrator.llm = llm
    result = await svc.orchestrator.run_task(tid, "Why is conversion low?")
    assert result["status"] == "completed"
    assert llm.judge_calls == 2
    replan_decisions = [
        t
        for t in result["trace"]
        if t.get("phase") == LoopPhase.REPLAN.value and t.get("attempt")
    ]
    assert len(replan_decisions) == 1
    assert replan_decisions[0]["judge"] == "llm"
    assert "competitor pricing" in replan_decisions[0]["reason"]
    assert "competitor pricing" in (replan_decisions[0].get("follow_up_hint") or "")
    assert llm.hint_blobs, "follow_up_hint should reach the next plan/specialist context"
    assert any("Look up competitor pricing" in blob for blob in llm.hint_blobs)
    plan_phases = [t for t in result["trace"] if t.get("phase") in {LoopPhase.PLAN.value, LoopPhase.REPLAN.value}]
    assert any(t.get("replan") is True for t in plan_phases)
    assert assert_known_phases(result["trace"]) is None


@pytest.mark.asyncio
async def test_llm_judge_invalid_output_falls_back_to_heuristic(
    monkeypatch: pytest.MonkeyPatch,
):
    _use(
        monkeypatch,
        PROAGENT_REPLAN_ENABLED="true",
        PROAGENT_REPLAN_JUDGE="llm",
        PROAGENT_REPLAN_MAX="1",
        PROAGENT_REPLAN_FORCE="false",
    )
    tid = _tenant()
    svc = get_services()
    svc.kb.ingest_text(tid, "manual", "Product", "Conversion is 1.8 percent.")
    llm = _ScriptedJudgeLLM(["this is not json at all"])
    svc.orchestrator.llm = llm
    result = await svc.orchestrator.run_task(tid, "Why is conversion low?")
    assert result["status"] == "completed"
    assert llm.judge_calls == 1
    # Mock specialists return usable text, so heuristic says sufficient and does not replan.
    assert not any(
        t.get("phase") == LoopPhase.REPLAN.value and t.get("attempt") for t in result["trace"]
    )
    assert result["result"]


@pytest.mark.asyncio
async def test_llm_judge_exception_falls_back_without_crashing(
    monkeypatch: pytest.MonkeyPatch,
):
    _use(
        monkeypatch,
        PROAGENT_REPLAN_ENABLED="true",
        PROAGENT_REPLAN_JUDGE="llm",
        PROAGENT_REPLAN_FORCE="false",
        PROAGENT_REPLAN_MAX="1",
    )
    tid = _tenant()
    svc = get_services()
    svc.kb.ingest_text(tid, "manual", "Product", "Conversion is 1.8 percent.")
    llm = _ScriptedJudgeLLM([RuntimeError("judge transport down")])
    svc.orchestrator.llm = llm

    from proagent_os.harness.loop import event
    from proagent_os.harness.orchestrator import Orchestrator

    calls = {"n": 0}
    real_plan = Orchestrator._plan

    async def empty_then_real(
        self,
        task: str,
        brand_block: str,
        trace: List[Dict[str, Any]],
        *,
        prior_context: str = "",
        phase: LoopPhase = LoopPhase.PLAN,
        prior_plan: Optional[Dict[str, Any]] = None,
        observations: str = "",
    ):
        calls["n"] += 1
        if calls["n"] == 1:
            parsed = {"steps": [], "summary": "fixture empty plan"}
            trace.append(event(phase, model="fixture-empty", parsed=parsed, replan=False))
            return parsed
        return await real_plan(
            self,
            task,
            brand_block,
            trace,
            prior_context=prior_context,
            phase=phase,
            prior_plan=prior_plan,
            observations=observations,
        )

    monkeypatch.setattr(Orchestrator, "_plan", empty_then_real)
    result = await svc.orchestrator.run_task(tid, "Why is conversion low?")
    assert result["status"] == "completed"
    assert llm.judge_calls == 1
    replan_decisions = [
        t
        for t in result["trace"]
        if t.get("phase") == LoopPhase.REPLAN.value and t.get("attempt")
    ]
    assert replan_decisions
    assert replan_decisions[0].get("judge") == "heuristic_fallback"
    assert replan_decisions[0].get("reason") == "empty_plan"


@pytest.mark.asyncio
async def test_token_budget_halts_specialist_rounds_and_replans(
    monkeypatch: pytest.MonkeyPatch,
):
    _use(
        monkeypatch,
        PROAGENT_REPLAN_ENABLED="true",
        PROAGENT_REPLAN_FORCE="true",
        PROAGENT_REPLAN_MAX="2",
        PROAGENT_RUN_MAX_TOKENS="250",
        PROAGENT_RUN_MAX_COST_USD="0",
    )
    tid = _tenant()
    svc = get_services()
    svc.kb.ingest_text(tid, "manual", "Product", "Conversion is 1.8 percent.")
    llm = _UsageLLM({"prompt_tokens": 60, "completion_tokens": 40, "total_tokens": 100})
    svc.orchestrator.llm = llm
    result = await svc.orchestrator.run_task(tid, "Why is conversion low?")
    assert result["status"] == "completed"
    assert result["result"]
    budget_rows = [t for t in result["trace"] if t.get("phase") == LoopPhase.BUDGET.value]
    assert budget_rows
    assert budget_rows[0]["status"] == "budget_exceeded"
    assert budget_rows[0]["reason"] == TOKEN_BUDGET_EXCEEDED
    assert budget_rows[0]["budget"]["exceeded"] is True
    assert result["budget"]["reason"] == TOKEN_BUDGET_EXCEEDED
    replan_decisions = [
        t
        for t in result["trace"]
        if t.get("phase") == LoopPhase.REPLAN.value and t.get("reason") == "force"
    ]
    assert replan_decisions == []
    # Planner (100) + a couple of specialist calls should trip 250 before a full mock loop.
    assert llm.chat_calls < 12
    assert assert_known_phases(result["trace"]) is None


@pytest.mark.asyncio
async def test_cost_budget_halts_cleanly(monkeypatch: pytest.MonkeyPatch):
    _use(
        monkeypatch,
        PROAGENT_REPLAN_ENABLED="true",
        PROAGENT_REPLAN_FORCE="true",
        PROAGENT_REPLAN_MAX="2",
        PROAGENT_RUN_MAX_TOKENS="0",
        PROAGENT_RUN_MAX_COST_USD="0.05",
    )
    tid = _tenant()
    svc = get_services()
    svc.kb.ingest_text(tid, "manual", "Product", "Conversion is 1.8 percent.")
    llm = _UsageLLM(
        {
            "prompt_tokens": 10,
            "completion_tokens": 10,
            "total_tokens": 20,
            "cost_usd": 0.03,
        }
    )
    svc.orchestrator.llm = llm
    result = await svc.orchestrator.run_task(tid, "Why is conversion low?")
    assert result["status"] == "completed"
    assert result["result"]
    budget_rows = [t for t in result["trace"] if t.get("phase") == LoopPhase.BUDGET.value]
    assert budget_rows
    assert budget_rows[0]["reason"] == COST_BUDGET_EXCEEDED
    assert result["budget"]["reason"] == COST_BUDGET_EXCEEDED
    assert not any(
        t.get("phase") == LoopPhase.REPLAN.value and t.get("reason") == "force"
        for t in result["trace"]
    )
    stored = get_db().fetchone("SELECT status, result, trace_json FROM tasks WHERE id=?", (result["task_id"],))
    assert stored["status"] == "completed"
    assert stored["result"]
