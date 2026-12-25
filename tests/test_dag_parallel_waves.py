"""Opt-in parallel DAG wave execution with bounded concurrency."""

from __future__ import annotations

import asyncio
import json
from typing import Any, Dict, List, Optional

import pytest

from proagent_os.config import Settings, get_settings
from proagent_os.db import get_db, new_id, utcnow
from proagent_os.harness.dag import (
    FALLBACK_CYCLE,
    FALLBACK_UNKNOWN_DEPENDS_ON,
    group_plan_waves,
)
from proagent_os.harness.hitl import STATUS_AWAITING_HUMAN
from proagent_os.harness.loop import LoopPhase, assert_known_phases
from proagent_os.harness.replay import SCHEMA_VERSION, build_replay_bundle
from proagent_os.llm.base import LLMMessage, LLMResponse, ToolCall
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
            "name": "DAG Waves Co",
            "api_key": "pk_dag_waves",
            "goals": "Test parallel DAG waves",
            "constraints": "",
            "tone": "professional",
            "created_at": utcnow(),
        },
    )
    return tid


def _system_text(messages: List[LLMMessage]) -> str:
    for message in messages:
        if message.role == "system":
            return message.content or ""
    return ""


def _user_text(messages: List[LLMMessage]) -> str:
    return "\n".join((m.content or "") for m in messages if m.role == "user")


def _tool_names(tools: Optional[List[Dict[str, Any]]]) -> List[str]:
    names: List[str] = []
    for tool in tools or []:
        fn = tool.get("function") if isinstance(tool, dict) else None
        if isinstance(fn, dict) and fn.get("name"):
            names.append(str(fn["name"]))
    return names


def _goal_from_user(user: str) -> str:
    for line in user.splitlines():
        if line.startswith("Your goal:"):
            return line.split(":", 1)[1].strip()
    return ""


DIAMOND_PLAN = {
    "steps": [
        {"id": "s1", "agent": "researcher", "goal": "Root work"},
        {
            "id": "s2",
            "agent": "researcher",
            "goal": "Left branch",
            "depends_on": ["s1"],
        },
        {
            "id": "s3",
            "agent": "analyst",
            "goal": "Right branch",
            "depends_on": ["s1"],
        },
        {
            "id": "s4",
            "agent": "analyst",
            "goal": "Join branches",
            "depends_on": ["s2", "s3"],
        },
    ],
    "summary": "diamond",
}

FANIN_PLAN = {
    "steps": [
        {"id": "s1", "agent": "researcher", "goal": "Fetch alpha"},
        {"id": "s2", "agent": "researcher", "goal": "Fetch beta"},
        {
            "id": "s3",
            "agent": "analyst",
            "goal": "Merge alpha and beta",
            "depends_on": ["s1", "s2"],
        },
    ],
    "summary": "fan-in",
}


class ScriptedPlanLLM:
    """Planner returns queued JSON plans; specialists answer from the goal text."""

    def __init__(
        self,
        plans: List[Dict[str, Any]],
        *,
        specialist_answers: Optional[Dict[str, str]] = None,
        pause_goals: Optional[List[str]] = None,
        usage: Optional[Dict[str, Any]] = None,
        hold_goals: Optional[List[str]] = None,
        hold_s: float = 0.05,
        overlap_barrier: int = 0,
    ) -> None:
        self.plans = list(plans)
        self.specialist_answers = dict(specialist_answers or {})
        self.pause_goals = set(pause_goals or [])
        self.usage = usage
        self.hold_goals = set(hold_goals or [])
        self.hold_s = hold_s
        self.overlap_barrier = overlap_barrier
        self.plan_calls = 0
        self.specialist_calls: List[str] = []
        self.downstream_prompts: List[str] = []
        self.chat_calls = 0
        self.in_flight = 0
        self.max_in_flight = 0
        self.started_goals: List[str] = []
        self.finished_goals: List[str] = []
        self.s3_started_after: Optional[List[str]] = None
        self._release = asyncio.Event()
        self._barrier_waiters = 0

    def _stamp(self, resp: LLMResponse) -> LLMResponse:
        if self.usage:
            resp.usage = dict(self.usage)
        return resp

    async def chat(
        self,
        messages: List[LLMMessage],
        *,
        temperature: float = 0.2,
        max_tokens: int = 2048,
        tools: Optional[List[Dict[str, Any]]] = None,
        tool_choice: Any = None,
    ) -> LLMResponse:
        del temperature, max_tokens, tool_choice
        self.chat_calls += 1
        system = _system_text(messages).lower()
        user = _user_text(messages)
        if tools:
            goal = _goal_from_user(user)
            prior_tools = [m for m in messages if m.role == "tool"]
            if (
                goal in self.pause_goals
                and "request_run_approval" in _tool_names(tools)
                and not prior_tools
            ):
                self.specialist_calls.append(goal)
                return self._stamp(
                    LLMResponse(
                        content=None,
                        model="scripted-waves",
                        tool_calls=[
                            ToolCall(
                                id="tc_wave_hitl",
                                name="request_run_approval",
                                arguments={"reason": "wave pause", "action": {"kind": "review"}},
                                raw_arguments="",
                            )
                        ],
                    )
                )
            self.in_flight += 1
            self.max_in_flight = max(self.max_in_flight, self.in_flight)
            self.started_goals.append(goal)
            if goal == "Merge alpha and beta":
                self.s3_started_after = list(self.finished_goals)
            try:
                if self.overlap_barrier and goal in self.hold_goals:
                    self._barrier_waiters += 1
                    if self._barrier_waiters >= self.overlap_barrier:
                        self._release.set()
                    await asyncio.wait_for(self._release.wait(), timeout=2)
                elif goal in self.hold_goals or self.hold_s:
                    await asyncio.sleep(self.hold_s)
                self.specialist_calls.append(goal)
                if "Prior step results:" in user:
                    self.downstream_prompts.append(user)
                answer = self.specialist_answers.get(goal) or f"done:{goal}"
                return self._stamp(LLMResponse(content=answer, model="scripted-waves"))
            finally:
                self.in_flight -= 1
                self.finished_goals.append(goal)

        if "aggregator" in system or "synthesize" in system:
            return self._stamp(LLMResponse(content="aggregated", model="scripted-waves"))

        self.plan_calls += 1
        plan = self.plans.pop(0) if self.plans else {"steps": [], "summary": "empty"}
        return self._stamp(LLMResponse(content=json.dumps(plan), model="scripted-waves"))


def test_group_plan_waves_diamond_and_fan_in():
    diamond = group_plan_waves(DIAMOND_PLAN)
    assert diamond.fallback_reason is None
    assert diamond.parallel is True
    assert diamond.waves == [[0], [1, 2], [3]]

    fanin = group_plan_waves(FANIN_PLAN)
    assert fanin.fallback_reason is None
    assert fanin.parallel is True
    assert fanin.waves == [[0, 1], [2]]

    out_of_order = {
        "steps": [
            {"id": "s2", "agent": "researcher", "goal": "Fetch beta"},
            {"id": "s1", "agent": "researcher", "goal": "Fetch alpha"},
            {
                "id": "s3",
                "agent": "analyst",
                "goal": "Merge alpha and beta",
                "depends_on": ["s1", "s2"],
            },
        ]
    }
    ordered_waves = group_plan_waves(out_of_order)
    assert ordered_waves.waves == [[0, 1], [2]]


def test_group_plan_waves_fallback_and_flat_plans_are_sequential():
    cycle = {
        "steps": [
            {"id": "s1", "agent": "researcher", "goal": "one", "depends_on": ["s2"]},
            {"id": "s2", "agent": "analyst", "goal": "two", "depends_on": ["s1"]},
        ]
    }
    cyclic = group_plan_waves(cycle)
    assert cyclic.fallback_reason == FALLBACK_CYCLE
    assert cyclic.parallel is False
    assert cyclic.waves == [[0], [1]]

    unknown = {
        "steps": [
            {"id": "s1", "agent": "researcher", "goal": "one"},
            {"id": "s2", "agent": "analyst", "goal": "two", "depends_on": ["missing"]},
        ]
    }
    unknown_waves = group_plan_waves(unknown)
    assert unknown_waves.fallback_reason == FALLBACK_UNKNOWN_DEPENDS_ON
    assert unknown_waves.waves == [[0], [1]]

    flat = {
        "steps": [
            {"agent": "researcher", "goal": "Gather relevant knowledge and facts"},
            {"agent": "analyst", "goal": "Analyze findings and draft recommendation"},
        ]
    }
    flat_waves = group_plan_waves(flat)
    assert flat_waves.fallback_reason is None
    assert flat_waves.parallel is False
    assert flat_waves.waves == [[0], [1]]

    named_flat = {
        "steps": [
            {"id": "s1", "agent": "researcher", "goal": "Fetch alpha"},
            {"id": "s2", "agent": "analyst", "goal": "Analyze findings"},
        ]
    }
    named_waves = group_plan_waves(named_flat)
    assert named_waves.parallel is False
    assert named_waves.waves == [[0], [1]]


def test_dag_max_concurrency_defaults_and_clamps(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("PROAGENT_DAG_MAX_CONCURRENCY", raising=False)
    settings = Settings()
    assert settings.dag_max_concurrency == 1

    monkeypatch.setenv("PROAGENT_DAG_MAX_CONCURRENCY", "0")
    assert Settings().dag_max_concurrency == 1
    monkeypatch.setenv("PROAGENT_DAG_MAX_CONCURRENCY", "-4")
    assert Settings().dag_max_concurrency == 1
    monkeypatch.setenv("PROAGENT_DAG_MAX_CONCURRENCY", "nope")
    assert Settings().dag_max_concurrency == 1
    monkeypatch.setenv("PROAGENT_DAG_MAX_CONCURRENCY", "3")
    assert Settings().dag_max_concurrency == 3


@pytest.mark.asyncio
async def test_parallel_wave_overlaps_and_fan_in_waits(monkeypatch: pytest.MonkeyPatch):
    _use(monkeypatch, PROAGENT_REPLAN_ENABLED="false", PROAGENT_DAG_MAX_CONCURRENCY="2")
    tid = _tenant()
    svc = get_services()
    llm = ScriptedPlanLLM(
        [FANIN_PLAN],
        specialist_answers={
            "Fetch alpha": "alpha-out",
            "Fetch beta": "beta-out",
            "Merge alpha and beta": "merged",
        },
        hold_goals=["Fetch alpha", "Fetch beta"],
        overlap_barrier=2,
        hold_s=0,
    )
    svc.orchestrator.llm = llm
    result = await svc.orchestrator.run_task(tid, "Merge two independent fetches")
    assert result["status"] == "completed"
    assert llm.max_in_flight >= 2
    assert llm.s3_started_after is not None
    assert set(llm.s3_started_after) >= {"Fetch alpha", "Fetch beta"}
    specialist_rows = [
        row
        for row in result["trace"]
        if row.get("phase") == LoopPhase.SPECIALIST.value and row.get("parallel_wave_size") == 2
    ]
    assert specialist_rows
    assert {row.get("wave_index") for row in specialist_rows} == {0}
    merge_prompt = next(prompt for prompt in llm.downstream_prompts if "Merge alpha and beta" in prompt or "alpha-out" in prompt)
    assert "alpha-out" in merge_prompt
    assert "beta-out" in merge_prompt
    assert merge_prompt.index("alpha-out") < merge_prompt.index("beta-out")
    completed_ids = [step.get("id") for step in (result.get("plan") or {}).get("steps") or []]
    assert completed_ids == ["s1", "s2", "s3"]
    assert assert_known_phases(result["trace"]) is None


@pytest.mark.asyncio
async def test_concurrency_bound_caps_in_flight_specialists(monkeypatch: pytest.MonkeyPatch):
    _use(monkeypatch, PROAGENT_REPLAN_ENABLED="false", PROAGENT_DAG_MAX_CONCURRENCY="2")
    tid = _tenant()
    svc = get_services()
    plan = {
        "steps": [
            {"id": "a", "agent": "researcher", "goal": "Work A"},
            {"id": "b", "agent": "researcher", "goal": "Work B"},
            {"id": "c", "agent": "researcher", "goal": "Work C"},
            {"id": "d", "agent": "researcher", "goal": "Work D"},
            {
                "id": "join",
                "agent": "analyst",
                "goal": "Join all work",
                "depends_on": ["a", "b", "c", "d"],
            },
        ],
        "summary": "wide",
    }
    llm = ScriptedPlanLLM([plan], hold_s=0.05)
    svc.orchestrator.llm = llm
    result = await svc.orchestrator.run_task(tid, "Run four independent specialists")
    assert result["status"] == "completed"
    assert llm.max_in_flight == 2
    assert llm.specialist_calls[-1] == "Join all work"


@pytest.mark.asyncio
async def test_default_concurrency_stays_sequential(monkeypatch: pytest.MonkeyPatch):
    _use(monkeypatch, PROAGENT_REPLAN_ENABLED="false", PROAGENT_DAG_MAX_CONCURRENCY="1")
    tid = _tenant()
    svc = get_services()
    llm = ScriptedPlanLLM([FANIN_PLAN], hold_s=0.03)
    svc.orchestrator.llm = llm
    result = await svc.orchestrator.run_task(tid, "Sequential fan-in")
    assert result["status"] == "completed"
    assert llm.max_in_flight == 1
    assert llm.specialist_calls == ["Fetch alpha", "Fetch beta", "Merge alpha and beta"]
    assert not any(row.get("parallel_wave_size") for row in result["trace"])


@pytest.mark.asyncio
async def test_flat_plan_does_not_run_in_parallel_even_when_concurrency_enabled(
    monkeypatch: pytest.MonkeyPatch,
):
    _use(monkeypatch, PROAGENT_REPLAN_ENABLED="false", PROAGENT_DAG_MAX_CONCURRENCY="2")
    tid = _tenant()
    svc = get_services()
    plan = {
        "steps": [
            {"agent": "researcher", "goal": "Gather relevant knowledge and facts"},
            {"agent": "analyst", "goal": "Analyze findings and draft recommendation"},
        ],
        "summary": "flat",
    }
    llm = ScriptedPlanLLM([plan], hold_s=0.03)
    svc.orchestrator.llm = llm
    result = await svc.orchestrator.run_task(tid, "Why is conversion low?")
    assert result["status"] == "completed"
    assert llm.max_in_flight == 1
    assert llm.specialist_calls == [
        "Gather relevant knowledge and facts",
        "Analyze findings and draft recommendation",
    ]


@pytest.mark.asyncio
async def test_replan_reuse_inside_parallel_wave(monkeypatch: pytest.MonkeyPatch):
    _use(
        monkeypatch,
        PROAGENT_REPLAN_ENABLED="true",
        PROAGENT_REPLAN_FORCE="true",
        PROAGENT_REPLAN_MAX="1",
        PROAGENT_DAG_MAX_CONCURRENCY="2",
    )
    tid = _tenant()
    svc = get_services()
    first = {
        "steps": [
            {"id": "s1", "agent": "researcher", "goal": "Fetch alpha"},
            {"id": "s2", "agent": "researcher", "goal": "Fetch beta"},
            {
                "id": "s3",
                "agent": "analyst",
                "goal": "Merge alpha and beta",
                "depends_on": ["s1", "s2"],
            },
        ],
        "summary": "round1",
    }
    second = {
        "steps": [
            {"id": "s1", "agent": "researcher", "goal": "Fetch alpha"},
            {"id": "s2", "agent": "researcher", "goal": "Fetch beta and gamma"},
            {
                "id": "s3",
                "agent": "analyst",
                "goal": "Merge alpha and beta",
                "depends_on": ["s1", "s2"],
            },
        ],
        "summary": "round2",
    }
    llm = ScriptedPlanLLM([first, second], hold_s=0)
    svc.orchestrator.llm = llm
    result = await svc.orchestrator.run_task(tid, "Merge two independent fetches")
    assert result["status"] == "completed"
    assert llm.specialist_calls == [
        "Fetch alpha",
        "Fetch beta",
        "Merge alpha and beta",
        "Fetch beta and gamma",
        "Merge alpha and beta",
    ]
    reused_rows = [row for row in result["trace"] if row.get("reused") is True]
    assert len(reused_rows) == 1
    assert reused_rows[0]["step_id"] == "s1"
    assert reused_rows[0]["replan_round"] == 1


@pytest.mark.asyncio
async def test_budget_aggregates_across_parallel_wave_and_halts_before_next(
    monkeypatch: pytest.MonkeyPatch,
):
    _use(
        monkeypatch,
        PROAGENT_REPLAN_ENABLED="false",
        PROAGENT_DAG_MAX_CONCURRENCY="2",
        PROAGENT_RUN_MAX_TOKENS="40",
        PROAGENT_RUN_MAX_COST_USD="0",
    )
    tid = _tenant()
    svc = get_services()
    usage = {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15, "cost_usd": 0.01}
    llm = ScriptedPlanLLM([FANIN_PLAN], usage=usage, hold_s=0.02)
    svc.orchestrator.llm = llm
    result = await svc.orchestrator.run_task(tid, "Merge two independent fetches")
    assert result["status"] == "completed"
    # Planner (15) + two wave-0 specialists (15+15) trip the 40-token cap.
    assert "Fetch alpha" in llm.specialist_calls
    assert "Fetch beta" in llm.specialist_calls
    assert "Merge alpha and beta" not in llm.specialist_calls
    budget_rows = [row for row in result["trace"] if row.get("phase") == LoopPhase.BUDGET.value]
    assert budget_rows
    assert budget_rows[0]["status"] == "budget_exceeded"
    snapshot = budget_rows[0]["budget"]
    assert snapshot["used_tokens"] >= 45
    assert snapshot["exceeded"] is True


@pytest.mark.asyncio
async def test_hitl_pause_in_parallel_wave_resumes_without_rerunning_sibling(
    monkeypatch: pytest.MonkeyPatch,
):
    _use(monkeypatch, PROAGENT_REPLAN_ENABLED="false", PROAGENT_DAG_MAX_CONCURRENCY="2")
    tid = _tenant()
    svc = get_services()
    plan = {
        "steps": [
            {"id": "s1", "agent": "analyst", "goal": "Pause for review"},
            {"id": "s2", "agent": "researcher", "goal": "Fetch beta"},
            {
                "id": "s3",
                "agent": "analyst",
                "goal": "Merge alpha and beta",
                "depends_on": ["s1", "s2"],
            },
        ],
        "summary": "hitl-fan-in",
    }
    llm = ScriptedPlanLLM(
        [plan],
        pause_goals=["Pause for review"],
        specialist_answers={"Fetch beta": "beta-out", "Merge alpha and beta": "merged"},
        hold_s=0.02,
    )
    svc.orchestrator.llm = llm
    paused = await svc.orchestrator.run_task(tid, "Merge two independent fetches")
    assert paused["status"] == STATUS_AWAITING_HUMAN
    checkpoint = paused.get("hitl_checkpoint") or {}
    completed = checkpoint.get("completed_steps") or []
    completed_ids = [row.get("id") for row in completed]
    assert "s2" in completed_ids
    assert "s1" not in completed_ids
    assert checkpoint.get("paused_step_index") == 0
    assert llm.specialist_calls.count("Fetch beta") == 1
    pending_tasks = [task for task in asyncio.all_tasks() if task is not asyncio.current_task() and not task.done()]
    assert pending_tasks == []

    resumed = await svc.orchestrator.resume_after_hitl(tid, paused["task_id"], note="ok")
    assert resumed["status"] == "completed"
    assert llm.specialist_calls.count("Fetch beta") == 1
    assert llm.specialist_calls.count("Pause for review") == 2
    assert "Merge alpha and beta" in llm.specialist_calls
    merge_prompt = next(prompt for prompt in llm.downstream_prompts if "beta-out" in prompt)
    assert "beta-out" in merge_prompt


@pytest.mark.asyncio
async def test_replay_bundle_preserves_wave_metadata(monkeypatch: pytest.MonkeyPatch):
    _use(monkeypatch, PROAGENT_REPLAN_ENABLED="false", PROAGENT_DAG_MAX_CONCURRENCY="2")
    tid = _tenant()
    svc = get_services()
    llm = ScriptedPlanLLM([FANIN_PLAN], hold_s=0)
    svc.orchestrator.llm = llm
    result = await svc.orchestrator.run_task(tid, "Merge two independent fetches")
    assert result["status"] == "completed"
    bundle = build_replay_bundle(result["task_id"], tenant_id=tid)
    assert bundle["schema_version"] == SCHEMA_VERSION == "1.0"
    wave_events = [
        item
        for item in bundle["timeline"]
        if item.get("wave_index") == 0 and item.get("parallel_wave_size") == 2
    ]
    assert wave_events
    assert all(item.get("kind") == "specialist" for item in wave_events)
