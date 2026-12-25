"""DAG plan ordering and selective replan step reuse."""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

import pytest

from proagent_os.config import get_settings
from proagent_os.db import get_db, new_id, utcnow
from proagent_os.harness.budget import current_run_budget
from proagent_os.harness.dag import (
    FALLBACK_CYCLE,
    FALLBACK_DUPLICATE_IDS,
    FALLBACK_UNKNOWN_DEPENDS_ON,
    apply_plan_order,
    order_plan_steps,
    select_reusable_steps,
    step_fingerprint,
    step_succeeded,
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
            "name": "DAG Replan Co",
            "api_key": "pk_dag_replan",
            "goals": "Test DAG replan",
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


class ScriptedPlanLLM:
    """Planner returns queued JSON plans; specialists answer from the goal text."""

    def __init__(
        self,
        plans: List[Dict[str, Any]],
        *,
        specialist_answers: Optional[Dict[str, str]] = None,
        fail_goals: Optional[List[str]] = None,
        empty_goals: Optional[List[str]] = None,
        pause_goals: Optional[List[str]] = None,
        call_clock: bool = True,
        usage: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.plans = list(plans)
        self.specialist_answers = dict(specialist_answers or {})
        self.fail_goals = set(fail_goals or [])
        self.empty_goals = set(empty_goals or [])
        self.pause_goals = set(pause_goals or [])
        self.call_clock = call_clock
        self.usage = usage
        self.plan_calls = 0
        self.specialist_calls: List[str] = []
        self.tool_goals: List[str] = []
        self.downstream_prompts: List[str] = []
        self.chat_calls = 0
        self.replan_prompts: List[str] = []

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
            goal = ""
            for line in user.splitlines():
                if line.startswith("Your goal:"):
                    goal = line.split(":", 1)[1].strip()
                    break
            prior_tools = [m for m in messages if m.role == "tool"]
            if goal in self.pause_goals and "request_run_approval" in _tool_names(tools) and not prior_tools:
                self.specialist_calls.append(goal)
                return self._stamp(
                    LLMResponse(
                        content=None,
                        model="scripted-dag",
                        tool_calls=[
                            ToolCall(
                                id="tc_dag_hitl",
                                name="request_run_approval",
                                arguments={"reason": "DAG pause", "action": {"kind": "review"}},
                                raw_arguments="",
                            )
                        ],
                    )
                )
            if self.call_clock and "clock" in _tool_names(tools) and not prior_tools:
                self.tool_goals.append(goal)
                return self._stamp(
                    LLMResponse(
                        content=None,
                        model="scripted-dag",
                        tool_calls=[
                            ToolCall(
                                id=f"tc_clock_{len(self.tool_goals)}",
                                name="clock",
                                arguments={},
                                raw_arguments="{}",
                            )
                        ],
                    )
                )
            self.specialist_calls.append(goal)
            if "Prior step results:" in user:
                self.downstream_prompts.append(user)
            if goal in self.empty_goals:
                return self._stamp(LLMResponse(content="", model="scripted-dag"))
            if goal in self.fail_goals:
                return self._stamp(LLMResponse(content=f"[error] {goal} failed", model="scripted-dag"))
            answer = self.specialist_answers.get(goal) or f"done:{goal}"
            return self._stamp(LLMResponse(content=answer, model="scripted-dag"))

        if "aggregator" in system or "synthesize" in system:
            return self._stamp(LLMResponse(content="aggregated", model="scripted-dag"))

        self.plan_calls += 1
        if "revise the plan" in system:
            self.replan_prompts.append(system + "\n" + user)
        plan = self.plans.pop(0) if self.plans else {"steps": [], "summary": "empty"}
        return self._stamp(LLMResponse(content=json.dumps(plan), model="scripted-dag"))


def test_order_plan_steps_resolves_out_of_order_dependencies():
    plan = {
        "steps": [
            {
                "id": "analyze",
                "agent": "analyst",
                "goal": "Analyze findings",
                "depends_on": ["fetch"],
            },
            {"id": "fetch", "agent": "researcher", "goal": "Fetch policy"},
            {
                "id": "recommend",
                "agent": "analyst",
                "goal": "Recommend",
                "depends_on": ["analyze"],
            },
        ]
    }
    ordered = order_plan_steps(plan)
    assert ordered.fallback_reason is None
    assert [step["id"] for step in ordered.steps] == ["fetch", "analyze", "recommend"]
    assert ordered.indices == [1, 0, 2]


def test_order_plan_steps_tie_break_preserves_original_index():
    plan = {
        "steps": [
            {"id": "b", "agent": "researcher", "goal": "B"},
            {"id": "a", "agent": "researcher", "goal": "A"},
            {
                "id": "c",
                "agent": "analyst",
                "goal": "C",
                "depends_on": ["a", "b"],
            },
        ]
    }
    ordered = order_plan_steps(plan)
    assert ordered.fallback_reason is None
    # a and b are independent; original index order wins (b before a).
    assert [step["id"] for step in ordered.steps] == ["b", "a", "c"]


def test_order_plan_steps_falls_back_on_cycle_and_unknown_dep():
    cycle = {
        "steps": [
            {"id": "s1", "agent": "researcher", "goal": "one", "depends_on": ["s2"]},
            {"id": "s2", "agent": "analyst", "goal": "two", "depends_on": ["s1"]},
        ]
    }
    ordered = order_plan_steps(cycle)
    assert ordered.fallback_reason == FALLBACK_CYCLE
    assert [step["id"] for step in ordered.steps] == ["s1", "s2"]

    unknown = {
        "steps": [
            {"id": "s1", "agent": "researcher", "goal": "one"},
            {
                "id": "s2",
                "agent": "analyst",
                "goal": "two",
                "depends_on": ["missing"],
            },
        ]
    }
    ordered_unknown = order_plan_steps(unknown)
    assert ordered_unknown.fallback_reason == FALLBACK_UNKNOWN_DEPENDS_ON
    assert [step["goal"] for step in ordered_unknown.steps] == ["one", "two"]

    dup = {
        "steps": [
            {"id": "s1", "agent": "researcher", "goal": "one"},
            {"id": "s1", "agent": "analyst", "goal": "two"},
        ]
    }
    ordered_dup = order_plan_steps(dup)
    assert ordered_dup.fallback_reason == FALLBACK_DUPLICATE_IDS


def test_flat_plan_without_dag_fields_keeps_sequential_order():
    plan = {
        "steps": [
            {"agent": "researcher", "goal": "Gather relevant knowledge and facts"},
            {"agent": "analyst", "goal": "Analyze findings and draft recommendation"},
        ]
    }
    ordered = order_plan_steps(plan)
    assert ordered.fallback_reason is None
    assert [step["agent"] for step in ordered.steps] == ["researcher", "analyst"]
    assert step_fingerprint(plan["steps"][0]) == step_fingerprint(
        {"agent": "researcher", "goal": "  Gather   relevant knowledge and facts "}
    )


def test_select_reusable_steps_flat_and_dependency_invalidation():
    prior = {
        "steps": [
            {"agent": "researcher", "goal": "Fetch policy"},
            {"agent": "analyst", "goal": "Analyze findings"},
        ]
    }
    prior_results = [
        {"agent": "researcher", "goal": "Fetch policy", "result": "policy text"},
        {"agent": "analyst", "goal": "Analyze findings", "result": "analysis"},
    ]
    new_flat = {
        "steps": [
            {"agent": "researcher", "goal": "Fetch policy"},
            {"agent": "analyst", "goal": "Analyze findings with pricing"},
        ]
    }
    reused = select_reusable_steps(prior, prior_results, new_flat)
    assert set(reused) == {0}
    assert reused[0]["result"] == "policy text"

    dag_prior = {
        "steps": [
            {"id": "fetch", "agent": "researcher", "goal": "Fetch policy"},
            {
                "id": "analyze",
                "agent": "analyst",
                "goal": "Analyze findings",
                "depends_on": ["fetch"],
            },
        ]
    }
    dag_results = [
        {"id": "fetch", "agent": "researcher", "goal": "Fetch policy", "result": "policy v1"},
        {"id": "analyze", "agent": "analyst", "goal": "Analyze findings", "result": "analysis v1"},
    ]
    changed_upstream = {
        "steps": [
            {"id": "fetch", "agent": "researcher", "goal": "Fetch policy and pricing"},
            {
                "id": "analyze",
                "agent": "analyst",
                "goal": "Analyze findings",
                "depends_on": ["fetch"],
            },
        ]
    }
    reused_changed = select_reusable_steps(dag_prior, dag_results, changed_upstream)
    assert reused_changed == {}

    failed_results = [
        {"id": "fetch", "agent": "researcher", "goal": "Fetch policy", "result": "[error] timeout"},
        {"id": "analyze", "agent": "analyst", "goal": "Analyze findings", "result": "analysis v1"},
    ]
    reused_failed = select_reusable_steps(dag_prior, failed_results, dag_prior)
    assert 0 not in reused_failed
    assert 1 not in reused_failed
    assert step_succeeded(failed_results[0]) is False
    assert step_succeeded({"result": ""}) is False
    assert step_succeeded({"result": "ok"}) is True


@pytest.mark.asyncio
async def test_orchestrator_runs_dag_order_and_falls_back_on_cycle(
    monkeypatch: pytest.MonkeyPatch,
):
    _use(monkeypatch, PROAGENT_REPLAN_ENABLED="false")
    tid = _tenant()
    svc = get_services()
    llm = ScriptedPlanLLM(
        [
            {
                "steps": [
                    {
                        "id": "analyze",
                        "agent": "analyst",
                        "goal": "Analyze findings",
                        "depends_on": ["fetch"],
                    },
                    {"id": "fetch", "agent": "researcher", "goal": "Fetch policy"},
                ],
                "summary": "dag",
            }
        ]
    )
    svc.orchestrator.llm = llm
    result = await svc.orchestrator.run_task(tid, "Review the refund policy")
    assert result["status"] == "completed"
    assert [step["id"] for step in result["plan"]["steps"]] == ["fetch", "analyze"]
    assert llm.specialist_calls == ["Fetch policy", "Analyze findings"]
    assert any("done:Fetch policy" in prompt for prompt in llm.downstream_prompts)

    llm_cycle = ScriptedPlanLLM(
        [
            {
                "steps": [
                    {
                        "id": "s1",
                        "agent": "researcher",
                        "goal": "First",
                        "depends_on": ["s2"],
                    },
                    {
                        "id": "s2",
                        "agent": "analyst",
                        "goal": "Second",
                        "depends_on": ["s1"],
                    },
                ],
                "summary": "cycle",
            }
        ]
    )
    svc.orchestrator.llm = llm_cycle
    cyclic = await svc.orchestrator.run_task(tid, "Cycle plan")
    assert cyclic["status"] == "completed"
    assert cyclic["plan"].get("dag_order_fallback") == FALLBACK_CYCLE
    assert llm_cycle.specialist_calls == ["First", "Second"]
    assert any(row.get("dag_order_fallback") == FALLBACK_CYCLE for row in cyclic["trace"])


@pytest.mark.asyncio
async def test_replan_skips_unchanged_succeeded_steps(monkeypatch: pytest.MonkeyPatch):
    _use(
        monkeypatch,
        PROAGENT_REPLAN_ENABLED="true",
        PROAGENT_REPLAN_FORCE="true",
        PROAGENT_REPLAN_MAX="1",
    )
    tid = _tenant()
    svc = get_services()
    first = {
        "steps": [
            {"id": "fetch", "agent": "researcher", "goal": "Fetch policy"},
            {"id": "analyze", "agent": "analyst", "goal": "Analyze findings"},
        ],
        "summary": "round1",
    }
    second = {
        "steps": [
            {"id": "fetch", "agent": "researcher", "goal": "Fetch policy"},
            {"id": "analyze", "agent": "analyst", "goal": "Analyze findings with pricing"},
        ],
        "summary": "round2",
    }
    llm = ScriptedPlanLLM([first, second])
    svc.orchestrator.llm = llm
    result = await svc.orchestrator.run_task(tid, "Review the refund policy")
    assert result["status"] == "completed"
    assert llm.plan_calls == 2
    assert llm.specialist_calls == [
        "Fetch policy",
        "Analyze findings",
        "Analyze findings with pricing",
    ]
    assert llm.tool_goals == [
        "Fetch policy",
        "Analyze findings",
        "Analyze findings with pricing",
    ]
    reused_rows = [row for row in result["trace"] if row.get("reused") is True]
    assert len(reused_rows) == 1
    assert reused_rows[0]["phase"] == LoopPhase.SPECIALIST.value
    assert reused_rows[0]["step_id"] == "fetch"
    assert reused_rows[0]["replan_round"] == 1
    assert llm.replan_prompts
    assert "reuse" in llm.replan_prompts[0].lower()
    assert assert_known_phases(result["trace"]) is None

    bundle = build_replay_bundle(result["task_id"], tenant_id=tid)
    assert bundle["schema_version"] == SCHEMA_VERSION == "1.0"
    assert any(item.get("reused") is True and item.get("step_id") == "fetch" for item in bundle["timeline"])


@pytest.mark.asyncio
async def test_replan_reruns_downstream_when_upstream_changes(
    monkeypatch: pytest.MonkeyPatch,
):
    _use(
        monkeypatch,
        PROAGENT_REPLAN_ENABLED="true",
        PROAGENT_REPLAN_FORCE="true",
        PROAGENT_REPLAN_MAX="1",
    )
    tid = _tenant()
    svc = get_services()
    first = {
        "steps": [
            {"id": "fetch", "agent": "researcher", "goal": "Fetch policy"},
            {
                "id": "analyze",
                "agent": "analyst",
                "goal": "Analyze findings",
                "depends_on": ["fetch"],
            },
        ],
        "summary": "round1",
    }
    second = {
        "steps": [
            {"id": "fetch", "agent": "researcher", "goal": "Fetch policy and pricing"},
            {
                "id": "analyze",
                "agent": "analyst",
                "goal": "Analyze findings",
                "depends_on": ["fetch"],
            },
        ],
        "summary": "round2",
    }
    llm = ScriptedPlanLLM(
        [first, second],
        specialist_answers={
            "Fetch policy": "policy-v1",
            "Fetch policy and pricing": "policy-v2-with-pricing",
            "Analyze findings": "analysis",
        },
    )
    svc.orchestrator.llm = llm
    result = await svc.orchestrator.run_task(tid, "Review the refund policy")
    assert result["status"] == "completed"
    assert llm.specialist_calls == [
        "Fetch policy",
        "Analyze findings",
        "Fetch policy and pricing",
        "Analyze findings",
    ]
    assert not any(row.get("reused") is True for row in result["trace"])
    assert any("policy-v2-with-pricing" in prompt for prompt in llm.downstream_prompts)


@pytest.mark.asyncio
async def test_failed_and_empty_steps_are_not_reused(monkeypatch: pytest.MonkeyPatch):
    _use(
        monkeypatch,
        PROAGENT_REPLAN_ENABLED="true",
        PROAGENT_REPLAN_FORCE="true",
        PROAGENT_REPLAN_MAX="1",
    )
    tid = _tenant()
    svc = get_services()
    plan = {
        "steps": [
            {"id": "fetch", "agent": "researcher", "goal": "Fetch policy"},
            {"id": "analyze", "agent": "analyst", "goal": "Analyze findings"},
        ],
        "summary": "same",
    }
    llm = ScriptedPlanLLM(
        [plan, plan],
        fail_goals=["Fetch policy", "Analyze findings"],
    )
    svc.orchestrator.llm = llm
    result = await svc.orchestrator.run_task(tid, "Review the refund policy")
    assert result["status"] == "completed"
    # Round 1 fails/empties; round 2 must invoke both specialists again.
    assert llm.specialist_calls == [
        "Fetch policy",
        "Analyze findings",
        "Fetch policy",
        "Analyze findings",
    ]
    assert not any(row.get("reused") is True for row in result["trace"])


@pytest.mark.asyncio
async def test_reused_steps_consume_zero_additional_budget(
    monkeypatch: pytest.MonkeyPatch,
):
    _use(
        monkeypatch,
        PROAGENT_REPLAN_ENABLED="true",
        PROAGENT_REPLAN_FORCE="true",
        PROAGENT_REPLAN_MAX="1",
        PROAGENT_RUN_MAX_TOKENS="0",
        PROAGENT_RUN_MAX_COST_USD="0",
    )
    tid = _tenant()
    svc = get_services()
    plan = {
        "steps": [
            {"id": "fetch", "agent": "researcher", "goal": "Fetch policy"},
            {"id": "analyze", "agent": "analyst", "goal": "Analyze findings"},
        ],
        "summary": "reuse-all",
    }
    usage = {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15, "cost_usd": 0.01}
    llm = ScriptedPlanLLM([plan, plan], usage=usage)
    svc.orchestrator.llm = llm

    snapshots: List[Dict[str, Any]] = []
    from proagent_os.harness.orchestrator import Orchestrator

    real_orch_chat = Orchestrator._chat

    async def tracking_orch_chat(self, messages, **kwargs):
        resp = await real_orch_chat(self, messages, **kwargs)
        budget = current_run_budget()
        if budget is not None:
            snapshots.append(budget.snapshot())
        return resp

    monkeypatch.setattr(Orchestrator, "_chat", tracking_orch_chat)
    result = await svc.orchestrator.run_task(tid, "Review the refund policy")
    assert result["status"] == "completed"
    reused_rows = [row for row in result["trace"] if row.get("reused") is True]
    assert len(reused_rows) == 2
    # Round 1: planner + two specialist tool rounds + two specialist finals.
    # Replan adds only the planner call; reused steps add zero chat calls.
    # Aggregate runs once after the outer loop finishes.
    assert llm.chat_calls == 7
    assert llm.specialist_calls == ["Fetch policy", "Analyze findings"]
    assert snapshots[-1]["used_tokens"] == 7 * 15
    assert snapshots[-1]["used_cost_usd"] == pytest.approx(0.07)
    after_round1 = snapshots[4]
    after_replan_plan = snapshots[5]
    after_final_agg = snapshots[6]
    assert after_replan_plan["used_tokens"] == after_round1["used_tokens"] + 15
    assert after_final_agg["used_tokens"] == after_replan_plan["used_tokens"] + 15
    assert after_final_agg["used_cost_usd"] == pytest.approx(after_replan_plan["used_cost_usd"] + 0.01)


@pytest.mark.asyncio
async def test_flat_plan_replan_reuse_is_backward_compatible(
    monkeypatch: pytest.MonkeyPatch,
):
    _use(
        monkeypatch,
        PROAGENT_REPLAN_ENABLED="true",
        PROAGENT_REPLAN_FORCE="true",
        PROAGENT_REPLAN_MAX="1",
    )
    tid = _tenant()
    svc = get_services()
    first = {
        "steps": [
            {"agent": "researcher", "goal": "Gather relevant knowledge and facts"},
            {"agent": "analyst", "goal": "Analyze findings and draft recommendation"},
        ],
        "summary": "flat",
    }
    second = {
        "steps": [
            {"agent": "researcher", "goal": "Gather relevant knowledge and facts"},
            {"agent": "analyst", "goal": "Analyze findings and draft recommendation"},
            {"agent": "analyst", "goal": "Add a pricing comparison"},
        ],
        "summary": "flat-plus",
    }
    llm = ScriptedPlanLLM([first, second], call_clock=False)
    svc.orchestrator.llm = llm
    result = await svc.orchestrator.run_task(tid, "Why is conversion low?")
    assert result["status"] == "completed"
    assert [step.get("agent") for step in result["plan"]["steps"]] == [
        "researcher",
        "analyst",
        "analyst",
    ]
    assert llm.specialist_calls == [
        "Gather relevant knowledge and facts",
        "Analyze findings and draft recommendation",
        "Add a pricing comparison",
    ]
    reused_rows = [row for row in result["trace"] if row.get("reused") is True]
    assert len(reused_rows) == 2
    assert apply_plan_order(first)["steps"] == first["steps"]


@pytest.mark.asyncio
async def test_hitl_resume_keeps_dag_execution_indexes(monkeypatch: pytest.MonkeyPatch):
    _use(monkeypatch, PROAGENT_REPLAN_ENABLED="false")
    tid = _tenant()
    svc = get_services()
    llm = ScriptedPlanLLM(
        [
            {
                "steps": [
                    {
                        "id": "gate",
                        "agent": "analyst",
                        "goal": "Pause for review",
                        "depends_on": ["fetch"],
                    },
                    {"id": "fetch", "agent": "researcher", "goal": "Fetch policy"},
                    {
                        "id": "wrap",
                        "agent": "analyst",
                        "goal": "Write the recommendation",
                        "depends_on": ["gate"],
                    },
                ],
                "summary": "hitl-dag",
            }
        ],
        pause_goals=["Pause for review"],
        call_clock=False,
    )
    svc.orchestrator.llm = llm
    paused = await svc.orchestrator.run_task(tid, "Review the refund policy")
    assert paused["status"] == STATUS_AWAITING_HUMAN
    checkpoint = paused.get("hitl_checkpoint") or {}
    assert [step["id"] for step in checkpoint["plan"]["steps"]] == ["fetch", "gate", "wrap"]
    assert checkpoint["paused_step_index"] == 1
    assert len(checkpoint.get("completed_steps") or []) == 1
    assert checkpoint["completed_steps"][0]["id"] == "fetch"

    resumed = await svc.orchestrator.resume_after_hitl(tid, paused["task_id"], note="ok")
    assert resumed["status"] == "completed"
    assert llm.specialist_calls == [
        "Fetch policy",
        "Pause for review",
        "Pause for review",
        "Write the recommendation",
    ]
