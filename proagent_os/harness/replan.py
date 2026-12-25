"""Plan-and-replan outer loop helpers.

Industry mapping:

* LangGraph plan-and-execute — after executing steps, optionally replan when
  results are empty / failed / insufficient
  (https://www.langchain.com/blog/planning-agents)
* Plan-and-Solve (Wang et al., 2023) — the planner can revise the plan
  (https://arxiv.org/abs/2305.04091)

The ReAct-style specialist tool loop stays the inner ring. This module
decides *when* the outer planner should run again.

Default ``PROAGENT_REPLAN_JUDGE=heuristic`` keeps the original empty/failed
triggers and makes zero extra LLM calls. ``llm`` asks the configured chat
client whether observations are sufficient; parse or transport failures
fall back to the heuristic. DAG ordering and selective reuse of
succeeded steps live in ``proagent_os.harness.dag``.
See docs/ARCHITECTURE.md.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

logger = logging.getLogger("proagent.replan")

# Leading sentence is the mock-provider marker (see llm/mock.py). Keep it stable.
REPLAN_JUDGE_SYSTEM = (
    "You are a sufficiency judge for a ProAgent plan-and-replan loop. "
    "Decide whether the accumulated specialist observations are sufficient "
    "to answer the user's request. "
    'Reply with JSON only: {"sufficient": true or false, "reason": "one or two sentences", '
    '"follow_up_hint": "what the next plan should gather, or empty if sufficient"}. '
    "Do not call tools. Do not add a preamble."
)

_REASON_CHARS = 500
_HINT_CHARS = 1000


def _steps_of(plan: Optional[Mapping[str, Any]]) -> List[Any]:
    if not isinstance(plan, Mapping):
        return []
    steps = plan.get("steps")
    if not isinstance(steps, list):
        return []
    return steps


def _result_text(step: Mapping[str, Any]) -> str:
    return str(step.get("result") or "").strip()


def step_looks_failed(step: Mapping[str, Any]) -> bool:
    """Heuristic failure marker for one specialist step (stub, not an LLM judge)."""
    if step.get("failed") is True:
        return True
    text = _result_text(step)
    if not text:
        return True
    lower = text.lower()
    if lower.startswith("[error]") or lower.startswith("error:"):
        return True
    if "all tool calls failed" in lower:
        return True
    return False


def observations_summary(
    plan: Optional[Mapping[str, Any]],
    step_results: Sequence[Mapping[str, Any]],
    *,
    limit: int = 4000,
) -> str:
    """Compact prior-plan + step observations for a replan planner prompt."""
    payload = {
        "prior_plan": plan if isinstance(plan, Mapping) else {},
        "step_results": [
            {
                "agent": s.get("agent"),
                "goal": s.get("goal"),
                "result": _result_text(s)[:800],
                "failed": step_looks_failed(s),
            }
            for s in step_results
        ],
    }
    try:
        raw = json.dumps(payload, ensure_ascii=False, default=str)
    except TypeError:
        raw = str(payload)
    return raw if len(raw) <= limit else raw[: limit - 3] + "..."


def should_replan(
    plan: Optional[Mapping[str, Any]],
    step_results: Sequence[Mapping[str, Any]],
    *,
    enabled: bool,
    attempt: int,
    max_replans: int,
    force: bool = False,
) -> Tuple[bool, str]:
    """Decide whether to call the planner again.

    ``attempt`` is how many replans have already completed (0 = first chance).
    ``force`` is for fixtures / demos: triggers while ``attempt < max_replans``.

    Returns ``(do_replan, reason)``.
    """
    if not enabled:
        return False, "disabled"
    if max_replans <= 0:
        return False, "max_zero"
    if attempt >= max_replans:
        return False, "max_reached"
    if force:
        return True, "force"

    steps = _steps_of(plan)
    if not steps:
        return True, "empty_plan"
    if not step_results:
        return True, "empty_step_results"
    if all(step_looks_failed(s) for s in step_results):
        # Distinguishes blank aggregate inputs from explicit failures when possible.
        if all(not _result_text(s) for s in step_results):
            return True, "empty_aggregate_inputs"
        return True, "all_steps_failed"
    return False, "sufficient"


@dataclass(frozen=True)
class SufficiencyVerdict:
    """Parsed LLM judge output."""

    sufficient: bool
    reason: str
    follow_up_hint: str


@dataclass(frozen=True)
class ReplanDecision:
    """Outer-loop decision after one specialist round."""

    do_replan: bool
    reason: str
    judge: str
    follow_up_hint: str = ""


class SufficiencyParseError(ValueError):
    """Model text was not the required sufficiency JSON object."""


def _clip(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    return text[: limit - 3] + "..."


def _load_json_object(text: str) -> Any:
    raw = text.strip()
    if raw.startswith("```"):
        lines = raw.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        raw = "\n".join(lines).strip()
        if raw.lower().startswith("json"):
            raw = raw[4:].strip()
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        start = raw.find("{")
        end = raw.rfind("}")
        if start == -1 or end <= start:
            raise
        return json.loads(raw[start : end + 1])


def parse_sufficiency_output(text: str) -> SufficiencyVerdict:
    """Parse a judge completion. Raises :class:`SufficiencyParseError` when unusable."""
    if not isinstance(text, str) or not text.strip():
        raise SufficiencyParseError("empty sufficiency judge output")
    try:
        data = _load_json_object(text)
    except json.JSONDecodeError as exc:
        snippet = " ".join(text.split())[:120]
        raise SufficiencyParseError(f"unparseable sufficiency output: {snippet}") from exc
    if not isinstance(data, dict):
        raise SufficiencyParseError("unparseable sufficiency output: JSON value is not an object")
    sufficient = data.get("sufficient")
    if not isinstance(sufficient, bool):
        raise SufficiencyParseError("unparseable sufficiency output: sufficient must be a JSON boolean")
    reason = data.get("reason")
    if reason is None:
        reason = ""
    if not isinstance(reason, str):
        reason = str(reason)
    hint = data.get("follow_up_hint")
    if hint is None:
        hint = ""
    if not isinstance(hint, str):
        hint = str(hint)
    return SufficiencyVerdict(
        sufficient=sufficient,
        reason=_clip(reason.strip(), _REASON_CHARS),
        follow_up_hint=_clip(hint.strip(), _HINT_CHARS),
    )


def sufficiency_user_payload(
    task: str,
    plan: Optional[Mapping[str, Any]],
    step_results: Sequence[Mapping[str, Any]],
) -> str:
    payload = {
        "task": str(task or "")[:2000],
        "observations": json.loads(observations_summary(plan, step_results)),
    }
    return json.dumps(payload, ensure_ascii=False, default=str)


def _fallback_reason(exc: BaseException) -> str:
    text = f"{type(exc).__name__}: {exc}"
    text = " ".join(text.split())
    if len(text) > 240:
        return text[:237] + "..."
    return text


async def judge_sufficiency(
    llm: Any,
    *,
    task: str,
    plan: Optional[Mapping[str, Any]],
    step_results: Sequence[Mapping[str, Any]],
    tenant_id: str = "",
    task_id: str = "",
) -> SufficiencyVerdict:
    """One low-temperature chat call. Raises on transport or parse failure."""
    from proagent_os.harness.prompts import apply_harness_prompt
    from proagent_os.llm.base import LLMMessage

    system = apply_harness_prompt(
        "replan_judge",
        REPLAN_JUDGE_SYSTEM,
        tenant_id=tenant_id,
        task_id=task_id,
    )
    messages = [
        LLMMessage(role="system", content=system),
        LLMMessage(
            role="user",
            content=sufficiency_user_payload(task, plan, step_results),
        ),
    ]
    try:
        response = await llm.chat(
            messages,
            temperature=0.0,
            max_tokens=256,
            tools=None,
            tool_choice=None,
        )
    except TypeError:
        # Test doubles may only accept (messages, tools=, tool_choice=).
        response = await llm.chat(messages)
    content = getattr(response, "content", None)
    return parse_sufficiency_output("" if content is None else str(content))


async def decide_replan(
    plan: Optional[Mapping[str, Any]],
    step_results: Sequence[Mapping[str, Any]],
    *,
    enabled: bool,
    attempt: int,
    max_replans: int,
    force: bool = False,
    judge: str = "heuristic",
    llm: Any = None,
    task: str = "",
    tenant_id: str = "",
    task_id: str = "",
) -> ReplanDecision:
    """Heuristic by default; optional LLM sufficiency judge with safe fallback.

    ``judge="heuristic"`` calls :func:`should_replan` only. ``judge="llm"``
    still honors ``enabled``, ``max_replans``, and ``force``. A failed or
    unparseable LLM verdict logs a warning and uses the heuristic.
    """
    mode = str(judge or "heuristic").strip().lower()
    if mode != "llm":
        do_replan, reason = should_replan(
            plan,
            step_results,
            enabled=enabled,
            attempt=attempt,
            max_replans=max_replans,
            force=force,
        )
        return ReplanDecision(do_replan=do_replan, reason=reason, judge="heuristic")

    # Same gates as the heuristic path so a disabled / capped loop stays quiet.
    gated, gate_reason = should_replan(
        plan,
        step_results,
        enabled=enabled,
        attempt=attempt,
        max_replans=max_replans,
        force=False,
    )
    if not enabled:
        return ReplanDecision(do_replan=False, reason="disabled", judge="llm")
    if max_replans <= 0:
        return ReplanDecision(do_replan=False, reason="max_zero", judge="llm")
    if attempt >= max_replans:
        return ReplanDecision(do_replan=False, reason="max_reached", judge="llm")
    if force:
        return ReplanDecision(do_replan=True, reason="force", judge="llm")

    try:
        if llm is None:
            raise RuntimeError("no LLM client for sufficiency judge")
        verdict = await judge_sufficiency(
            llm,
            task=task,
            plan=plan,
            step_results=step_results,
            tenant_id=tenant_id,
            task_id=task_id,
        )
    except Exception as exc:
        fallback = _fallback_reason(exc)
        logger.warning(
            "replan llm sufficiency judge failed; using heuristic (%s)",
            fallback,
        )
        return ReplanDecision(
            do_replan=gated,
            reason=gate_reason,
            judge="heuristic_fallback",
            follow_up_hint="",
        )

    if verdict.sufficient:
        return ReplanDecision(
            do_replan=False,
            reason=verdict.reason or "sufficient",
            judge="llm",
            follow_up_hint="",
        )
    return ReplanDecision(
        do_replan=True,
        reason=verdict.reason or "insufficient",
        judge="llm",
        follow_up_hint=verdict.follow_up_hint,
    )
