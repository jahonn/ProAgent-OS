"""DAG plan ordering, wave decomposition, and selective replan step reuse.

Plan steps may carry optional ``id`` and ``depends_on`` metadata. Plans
without those fields keep the original sequential order. Invalid DAGs
(cycles, duplicate ids, unknown ``depends_on``) never raise: callers get
the original order plus a fallback reason.

``group_plan_waves`` splits a valid DAG into deterministic topological
waves (Kahn levels). Flat plans and invalid DAGs stay sequential
single-step waves so order-dependent implicit steps never run in
parallel by accident.

On an outer replan, unchanged succeeded steps can be reused so the
harness does not re-invoke specialist LLMs or tools. Downstream
dependents re-run whenever an upstream step is new, modified, failed,
or executed again.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from proagent_os.harness.replan import step_looks_failed

FALLBACK_CYCLE = "cycle"
FALLBACK_DUPLICATE_IDS = "duplicate_ids"
FALLBACK_UNKNOWN_DEPENDS_ON = "unknown_depends_on"
FALLBACK_INVALID_DEPENDS_ON = "invalid_depends_on"


def normalize_ws(value: Any) -> str:
    """Trim and collapse internal whitespace for stable step matching."""
    return " ".join(str(value or "").split())


def step_agent_id(step: Mapping[str, Any]) -> str:
    raw = step.get("agent")
    if raw is None or raw == "":
        raw = step.get("agent_id")
    return normalize_ws(raw)


def step_task_text(step: Mapping[str, Any]) -> str:
    raw = step.get("goal")
    if raw is None or raw == "":
        raw = step.get("task")
    return normalize_ws(raw)


def step_id_of(step: Mapping[str, Any]) -> Optional[str]:
    raw = step.get("id")
    if not isinstance(raw, str):
        return None
    text = raw.strip()
    return text or None


def step_depends_on(step: Mapping[str, Any]) -> Optional[List[str]]:
    """Return cleaned dependency ids, ``[]`` when absent, or ``None`` if invalid."""
    if "depends_on" not in step or step.get("depends_on") in (None, ""):
        return []
    raw = step.get("depends_on")
    if not isinstance(raw, list):
        return None
    cleaned: List[str] = []
    seen = set()
    for item in raw:
        if not isinstance(item, str):
            return None
        dep = item.strip()
        if not dep:
            return None
        if dep in seen:
            continue
        seen.add(dep)
        cleaned.append(dep)
    return cleaned


def normalize_plan_step(raw: Any) -> Optional[Dict[str, Any]]:
    """Copy one plan step and keep optional DAG fields when they are well-formed."""
    if not isinstance(raw, dict):
        return None
    step = dict(raw)
    sid = step_id_of(step)
    if sid:
        step["id"] = sid
    else:
        step.pop("id", None)
    deps = step_depends_on(step)
    if deps is None:
        # Keep the original value so ordering can record an invalid-depends_on fallback.
        return step
    if deps:
        step["depends_on"] = deps
    else:
        step.pop("depends_on", None)
    return step


def normalize_plan(plan: Any) -> Dict[str, Any]:
    """Return a plan dict whose ``steps`` list contains normalized step objects."""
    if not isinstance(plan, dict):
        return {"steps": [], "summary": ""}
    out = dict(plan)
    raw_steps = plan.get("steps")
    steps: List[Dict[str, Any]] = []
    if isinstance(raw_steps, list):
        for item in raw_steps:
            normalized = normalize_plan_step(item)
            if normalized is not None:
                steps.append(normalized)
    out["steps"] = steps
    if "summary" not in out:
        out["summary"] = plan.get("summary") or ""
    return out


def step_fingerprint(step: Mapping[str, Any]) -> str:
    """Deterministic key for a step definition.

    Named steps include the explicit ``id`` plus the normalized
    ``(agent_id, task)`` pair. Unnamed steps use only that pair so a
    replan can tell whether the specialist assignment changed.
    """
    agent = step_agent_id(step)
    task = step_task_text(step)
    sid = step_id_of(step)
    if sid:
        return f"id:{sid}|agent:{agent}|task:{task}"
    return f"sig:agent:{agent}|task:{task}"


def step_signature(step: Mapping[str, Any]) -> Tuple[str, str]:
    """Normalized ``(agent_id, task)`` pair used for unnamed matching."""
    return (step_agent_id(step), step_task_text(step))


def step_succeeded(result: Any) -> bool:
    """True when a recorded step result is reusable.

    Aligns with ``_run_plan`` outcomes and ``step_looks_failed``: empty
    text, ``failed: true``, ``[error]`` / ``error:`` prefixes, and
    ``all tool calls failed`` are not successes.
    """
    if not isinstance(result, Mapping):
        return False
    return not step_looks_failed(result)


@dataclass(frozen=True)
class PlanOrderResult:
    """Ordered steps plus an optional safe fallback reason."""

    steps: List[Dict[str, Any]]
    indices: List[int]
    fallback_reason: Optional[str] = None

    @property
    def used_fallback(self) -> bool:
        return bool(self.fallback_reason)


@dataclass(frozen=True)
class DagWaveResult:
    """Topological waves of plan-step indices plus an optional fallback reason.

    ``waves[k]`` holds the indices of steps that become ready together.
    Indices refer to the plan as passed in. Sequential fallbacks emit one
    index per wave so callers can keep the historical execution order.
    """

    waves: List[List[int]]
    fallback_reason: Optional[str] = None
    parallel: bool = False

    @property
    def used_fallback(self) -> bool:
        return bool(self.fallback_reason)


def _plan_steps(plan: Any) -> List[Dict[str, Any]]:
    if isinstance(plan, list):
        steps: List[Dict[str, Any]] = []
        for item in plan:
            if isinstance(item, dict):
                steps.append(item)
        return steps
    if isinstance(plan, Mapping):
        raw = plan.get("steps")
        if isinstance(raw, list):
            return [item for item in raw if isinstance(item, dict)]
    return []


def _original_order(steps: Sequence[Mapping[str, Any]], reason: Optional[str] = None) -> PlanOrderResult:
    copied = [dict(step) for step in steps]
    return PlanOrderResult(
        steps=copied,
        indices=list(range(len(copied))),
        fallback_reason=reason,
    )


def order_plan_steps(plan: Any) -> PlanOrderResult:
    """Deterministic topological order of plan steps.

    Independent steps keep their original plan index as the tie-breaker.
    Cycles, duplicate ids, unknown ``depends_on`` references, or a
    non-list ``depends_on`` fall back to the original sequential order
    and set ``fallback_reason``. This function never raises.
    """
    steps = _plan_steps(plan)
    if not steps:
        return PlanOrderResult(steps=[], indices=[], fallback_reason=None)

    id_to_index: Dict[str, int] = {}
    deps_by_index: List[List[str]] = []
    saw_depends = False
    for index, step in enumerate(steps):
        deps = step_depends_on(step)
        if deps is None:
            return _original_order(steps, FALLBACK_INVALID_DEPENDS_ON)
        deps_by_index.append(deps)
        if deps:
            saw_depends = True
        sid = step_id_of(step)
        if sid:
            if sid in id_to_index:
                return _original_order(steps, FALLBACK_DUPLICATE_IDS)
            id_to_index[sid] = index

    if not saw_depends:
        return _original_order(steps, None)

    for deps in deps_by_index:
        for dep in deps:
            if dep not in id_to_index:
                return _original_order(steps, FALLBACK_UNKNOWN_DEPENDS_ON)

    n = len(steps)
    outgoing: List[List[int]] = [[] for _ in range(n)]
    indegree = [0] * n
    for index, deps in enumerate(deps_by_index):
        for dep in deps:
            parent = id_to_index[dep]
            if parent == index:
                return _original_order(steps, FALLBACK_CYCLE)
            outgoing[parent].append(index)
            indegree[index] += 1

    ready = [i for i in range(n) if indegree[i] == 0]
    ordered_indices: List[int] = []
    while ready:
        ready.sort()
        current = ready.pop(0)
        ordered_indices.append(current)
        for child in outgoing[current]:
            indegree[child] -= 1
            if indegree[child] == 0:
                ready.append(child)

    if len(ordered_indices) != n:
        return _original_order(steps, FALLBACK_CYCLE)

    return PlanOrderResult(
        steps=[dict(steps[i]) for i in ordered_indices],
        indices=ordered_indices,
        fallback_reason=None,
    )


def apply_plan_order(plan: Any) -> Dict[str, Any]:
    """Normalize ``plan`` and replace ``steps`` with the DAG execution order."""
    normalized = normalize_plan(plan)
    ordered = order_plan_steps(normalized)
    normalized["steps"] = ordered.steps
    if ordered.fallback_reason:
        normalized["dag_order_fallback"] = ordered.fallback_reason
    else:
        normalized.pop("dag_order_fallback", None)
    return normalized


def _sequential_waves(step_count: int, reason: Optional[str] = None) -> DagWaveResult:
    return DagWaveResult(
        waves=[[index] for index in range(step_count)],
        fallback_reason=reason,
        parallel=False,
    )


def _plan_has_depends_on(steps: Sequence[Mapping[str, Any]]) -> bool:
    for step in steps:
        deps = step_depends_on(step)
        if deps:
            return True
    return False


def group_plan_waves(plan: Any) -> DagWaveResult:
    """Group plan steps into deterministic topological waves.

    A valid DAG with at least one ``depends_on`` edge is split with Kahn's
    algorithm, level by level:

    * Wave 0: every step with no unsatisfied dependencies, sorted by the
      original plan index.
    * Wave k: every step whose ``depends_on`` ids all landed in waves
      ``< k``, sorted by the original plan index.

    Flat plans without ``depends_on``, and invalid DAGs (cycles, duplicate
    ids, unknown or non-list ``depends_on``), fall back to sequential
    single-step waves in the original plan order. That keeps implicit
    order-dependent steps from running in parallel. This function never
    raises.
    """
    steps = _plan_steps(plan)
    if not steps:
        return DagWaveResult(waves=[], fallback_reason=None, parallel=False)

    ordered = order_plan_steps(plan)
    if ordered.fallback_reason or not _plan_has_depends_on(steps):
        return _sequential_waves(len(steps), ordered.fallback_reason)

    id_to_index: Dict[str, int] = {}
    deps_by_index: List[List[str]] = []
    for index, step in enumerate(steps):
        deps = step_depends_on(step)
        if deps is None:
            return _sequential_waves(len(steps), FALLBACK_INVALID_DEPENDS_ON)
        deps_by_index.append(deps)
        sid = step_id_of(step)
        if sid:
            if sid in id_to_index:
                return _sequential_waves(len(steps), FALLBACK_DUPLICATE_IDS)
            id_to_index[sid] = index

    n = len(steps)
    outgoing: List[List[int]] = [[] for _ in range(n)]
    indegree = [0] * n
    for index, deps in enumerate(deps_by_index):
        for dep in deps:
            parent = id_to_index.get(dep)
            if parent is None:
                return _sequential_waves(n, FALLBACK_UNKNOWN_DEPENDS_ON)
            if parent == index:
                return _sequential_waves(n, FALLBACK_CYCLE)
            outgoing[parent].append(index)
            indegree[index] += 1

    remaining = set(range(n))
    waves: List[List[int]] = []
    placed: set[int] = set()
    while remaining:
        ready = sorted(index for index in remaining if indegree[index] == 0)
        if not ready:
            return _sequential_waves(n, FALLBACK_CYCLE)
        waves.append(ready)
        for index in ready:
            remaining.remove(index)
            placed.add(index)
            for child in outgoing[index]:
                indegree[child] -= 1

    if len(placed) != n:
        return _sequential_waves(n, FALLBACK_CYCLE)

    return DagWaveResult(waves=waves, fallback_reason=None, parallel=True)


def _result_at(results: Sequence[Any], index: int) -> Optional[Mapping[str, Any]]:
    if index < 0 or index >= len(results):
        return None
    item = results[index]
    return item if isinstance(item, Mapping) else None


def _index_prior_steps(
    prior_steps: Sequence[Mapping[str, Any]],
    prior_results: Sequence[Any],
) -> Tuple[Dict[str, int], List[int]]:
    by_id: Dict[str, int] = {}
    unnamed: List[int] = []
    for index, step in enumerate(prior_steps):
        sid = step_id_of(step)
        if sid and sid not in by_id:
            by_id[sid] = index
        elif not sid:
            unnamed.append(index)
        # Named prior steps are matched only by id.
        _ = _result_at(prior_results, index)
    return by_id, unnamed


def _match_prior_index(
    new_step: Mapping[str, Any],
    prior_steps: Sequence[Mapping[str, Any]],
    by_id: Mapping[str, int],
    unused_unnamed: List[int],
    unused_named_by_sig: Dict[Tuple[str, str], List[int]],
    used_prior: set[int],
) -> Optional[int]:
    """Match a new step to a prior step: id when both named, else signature."""
    new_id = step_id_of(new_step)
    if new_id:
        prior_index = by_id.get(new_id)
        if prior_index is None or prior_index in used_prior:
            return None
        return prior_index
    signature = step_signature(new_step)
    for pool in (unused_unnamed, unused_named_by_sig.get(signature) or []):
        while pool:
            candidate = pool.pop(0)
            if candidate in used_prior:
                continue
            if 0 <= candidate < len(prior_steps) and step_signature(prior_steps[candidate]) == signature:
                return candidate
    return None


def select_reusable_steps(
    prior_plan: Any,
    prior_results: Sequence[Any],
    new_plan: Any,
) -> Dict[int, Dict[str, Any]]:
    """Return ``{new_step_index: prior_result}`` for steps that can be reused.

    A new-plan step is reusable only when all of the following hold:

    1. A matching prior step exists (by ``id`` when the new step is named,
       otherwise by normalized ``(agent_id, task)``) and that pair is
       unchanged.
    2. The prior execution succeeded.
    3. Every ``depends_on`` dependency is also reused. If an upstream step
       is new, modified, failed, or re-executed, dependents re-run.

    Flat plans without ``depends_on`` reuse unchanged succeeded steps and
    re-run newly added or edited steps. Indices refer to ``new_plan``
    after the caller has applied the intended execution order.
    """
    prior_steps = _plan_steps(prior_plan)
    new_steps = _plan_steps(new_plan)
    if not new_steps or not prior_steps:
        return {}

    by_id, unnamed = _index_prior_steps(prior_steps, prior_results)
    unused_unnamed = list(unnamed)
    unused_named_by_sig: Dict[Tuple[str, str], List[int]] = {}
    for index, step in enumerate(prior_steps):
        if step_id_of(step):
            unused_named_by_sig.setdefault(step_signature(step), []).append(index)

    new_id_to_index: Dict[str, int] = {}
    for index, step in enumerate(new_steps):
        sid = step_id_of(step)
        if sid and sid not in new_id_to_index:
            new_id_to_index[sid] = index

    matched_prior: Dict[int, int] = {}
    used_prior: set[int] = set()
    for new_index, new_step in enumerate(new_steps):
        prior_index = _match_prior_index(
            new_step,
            prior_steps,
            by_id,
            unused_unnamed,
            unused_named_by_sig,
            used_prior,
        )
        if prior_index is None or prior_index in used_prior:
            continue
        prior_step = prior_steps[prior_index]
        used_prior.add(prior_index)
        if step_signature(prior_step) != step_signature(new_step):
            continue
        matched_prior[new_index] = prior_index

    reusable: Dict[int, Dict[str, Any]] = {}
    reused_indices: set[int] = set()

    # new_steps are expected in dependency order; a second pass covers any
    # remaining forward references if the caller passed original order.
    pending = list(range(len(new_steps)))
    progressed = True
    while pending and progressed:
        progressed = False
        next_pending: List[int] = []
        for new_index in pending:
            new_step = new_steps[new_index]
            prior_index = matched_prior.get(new_index)
            if prior_index is None:
                progressed = True
                continue
            prior_result = _result_at(prior_results, prior_index)
            if prior_result is None or not step_succeeded(prior_result):
                progressed = True
                continue
            deps = step_depends_on(new_step)
            if deps is None:
                progressed = True
                continue
            blocked = False
            missing_dep = False
            for dep in deps:
                dep_index = new_id_to_index.get(dep)
                if dep_index is None:
                    missing_dep = True
                    break
                if dep_index not in reused_indices:
                    if dep_index in pending:
                        blocked = True
                        break
                    missing_dep = True
                    break
            if missing_dep:
                progressed = True
                continue
            if blocked:
                next_pending.append(new_index)
                continue
            cached = dict(prior_result)
            reusable[new_index] = cached
            reused_indices.add(new_index)
            progressed = True
        pending = next_pending

    return reusable
