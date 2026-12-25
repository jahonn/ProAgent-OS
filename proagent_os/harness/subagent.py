"""Opt-in context-isolated sub-agent delegation.

Modeled on Anthropic sub-agents and OpenAI Agents SDK agents-as-tools:
the parent calls ``delegate_subagent`` with a distilled goal and optional
structured context. The child starts a fresh conversation (no parent
message history), inherits tenant / remaining run budget, and returns a
compact JSON outcome.

``PROAGENT_SUBAGENT_ENABLED`` defaults to false, so the tool is not
registered and existing runs stay unchanged.
"""

from __future__ import annotations

import json
import logging
from typing import Any, Dict, Optional

from proagent_os.config import get_settings
from proagent_os.db import get_db
from proagent_os.harness.audit import (
    EVENT_SUBAGENT_COMPLETED,
    EVENT_SUBAGENT_DELEGATED,
    EVENT_SUBAGENT_FAILED,
    EVENT_SUBAGENT_REJECTED,
    record_audit_event,
)
from proagent_os.harness.budget import RunBudget, current_run_budget
from proagent_os.harness.cancellation import (
    STATUS_CANCELED,
    TaskCanceledError,
    is_cancel_requested,
    raise_if_canceled,
)
from proagent_os.professional.tools.base import Tool, ToolContext, ToolResult

logger = logging.getLogger("proagent.subagent")

TOOL_NAME = "delegate_subagent"
ERROR_DISABLED = "subagent_disabled"
ERROR_MAX_DEPTH = "subagent_max_depth_exceeded"
ERROR_MAX_CHILDREN = "subagent_max_children_exceeded"
ERROR_INVALID_GOAL = "subagent_invalid_goal"
ERROR_PARENT_MISSING = "subagent_parent_missing"
ERROR_BUDGET = "subagent_budget_exhausted"
ERROR_CANCELED = "subagent_canceled"

_SUMMARY_CHARS = 2000


def subagent_enabled(settings: Any = None) -> bool:
    cfg = settings if settings is not None else get_settings()
    return bool(getattr(cfg, "subagent_enabled", False))


def subagent_max_depth(settings: Any = None) -> int:
    cfg = settings if settings is not None else get_settings()
    try:
        value = int(getattr(cfg, "subagent_max_depth", 2) or 2)
    except (TypeError, ValueError):
        value = 2
    return min(5, max(1, value))


def subagent_max_children(settings: Any = None) -> int:
    cfg = settings if settings is not None else get_settings()
    try:
        value = int(getattr(cfg, "subagent_max_children_per_task", 8) or 8)
    except (TypeError, ValueError):
        value = 8
    return min(50, max(1, value))


def _error_payload(code: str, message: str, **extra: Any) -> Dict[str, Any]:
    payload: Dict[str, Any] = {"ok": False, "error": code, "message": message}
    payload.update(extra)
    return payload


def _tool_error(code: str, message: str, **extra: Any) -> ToolResult:
    payload = _error_payload(code, message, **extra)
    return ToolResult(ok=False, output=payload, error=code)


def _clip_summary(text: Any) -> str:
    value = str(text or "").strip()
    if len(value) <= _SUMMARY_CHARS:
        return value
    return value[: _SUMMARY_CHARS - 3] + "..."


def _task_row(tenant_id: str, task_id: str) -> Optional[Dict[str, Any]]:
    if not tenant_id or not task_id:
        return None
    return get_db().fetchone(
        "SELECT * FROM tasks WHERE id=? AND tenant_id=?",
        (str(task_id), str(tenant_id)),
    )


def count_child_tasks(tenant_id: str, parent_task_id: str) -> int:
    row = get_db().fetchone(
        """
        SELECT COUNT(*) AS n FROM tasks
        WHERE tenant_id=? AND parent_task_id=?
        """,
        (str(tenant_id), str(parent_task_id)),
    )
    try:
        return int((row or {}).get("n") or 0)
    except (TypeError, ValueError):
        return 0


def list_child_tasks(tenant_id: str, parent_task_id: str) -> list[Dict[str, Any]]:
    return get_db().fetchall(
        """
        SELECT id, tenant_id, status, input, parent_task_id, root_task_id,
               delegation_depth, created_at, updated_at, result
        FROM tasks
        WHERE tenant_id=? AND parent_task_id=?
        ORDER BY created_at ASC
        """,
        (str(tenant_id), str(parent_task_id)),
    )


def _parent_depth(row: MappingLike) -> int:
    try:
        return max(0, int(row.get("delegation_depth") or 0))
    except (TypeError, ValueError):
        return 0


# typing alias without importing Mapping at module import time for sqlite rows
MappingLike = Dict[str, Any]


def _root_id(parent: Dict[str, Any], parent_task_id: str) -> str:
    stored = str(parent.get("root_task_id") or "").strip()
    if stored:
        return stored
    return str(parent_task_id)


def _child_input(goal: str, context: Optional[Dict[str, Any]], role: Optional[str]) -> str:
    parts = [goal.strip()]
    if role:
        parts.append(f"Specialist role hint: {role}")
    if context:
        parts.append(
            "Delegated context (structured snippet; parent scratchpad is not included):\n"
            + json.dumps(context, ensure_ascii=False, default=str)
        )
    return "\n\n".join(parts)


def _clamp_child_budget(
    parent_budget: Optional[RunBudget],
    *,
    max_tokens: Optional[int],
    max_cost_usd: Optional[float],
    settings: Any,
) -> RunBudget:
    settings_tokens = int(getattr(settings, "run_max_tokens", 0) or 0)
    settings_cost = float(getattr(settings, "run_max_cost_usd", 0.0) or 0.0)

    child_tokens = settings_tokens
    child_cost = settings_cost

    if max_tokens is not None:
        try:
            requested = int(max_tokens)
        except (TypeError, ValueError):
            requested = 0
        if requested > 0:
            child_tokens = requested if child_tokens <= 0 else min(child_tokens, requested)

    if max_cost_usd is not None:
        try:
            requested_cost = float(max_cost_usd)
        except (TypeError, ValueError):
            requested_cost = 0.0
        if requested_cost > 0:
            child_cost = requested_cost if child_cost <= 0 else min(child_cost, requested_cost)

    if parent_budget is not None:
        remaining_tokens = parent_budget.remaining_tokens()
        remaining_cost = parent_budget.remaining_cost_usd()
        if remaining_tokens is not None:
            child_tokens = remaining_tokens if child_tokens <= 0 else min(child_tokens, remaining_tokens)
        if remaining_cost is not None:
            child_cost = remaining_cost if child_cost <= 0 else min(child_cost, remaining_cost)

    return RunBudget(max_tokens=max(0, int(child_tokens or 0)), max_cost_usd=max(0.0, float(child_cost or 0.0)))


def _budget_exhausted(parent_budget: Optional[RunBudget]) -> Optional[str]:
    if parent_budget is None:
        return None
    remaining_tokens = parent_budget.remaining_tokens()
    remaining_cost = parent_budget.remaining_cost_usd()
    if remaining_tokens is not None and remaining_tokens <= 0:
        return "parent token budget exhausted"
    if remaining_cost is not None and remaining_cost <= 0:
        return "parent cost budget exhausted"
    return parent_budget.exceeded()


def _usage_from_budget(budget: Optional[RunBudget]) -> Dict[str, Any]:
    if budget is None:
        return {"total_tokens": 0, "cost_usd": 0.0}
    return {
        "total_tokens": int(budget.total_tokens or 0),
        "cost_usd": round(float(budget.cost_usd or 0.0), 8),
        "prompt_tokens": int(budget.prompt_tokens or 0),
        "completion_tokens": int(budget.completion_tokens or 0),
    }


def _audit(
    tenant_id: str,
    event_type: str,
    *,
    parent_task_id: str,
    child_task_id: str = "",
    root_task_id: str = "",
    delegation_depth: int = 0,
    extra: Optional[Dict[str, Any]] = None,
) -> None:
    details: Dict[str, Any] = {
        "parent_task_id": parent_task_id,
        "child_task_id": child_task_id,
        "root_task_id": root_task_id,
        "delegation_depth": int(delegation_depth),
    }
    if extra:
        details.update(extra)
    try:
        record_audit_event(
            tenant_id,
            event_type,
            task_id=parent_task_id,
            details=details,
        )
    except Exception:
        logger.exception(
            "subagent audit failed event=%s parent=%s child=%s",
            event_type,
            parent_task_id,
            child_task_id,
        )


def _resolve_orchestrator(ctx: ToolContext) -> Any:
    extras = ctx.extras if isinstance(ctx.extras, dict) else {}
    orch = extras.get("orchestrator")
    if orch is not None:
        return orch
    from proagent_os.services import get_services

    return get_services().orchestrator


async def run_delegate_subagent(arguments: Dict[str, Any], ctx: ToolContext) -> ToolResult:
    """Spawn a context-isolated child task and return a compact outcome."""
    settings = get_settings()
    tenant_id = str(ctx.tenant_id or "")
    parent_task_id = str(ctx.task_id or "")
    args = arguments if isinstance(arguments, dict) else {}

    if not subagent_enabled(settings):
        return _tool_error(ERROR_DISABLED, "sub-agent delegation is disabled")

    goal = str(args.get("goal") or "").strip()
    if not goal:
        _audit(
            tenant_id,
            EVENT_SUBAGENT_REJECTED,
            parent_task_id=parent_task_id,
            extra={"reason": ERROR_INVALID_GOAL},
        )
        return _tool_error(ERROR_INVALID_GOAL, "goal must be a non-empty string")

    raw_context = args.get("context")
    context = raw_context if isinstance(raw_context, dict) else None
    role_raw = args.get("role")
    role = str(role_raw).strip() if isinstance(role_raw, str) and role_raw.strip() else None

    max_tokens = args.get("max_tokens")
    max_cost_usd = args.get("max_cost_usd")

    if not parent_task_id:
        return _tool_error(ERROR_PARENT_MISSING, "delegate_subagent requires a running parent task")

    parent = _task_row(tenant_id, parent_task_id)
    if parent is None:
        return _tool_error(ERROR_PARENT_MISSING, "parent task not found for this tenant")

    parent_depth = _parent_depth(parent)
    max_depth = subagent_max_depth(settings)
    root_task_id = _root_id(parent, parent_task_id)

    if parent_depth >= max_depth:
        _audit(
            tenant_id,
            EVENT_SUBAGENT_REJECTED,
            parent_task_id=parent_task_id,
            root_task_id=root_task_id,
            delegation_depth=parent_depth,
            extra={"reason": ERROR_MAX_DEPTH, "max_depth": max_depth},
        )
        return _tool_error(
            ERROR_MAX_DEPTH,
            f"delegation depth {parent_depth} is at the max_depth cap ({max_depth})",
            delegation_depth=parent_depth,
            max_depth=max_depth,
            parent_task_id=parent_task_id,
        )

    max_children = subagent_max_children(settings)
    spawned = count_child_tasks(tenant_id, parent_task_id)
    if spawned >= max_children:
        _audit(
            tenant_id,
            EVENT_SUBAGENT_REJECTED,
            parent_task_id=parent_task_id,
            root_task_id=root_task_id,
            delegation_depth=parent_depth,
            extra={
                "reason": ERROR_MAX_CHILDREN,
                "max_children_per_task": max_children,
                "children": spawned,
            },
        )
        return _tool_error(
            ERROR_MAX_CHILDREN,
            f"parent already spawned {spawned} children (max {max_children})",
            children=spawned,
            max_children_per_task=max_children,
            parent_task_id=parent_task_id,
        )

    try:
        raise_if_canceled(tenant_id, parent_task_id)
    except TaskCanceledError:
        _audit(
            tenant_id,
            EVENT_SUBAGENT_REJECTED,
            parent_task_id=parent_task_id,
            root_task_id=root_task_id,
            delegation_depth=parent_depth,
            extra={"reason": ERROR_CANCELED},
        )
        return _tool_error(
            ERROR_CANCELED,
            "parent task is canceled",
            status=STATUS_CANCELED,
            parent_task_id=parent_task_id,
        )

    parent_budget = current_run_budget()
    exhausted = _budget_exhausted(parent_budget)
    if exhausted:
        _audit(
            tenant_id,
            EVENT_SUBAGENT_REJECTED,
            parent_task_id=parent_task_id,
            root_task_id=root_task_id,
            delegation_depth=parent_depth,
            extra={"reason": ERROR_BUDGET, "budget_reason": exhausted},
        )
        return _tool_error(
            ERROR_BUDGET,
            str(exhausted),
            parent_task_id=parent_task_id,
        )

    child_budget = _clamp_child_budget(
        parent_budget,
        max_tokens=max_tokens if max_tokens is not None else None,
        max_cost_usd=max_cost_usd if max_cost_usd is not None else None,
        settings=settings,
    )
    child_depth = parent_depth + 1
    child_input = _child_input(goal, context, role)
    session_id = ""
    extras = ctx.extras if isinstance(ctx.extras, dict) else {}
    session_id = str(extras.get("session_id") or parent.get("session_id") or "")

    orchestrator = _resolve_orchestrator(ctx)

    child_result: Dict[str, Any] = {}
    child_task_id = ""
    status = "failed"
    try:
        child_result = await orchestrator.run_task(
            tenant_id,
            child_input,
            conversation_id=None,
            session_id=session_id or None,
            event_sink=None,
            parent_task_id=parent_task_id,
            root_task_id=root_task_id,
            delegation_depth=child_depth,
            run_budget=child_budget,
        )
        child_task_id = str(
            (child_result or {}).get("task_id")
            or (child_result or {}).get("id")
            or ""
        )
        status = str((child_result or {}).get("status") or "completed")
    except TaskCanceledError as exc:
        child_task_id = str(exc.task_id or "")
        status = STATUS_CANCELED
        child_result = {"status": STATUS_CANCELED, "result": str(exc)}
    except Exception as exc:
        logger.exception(
            "subagent child run failed parent=%s tenant=%s",
            parent_task_id,
            tenant_id,
        )
        status = "failed"
        child_result = {"status": "failed", "result": str(exc)}

    _audit(
        tenant_id,
        EVENT_SUBAGENT_DELEGATED,
        parent_task_id=parent_task_id,
        child_task_id=child_task_id,
        root_task_id=root_task_id,
        delegation_depth=child_depth,
        extra={"goal": goal[:240], "role": role or ""},
    )

    if parent_budget is not None:
        parent_budget.record_delegated_usage(
            prompt_tokens=int(child_budget.prompt_tokens or 0),
            completion_tokens=int(child_budget.completion_tokens or 0),
            total_tokens=int(child_budget.total_tokens or 0),
            cost_usd=float(child_budget.cost_usd or 0.0),
            cached_input_tokens=int(child_budget.cached_input_tokens or 0),
            cache_write_tokens=int(child_budget.cache_write_tokens or 0),
        )

    if is_cancel_requested(tenant_id, parent_task_id) and status not in {
        STATUS_CANCELED,
        "cancelled",
    }:
        if child_task_id:
            from proagent_os.harness.cancellation import request_task_cancellation

            request_task_cancellation(
                tenant_id,
                child_task_id,
                reason=f"parent task {parent_task_id} canceled",
            )
        status = STATUS_CANCELED

    summary = _clip_summary((child_result or {}).get("result") or (child_result or {}).get("summary") or "")
    payload = {
        "child_task_id": child_task_id,
        "status": status,
        "summary": summary,
        "result": summary,
        "usage": {
            "total_tokens": int(child_budget.total_tokens or 0),
            "cost_usd": round(float(child_budget.cost_usd or 0.0), 8),
        },
        "delegation_depth": child_depth,
        "parent_task_id": parent_task_id,
        "root_task_id": root_task_id,
    }

    if status in {STATUS_CANCELED, "cancelled"}:
        _audit(
            tenant_id,
            EVENT_SUBAGENT_FAILED,
            parent_task_id=parent_task_id,
            child_task_id=child_task_id,
            root_task_id=root_task_id,
            delegation_depth=child_depth,
            extra={"status": status},
        )
        payload["error"] = ERROR_CANCELED
        return ToolResult(ok=False, output=payload, error=ERROR_CANCELED)

    if status == "failed":
        _audit(
            tenant_id,
            EVENT_SUBAGENT_FAILED,
            parent_task_id=parent_task_id,
            child_task_id=child_task_id,
            root_task_id=root_task_id,
            delegation_depth=child_depth,
            extra={"status": status},
        )
        return ToolResult(ok=False, output=payload, error="subagent_failed")

    _audit(
        tenant_id,
        EVENT_SUBAGENT_COMPLETED,
        parent_task_id=parent_task_id,
        child_task_id=child_task_id,
        root_task_id=root_task_id,
        delegation_depth=child_depth,
        extra={"status": status},
    )
    return ToolResult(ok=True, output=payload)


class DelegateSubagentTool(Tool):
    """Spawn a context-isolated child agent and return a distilled result."""

    name = TOOL_NAME
    description = (
        "Delegate a sub-goal to a context-isolated child agent. The child does "
        "not inherit this run's message history. Pass an optional structured "
        "context snippet. Returns a compact result with child_task_id, status, "
        "summary, and usage."
    )
    # Nested runs can exceed the default 30s tool timeout. 0 disables the
    # registry default; PROAGENT_TOOL_TIMEOUTS can still name this tool.
    timeout_s = 0.0
    parameters = {
        "type": "object",
        "properties": {
            "goal": {
                "type": "string",
                "description": "Required non-empty sub-goal for the child agent",
            },
            "context": {
                "type": ["object", "null"],
                "description": "Optional structured context snippet; parent history is not inherited",
                "additionalProperties": True,
            },
            "role": {
                "type": ["string", "null"],
                "description": "Optional specialist role hint",
            },
            "max_tokens": {
                "type": ["integer", "null"],
                "description": "Optional token cap, clamped to the parent's remaining budget",
            },
            "max_cost_usd": {
                "type": ["number", "null"],
                "description": "Optional USD cap, clamped to the parent's remaining budget",
            },
        },
        "required": ["goal"],
    }

    async def run(self, arguments: Dict[str, Any], ctx: ToolContext) -> ToolResult:
        return await run_delegate_subagent(arguments, ctx)
