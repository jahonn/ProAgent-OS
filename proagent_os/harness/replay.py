"""Structured run replay export and offline tool-stub evaluation.

A finished (or paused) task already stores a plan, a phase trace, HITL
checkpoint / decision fields, and execute receipts. This module turns that
persisted state into a versioned JSON bundle that is safe to commit as a
golden fixture, then replays the same goal through ``Orchestrator`` with
recorded tool outputs. Real tool handlers and network calls stay off.

Default task-run behavior is unchanged: nothing here is on the live
``POST /api/v1/tasks`` path. See ``docs/ARCHITECTURE.md``.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import re
import sys
from collections import defaultdict, deque
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Deque, Dict, List, Mapping, Optional, Sequence

from proagent_os.db import get_db, loads, new_id, utcnow
from proagent_os.harness.hitl import (
    TaskHitlService,
    public_approved_tools,
    public_execute_receipts,
    public_hitl_action_preview,
)
from proagent_os.harness.loop import LoopPhase, tool_trajectory
from proagent_os.professional.tools.base import Tool, ToolContext, ToolRegistry, ToolResult

logger = logging.getLogger("proagent.replay")

SCHEMA_VERSION = "1.0"
REDACTED = "[redacted]"

# Keys whose values are replaced wholesale. Matching is case-insensitive and
# treats ``-`` and ``_`` as the same separator so ``X-Api-Key`` and
# ``x_api_key`` both redact. ``arguments`` is intentionally absent: stub
# replay needs the recorded argument object.
SENSITIVE_KEYS = frozenset(
    {
        "authorization",
        "api_key",
        "apikey",
        "token",
        "access_token",
        "refresh_token",
        "secret",
        "password",
        "cookie",
        "set_cookie",
        "x_api_key",
        "x_admin_key",
        "private_key",
    }
)

_INLINE_SECRET_RE = re.compile(
    r"(?i)("
    r"Bearer\s+\S+"
    r"|sk-[A-Za-z0-9_\-]{8,}"
    r"|ghp_[A-Za-z0-9]{8,}"
    r")"
)

_CORE_AGENTS = frozenset({"planner", "researcher", "analyst", "aggregator"})


class ReplayError(Exception):
    """Base error for replay export or offline evaluation."""


class TaskNotFound(ReplayError, KeyError):
    """The task id is missing, or it belongs to another tenant."""


class StubMissError(ReplayError):
    """A replay invoked a tool that has no remaining recorded stub."""

    def __init__(self, tool_name: str, arguments: Any) -> None:
        self.tool_name = tool_name
        self.arguments = arguments
        super().__init__(
            f"stub miss: no recorded output for tool {tool_name!r} "
            f"with arguments {canonical_arguments(arguments)}"
        )


def _normalize_key(name: str) -> str:
    return str(name).strip().lower().replace("-", "_")


def _is_sensitive_key(name: str) -> bool:
    return _normalize_key(name) in SENSITIVE_KEYS


def redact_secrets(obj: Any) -> Any:
    """Copy JSON-ish data with secret keys and inline token patterns removed.

    Sensitive keys are matched case-insensitively. String values also lose
    ``Bearer <token>``, ``sk-...``, and ``ghp_...`` substrings so an exported
    bundle can be committed as a CI fixture.
    """
    if isinstance(obj, dict):
        redacted: Dict[str, Any] = {}
        for key, item in obj.items():
            name = str(key)
            if _is_sensitive_key(name):
                redacted[name] = REDACTED
            else:
                redacted[name] = redact_secrets(item)
        return redacted
    if isinstance(obj, list):
        return [redact_secrets(item) for item in obj]
    if isinstance(obj, tuple):
        return [redact_secrets(item) for item in obj]
    if isinstance(obj, str):
        stripped = obj.strip()
        if stripped[:1] in "{[":
            try:
                parsed = json.loads(obj)
            except json.JSONDecodeError:
                parsed = None
            if isinstance(parsed, (dict, list)):
                encoded = json.dumps(redact_secrets(parsed), ensure_ascii=False)
                return _INLINE_SECRET_RE.sub(REDACTED, encoded)
        return _INLINE_SECRET_RE.sub(REDACTED, obj)
    return obj


def canonical_arguments(arguments: Any) -> str:
    """Stable JSON for matching a live call to a recorded stub."""
    if arguments is None:
        payload: Any = {}
    elif isinstance(arguments, dict):
        payload = arguments
    else:
        payload = {"value": arguments}
    return json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str)


def _as_dict(value: Any) -> Dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _replay_usage_summary(
    tenant_id: str,
    task_id: str,
    budget_summary: Optional[Mapping[str, Any]],
) -> Dict[str, Any]:
    """Cache-aware usage totals for a replay bundle.

    Prefers the tenant usage ledger for this task when it has recorded
    rows, otherwise falls back to a budget snapshot. Missing values stay
    0 / 0.0.
    """
    from proagent_os.metering import cache_hit_rate

    prompt = completion = total = cached = write = 0
    cost = 0.0
    ledger_row = None
    try:
        ledger_row = get_db().fetchone(
            """
            SELECT COUNT(*) AS row_count,
                   COALESCE(SUM(prompt_tokens), 0) AS prompt_tokens,
                   COALESCE(SUM(completion_tokens), 0) AS completion_tokens,
                   COALESCE(SUM(total_tokens), 0) AS total_tokens,
                   COALESCE(SUM(cached_input_tokens), 0) AS cached_input_tokens,
                   COALESCE(SUM(cache_write_tokens), 0) AS cache_write_tokens,
                   COALESCE(SUM(cost_usd), 0.0) AS cost_usd
            FROM tenant_usage_ledger
            WHERE tenant_id=? AND task_id=?
            """,
            (tenant_id, task_id),
        )
    except Exception:
        ledger_row = None
    used_ledger = False
    if ledger_row is not None:
        try:
            used_ledger = int(ledger_row.get("row_count") or 0) > 0
        except (TypeError, ValueError):
            used_ledger = False
    if used_ledger:
        prompt = int(ledger_row.get("prompt_tokens") or 0)
        completion = int(ledger_row.get("completion_tokens") or 0)
        total = int(ledger_row.get("total_tokens") or 0)
        cached = int(ledger_row.get("cached_input_tokens") or 0)
        write = int(ledger_row.get("cache_write_tokens") or 0)
        try:
            cost = float(ledger_row.get("cost_usd") or 0.0)
        except (TypeError, ValueError):
            cost = 0.0
    elif isinstance(budget_summary, dict):
        prompt = int(budget_summary.get("prompt_tokens") or 0)
        completion = int(budget_summary.get("completion_tokens") or 0)
        total = int(budget_summary.get("used_tokens") or budget_summary.get("total_tokens") or 0)
        cached = int(budget_summary.get("cached_input_tokens") or 0)
        write = int(budget_summary.get("cache_write_tokens") or 0)
        try:
            cost = float(budget_summary.get("used_cost_usd") or budget_summary.get("cost_usd") or 0.0)
        except (TypeError, ValueError):
            cost = 0.0
    if total == 0:
        total = prompt + completion
    return {
        "prompt_tokens": max(0, prompt),
        "completion_tokens": max(0, completion),
        "total_tokens": max(0, total),
        "cached_input_tokens": max(0, cached),
        "cache_write_tokens": max(0, write),
        "cache_hit_rate": cache_hit_rate(cached, prompt),
        "cost_usd": max(0.0, cost),
    }


def _checkpoint_specialist_messages(checkpoint: Dict[str, Any]) -> Optional[List[Any]]:
    """Return stored specialist window, or ``None`` when the checkpoint has none."""
    raw = checkpoint.get("specialist_messages")
    if not isinstance(raw, list):
        return None
    return list(raw)


def _as_list(value: Any) -> List[Any]:
    return value if isinstance(value, list) else []


def _parse_jsonish(raw: Any) -> Any:
    if isinstance(raw, (dict, list)):
        return raw
    if not isinstance(raw, str):
        return raw
    text = raw.strip()
    if not text:
        return raw
    if text.endswith("..."):
        text = text[:-3]
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return raw


def _arguments_from_trace(row: Mapping[str, Any], pending: Mapping[str, Any], checkpoint: Mapping[str, Any]) -> Dict[str, Any]:
    """Best-effort argument object from trace, pending snapshot, or checkpoint."""
    name = str(row.get("name") or "")
    parsed = _parse_jsonish(row.get("args_summary"))
    if isinstance(parsed, dict) and not str(row.get("args_summary") or "").endswith("..."):
        return parsed
    pending_tool = str(pending.get("tool") or "")
    pending_args = pending.get("arguments")
    if name and name == pending_tool and isinstance(pending_args, dict):
        return dict(pending_args)
    ckpt_tool = str(checkpoint.get("tool_name") or "")
    ckpt_args = checkpoint.get("gated_arguments")
    if name and name == ckpt_tool and isinstance(ckpt_args, dict):
        return dict(ckpt_args)
    if isinstance(parsed, dict):
        return parsed
    summary = row.get("args_summary")
    if isinstance(summary, str) and summary:
        return {"_summary": summary}
    return {}


def _output_from_trace(row: Mapping[str, Any]) -> Any:
    preview = row.get("output_preview")
    parsed = _parse_jsonish(preview)
    if isinstance(parsed, dict) and "output" in parsed:
        return parsed.get("output")
    if preview is None:
        return None
    return parsed


def _infer_vertical(plan: Any, trace: Sequence[Mapping[str, Any]]) -> str:
    agents: List[str] = []
    if isinstance(plan, dict):
        for step in _as_list(plan.get("steps")):
            if isinstance(step, dict) and step.get("agent"):
                agents.append(str(step["agent"]))
    for row in trace:
        agent = row.get("agent")
        if agent:
            agents.append(str(agent))
    for agent in agents:
        if agent not in _CORE_AGENTS:
            return agent
    return ""


def _decode_task_row(row: Mapping[str, Any]) -> Dict[str, Any]:
    decoded = dict(row)
    decoded["plan"] = loads(decoded.pop("plan_json", "[]"), [])
    decoded["trace"] = loads(decoded.pop("trace_json", "[]"), [])
    decoded["pending_action"] = loads(decoded.pop("pending_action_json", "{}"), {})
    decoded["hitl_checkpoint"] = loads(decoded.pop("hitl_checkpoint_json", "{}"), {})
    schema_raw = decoded.pop("output_schema_json", "") or ""
    decoded["output_schema"] = loads(schema_raw, None) if schema_raw else None
    structured_raw = decoded.pop("structured_output_json", "") or ""
    decoded["structured_output"] = loads(structured_raw, None) if structured_raw else None
    valid_raw = decoded.get("structured_output_valid")
    if valid_raw is None or valid_raw == "":
        decoded["structured_output_valid"] = None
    else:
        decoded["structured_output_valid"] = bool(int(valid_raw))
    return decoded


def _load_task(task_id: str, tenant_id: Optional[str]) -> Dict[str, Any]:
    row = get_db().fetchone("SELECT * FROM tasks WHERE id=?", (task_id,))
    if not row:
        raise TaskNotFound("task not found")
    if tenant_id is not None and row["tenant_id"] != tenant_id:
        raise TaskNotFound("task not found")
    return _decode_task_row(row)


def _timeline_kind(row: Mapping[str, Any]) -> str:
    phase = str(row.get("phase") or "event")
    if phase == LoopPhase.TOOL.value:
        return "tool_call"
    if phase == LoopPhase.HITL.value:
        action = str(row.get("action") or "")
        if action == "pause":
            return "hitl_pause"
        if action in {"resume", "continue", "recover"}:
            return "hitl_resume"
        if action == "reject":
            return "hitl_reject"
        return "hitl"
    if phase == LoopPhase.COMPACTION.value:
        return "compaction"
    if phase == LoopPhase.BUDGET.value:
        return "budget"
    if phase in {
        LoopPhase.PLAN.value,
        LoopPhase.SPECIALIST.value,
        LoopPhase.AGGREGATE.value,
        LoopPhase.REPLAN.value,
    }:
        return phase
    return phase or "event"


def _normalize_timeline_event(index: int, row: Mapping[str, Any]) -> Dict[str, Any]:
    kind = _timeline_kind(row)
    event: Dict[str, Any] = {
        "index": index,
        "kind": kind,
        "phase": row.get("phase"),
    }
    for key in (
        "agent",
        "name",
        "id",
        "round",
        "ok",
        "error",
        "action",
        "decision",
        "reason",
        "note",
        "tool",
        "tool_call_id",
        "hitl_pause",
        "hitl_executed",
        "hitl_receipt",
        "hitl_receipt_id",
        "approval_bypassed",
        "approval_scope",
        "args_summary",
        "output_preview",
        "kind",
        "status",
        "boundary",
        "judge",
        "follow_up_hint",
        "budget",
        "reused",
        "step_id",
        "replan_round",
        "step_index",
        "dag_order_fallback",
        "wave_index",
        "parallel_wave_size",
        "guardrail_action",
        "guardrail_rule",
        "guardrail_reason",
        "tool_name",
    ):
        if key in row and key != "kind":
            value = row.get(key)
            if key in {"args_summary", "output_preview"}:
                parsed = _parse_jsonish(value)
                truncated = isinstance(value, str) and value.endswith("...")
                event[key] = value if truncated or not isinstance(parsed, (dict, list)) else parsed
            else:
                event[key] = value
    if kind == "compaction" and row.get("kind"):
        event["compaction_kind"] = row.get("kind")
    return event


def _receipt_observation(row: Mapping[str, Any]) -> Dict[str, Any]:
    parsed = loads(str(row.get("observation_json") or ""), {})
    return parsed if isinstance(parsed, dict) else {}


def _build_tool_stubs(
    trace: Sequence[Mapping[str, Any]],
    pending: Mapping[str, Any],
    checkpoint: Mapping[str, Any],
    receipts: Sequence[Mapping[str, Any]],
) -> List[Dict[str, Any]]:
    receipts_by_call: Dict[str, Mapping[str, Any]] = {}
    receipts_by_tool: Dict[str, List[Mapping[str, Any]]] = defaultdict(list)
    for receipt in receipts:
        call_id = str(receipt.get("tool_call_id") or "")
        if call_id:
            receipts_by_call[call_id] = receipt
        receipts_by_tool[str(receipt.get("tool_name") or "")].append(receipt)

    stubs: List[Dict[str, Any]] = []
    used_receipt_ids = set()
    for row in trace:
        if row.get("phase") != LoopPhase.TOOL.value:
            continue
        # A gated pause records a tool row but does not invoke the handler.
        if row.get("hitl_pause"):
            continue
        # Pre-tool DENY records a tool row and never invokes the handler.
        if row.get("guardrail_action") == "deny" and row.get("error") == "blocked_by_guardrail":
            continue
        name = str(row.get("name") or "")
        if not name:
            continue
        arguments = _arguments_from_trace(row, pending, checkpoint)
        output = _output_from_trace(row)
        ok = bool(row.get("ok")) if row.get("ok") is not None else row.get("error") in (None, "")
        error = row.get("error")
        call_id = str(row.get("id") or "")
        receipt = receipts_by_call.get(call_id)
        if receipt is None and row.get("hitl_executed"):
            queue = receipts_by_tool.get(name) or []
            receipt = next((item for item in queue if item.get("id") not in used_receipt_ids), None)
        if receipt is not None:
            used_receipt_ids.add(receipt.get("id"))
            observation = _receipt_observation(receipt)
            if "output" in observation:
                output = observation.get("output")
            if observation.get("ok") is not None:
                ok = bool(observation.get("ok"))
            if observation.get("error"):
                error = observation.get("error")
            pending_args = pending.get("arguments")
            if isinstance(pending_args, dict) and str(pending.get("tool") or "") == name:
                arguments = dict(pending_args)
        stubs.append(
            {
                "tool_name": name,
                "arguments": arguments,
                "output": output,
                "ok": ok,
                "error": error,
            }
        )

    # Receipts that never appeared as a tool row still belong in the stub list
    # so an execute-on-approve side effect can be replayed.
    for receipt in receipts:
        if receipt.get("id") in used_receipt_ids:
            continue
        if str(receipt.get("status") or "") == "started":
            continue
        observation = _receipt_observation(receipt)
        name = str(receipt.get("tool_name") or "")
        arguments: Dict[str, Any] = {}
        if str(pending.get("tool") or "") == name and isinstance(pending.get("arguments"), dict):
            arguments = dict(pending["arguments"])
        elif str(checkpoint.get("tool_name") or "") == name and isinstance(
            checkpoint.get("gated_arguments"), dict
        ):
            arguments = dict(checkpoint["gated_arguments"])
        stubs.append(
            {
                "tool_name": name,
                "arguments": arguments,
                "output": observation.get("output"),
                "ok": bool(observation.get("ok")) if observation else receipt.get("status") == "succeeded",
                "error": observation.get("error") or receipt.get("error") or None,
            }
        )
    return stubs


def build_replay_bundle(
    task_id: str,
    *,
    tenant_id: str | None = None,
    redact: bool = True,
) -> dict:
    """Build a self-contained, versioned replay bundle from persisted task state.

    ``tenant_id``, when set, must own the task. A mismatch raises
    :class:`TaskNotFound` (same isolation as ``GET /api/v1/tasks/{id}``).
    ``redact=True`` (the default) strips secrets so the bundle can be stored
    as a golden fixture.
    """
    task = _load_task(task_id, tenant_id)
    owner = str(task["tenant_id"])
    trace = [row for row in _as_list(task.get("trace")) if isinstance(row, dict)]
    pending = _as_dict(task.get("pending_action"))
    checkpoint = _as_dict(task.get("hitl_checkpoint"))
    receipts = TaskHitlService().list_execute_receipts(owner, task_id)

    timeline: List[Dict[str, Any]] = []
    for index, row in enumerate(trace):
        timeline.append(_normalize_timeline_event(index, row))
    next_index = len(timeline)
    public_receipts = public_execute_receipts(list(receipts))
    for offset, receipt in enumerate(public_receipts):
        timeline.append(
            {
                "index": next_index + offset,
                "kind": "execute_receipt",
                "phase": "hitl",
                "tool": receipt.get("tool_name"),
                "tool_call_id": receipt.get("tool_call_id"),
                "status": receipt.get("status"),
                "receipt_id": receipt.get("id"),
                "fingerprint_prefix": receipt.get("fingerprint_prefix"),
                "args_hash": receipt.get("args_hash"),
                "ok": receipt.get("status") == "succeeded",
                "error": receipt.get("error") or None,
                "observation": receipt.get("observation"),
            }
        )

    tool_stubs = _build_tool_stubs(trace, pending, checkpoint, receipts)
    tool_names: List[str] = []
    seen = set()
    for stub in tool_stubs:
        name = str(stub.get("tool_name") or "")
        if name and name not in seen:
            seen.add(name)
            tool_names.append(name)

    from proagent_os.harness.audit import list_task_audit_events

    try:
        audit_events = list_task_audit_events(
            owner, task_id, is_admin=False, limit=500
        )
    except TaskNotFound:
        audit_events = []

    hitl_paused = any(item.get("kind") == "hitl_pause" for item in timeline) or str(
        task.get("status") or ""
    ) == "awaiting_human"
    had_compaction = any(item.get("kind") == "compaction" for item in timeline)
    budget_summary = None
    for row in reversed(trace):
        if row.get("phase") == LoopPhase.BUDGET.value and isinstance(row.get("budget"), dict):
            budget_summary = row.get("budget")
            break
    usage_summary = _replay_usage_summary(owner, task_id, budget_summary)
    result_text = task.get("result") or ""
    plan = task.get("plan")
    bundle: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "exported_at": utcnow(),
        "task": {
            "id": task.get("id"),
            "tenant_id": owner,
            "goal": task.get("input") or "",
            "status": task.get("status") or "",
            "vertical": _infer_vertical(plan, trace),
            "created_at": task.get("created_at") or "",
            "updated_at": task.get("updated_at") or "",
            "result": result_text,
            "output": result_text,
            "plan": plan,
            "hitl_decision": task.get("hitl_decision") or "",
            "pause_reason": task.get("pause_reason") or "",
            "hitl_approved_tools": public_approved_tools(checkpoint),
            "hitl_action_preview": public_hitl_action_preview(
                pending, status=str(task.get("status") or "")
            ),
            "output_schema_present": bool(task.get("output_schema")),
            "structured_output_valid": task.get("structured_output_valid"),
            "structured_output": task.get("structured_output"),
            "structured_output_error": task.get("structured_output_error") or None,
        },
        "timeline": timeline,
        "audit_events": audit_events,
        "tool_stubs": tool_stubs,
        "hitl": {
            "decision": task.get("hitl_decision") or "",
            "decided_at": task.get("hitl_decided_at") or "",
            "pause_reason": task.get("pause_reason") or "",
            "pending_action": pending,
            "checkpoint": checkpoint,
            "execute_receipts": public_receipts,
            "approved_tools": public_approved_tools(checkpoint),
            "action_preview": public_hitl_action_preview(
                pending, status=str(task.get("status") or "")
            ),
            "specialist_messages": _checkpoint_specialist_messages(checkpoint),
        },
        "summary": {
            "event_count": len(timeline),
            "tool_call_count": len(tool_stubs),
            "tool_names": tool_names,
            "hitl_paused": hitl_paused,
            "had_compaction": had_compaction,
            "hitl_approved_tools": public_approved_tools(checkpoint),
            "budget": budget_summary,
            "usage": usage_summary,
            "cached_input_tokens": usage_summary.get("cached_input_tokens", 0),
            "cache_write_tokens": usage_summary.get("cache_write_tokens", 0),
            "cache_hit_rate": usage_summary.get("cache_hit_rate", 0.0),
        },
    }
    if redact:
        return redact_secrets(bundle)
    return bundle


@dataclass
class ReplayAssertion:
    """Optional checks applied after an offline replay."""

    expected_status: Optional[str] = None
    required_tools: Optional[List[str]] = None
    forbidden_tools: Optional[List[str]] = None
    output_contains: Optional[List[str]] = None
    max_tool_calls: Optional[int] = None
    match_tool_sequence: bool = False


class _StubbedTool(Tool):
    """Tool wrapper that returns a recorded stub and never calls the inner handler."""

    def __init__(self, inner: Tool, owner: "StubToolRegistry") -> None:
        self.name = inner.name
        self.description = inner.description
        self.parameters = deepcopy(inner.parameters) if isinstance(inner.parameters, dict) else {
            "type": "object",
            "properties": {},
            "additionalProperties": True,
        }
        self.requires_human_approval = bool(getattr(inner, "requires_human_approval", False))
        self.timeout_s = getattr(inner, "timeout_s", None)
        self.rate_limit = getattr(inner, "rate_limit", None)
        self._owner = owner
        if hasattr(inner, "requires_human_approval_base"):
            self.requires_human_approval_base = bool(inner.requires_human_approval_base)  # type: ignore[attr-defined]

    async def run(self, arguments: Dict[str, Any], ctx: ToolContext) -> ToolResult:
        del ctx
        return self._owner.consume(self.name, arguments if isinstance(arguments, dict) else {})


class _RecordedOnlyTool(Tool):
    """Stand-in when a stub names a tool that is not on the base registry."""

    def __init__(self, name: str, owner: "StubToolRegistry") -> None:
        self.name = name
        self.description = f"Recorded stub for {name}"
        self.parameters = {
            "type": "object",
            "properties": {},
            "additionalProperties": True,
        }
        self._owner = owner

    async def run(self, arguments: Dict[str, Any], ctx: ToolContext) -> ToolResult:
        del ctx
        return self._owner.consume(self.name, arguments if isinstance(arguments, dict) else {})


class StubToolRegistry(ToolRegistry):
    """``ToolRegistry`` clone whose handlers return recorded stub outputs.

    Matching prefers ``(tool_name, canonical_arguments)``, then a FIFO queue
    per tool name. Real ``Tool.run`` methods are never invoked. When
    ``strict=True``, an unmatched call returns a stub-miss failure and is
    recorded on :attr:`stub_misses`.
    """

    def __init__(
        self,
        base_registry: ToolRegistry,
        tool_stubs: Sequence[Mapping[str, Any]] | None = None,
        *,
        strict: bool = True,
        match: str = "canonical_then_fifo",
    ) -> None:
        super().__init__(
            strict_schema=base_registry.strict_schema,
            default_timeout_s=base_registry.default_timeout_s,
            timeout_overrides=base_registry.timeout_overrides,
            rate_limit_policy=base_registry.rate_limit_policy,
            llm_strict_tools=base_registry.llm_strict_tools,
            tool_validate_args=base_registry.tool_validate_args,
        )
        self.strict = bool(strict)
        self.match = match or "canonical_then_fifo"
        self.stub_misses: List[Dict[str, Any]] = []
        self.consumed: List[Dict[str, Any]] = []
        self._exact: Dict[tuple[str, str], Deque[Dict[str, Any]]] = defaultdict(deque)
        self._fifo: Dict[str, Deque[Dict[str, Any]]] = defaultdict(deque)
        self._load_stubs(tool_stubs or [])
        for schema in base_registry.list():
            inner = base_registry.get(str(schema.get("name") or ""))
            if inner is None:
                continue
            self.register(_StubbedTool(inner, self))
        for stub in tool_stubs or []:
            name = str(stub.get("tool_name") or "")
            if name and self.get(name) is None:
                self.register(_RecordedOnlyTool(name, self))

    def _load_stubs(self, tool_stubs: Sequence[Mapping[str, Any]]) -> None:
        for raw in tool_stubs:
            stub = {
                "tool_name": str(raw.get("tool_name") or ""),
                "arguments": raw.get("arguments") if isinstance(raw.get("arguments"), dict) else {},
                "output": raw.get("output"),
                "ok": bool(raw.get("ok")) if raw.get("ok") is not None else raw.get("error") in (None, ""),
                "error": raw.get("error"),
            }
            name = stub["tool_name"]
            if not name:
                continue
            key = (name, canonical_arguments(stub["arguments"]))
            self._exact[key].append(stub)
            self._fifo[name].append(stub)

    def consume(self, tool_name: str, arguments: Mapping[str, Any] | None) -> ToolResult:
        args = dict(arguments or {})
        stub = self._take_stub(tool_name, args)
        if stub is None:
            miss = {
                "tool_name": tool_name,
                "arguments": args,
                "error": str(StubMissError(tool_name, args)),
            }
            self.stub_misses.append(miss)
            logger.info("replay_stub_miss tool=%s strict=%s", tool_name, self.strict)
            if self.strict:
                return ToolResult(
                    ok=False,
                    output={"error": "stub_miss", "tool": tool_name, "arguments": args},
                    error=miss["error"],
                )
            return ToolResult(
                ok=True,
                output={"stub_miss": True, "tool": tool_name, "arguments": args},
                error=None,
            )
        self.consumed.append(stub)
        return ToolResult(ok=bool(stub.get("ok")), output=stub.get("output"), error=stub.get("error"))

    def _take_stub(self, tool_name: str, arguments: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
        mode = self.match
        if mode in {"canonical_then_fifo", "canonical"}:
            key = (tool_name, canonical_arguments(arguments))
            queue = self._exact.get(key)
            if queue:
                stub = queue.popleft()
                self._drop_fifo(tool_name, stub)
                return stub
            if mode == "canonical":
                return None
        fifo = self._fifo.get(tool_name)
        if fifo:
            stub = fifo.popleft()
            self._drop_exact(tool_name, stub)
            return stub
        return None

    def _drop_fifo(self, tool_name: str, stub: Mapping[str, Any]) -> None:
        fifo = self._fifo.get(tool_name)
        if not fifo:
            return
        remaining: Deque[Dict[str, Any]] = deque()
        dropped = False
        while fifo:
            item = fifo.popleft()
            if not dropped and item is stub:
                dropped = True
                continue
            remaining.append(item)
        self._fifo[tool_name] = remaining

    def _drop_exact(self, tool_name: str, stub: Mapping[str, Any]) -> None:
        key = (tool_name, canonical_arguments(stub.get("arguments")))
        queue = self._exact.get(key)
        if not queue:
            return
        remaining: Deque[Dict[str, Any]] = deque()
        dropped = False
        while queue:
            item = queue.popleft()
            if not dropped and item is stub:
                dropped = True
                continue
            remaining.append(item)
        self._exact[key] = remaining


def build_stub_registry(
    base_registry: ToolRegistry,
    tool_stubs: Sequence[Mapping[str, Any]] | None,
    *,
    strict: bool = True,
    match: str = "canonical_then_fifo",
) -> StubToolRegistry:
    """Wrap ``base_registry`` so invoke returns recorded stub outputs."""
    return StubToolRegistry(base_registry, tool_stubs, strict=strict, match=match)


def _recorded_tools(bundle: Mapping[str, Any]) -> List[str]:
    names: List[str] = []
    for stub in _as_list(bundle.get("tool_stubs")):
        if isinstance(stub, dict) and stub.get("tool_name"):
            names.append(str(stub["tool_name"]))
    if names:
        return names
    timeline = _as_list(bundle.get("timeline"))
    for row in timeline:
        if isinstance(row, dict) and row.get("kind") == "tool_call" and row.get("name"):
            if row.get("hitl_pause"):
                continue
            names.append(str(row["name"]))
    return names


def _actual_tools(actual_result: Mapping[str, Any]) -> List[str]:
    trace = actual_result.get("trace")
    if isinstance(trace, list):
        names = tool_trajectory(trace)
        # Drop gated pause rows: those tools did not run.
        filtered: List[str] = []
        tool_rows = [row for row in trace if isinstance(row, dict) and row.get("phase") == "tool"]
        if tool_rows:
            for row in tool_rows:
                if row.get("hitl_pause"):
                    continue
                name = row.get("name")
                if name:
                    filtered.append(str(name))
            return filtered
        return names
    tools = actual_result.get("tools") or actual_result.get("actual_tools")
    if isinstance(tools, list):
        return [str(name) for name in tools]
    return []


def _actual_output_text(actual_result: Mapping[str, Any]) -> str:
    for key in ("result", "output", "actual_output"):
        value = actual_result.get(key)
        if isinstance(value, str) and value:
            return value
    return json.dumps(actual_result, ensure_ascii=False, default=str)


def _sequence_diff(recorded: Sequence[str], actual: Sequence[str]) -> List[Dict[str, Any]]:
    diffs: List[Dict[str, Any]] = []
    limit = max(len(recorded), len(actual))
    for index in range(limit):
        left = recorded[index] if index < len(recorded) else None
        right = actual[index] if index < len(actual) else None
        if left != right:
            diffs.append({"index": index, "recorded": left, "actual": right})
    return diffs


def _check(name: str, passed: bool, detail: str) -> Dict[str, Any]:
    return {"name": name, "passed": bool(passed), "detail": detail}


def evaluate_replay(
    bundle: dict,
    actual_result: dict,
    *,
    expected_status: str | None = None,
    required_tools: list[str] | None = None,
    forbidden_tools: list[str] | None = None,
    output_contains: list[str] | None = None,
    max_tool_calls: int | None = None,
    match_tool_sequence: bool = False,
    assertion: ReplayAssertion | None = None,
) -> dict:
    """Compare an offline replay against the recorded bundle and optional checks.

    The report is JSON-serializable::

        {passed, checks, recorded_tools, actual_tools, tool_sequence_diff,
         actual_status, stub_misses}
    """
    if assertion is not None:
        expected_status = assertion.expected_status if expected_status is None else expected_status
        required_tools = assertion.required_tools if required_tools is None else required_tools
        forbidden_tools = assertion.forbidden_tools if forbidden_tools is None else forbidden_tools
        output_contains = assertion.output_contains if output_contains is None else output_contains
        max_tool_calls = assertion.max_tool_calls if max_tool_calls is None else max_tool_calls
        match_tool_sequence = bool(assertion.match_tool_sequence or match_tool_sequence)

    recorded = _recorded_tools(bundle)
    actual = _actual_tools(actual_result)
    actual_status = str(actual_result.get("status") or actual_result.get("actual_status") or "")
    stub_misses = list(actual_result.get("stub_misses") or [])
    output_text = _actual_output_text(actual_result)
    checks: List[Dict[str, Any]] = []

    if stub_misses:
        checks.append(
            _check(
                "stub_misses",
                False,
                f"{len(stub_misses)} unstubbed tool call(s): "
                + ", ".join(str(item.get("tool_name") or "?") for item in stub_misses),
            )
        )
    else:
        checks.append(_check("stub_misses", True, "no stub misses"))

    if expected_status is not None:
        checks.append(
            _check(
                "expected_status",
                actual_status == expected_status,
                f"expected status {expected_status!r}, got {actual_status!r}",
            )
        )

    if required_tools:
        missing = [name for name in required_tools if name not in actual]
        checks.append(
            _check(
                "required_tools",
                not missing,
                "all required tools ran" if not missing else f"missing required tools: {missing}",
            )
        )

    if forbidden_tools:
        present = [name for name in forbidden_tools if name in actual]
        checks.append(
            _check(
                "forbidden_tools",
                not present,
                "no forbidden tools ran" if not present else f"forbidden tools ran: {present}",
            )
        )

    if output_contains:
        missing_text = [snippet for snippet in output_contains if snippet not in output_text]
        checks.append(
            _check(
                "output_contains",
                not missing_text,
                "output contains required snippets"
                if not missing_text
                else f"output missing snippets: {missing_text}",
            )
        )

    if max_tool_calls is not None:
        checks.append(
            _check(
                "max_tool_calls",
                len(actual) <= int(max_tool_calls),
                f"actual tool calls {len(actual)} (max {max_tool_calls})",
            )
        )

    sequence_diff = _sequence_diff(recorded, actual)
    if match_tool_sequence:
        checks.append(
            _check(
                "match_tool_sequence",
                not sequence_diff,
                "tool sequence matches the recorded bundle"
                if not sequence_diff
                else f"tool sequence differs: {sequence_diff}",
            )
        )

    passed = all(item["passed"] for item in checks) if checks else True
    return {
        "passed": passed,
        "checks": checks,
        "recorded_tools": recorded,
        "actual_tools": actual,
        "tool_sequence_diff": sequence_diff,
        "actual_status": actual_status,
        "stub_misses": stub_misses,
    }


def _ensure_tenant(tenant_id: str) -> str:
    db = get_db()
    row = db.fetchone("SELECT id FROM tenants WHERE id=?", (tenant_id,))
    if row:
        return tenant_id
    db.insert(
        "tenants",
        {
            "id": tenant_id,
            "name": "replay",
            "api_key": f"pk_replay_{new_id()}",
            "goals": "",
            "constraints": "",
            "tone": "professional",
            "created_at": utcnow(),
            "key_status": "active",
        },
    )
    return tenant_id


def _default_registry() -> ToolRegistry:
    from proagent_os.professional.tools.builtins import build_tool_registry

    return build_tool_registry()


def _default_agents():
    from pathlib import Path as _Path

    from proagent_os.config import get_settings
    from proagent_os.harness.registry import AgentRegistry

    settings = get_settings()
    agents = AgentRegistry(_Path(settings.agents_config))
    agents.merge_tree(_Path("verticals"))
    return agents


def _default_skills():
    from proagent_os.config import get_settings
    from proagent_os.professional.skills.loader import SkillLoader

    return SkillLoader(get_settings().skills_dir_list)


async def replay_task_bundle(
    bundle: dict,
    *,
    llm=None,
    registry=None,
    strict_stubs: bool = True,
    **eval_kwargs: Any,
) -> dict:
    """Re-run a bundle's goal offline with stubbed tools and return an eval report.

    Uses ``MockLLM`` when ``llm`` is omitted. Tool handlers on ``registry``
    (or a fresh builtin registry) are replaced with recorded stubs, so the
    replay does not open the network or run real side effects.
    """
    from proagent_os.harness.orchestrator import Orchestrator
    from proagent_os.llm.mock import MockLLMProvider

    task = _as_dict(bundle.get("task"))
    goal = str(task.get("goal") or task.get("input") or "")
    tenant_id = str(task.get("tenant_id") or "ten_replay")
    _ensure_tenant(tenant_id)

    base = registry if registry is not None else _default_registry()
    stubs = [item for item in _as_list(bundle.get("tool_stubs")) if isinstance(item, dict)]
    stubbed = build_stub_registry(base, stubs, strict=strict_stubs)
    provider = llm if llm is not None else MockLLMProvider()
    orchestrator = Orchestrator(provider, _default_agents(), stubbed, _default_skills())
    actual = await orchestrator.run_task(tenant_id, goal)
    actual_payload = dict(actual)
    actual_payload["stub_misses"] = list(stubbed.stub_misses)
    actual_payload["output"] = actual.get("result") or ""

    recorded_status = str(task.get("status") or "")
    if "expected_status" not in eval_kwargs and recorded_status in {
        "completed",
        "cancelled",
        "awaiting_human",
    }:
        eval_kwargs = dict(eval_kwargs)
        eval_kwargs["expected_status"] = recorded_status

    report = evaluate_replay(bundle, actual_payload, **eval_kwargs)
    report["actual_result"] = {
        "task_id": actual.get("task_id"),
        "status": actual.get("status"),
        "result": actual.get("result"),
        "plan": actual.get("plan"),
        "trace": actual.get("trace"),
    }
    report["actual_output"] = actual.get("result") or ""
    report["strict_stubs"] = bool(strict_stubs)
    return report


def _cli(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m proagent_os.harness.replay",
        description="Replay a saved ProAgent OS task bundle offline with tool stubs.",
    )
    parser.add_argument("bundle", help="Path to a replay bundle JSON file")
    parser.add_argument(
        "--no-strict",
        action="store_true",
        help="Allow stub misses to continue with a placeholder observation",
    )
    parser.add_argument(
        "--match-tool-sequence",
        action="store_true",
        default=True,
        help="Require the replay tool sequence to match the bundle (default)",
    )
    parser.add_argument(
        "--no-match-tool-sequence",
        action="store_false",
        dest="match_tool_sequence",
        help="Do not require an exact tool sequence match",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)
    path = Path(args.bundle)
    if not path.is_file():
        print(f"bundle not found: {path}", file=sys.stderr)
        return 1
    try:
        bundle = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        print(f"failed to read bundle: {exc}", file=sys.stderr)
        return 1
    if not isinstance(bundle, dict):
        print("bundle must be a JSON object", file=sys.stderr)
        return 1

    report = asyncio.run(
        replay_task_bundle(
            bundle,
            strict_stubs=not args.no_strict,
            match_tool_sequence=bool(args.match_tool_sequence),
        )
    )
    print(json.dumps(report, ensure_ascii=False, indent=2, default=str))
    return 0 if report.get("passed") else 1


if __name__ == "__main__":
    raise SystemExit(_cli())
