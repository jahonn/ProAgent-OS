from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from contextvars import ContextVar
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

from proagent_os.config import get_settings
from proagent_os.db import dumps, get_db, new_id, utcnow
from proagent_os.observability import execute_tool_span, invoke_agent_span
from proagent_os.observability.otel import current_span, maybe_capture_content
from proagent_os.harness.audit import (
    EVENT_TASK_APPROVAL_BYPASSED,
    EVENT_TASK_CANCELED,
    EVENT_TASK_PAUSED,
    record_audit_event,
)
from proagent_os.harness.dlp import (
    DlpBlockedError,
    bind_dlp_session,
    current_dlp_session,
    scrub_llm_messages,
    scrub_tool_output,
    start_run_session,
    unbind_dlp_session,
)
from proagent_os.harness.cancellation import (
    STATUS_CANCELED,
    TaskCanceledError,
    bind_cancel_scope,
    is_cancel_requested,
    mark_task_canceled,
    raise_if_canceled,
    raise_if_current_canceled,
    register_active_task,
    request_task_cancellation,
    unbind_cancel_scope,
    unregister_active_task,
)
from proagent_os.harness.hitl import (
    APPROVAL_SCOPE_SESSION,
    CHECKPOINT_VERSION,
    RECEIPT_FAILED,
    RECEIPT_STARTED,
    RECEIPT_SUCCEEDED,
    REQUEST_RUN_APPROVAL_TOOL,
    HitlExecuteBlocked,
    HitlLease,
    HitlLeaseLost,
    RunPaused,
    TaskHitlService,
    approved_tools_from_checkpoint,
    build_action_preview,
    build_gated_pending_action,
    checkpoint_is_resumable,
    checkpoint_with_approved_tools,
    grant_run_approval,
    hold_hitl_lease_async,
    leftover_checkpoint_after_run,
    normalize_approval_scope,
    parse_gated_tool_call,
    public_hitl_action_preview,
    require_hitl_lease,
    run_grant_covers,
    deserialize_specialist_messages,
    serialize_specialist_messages,
    specialist_messages_from_checkpoint,
)
from proagent_os.harness.session_grants import (
    grant_session_tool,
    has_active_session_grant,
    normalize_session_id,
    session_grants_enabled,
    task_session_id,
)
from proagent_os.harness.context_compaction import (
    compact_llm_messages,
    log_compaction_stats,
)
from proagent_os.harness.context_policy import (
    policy_from_resolved_config,
    resolve_context_compaction_config,
)
from proagent_os.harness.budget import (
    bind_run_budget,
    budget_from_settings,
    current_run_budget,
    record_run_usage,
    unbind_run_budget,
)
from proagent_os.harness.quotas import record_run_usage_safe
from proagent_os.harness.dag import (
    apply_plan_order,
    group_plan_waves,
    normalize_plan,
    select_reusable_steps,
    step_id_of,
)
from proagent_os.harness.events import (
    EVENT_BUDGET_EXCEEDED,
    EVENT_GUARDRAIL_TRIGGERED,
    EVENT_HITL_PAUSED,
    EVENT_PLAN_CREATED,
    EVENT_STEP_COMPLETED,
    EVENT_STEP_STARTED,
    EVENT_TASK_CANCELED,
    EVENT_TASK_COMPLETED,
    EVENT_TASK_FAILED,
    EVENT_TASK_STARTED,
    EVENT_TOOL_CALLED,
    bind_event_sink,
    current_event_sink,
    emit_task_event,
    emit_task_event_sync,
    sanitize_error_message,
    streaming_enabled,
    unbind_event_sink,
)
from proagent_os.harness.guardrails import (
    ALLOW_DECISION,
    GuardrailAction,
    GuardrailEngine,
    blocked_observation,
    guardrail_requires_approval,
    make_tool_guardrail_context,
)
from proagent_os.harness.loop import LoopPhase, event
from proagent_os.harness.memory import recall_memories_for_prompt
from proagent_os.harness.memory import ConversationMemory
from proagent_os.harness.structured_output import (
    clamp_repair_retries,
    openai_response_format,
    parse_and_validate,
    public_structured_output,
    repair_instruction,
    sanitize_structured_error,
    structured_instruction,
)
from proagent_os.harness.registry import AgentRegistry
from proagent_os.harness.prompts import (
    apply_harness_prompt,
    prompt_resolution_metadata,
    remembered_prompt_resolution,
    restore_prompt_resolution,
)
from proagent_os.harness.replan import decide_replan, observations_summary
from proagent_os.llm.base import LLMMessage, LLMProvider, LLMResponse, ToolCall
from proagent_os.metering import bind_tenant, current_tenant_id, unbind_tenant
from proagent_os.professional.brand.store import BrandStore
from proagent_os.professional.skills.loader import SkillLoader
from proagent_os.professional.tools.approval import tool_requires_approval_for_tenant
from proagent_os.professional.tools.base import ToolContext, ToolRegistry
from proagent_os.professional.tools.http_tools import tenant_http_tool_names
from proagent_os.professional.tools.tenant_mcp import (
    bind_tenant_mcp_tools,
    current_run_registry,
    tenant_mcp_tool_names,
)

logger = logging.getLogger("proagent.orchestrator")
_webhook_task_id: ContextVar[str] = ContextVar("proagent_webhook_task_id", default="")


def _dispatch_webhook_task_canceled(
    tenant_id: str,
    task_id: str,
    *,
    reason: str = "",
    canceled_at: str = "",
) -> None:
    try:
        from proagent_os.harness.webhooks import (
            EVENT_TASK_CANCELED as WEBHOOK_TASK_CANCELED,
            dispatch_task_lifecycle,
        )

        dispatch_task_lifecycle(
            tenant_id,
            WEBHOOK_TASK_CANCELED,
            task_id=task_id,
            extra={
                "status": STATUS_CANCELED,
                "reason": reason or "",
                "canceled_at": canceled_at or "",
            },
        )
    except Exception:
        logger.exception(
            "webhook task.canceled dispatch failed tenant_id=%s task_id=%s",
            tenant_id,
            task_id,
        )


def _dispatch_webhook_task_failed(tenant_id: str, task_id: str, exc: BaseException) -> None:
    try:
        from proagent_os.harness.webhooks import (
            EVENT_TASK_FAILED,
            dispatch_task_lifecycle,
        )

        dispatch_task_lifecycle(
            tenant_id,
            EVENT_TASK_FAILED,
            task_id=task_id,
            extra={
                "status": "failed",
                "error": sanitize_error_message(exc),
            },
        )
    except Exception:
        logger.exception(
            "webhook task.failed dispatch failed tenant_id=%s task_id=%s",
            tenant_id,
            task_id,
        )

# Tools the specialist loop may call even when the agent YAML omits them.
_ALWAYS_ALLOWED_TOOLS = frozenset(
    {
        "kb_search",
        "emit_recommendation",
        "clock",
        "request_run_approval",
        "memory_search",
        "memory_save",
    }
)
_MEMORY_TOOLS = ("memory_search", "memory_save")
_SUBAGENT_TOOL = "delegate_subagent"


def _extract_json(text: Optional[str]) -> Any:
    if not text:
        return None
    text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", text, re.S)
        if m:
            try:
                return json.loads(m.group(0))
            except json.JSONDecodeError:
                return None
    return None


def _json_obj_equal(left: Dict[str, Any], right: Dict[str, Any]) -> bool:
    """Stable compare for argument snapshots (key order does not matter)."""
    return json.dumps(left, sort_keys=True, ensure_ascii=False, default=str) == json.dumps(
        right, sort_keys=True, ensure_ascii=False, default=str
    )


def _conversation_has_task_user_message(
    memory: Any, conversation_id: str, task_id: str
) -> bool:
    """True when this task already stored its user turn.

    Recovery re-enters a precreated task after a crash. Matching is by
    ``meta.task_id``, not historical text, so a later task that repeats an
    earlier request still inserts its own user message. A missing
    conversation or a read error returns False so the insert still happens.
    """
    if not conversation_id or not task_id:
        return False
    try:
        history = memory.history_all(conversation_id)
    except Exception:
        return False
    wanted = str(task_id)
    for row in history or []:
        if str(row.get("role") or "") != "user":
            continue
        meta = row.get("meta_json")
        if isinstance(meta, str):
            try:
                meta = json.loads(meta) if meta else {}
            except json.JSONDecodeError:
                meta = {}
        if isinstance(meta, dict) and str(meta.get("task_id") or "") == wanted:
            return True
    return False


def _open_gated_snapshot(pending: Any, checkpoint: Any) -> Optional[Dict[str, Any]]:
    """Gated call when pending and the checkpoint name the same tool and arguments.

    ``None`` means there is nothing safe to re-inject. Callers must not invoke.
    """
    if not isinstance(checkpoint, dict) or not isinstance(pending, dict):
        return None
    parsed = parse_gated_tool_call(pending)
    if parsed is None:
        return None
    ckpt_tool = checkpoint.get("tool_name")
    if not isinstance(ckpt_tool, str) or ckpt_tool != parsed["tool"]:
        return None
    ckpt_args = checkpoint.get("gated_arguments")
    if not isinstance(ckpt_args, dict) or not _json_obj_equal(ckpt_args, parsed["arguments"]):
        return None
    return parsed


def _format_prior_step_results(
    step_results: Optional[List[Dict[str, Any]]],
    *,
    limit: int = 2400,
) -> str:
    """Compact completed step outputs for a downstream specialist prompt."""
    if not step_results:
        return ""
    lines = ["Prior step results:"]
    for item in step_results:
        if not isinstance(item, dict):
            continue
        label = str(item.get("id") or item.get("agent") or "step")
        agent = str(item.get("agent") or "")
        preview = str(item.get("result") or "").strip()
        if len(preview) > 800:
            preview = preview[:797] + "..."
        if agent and agent != label:
            lines.append(f"- {label} ({agent}): {preview}")
        else:
            lines.append(f"- {label}: {preview}")
    text = "\n".join(lines)
    if len(text) <= limit:
        return text
    return text[: limit - 3] + "..."


def _step_result_row(
    step: Dict[str, Any],
    *,
    agent_id: str,
    goal: str,
    result: str,
    reused: bool = False,
) -> Dict[str, Any]:
    row: Dict[str, Any] = {"agent": agent_id, "goal": goal, "result": result}
    sid = step_id_of(step)
    if sid:
        row["id"] = sid
    if reused:
        row["reused"] = True
    return row


def _completed_result_ids(step_results: Sequence[Any]) -> Set[str]:
    ids: Set[str] = set()
    for row in step_results:
        if isinstance(row, dict) and row.get("id"):
            ids.add(str(row["id"]))
    return ids


def _match_result_to_step_index(
    steps: Sequence[Any],
    result: Mapping[str, Any],
    used: Set[int],
) -> Optional[int]:
    rid = result.get("id")
    if rid:
        for index, step in enumerate(steps):
            if index in used or not isinstance(step, dict):
                continue
            if step_id_of(step) == str(rid):
                return index
    agent = str(result.get("agent") or "")
    goal = str(result.get("goal") or "")
    for index, step in enumerate(steps):
        if index in used or not isinstance(step, dict):
            continue
        if str(step.get("agent") or "") == agent and str(step.get("goal") or "") == goal:
            return index
    return None


def completed_step_indices_from_results(
    steps: Sequence[Any],
    step_results: Sequence[Any],
) -> List[int]:
    """Map completed result rows back onto plan-step indices."""
    used: Set[int] = set()
    indices: List[int] = []
    for result in step_results:
        if not isinstance(result, dict):
            continue
        matched = _match_result_to_step_index(steps, result, used)
        if matched is None:
            continue
        used.add(matched)
        indices.append(matched)
    return indices


def order_step_results_like_plan(
    steps: Sequence[Any],
    step_results: Sequence[Any],
) -> List[Dict[str, Any]]:
    """Return completed rows in plan order when they can be matched."""
    unused = [row for row in step_results if isinstance(row, dict)]
    ordered: List[Dict[str, Any]] = []
    used_ids: Set[int] = set()
    for index, step in enumerate(steps):
        if not isinstance(step, dict):
            continue
        sid = step_id_of(step)
        match_at: Optional[int] = None
        if sid:
            for offset, row in enumerate(unused):
                if str(row.get("id") or "") == sid:
                    match_at = offset
                    break
        if match_at is None:
            agent = str(step.get("agent") or "")
            goal = str(step.get("goal") or "")
            for offset, row in enumerate(unused):
                if str(row.get("agent") or "") == agent and str(row.get("goal") or "") == goal:
                    match_at = offset
                    break
        if match_at is None:
            continue
        ordered.append(unused.pop(match_at))
        used_ids.add(index)
    ordered.extend(unused)
    return ordered


def _stamp_wave_trace(
    rows: Sequence[Dict[str, Any]],
    *,
    wave_index: int,
    parallel_wave_size: int,
) -> None:
    if parallel_wave_size <= 1:
        return
    for row in rows:
        if not isinstance(row, dict):
            continue
        if row.get("phase") != LoopPhase.SPECIALIST.value:
            continue
        row["wave_index"] = wave_index
        row["parallel_wave_size"] = parallel_wave_size


def _should_skip_plan_step(
    step: Any,
    step_index: int,
    *,
    start_index: int,
    skip_indices: Optional[Set[int]],
    completed_ids: Set[str],
) -> bool:
    if step_index < start_index:
        return True
    if skip_indices and step_index in skip_indices:
        return True
    if isinstance(step, dict):
        sid = step_id_of(step)
        if sid and sid in completed_ids:
            return True
    return False


def _args_summary(arguments: Dict[str, Any], limit: int = 240) -> str:
    try:
        s = json.dumps(arguments, ensure_ascii=False, default=str)
    except TypeError:
        s = str(arguments)
    return s if len(s) <= limit else s[: limit - 3] + "..."


def _legacy_tool_calls_from_content(content: Optional[str]) -> Tuple[List[ToolCall], Optional[str]]:
    """Compat: parse old JSON-in-content {tool_calls, answer} into ToolCall list."""
    parsed = _extract_json(content)
    if not isinstance(parsed, dict):
        return [], None
    raw_calls = parsed.get("tool_calls") or []
    answer = parsed.get("answer")
    if not raw_calls:
        return [], answer if isinstance(answer, str) else None
    calls: List[ToolCall] = []
    for i, call in enumerate(raw_calls):
        if not isinstance(call, dict):
            continue
        name = call.get("name") or ""
        args = call.get("arguments") or {}
        if not isinstance(args, dict):
            args = {"value": args}
        calls.append(
            ToolCall(
                id=call.get("id") or f"legacy_{i}",
                name=name,
                arguments=args,
                raw_arguments=json.dumps(args, ensure_ascii=False),
            )
        )
    return calls, answer if isinstance(answer, str) else None


def _assistant_tool_call_ids(message: LLMMessage) -> List[str]:
    ids: List[str] = []
    for call in message.tool_calls or []:
        if call.id:
            ids.append(call.id)
    return ids


def _has_tool_observation(messages: List[LLMMessage], tool_call_id: str) -> bool:
    if not tool_call_id:
        return False
    return any(
        message.role == "tool" and message.tool_call_id == tool_call_id
        for message in messages
    )


def _assistant_has_tool_call(messages: List[LLMMessage], tool_call_id: str) -> bool:
    if not tool_call_id:
        return False
    for message in messages:
        if message.role == "assistant" and tool_call_id in _assistant_tool_call_ids(message):
            return True
    return False


def last_unpaired_tool_calls(messages: List[LLMMessage]) -> List[ToolCall]:
    """Return tool calls from the latest assistant turn that still lack observations."""
    last_index = -1
    for index, message in enumerate(messages):
        if message.role == "assistant" and message.tool_calls:
            last_index = index
    if last_index < 0:
        return []
    observed = {
        message.tool_call_id
        for message in messages[last_index + 1 :]
        if message.role == "tool" and message.tool_call_id
    }
    unpaired: List[ToolCall] = []
    for call in messages[last_index].tool_calls or []:
        if call.id not in observed:
            unpaired.append(call)
    return unpaired


def tool_call_pairing_errors(
    messages: List[LLMMessage],
    *,
    allow_trailing_unpaired: bool = False,
) -> List[str]:
    """Return pairing problems in an OpenAI-style specialist window."""
    errors: List[str] = []
    pending: List[str] = []
    known: set[str] = set()
    for index, message in enumerate(messages):
        if message.role == "assistant" and message.tool_calls:
            if pending:
                errors.append(f"unpaired tool_calls before message {index}: {pending}")
            pending = _assistant_tool_call_ids(message)
            known.update(pending)
            continue
        if message.role == "tool":
            call_id = message.tool_call_id or ""
            if not call_id:
                errors.append(f"tool message {index} is missing tool_call_id")
            elif call_id not in known:
                errors.append(f"orphan tool message {index} id={call_id}")
            elif call_id not in pending:
                errors.append(f"tool message {index} id={call_id} is not pending")
            else:
                pending.remove(call_id)
            continue
        if pending:
            errors.append(f"unpaired tool_calls before {message.role} message {index}: {pending}")
            pending = []
    if pending and not allow_trailing_unpaired:
        errors.append(f"dangling unpaired tool_calls: {pending}")
    return errors


class Orchestrator:
    """Planner → Specialist agents → Aggregator run loop.

    Trace phases use :class:`~proagent_os.harness.loop.LoopPhase` (see
    ``docs/ARCHITECTURE.md``). Specialist steps still run an inner
    model→tool→observe loop up to ``max_tool_rounds``.

    Optional outer **plan-and-replan** ring (``PROAGENT_REPLAN_*``, default off):
    after specialist steps, heuristic triggers may re-call the planner with the
    prior plan + observations (capped by ``replan_max``).
    ``PROAGENT_REPLAN_JUDGE=llm`` asks the chat client whether observations
    are sufficient; failures fall back to the heuristic. Optional per-run
    token / cost caps (``PROAGENT_RUN_MAX_*``, default unlimited) stop extra
    specialist tool rounds and outer replans without raising.
    """

    def __init__(
        self,
        llm: LLMProvider,
        agents: AgentRegistry,
        tools: ToolRegistry,
        skills: SkillLoader,
        *,
        max_tool_rounds: Optional[int] = None,
        guardrails: Optional[GuardrailEngine] = None,
        dag_max_concurrency: Optional[int] = None,
        event_sink: Optional[Any] = None,
        llm_router: Optional[Any] = None,
    ) -> None:
        self.llm = llm
        # None keeps every harness stage on ``llm`` so tests that construct
        # Orchestrator(llm=custom_llm) stay backwards compatible.
        self.llm_router = llm_router
        self.agents = agents
        self.tools = tools
        self.skills = skills
        self.memory = ConversationMemory()
        self.brand = BrandStore()
        self.db = get_db()
        settings = get_settings()
        self.max_tool_rounds = max_tool_rounds if max_tool_rounds is not None else settings.max_tool_rounds
        # None means "read opt-in env knobs on each evaluation". An explicit
        # engine (including an empty one) is used as-is. Default env is empty,
        # so existing tests keep the historical invoke path.
        self.guardrails = guardrails
        # None reads PROAGENT_DAG_MAX_CONCURRENCY on each plan run. Default 1
        # keeps specialist steps sequential with no extra asyncio tasks.
        self.dag_max_concurrency = dag_max_concurrency
        # Default None: POST /api/v1/tasks stays unchanged. A per-run sink is
        # passed to run_task(); this constructor value is only a fallback.
        self.event_sink = event_sink

    def _resolved_dag_max_concurrency(self) -> int:
        raw = self.dag_max_concurrency
        if raw is None:
            raw = get_settings().dag_max_concurrency
        try:
            value = int(raw)
        except (TypeError, ValueError):
            value = 1
        return value if value >= 1 else 1

    def _stream_task_id(self, ctx: Optional[ToolContext] = None) -> str:
        if ctx is not None and ctx.task_id:
            return str(ctx.task_id)
        sink = current_event_sink()
        if sink is not None and sink.task_id:
            return str(sink.task_id)
        return ""

    def _step_stream_fields(
        self,
        step: Any,
        step_index: int,
        *,
        agent: str,
        reused: bool,
        wave_index: int,
        parallel_wave_size: int,
        task_id: str = "",
    ) -> Dict[str, Any]:
        fields: Dict[str, Any] = {
            "step_index": int(step_index),
            "step_id": step_id_of(step) or "" if isinstance(step, dict) else "",
            "agent": agent,
            "reused": bool(reused),
            "wave_index": int(wave_index),
            "parallel_wave_size": int(parallel_wave_size),
        }
        if task_id:
            fields["task_id"] = task_id
        return fields

    async def _emit_plan_created(
        self,
        plan: Dict[str, Any],
        *,
        replan_round: int,
        task_id: str,
    ) -> None:
        if not streaming_enabled():
            return
        steps = list(plan.get("steps") or [])
        waves = group_plan_waves(plan).waves
        await emit_task_event(
            EVENT_PLAN_CREATED,
            {
                "task_id": task_id,
                "step_count": len(steps),
                "replan_round": int(replan_round),
                "waves": waves,
            },
            task_id=task_id,
        )

    async def chat(
        self,
        messages: List[LLMMessage],
        **kwargs: Any,
    ) -> LLMResponse:
        """LLMClient-shaped alias so the sufficiency judge records run usage."""
        return await self._chat(messages, role="judge", **kwargs)

    def _llm_for(self, role: Optional[str] = None) -> LLMProvider:
        router = self.llm_router
        if router is None or not role:
            return self.llm
        getter = getattr(router, "for_role", None)
        if not callable(getter):
            return self.llm
        client = getter(role)
        return client if client is not None else self.llm

    async def _chat(
        self,
        messages: List[LLMMessage],
        *,
        role: Optional[str] = None,
        **kwargs: Any,
    ) -> LLMResponse:
        """Call the configured LLM and record usage on the active run budget."""
        raise_if_current_canceled()
        from proagent_os.llm.prompt_cache import (
            bind_prompt_cache_role,
            unbind_prompt_cache_role,
        )

        tenant_id = current_tenant_id() or ""
        if tenant_id:
            messages = scrub_llm_messages(
                messages,
                tenant_id=tenant_id,
                session=current_dlp_session(),
                task_id=_webhook_task_id.get(),
            )
        temperature = kwargs.get("temperature", 0.2)
        tools = kwargs.get("tools")
        response_format = kwargs.get("response_format")
        client = self._llm_for(role)
        cached_lookup = None
        if tenant_id:
            try:
                from proagent_os.harness.cache import (
                    deserialize_llm_response,
                    lookup_llm_response,
                )

                cached_lookup = await lookup_llm_response(
                    tenant_id=tenant_id,
                    client=client,
                    role=role or "",
                    messages=messages,
                    tools=tools,
                    temperature=temperature,
                    response_format=response_format,
                )
            except Exception:
                logger.exception("response cache lookup failed tenant_id=%s", tenant_id)
                cached_lookup = None
        if cached_lookup is not None and cached_lookup.payload is not None and cached_lookup.status in {
            "HIT",
            "SEMANTIC_HIT",
        }:
            resp = deserialize_llm_response(cached_lookup.payload)
            raise_if_current_canceled()
            return resp
        token = bind_prompt_cache_role(role or "")
        try:
            resp = await client.chat(messages, **kwargs)
        finally:
            unbind_prompt_cache_role(token)
        record_run_usage(resp, messages=messages)
        if tenant_id:
            try:
                from proagent_os.harness.cache import store_llm_response

                await store_llm_response(
                    tenant_id=tenant_id,
                    client=client,
                    role=role or "",
                    messages=messages,
                    response=resp,
                    tools=tools,
                    temperature=temperature,
                    response_format=response_format,
                )
            except Exception:
                logger.exception("response cache store failed tenant_id=%s", tenant_id)
        raise_if_current_canceled()
        return resp

    async def _invoke_tool_maybe_cached(
        self,
        registry: Any,
        name: str,
        arguments: Dict[str, Any],
        ctx: ToolContext,
    ) -> Any:
        """Invoke a tool, serving a cached read-only result when policy allows."""
        tenant_id = str(getattr(ctx, "tenant_id", "") or current_tenant_id() or "")
        extras = ctx.extras if isinstance(getattr(ctx, "extras", None), dict) else {}
        session_id = str(extras.get("session_id") or "")
        tool = None
        getter = getattr(registry, "get", None)
        if callable(getter):
            tool = getter(name)
        if tenant_id:
            try:
                from proagent_os.harness.cache import (
                    lookup_tool_result,
                    store_tool_result,
                    tool_result_from_payload,
                )

                cached = await lookup_tool_result(
                    tenant_id=tenant_id,
                    tool_name=name,
                    arguments=arguments,
                    tool=tool,
                    session_id=session_id,
                )
                if (
                    cached is not None
                    and cached.payload is not None
                    and cached.status in {"HIT", "SEMANTIC_HIT"}
                ):
                    return tool_result_from_payload(cached.payload)
            except Exception:
                logger.exception(
                    "tool cache lookup failed tenant_id=%s tool=%s", tenant_id, name
                )
        result = await registry.invoke(name, arguments, ctx)
        if tenant_id:
            try:
                from proagent_os.harness.cache import store_tool_result

                await store_tool_result(
                    tenant_id=tenant_id,
                    tool_name=name,
                    arguments=arguments,
                    result=result,
                    tool=tool,
                    session_id=session_id,
                )
            except Exception:
                logger.exception(
                    "tool cache store failed tenant_id=%s tool=%s", tenant_id, name
                )
        return result

    def _persist_dlp_block(
        self, tenant_id: str, task_id: str, exc: DlpBlockedError
    ) -> None:
        """Mark the task failed with a detector summary and no raw PII."""
        if not task_id:
            return
        try:
            self.db.update(
                "tasks",
                {
                    "status": "failed",
                    "result": str(exc),
                    "updated_at": utcnow(),
                },
                "id=? AND tenant_id=?",
                (task_id, tenant_id),
            )
        except Exception:
            logger.exception(
                "dlp block persist failed tenant_id=%s task_id=%s",
                tenant_id,
                task_id,
            )

    def _dlp_tool_payload(self, payload: Any, ctx: Optional[ToolContext] = None) -> Any:
        tenant_id = ""
        task_id = ""
        if ctx is not None:
            tenant_id = str(ctx.tenant_id or "")
            task_id = str(ctx.task_id or "")
        if not tenant_id:
            tenant_id = current_tenant_id() or ""
        if not tenant_id:
            return payload
        return scrub_tool_output(
            payload,
            tenant_id=tenant_id,
            session=current_dlp_session(),
            task_id=task_id or _webhook_task_id.get(),
        )

    def _budget_snapshot(self) -> Dict[str, Any]:
        budget = current_run_budget()
        if budget is None:
            return budget_from_settings(get_settings()).snapshot()
        return budget.snapshot()

    def _meter_finished_run(self, tenant_id: str, task_id: str, status: str) -> None:
        """Record this execution's token/cost delta. Never fails the task."""
        budget = current_run_budget()
        prompt = completion = total = 0
        cached = write = 0
        cost = 0.0
        if budget is not None:
            own = budget.own_usage() if hasattr(budget, "own_usage") else None
            if isinstance(own, dict):
                prompt = int(own.get("prompt_tokens") or 0)
                completion = int(own.get("completion_tokens") or 0)
                total = int(own.get("total_tokens") or 0)
                cached = int(own.get("cached_input_tokens") or 0)
                write = int(own.get("cache_write_tokens") or 0)
                cost = float(own.get("cost_usd") or 0.0)
            else:
                prompt = int(budget.prompt_tokens or 0)
                completion = int(budget.completion_tokens or 0)
                total = int(budget.total_tokens or 0)
                cached = int(getattr(budget, "cached_input_tokens", 0) or 0)
                write = int(getattr(budget, "cache_write_tokens", 0) or 0)
                cost = float(budget.cost_usd or 0.0)
        record_run_usage_safe(
            tenant_id,
            task_id,
            status=status,
            prompt_tokens=prompt,
            completion_tokens=completion,
            total_tokens=total,
            cost_usd=cost,
            cached_input_tokens=cached,
            cache_write_tokens=write,
        )
        try:
            from proagent_os.observability.prometheus import record_task_outcome

            record_task_outcome(status)
        except Exception:
            pass

    def _note_budget_exceeded(
        self,
        trace: List[Dict[str, Any]],
        *,
        boundary: str,
        noted: Dict[str, bool],
        **fields: Any,
    ) -> Optional[str]:
        """Append one budget trace row when a cap is hit. Never raises."""
        budget = current_run_budget()
        if budget is None:
            return None
        reason = budget.exceeded()
        if not reason:
            return None
        if not noted.get("budget"):
            trace.append(
                event(
                    LoopPhase.BUDGET,
                    status="budget_exceeded",
                    reason=reason,
                    boundary=boundary,
                    budget=budget.snapshot(),
                    **fields,
                )
            )
            noted["budget"] = True
            logger.info(
                "run_budget_exceeded reason=%s boundary=%s used_tokens=%s used_cost_usd=%s",
                reason,
                boundary,
                budget.total_tokens,
                budget.cost_usd,
            )
            if streaming_enabled():
                emit_task_event_sync(
                    EVENT_BUDGET_EXCEEDED,
                    {
                        "reason": reason,
                        "tokens": budget.total_tokens,
                        "cost_usd": budget.cost_usd,
                    },
                )
        return reason

    async def run_task(
        self,
        tenant_id: str,
        input_text: str,
        *,
        conversation_id: Optional[str] = None,
        session_id: Optional[str] = None,
        event_sink: Optional[Any] = None,
        output_schema: Optional[Dict[str, Any]] = None,
        output_schema_name: Optional[str] = None,
        precreated_task_id: Optional[str] = None,
        parent_task_id: Optional[str] = None,
        root_task_id: Optional[str] = None,
        delegation_depth: int = 0,
        run_budget: Optional[Any] = None,
        bypass_cache: bool = False,
        skip_duplicate_user_message: bool = False,
    ) -> Dict[str, Any]:
        """Run a task and attribute LLM usage rows to ``tenant_id``.

        ``event_sink`` is optional. ``None`` (default) keeps the historical
        non-streaming path: no event queue is allocated and no SSE frames
        are formatted.

        ``output_schema`` is optional. ``None`` keeps the historical free-text
        aggregator path. When set, the final answer is validated and may be
        repaired up to ``PROAGENT_STRUCTURED_OUTPUT_MAX_RETRIES``.

        ``precreated_task_id`` is optional. ``None`` (default) inserts a new
        ``tasks`` row. When set, the orchestrator reuses that id and updates
        the pre-created row instead of inserting a duplicate.
        """
        sink = event_sink if event_sink is not None else self.event_sink
        token = bind_tenant(tenant_id)
        sink_token = bind_event_sink(sink)
        task_token = _webhook_task_id.set("")
        dlp_token = bind_dlp_session(start_run_session(tenant_id))
        cache_bypass_token = None
        cache_stats_token = None
        try:
            from proagent_os.harness.cache import (
                bind_bypass_response_cache,
                bind_run_cache_stats,
                load_policy as load_cache_policy,
            )

            inherited_bypass = False
            try:
                from proagent_os.harness.cache import bypass_response_cache

                inherited_bypass = bool(bypass_response_cache())
            except Exception:
                inherited_bypass = False
            cache_bypass_token = bind_bypass_response_cache(
                bool(bypass_cache) or inherited_bypass
            )
            policy = load_cache_policy(tenant_id)
            if policy.enabled:
                cache_stats_token = bind_run_cache_stats()
        except Exception:
            logger.exception("response cache bind failed tenant_id=%s", tenant_id)
        try:
            with bind_tenant_mcp_tools(tenant_id, self.tools):
                try:
                    return await self._run_task(
                        tenant_id,
                        input_text,
                        conversation_id=conversation_id,
                        session_id=session_id,
                        output_schema=output_schema,
                        output_schema_name=output_schema_name,
                        precreated_task_id=precreated_task_id,
                        parent_task_id=parent_task_id,
                        root_task_id=root_task_id,
                        delegation_depth=delegation_depth,
                        run_budget=run_budget,
                        skip_duplicate_user_message=skip_duplicate_user_message,
                    )
                except TaskCanceledError as exc:
                    canceled_task_id = str(exc.task_id or "") or (
                        str(getattr(sink, "task_id", "") or "") if sink is not None else ""
                    )
                    if not canceled_task_id:
                        canceled_task_id = _webhook_task_id.get()
                    return await self._finalize_canceled_run(
                        tenant_id,
                        canceled_task_id,
                        exc,
                        sink=sink,
                    )
                except DlpBlockedError as exc:
                    failed_task_id = str(getattr(sink, "task_id", "") or "") if sink is not None else ""
                    if not failed_task_id:
                        failed_task_id = _webhook_task_id.get()
                    self._persist_dlp_block(tenant_id, failed_task_id, exc)
                    _dispatch_webhook_task_failed(tenant_id, failed_task_id, exc)
                    if sink is not None and not getattr(sink, "terminal", False):
                        await sink.emit(
                            EVENT_TASK_FAILED,
                            {
                                "task_id": failed_task_id,
                                "error": sanitize_error_message(exc),
                            },
                            task_id=failed_task_id or None,
                        )
                    raise
                except Exception as exc:
                    failed_task_id = str(getattr(sink, "task_id", "") or "") if sink is not None else ""
                    if not failed_task_id:
                        failed_task_id = _webhook_task_id.get()
                    _dispatch_webhook_task_failed(tenant_id, failed_task_id, exc)
                    if sink is not None and not getattr(sink, "terminal", False):
                        await sink.emit(
                            EVENT_TASK_FAILED,
                            {
                                "task_id": failed_task_id,
                                "error": sanitize_error_message(exc),
                            },
                            task_id=failed_task_id or None,
                        )
                    raise
        finally:
            if cache_stats_token is not None:
                try:
                    from proagent_os.harness.cache import unbind_run_cache_stats

                    unbind_run_cache_stats(cache_stats_token)
                except Exception:
                    pass
            if cache_bypass_token is not None:
                try:
                    from proagent_os.harness.cache import unbind_bypass_response_cache

                    unbind_bypass_response_cache(cache_bypass_token)
                except Exception:
                    pass
            unbind_dlp_session(dlp_token)
            _webhook_task_id.reset(task_token)
            unbind_event_sink(sink_token)
            unbind_tenant(token)

    async def _run_task(
        self,
        tenant_id: str,
        input_text: str,
        *,
        conversation_id: Optional[str] = None,
        session_id: Optional[str] = None,
        output_schema: Optional[Dict[str, Any]] = None,
        output_schema_name: Optional[str] = None,
        precreated_task_id: Optional[str] = None,
        parent_task_id: Optional[str] = None,
        root_task_id: Optional[str] = None,
        delegation_depth: int = 0,
        run_budget: Optional[Any] = None,
        skip_duplicate_user_message: bool = False,
    ) -> Dict[str, Any]:
        precreated_id = str(precreated_task_id or "").strip()
        if precreated_id:
            existing = self.db.fetchone(
                "SELECT id, conversation_id, status FROM tasks WHERE id=? AND tenant_id=?",
                (precreated_id, tenant_id),
            )
            if existing is None:
                raise KeyError("task not found")
            if not conversation_id:
                conversation_id = str(existing.get("conversation_id") or "") or None
        if not conversation_id:
            conversation_id = self.memory.create_conversation(tenant_id, title=input_text[:80])
        task_id = precreated_id or new_id("task")
        if not (
            skip_duplicate_user_message
            and _conversation_has_task_user_message(self.memory, conversation_id, task_id)
        ):
            self.memory.add_message(
                conversation_id, "user", input_text, meta={"task_id": task_id}
            )
        stored_session_id = normalize_session_id(session_id)
        stored_schema = output_schema if isinstance(output_schema, dict) else None
        stored_schema_name = (output_schema_name or "") if stored_schema else ""

        # Session compaction stub: fold older turns when over thresholds.
        # Originals stay in messages; summary row + tenant_memory are auditable.
        compaction = self.memory.compact_if_needed(
            conversation_id, tenant_id=tenant_id, persist=True
        )
        prior_block = self.memory.prior_context_block(conversation_id)
        prior_block = self._with_recalled_memories(
            tenant_id, input_text, stored_session_id, prior_block
        )

        _webhook_task_id.set(task_id)
        now = utcnow()
        cancel_token = bind_cancel_scope(tenant_id, task_id)
        register_active_task(tenant_id, task_id)
        try:
            return await self._run_task_registered(
                tenant_id,
                task_id,
                conversation_id,
                input_text,
                stored_session_id=stored_session_id,
                stored_schema=stored_schema,
                stored_schema_name=stored_schema_name,
                prior_block=prior_block,
                compaction=compaction,
                now=now,
                precreated=bool(precreated_id),
                parent_task_id=parent_task_id,
                root_task_id=root_task_id,
                delegation_depth=delegation_depth,
                run_budget=run_budget,
            )
        finally:
            unregister_active_task(tenant_id, task_id)
            unbind_cancel_scope(cancel_token)

    async def _run_task_registered(
        self,
        tenant_id: str,
        task_id: str,
        conversation_id: str,
        input_text: str,
        *,
        stored_session_id: str,
        stored_schema: Optional[Dict[str, Any]],
        stored_schema_name: str,
        prior_block: str,
        compaction: Any,
        now: str,
        precreated: bool = False,
        parent_task_id: Optional[str] = None,
        root_task_id: Optional[str] = None,
        delegation_depth: int = 0,
        run_budget: Optional[Any] = None,
    ) -> Dict[str, Any]:
        row_fields = {
            "conversation_id": conversation_id,
            "session_id": stored_session_id,
            "status": "running",
            "input": input_text,
            "plan_json": "[]",
            "result": "",
            "trace_json": "[]",
            "output_schema_json": dumps(stored_schema) if stored_schema else "",
            "output_schema_name": stored_schema_name,
            "structured_output_json": "",
            "structured_output_valid": None,
            "structured_output_error": "",
            "updated_at": now,
        }
        if precreated:
            raise_if_canceled(tenant_id, task_id)
            updated = self.db.update(
                "tasks",
                row_fields,
                "id=? AND tenant_id=? AND status=?",
                (task_id, tenant_id, "queued"),
            )
            if not updated:
                raise_if_canceled(tenant_id, task_id)
                current = self.db.fetchone(
                    "SELECT status FROM tasks WHERE id=? AND tenant_id=?",
                    (task_id, tenant_id),
                )
                status = str((current or {}).get("status") or "")
                if status == STATUS_CANCELED:
                    raise TaskCanceledError(task_id, tenant_id=tenant_id)
                if status != "running":
                    raise RuntimeError(
                        f"precreated task {task_id} is not queued (status={status!r})"
                    )
        else:
            insert_fields = dict(row_fields)
            insert_fields["id"] = task_id
            insert_fields["tenant_id"] = tenant_id
            insert_fields["created_at"] = now
            stored_parent = str(parent_task_id or "").strip() or None
            stored_root = str(root_task_id or "").strip() or None
            try:
                stored_depth = max(0, int(delegation_depth or 0))
            except (TypeError, ValueError):
                stored_depth = 0
            if stored_parent:
                insert_fields["parent_task_id"] = stored_parent
                insert_fields["root_task_id"] = stored_root or stored_parent
                insert_fields["delegation_depth"] = stored_depth
            self.db.insert("tasks", insert_fields)
            if stored_parent and is_cancel_requested(tenant_id, stored_parent):
                request_task_cancellation(
                    tenant_id,
                    task_id,
                    reason=f"parent task {stored_parent} canceled",
                )
                raise_if_canceled(tenant_id, task_id)

        trace: List[Dict[str, Any]] = []
        brand = self.brand.get(tenant_id)
        brand_block = brand.prompt_block() if brand else f"Tenant: {tenant_id}"

        if compaction.compacted:
            meta = compaction.meta or {}
            compaction_event: Dict[str, Any] = {
                "conversation_id": conversation_id,
                "dropped_count": compaction.dropped_count,
                "reason": compaction.reason,
                "strategy": meta.get("strategy"),
                "approx_chars_before": meta.get("approx_chars_before"),
                "kept_recent": meta.get("kept_recent"),
            }
            # Present only for the optional LLM summarizer (and its fallback).
            # The extractive default omits these so existing traces stay the same.
            for key in ("summarizer_mode", "summarizer_fallback"):
                if meta.get(key):
                    compaction_event[key] = meta[key]
            trace.append(event(LoopPhase.COMPACTION, **compaction_event))

        if streaming_enabled():
            sink = current_event_sink()
            if sink is not None:
                sink.set_task_id(task_id)
            started: Dict[str, Any] = {
                "task_id": task_id,
                "tenant_id": tenant_id,
            }
            if stored_session_id:
                started["session_id"] = stored_session_id
            await emit_task_event(EVENT_TASK_STARTED, started, task_id=task_id)

        settings = get_settings()
        budget = run_budget if run_budget is not None else budget_from_settings(settings)
        budget_token = bind_run_budget(budget)
        budget_noted = {"budget": False}
        follow_up_hint = ""
        try:
            span_parent = str(parent_task_id or "").strip() or None
            try:
                span_depth = int(delegation_depth or 0)
            except (TypeError, ValueError):
                span_depth = 0
            with invoke_agent_span(
                agent_name="orchestrator",
                tenant_id=tenant_id,
                task_id=task_id,
                session_id=stored_session_id or None,
                parent_task_id=span_parent,
                delegation_depth=span_depth if span_parent or span_depth else None,
            ) as agent_span:
                maybe_capture_content(agent_span, "gen_ai.prompt", input_text)
                if stored_schema is not None:
                    setter = getattr(agent_span, "set_attribute", None)
                    if setter is not None:
                        setter("proagent.output_schema.present", True)
                        if stored_schema_name:
                            setter("proagent.output_schema.name", stored_schema_name)
                try:
                    result = await self._run_task_loop(
                        tenant_id=tenant_id,
                        task_id=task_id,
                        conversation_id=conversation_id,
                        session_id=stored_session_id,
                        input_text=input_text,
                        brand_block=brand_block,
                        prior_block=prior_block,
                        trace=trace,
                        settings=settings,
                        budget_noted=budget_noted,
                        follow_up_hint=follow_up_hint,
                        output_schema=stored_schema,
                        output_schema_name=stored_schema_name or None,
                    )
                    self._meter_finished_run(
                        tenant_id,
                        task_id,
                        str((result or {}).get("status") or "completed"),
                    )
                    return result
                except TaskCanceledError as exc:
                    result = await self._finalize_canceled_run(
                        tenant_id,
                        task_id,
                        exc,
                        conversation_id=conversation_id,
                        trace=trace,
                    )
                    self._meter_finished_run(tenant_id, task_id, "canceled")
                    return result
                except Exception:
                    self._meter_finished_run(tenant_id, task_id, "failed")
                    raise
        finally:
            unbind_run_budget(budget_token)

    async def _finalize_canceled_run(
        self,
        tenant_id: str,
        task_id: str,
        exc: TaskCanceledError,
        *,
        sink: Optional[Any] = None,
        conversation_id: str = "",
        trace: Optional[List[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        """Persist ``canceled`` without treating the run as ``failed``."""
        reason = str(exc.reason or "")
        canceled_at = str(exc.canceled_at or "") or utcnow()
        prior_status = ""
        if task_id:
            prior = get_db().fetchone(
                "SELECT status, conversation_id FROM tasks WHERE id=?",
                (task_id,),
            )
            prior_status = str((prior or {}).get("status") or "")
            if not conversation_id:
                conversation_id = str((prior or {}).get("conversation_id") or "")
        already_finalized = prior_status == STATUS_CANCELED
        row = None
        if task_id:
            row = mark_task_canceled(
                tenant_id,
                task_id,
                reason=reason,
                trace=trace,
            )
            if not conversation_id and row:
                conversation_id = str(row.get("conversation_id") or "")
        span = current_span()
        setter = getattr(span, "set_attribute", None)
        if setter is not None:
            setter("proagent.task.canceled", True)
            if reason:
                setter("proagent.task.cancel_reason", reason[:200])
            setter("proagent.task.status", STATUS_CANCELED)
        status_setter = getattr(span, "set_status", None)
        if status_setter is not None:
            status_setter(1, "canceled")
        payload: Dict[str, Any] = {
            "task_id": task_id,
            "conversation_id": conversation_id,
            "status": STATUS_CANCELED,
            "canceled": True,
            "cancel_reason": reason,
            "canceled_at": canceled_at,
            "result": (row or {}).get("result") or "",
        }
        if already_finalized:
            return payload
        if streaming_enabled() or sink is not None:
            event_payload = dict(payload)
            if sink is not None and not getattr(sink, "terminal", False):
                await sink.emit(EVENT_TASK_CANCELED, event_payload, task_id=task_id or None)
            elif streaming_enabled():
                await emit_task_event(EVENT_TASK_CANCELED, event_payload, task_id=task_id)
        try:
            record_audit_event(
                tenant_id,
                EVENT_TASK_CANCELED,
                task_id=task_id,
                details={"reason": reason, "canceled_at": canceled_at},
            )
        except Exception:
            logger.exception(
                "audit task.canceled failed tenant_id=%s task_id=%s",
                tenant_id,
                task_id,
            )
        _dispatch_webhook_task_canceled(
            tenant_id, task_id, reason=reason, canceled_at=canceled_at
        )
        return payload

    async def _run_task_loop(
        self,
        *,
        tenant_id: str,
        task_id: str,
        conversation_id: str,
        session_id: str = "",
        input_text: str,
        brand_block: str,
        prior_block: str,
        trace: List[Dict[str, Any]],
        settings: Any,
        budget_noted: Dict[str, bool],
        follow_up_hint: str,
        output_schema: Optional[Dict[str, Any]] = None,
        output_schema_name: Optional[str] = None,
    ) -> Dict[str, Any]:
        raise_if_canceled(tenant_id, task_id)
        plan = await self._plan(input_text, brand_block, trace, prior_context=prior_block)
        raise_if_canceled(tenant_id, task_id)
        await self._emit_plan_created(plan, replan_round=0, task_id=task_id)
        self.db.update(
            "tasks",
            {"plan_json": dumps(plan), "updated_at": utcnow()},
            "id=?",
            (task_id,),
        )

        step_results: List[Dict[str, Any]] = []
        ctx = ToolContext(
            tenant_id=tenant_id,
            task_id=task_id,
            extras={
                "session_id": normalize_session_id(session_id),
                "orchestrator": self,
            },
        )
        hitl = TaskHitlService()
        replan_attempt = 0
        prior_plan: Optional[Dict[str, Any]] = None
        prior_step_results: Optional[List[Dict[str, Any]]] = None
        while True:
            raise_if_canceled(tenant_id, task_id)
            plan = apply_plan_order(plan)
            self.db.update(
                "tasks",
                {"plan_json": dumps(plan), "updated_at": utcnow()},
                "id=?",
                (task_id,),
            )
            step_results = []
            try:
                step_results = await self._run_plan(
                    plan=plan,
                    input_text=input_text,
                    brand_block=brand_block,
                    ctx=ctx,
                    trace=trace,
                    prior_block=prior_block,
                    budget_noted=budget_noted,
                    follow_up_hint=follow_up_hint,
                    replan_round=replan_attempt,
                    prior_plan=prior_plan,
                    prior_results=prior_step_results,
                    step_results=step_results,
                )
            except RunPaused as paused:
                return self._pause_for_hitl(
                    hitl=hitl,
                    tenant_id=tenant_id,
                    task_id=task_id,
                    conversation_id=conversation_id,
                    input_text=input_text,
                    plan=plan,
                    step_results=step_results,
                    trace=trace,
                    paused=paused,
                    output_schema=output_schema,
                    output_schema_name=output_schema_name,
                )

            budget_reason = None
            budget = current_run_budget()
            if budget is not None:
                budget_reason = budget.exceeded()
            if budget_reason:
                self._note_budget_exceeded(
                    trace, boundary="replan", noted=budget_noted
                )
                break

            raise_if_canceled(tenant_id, task_id)
            decision = await decide_replan(
                plan,
                step_results,
                enabled=settings.replan_enabled,
                attempt=replan_attempt,
                max_replans=settings.replan_max,
                force=settings.replan_force,
                judge=settings.replan_judge,
                llm=self,
                task=input_text,
                tenant_id=tenant_id,
                task_id=task_id,
            )
            if not decision.do_replan:
                break

            obs = observations_summary(plan, step_results)
            follow_up_hint = decision.follow_up_hint or ""
            if follow_up_hint:
                obs = (
                    obs
                    + "\n\nFollow-up hint from sufficiency judge:\n"
                    + follow_up_hint[:1000]
                )
            next_attempt = replan_attempt + 1
            replan_fields: Dict[str, Any] = {
                "attempt": next_attempt,
                "reason": decision.reason,
                "prior_steps": len(plan.get("steps") or []),
                "prior_step_results": len(step_results),
                "observations_preview": obs[:500],
            }
            # Default heuristic traces stay unchanged (no judge field).
            if decision.judge != "heuristic":
                replan_fields["judge"] = decision.judge
            if follow_up_hint:
                replan_fields["follow_up_hint"] = follow_up_hint[:500]
            trace.append(event(LoopPhase.REPLAN, **replan_fields))
            prior_plan = plan
            prior_step_results = list(step_results)
            raise_if_canceled(tenant_id, task_id)
            plan = await self._plan(
                input_text,
                brand_block,
                trace,
                prior_context=prior_block,
                phase=LoopPhase.REPLAN,
                prior_plan=plan,
                observations=obs,
            )
            raise_if_canceled(tenant_id, task_id)
            await self._emit_plan_created(
                plan, replan_round=next_attempt, task_id=task_id
            )
            replan_attempt = next_attempt
            self.db.update(
                "tasks",
                {"plan_json": dumps(plan), "updated_at": utcnow()},
                "id=?",
                (task_id,),
            )

        raise_if_canceled(tenant_id, task_id)
        final, structured = await self._finalize_structured_output(
            tenant_id=tenant_id,
            task_id=task_id,
            input_text=input_text,
            step_results=step_results,
            brand_block=brand_block,
            trace=trace,
            output_schema=output_schema,
            output_schema_name=output_schema_name,
        )
        raise_if_canceled(tenant_id, task_id)

        update_fields: Dict[str, Any] = {
            "status": "completed",
            "result": final,
            "trace_json": dumps(trace),
            "updated_at": utcnow(),
        }
        update_fields.update(self._structured_persist_fields(structured))
        self.db.update("tasks", update_fields, "id=?", (task_id,))
        self.memory.add_message(conversation_id, "assistant", final, meta={"task_id": task_id})

        payload: Dict[str, Any] = {
            "task_id": task_id,
            "conversation_id": conversation_id,
            "status": "completed",
            "plan": plan,
            "result": final,
            "trace": trace,
        }
        payload.update(self._structured_public_fields(structured, output_schema))
        snapshot = self._budget_snapshot()
        if snapshot.get("max_tokens") or snapshot.get("max_cost_usd") or snapshot.get("exceeded"):
            payload["budget"] = snapshot
        if streaming_enabled():
            completed = dict(payload)
            completed["answer"] = final
            completed["summary"] = final
            await emit_task_event(EVENT_TASK_COMPLETED, completed, task_id=task_id)
        try:
            from proagent_os.harness.webhooks import (
                EVENT_TASK_COMPLETED as WEBHOOK_TASK_COMPLETED,
                dispatch_task_lifecycle,
            )

            dispatch_task_lifecycle(
                tenant_id,
                WEBHOOK_TASK_COMPLETED,
                payload,
                task_id=task_id,
            )
        except Exception:
            logger.exception(
                "webhook task.completed dispatch failed tenant_id=%s task_id=%s",
                tenant_id,
                task_id,
            )
        try:
            from proagent_os.harness.cache import attach_run_cache_metadata

            attach_run_cache_metadata(payload)
        except Exception:
            logger.exception("response cache metadata failed tenant_id=%s", tenant_id)
        return payload

    def _pause_for_hitl(
        self,
        *,
        hitl: TaskHitlService,
        tenant_id: str,
        task_id: str,
        conversation_id: str,
        input_text: str,
        plan: Dict[str, Any],
        step_results: List[Dict[str, Any]],
        trace: List[Dict[str, Any]],
        paused: RunPaused,
        approved_tools: Optional[List[str]] = None,
        output_schema: Optional[Dict[str, Any]] = None,
        output_schema_name: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Persist checkpoint + pause. HITL short-circuits replan."""
        raise_if_canceled(tenant_id, task_id)
        partial = ""
        if step_results:
            partial = json.dumps(step_results, ensure_ascii=False, default=str)[:4000]
        pending_snapshot = paused.pending_action if isinstance(paused.pending_action, dict) else {}
        gated_arguments = pending_snapshot.get("arguments")
        if approved_tools is None:
            existing = hitl.get_task(tenant_id, task_id) or {}
            approved_tools = approved_tools_from_checkpoint(existing.get("hitl_checkpoint"))
        if output_schema is None:
            output_schema, output_schema_name = self._load_task_output_schema(task_id)
        checkpoint = {
            "v": CHECKPOINT_VERSION,
            "conversation_id": conversation_id,
            "input_text": input_text,
            "plan": plan,
            "completed_steps": step_results,
            "paused_step_index": paused.step_index,
            "completed_step_indices": completed_step_indices_from_results(
                plan.get("steps") or [],
                step_results,
            ),
            "paused_agent": paused.agent_id,
            "paused_goal": paused.step_goal or "",
            "tool_name": paused.tool_name,
            "tool_call_id": paused.tool_call_id,
            "pause_reason": paused.reason,
        }
        if isinstance(output_schema, dict) and output_schema:
            checkpoint["output_schema"] = output_schema
            if output_schema_name:
                checkpoint["output_schema_name"] = output_schema_name
        if isinstance(gated_arguments, dict):
            # Same snapshot approve will re-check before ToolRegistry.invoke.
            checkpoint["gated_arguments"] = gated_arguments
        if guardrail_requires_approval(pending_snapshot):
            checkpoint["guardrail_require_approval"] = True
            marker = pending_snapshot.get("guardrail")
            if isinstance(marker, dict):
                rule = marker.get("rule")
                if isinstance(rule, str) and rule:
                    checkpoint["guardrail_rule"] = rule[:128]
        stored_messages = serialize_specialist_messages(
            getattr(paused, "specialist_messages", None) or []
        )
        if stored_messages:
            checkpoint["specialist_messages"] = stored_messages
        stored_prompt = prompt_resolution_metadata(remembered_prompt_resolution("specialist"))
        if stored_prompt:
            checkpoint["prompt_resolution"] = stored_prompt
        checkpoint = checkpoint_with_approved_tools(checkpoint, approved_tools)
        self.db.update(
            "tasks",
            {
                "plan_json": dumps(plan),
                "trace_json": dumps(trace),
                "result": partial,
                "updated_at": utcnow(),
            },
            "id=?",
            (task_id,),
        )
        paused_row = hitl.pause_task(
            tenant_id,
            task_id,
            reason=paused.reason,
            pending_action=paused.pending_action,
            actor="orchestrator",
            trace_extra={
                "agent": paused.agent_id,
                "tool": paused.tool_name,
                "tool_call_id": paused.tool_call_id,
                "step_index": paused.step_index,
            },
            plan=plan,
            partial_result=partial,
            checkpoint=checkpoint,
        )
        pause_details: Dict[str, Any] = {
            "tool": paused.tool_name,
            "reason": paused.reason,
        }
        stored_preview = pending_snapshot.get("preview")
        if isinstance(stored_preview, dict):
            risk = stored_preview.get("risk_level")
            source = stored_preview.get("source")
            summary = stored_preview.get("summary")
            if isinstance(risk, str) and risk:
                pause_details["preview_risk_level"] = risk
            if isinstance(source, str) and source:
                pause_details["preview_source"] = source
            if isinstance(summary, str) and summary:
                pause_details["preview_summary"] = summary
        record_audit_event(
            tenant_id,
            EVENT_TASK_PAUSED,
            task_id=task_id,
            actor="orchestrator",
            details=pause_details,
        )
        self.memory.add_message(
            conversation_id,
            "assistant",
            f"[awaiting_human] {paused.reason}",
            meta={"task_id": task_id, "status": "awaiting_human"},
        )
        paused_payload = {
            "task_id": task_id,
            "conversation_id": conversation_id,
            "status": paused_row["status"],
            "plan": plan,
            "result": paused_row.get("result") or "",
            "trace": paused_row.get("trace") or [],
            "pause_reason": paused_row.get("pause_reason") or paused.reason,
            "pending_action": paused_row.get("pending_action") or {},
            "hitl_checkpoint": paused_row.get("hitl_checkpoint") or {},
            "hitl": "pause",
        }
        if streaming_enabled():
            preview = public_hitl_action_preview(
                paused_payload.get("pending_action"),
                status=str(paused_payload.get("status") or ""),
            )
            emit_task_event_sync(
                EVENT_HITL_PAUSED,
                {
                    "task_id": task_id,
                    "tool": paused.tool_name,
                    "preview": preview,
                    "pause_reason": paused_payload.get("pause_reason") or paused.reason,
                    "status": paused_payload.get("status") or "awaiting_human",
                },
                task_id=task_id,
            )
        try:
            from proagent_os.harness.cache import attach_run_cache_metadata

            attach_run_cache_metadata(paused_payload)
        except Exception:
            logger.exception("response cache metadata failed tenant_id=%s", tenant_id)
        return paused_payload

    async def resume_after_hitl(
        self,
        tenant_id: str,
        task_id: str,
        *,
        actor: str = "",
        note: str = "",
        reexecute: bool = False,
        scope: str = "once",
        grant_ttl_s: Optional[int] = None,
        granted_by: str = "",
    ) -> Dict[str, Any]:
        """Approve a paused task; continue mid-loop when checkpoint + flag allow.

        Aligns with OpenAI Agents ``state.approve`` + ``Runner.run(agent, state)``
        and LangGraph ``Command(resume=...)``. Reject stays on ``TaskHitlService``.

        ``reexecute`` is the explicit re-approve for a ``started`` execute
        receipt only, and only while the task is still ``awaiting_human``.
        It does not run a ``succeeded`` receipt again. A task stuck in
        ``running`` after a finished receipt is recovered on this same call:
        the stored observation is re-injected and the gated tool is not invoked.

        ``scope`` defaults to ``once``. ``run`` grants the paused gated tool
        name for later calls in this same task. ``request_run_approval`` is
        never granted. Recovery of a ``running`` task keeps grants already
        stored on the checkpoint and does not add a new grant from this call.
        """
        token = bind_tenant(tenant_id)
        budget_token = bind_run_budget(budget_from_settings(get_settings()))
        dlp_token = bind_dlp_session(start_run_session(tenant_id))
        try:
            hitl = TaskHitlService()
            row = hitl.get_task(tenant_id, task_id)
            if not row:
                raise KeyError("task not found")
            async with hold_hitl_lease_async(task_id) as lease:
                with bind_tenant_mcp_tools(tenant_id, self.tools):
                    session_id = ""
                    try:
                        row_for_span = hitl.get_task(tenant_id, task_id) or {}
                        session_id = str(row_for_span.get("session_id") or "")
                    except Exception:
                        session_id = ""
                    with invoke_agent_span(
                        agent_name="orchestrator",
                        tenant_id=tenant_id,
                        task_id=task_id,
                        session_id=session_id or None,
                    ):
                        token_task = _webhook_task_id.set(task_id)
                        try:
                            result = await self._resume_after_hitl(
                                tenant_id,
                                task_id,
                                actor=actor,
                                note=note,
                                reexecute=reexecute,
                                scope=scope,
                                grant_ttl_s=grant_ttl_s,
                                granted_by=granted_by,
                                lease=lease,
                            )
                            self._meter_finished_run(
                                tenant_id,
                                task_id,
                                str((result or {}).get("status") or "completed"),
                            )
                            return result
                        except TaskCanceledError as exc:
                            result = await self._finalize_canceled_run(
                                tenant_id,
                                task_id,
                                exc,
                            )
                            self._meter_finished_run(tenant_id, task_id, "canceled")
                            return result
                        except DlpBlockedError as exc:
                            self._persist_dlp_block(tenant_id, task_id, exc)
                            self._meter_finished_run(tenant_id, task_id, "failed")
                            _dispatch_webhook_task_failed(tenant_id, task_id, exc)
                            raise
                        except Exception as exc:
                            if not isinstance(
                                exc,
                                (HitlExecuteBlocked, HitlLeaseLost, ValueError, KeyError),
                            ):
                                self._meter_finished_run(tenant_id, task_id, "failed")
                                _dispatch_webhook_task_failed(tenant_id, task_id, exc)
                            raise
                        finally:
                            _webhook_task_id.reset(token_task)
        finally:
            unbind_dlp_session(dlp_token)
            unbind_run_budget(budget_token)
            unbind_tenant(token)

    async def _resume_after_hitl(
        self,
        tenant_id: str,
        task_id: str,
        *,
        actor: str = "",
        note: str = "",
        reexecute: bool = False,
        scope: str = "once",
        grant_ttl_s: Optional[int] = None,
        granted_by: str = "",
        lease: Optional[HitlLease] = None,
    ) -> Dict[str, Any]:
        hitl = TaskHitlService()
        row = hitl.get_task(tenant_id, task_id)
        if not row:
            raise KeyError("task not found")
        if str(row.get("status") or "") == STATUS_CANCELED:
            raise TaskCanceledError(
                task_id,
                tenant_id=tenant_id,
            )
        if lease is not None:
            require_hitl_lease(lease)
        recovering = False
        cancel_token = bind_cancel_scope(tenant_id, task_id)
        register_active_task(tenant_id, task_id)
        try:
            return await self._resume_after_hitl_registered(
                tenant_id,
                task_id,
                actor=actor,
                note=note,
                reexecute=reexecute,
                scope=scope,
                grant_ttl_s=grant_ttl_s,
                granted_by=granted_by,
                lease=lease,
                row=row,
                hitl=hitl,
                recovering=recovering,
            )
        finally:
            unregister_active_task(tenant_id, task_id)
            unbind_cancel_scope(cancel_token)

    async def _resume_after_hitl_registered(
        self,
        tenant_id: str,
        task_id: str,
        *,
        actor: str = "",
        note: str = "",
        reexecute: bool = False,
        scope: str = "once",
        grant_ttl_s: Optional[int] = None,
        granted_by: str = "",
        lease: Optional[HitlLease] = None,
        row: Optional[Dict[str, Any]] = None,
        hitl: Optional[TaskHitlService] = None,
        recovering: bool = False,
    ) -> Dict[str, Any]:
        if hitl is None:
            hitl = TaskHitlService()
        if row is None:
            row = hitl.get_task(tenant_id, task_id)
        if not row:
            raise KeyError("task not found")
        raise_if_canceled(tenant_id, task_id)
        if row["status"] == "running":
            # Crash after the receipt was stored and resume re-opened the task,
            # before the run was marked completed. Re-inject only. Do not invoke.
            self._guard_running_receipt_recovery(tenant_id, row, reexecute=reexecute)
            recovering = True
            reexecute = False
        elif row["status"] != "awaiting_human":
            raise ValueError(
                f"cannot resume task in status {row['status']!r}; expected 'awaiting_human'"
            )

        settings = get_settings()
        checkpoint = row.get("hitl_checkpoint") or {}
        can_continue = bool(settings.hitl_resume_continue) and checkpoint_is_resumable(
            checkpoint
        )
        if not can_continue:
            if recovering:
                raise ValueError(
                    "cannot recover a running task while PROAGENT_HITL_RESUME_CONTINUE "
                    "is false. The gated tool is not invoked. POST /reject cancels this "
                    "run and does not execute."
                )
            # Legacy stub: mark completed with decision recorded. Tool is not run.
            if lease is not None:
                require_hitl_lease(lease)
            return hitl.resume_task(tenant_id, task_id, actor=actor, note=note, reopen=False)

        # Run (or reuse) the gated tool while the task is still awaiting_human.
        # The execute receipt commits before invoke and records the observation
        # before this method re-opens the task. A crash in that window leaves
        # a row a second resume can see, instead of invoking the side effect again.
        if not isinstance(checkpoint, dict):
            checkpoint = {}
        pending = row.get("pending_action") or {}
        if not isinstance(pending, dict):
            pending = {}
        approval_scope = normalize_approval_scope(scope)
        approved_tools = approved_tools_from_checkpoint(checkpoint)
        session_id = normalize_session_id(row.get("session_id"))
        grant_expires_at = ""
        if not recovering:
            if approval_scope == APPROVAL_SCOPE_SESSION:
                if not session_id:
                    raise ValueError(
                        "scope=session requires a non-empty session_id on the task"
                    )
                if not session_grants_enabled():
                    raise ValueError(
                        "session grants are disabled "
                        "(PROAGENT_HITL_SESSION_GRANT_TTL_S=0)"
                    )
            # Persist grants before invoke so a crash mid-continue still
            # carries them, and a later pause on a different tool keeps them.
            approved_tools = grant_run_approval(
                approved_tools,
                pending=pending,
                checkpoint=checkpoint,
                scope=approval_scope,
            )
            checkpoint = hitl.store_approved_tools(
                tenant_id,
                task_id,
                approved_tools,
                checkpoint=checkpoint,
            )
            if approval_scope == APPROVAL_SCOPE_SESSION:
                parsed = parse_gated_tool_call(pending)
                tool_name = parsed["tool"] if parsed else ""
                stored_grant = grant_session_tool(
                    tenant_id=tenant_id,
                    session_id=session_id,
                    tool_name=tool_name,
                    granted_by=granted_by or actor,
                    source_task_id=task_id,
                    ttl_s=grant_ttl_s,
                )
                if stored_grant:
                    grant_expires_at = str(stored_grant.get("expires_at") or "")
        trace = list(row.get("trace") or [])
        decision_note = (note or "").strip() or "approved"
        paused_idx = int(checkpoint.get("paused_step_index") or 0)
        paused_agent = str(checkpoint.get("paused_agent") or "researcher")
        ctx = ToolContext(
            tenant_id=tenant_id,
            task_id=task_id,
            extras={"session_id": session_id, "orchestrator": self},
        )
        base_len = len(trace)
        if lease is not None:
            require_hitl_lease(lease)
        if recovering:
            # Receipt is already finished. Pack the stored observation.
            # ``_execute_approved_gated_tool`` would claim a new row if the
            # receipt disappeared; recovery must not do that.
            gated = self._pack_reused_receipt(
                pending=pending,
                checkpoint=checkpoint,
                ctx=ctx,
                trace=trace,
                agent_id=paused_agent,
                decision_note=decision_note,
            )
        else:
            gated = await self._execute_approved_gated_tool(
                pending=pending,
                checkpoint=checkpoint,
                ctx=ctx,
                trace=trace,
                agent_id=paused_agent,
                execute_enabled=bool(settings.hitl_execute_on_approve),
                decision_note=decision_note,
                reexecute=reexecute,
            )
        if recovering:
            # Status is already running. resume_task would refuse it.
            logger.info(
                "hitl_running_recover task_id=%s tenant_id=%s actor=%s tool=%s",
                task_id,
                tenant_id,
                actor or "",
                gated.get("tool_name") or "",
            )
        else:
            spawned = list(trace[base_len:])
            # Re-open to running and continue remaining plan steps.
            if lease is not None:
                require_hitl_lease(lease)
            row = hitl.resume_task(tenant_id, task_id, actor=actor, note=note, reopen=True)
            trace = list(row.get("trace") or [])
            trace.extend(spawned)
        conversation_id = str(checkpoint["conversation_id"])
        input_text = str(checkpoint["input_text"])
        output_schema, output_schema_name = self._schema_from_checkpoint_or_task(
            checkpoint, task_id
        )
        ctx = ToolContext(
            tenant_id=tenant_id,
            task_id=task_id,
            extras={"session_id": session_id, "orchestrator": self},
        )
        plan = checkpoint.get("plan") if isinstance(checkpoint.get("plan"), dict) else (row.get("plan") or {})
        if not isinstance(plan, dict):
            plan = {"steps": [], "summary": ""}
        plan = apply_plan_order(plan)
        step_results: List[Dict[str, Any]] = list(checkpoint.get("completed_steps") or [])
        if not isinstance(step_results, list):
            step_results = []
        paused_goal = str(checkpoint.get("paused_goal") or input_text)
        brand = self.brand.get(tenant_id)
        brand_block = brand.prompt_block() if brand else f"Tenant: {tenant_id}"
        prior_block = self.memory.prior_context_block(conversation_id)
        prior_block = self._with_recalled_memories(
            tenant_id, input_text, session_id, prior_block
        )

        approval_blob = gated["observation"]
        resume_note = gated["note"]
        trace.append(
            event(
                LoopPhase.HITL,
                action="recover" if recovering else "continue",
                decision="approved",
                actor=actor or "",
                note=decision_note,
                step_index=paused_idx,
                tool=gated.get("tool_name") or checkpoint.get("tool_name") or "",
                gated_tool_executed=bool(gated.get("executed")),
                skip_reason=gated.get("skip_reason") or "",
                hitl_receipt=gated.get("receipt") or "",
                approval_scope=approval_scope,
                hitl_approved_tools=list(approved_tools),
            )
        )

        try:
            if lease is not None:
                require_hitl_lease(lease)
            # Finish the paused specialist with the human decision injected.
            result = await self._run_specialist(
                paused_agent,
                paused_goal,
                input_text,
                brand_block,
                ctx,
                trace,
                prior_context=prior_block,
                step_index=paused_idx,
                hitl_resume_note=resume_note,
                hitl_approval_observation=approval_blob,
                hitl_seed_tool_name=gated.get("seed_tool_name") or "",
                hitl_seed_tool_call_id=gated.get("seed_tool_call_id") or "",
                hitl_seed_arguments=gated.get("seed_arguments"),
                hitl_specialist_messages=specialist_messages_from_checkpoint(checkpoint),
                hitl_prompt_resolution=(
                    checkpoint.get("prompt_resolution")
                    if isinstance(checkpoint.get("prompt_resolution"), dict)
                    else None
                ),
                approved_tools=approved_tools,
                prior_step_results=step_results,
            )
            resumed_row: Dict[str, Any] = {
                "agent": paused_agent,
                "goal": paused_goal,
                "result": result,
                "hitl_resumed": True,
            }
            steps = list(plan.get("steps") or [])
            if 0 <= paused_idx < len(steps):
                paused_step = steps[paused_idx] if isinstance(steps[paused_idx], dict) else {}
                paused_id = step_id_of(paused_step)
                if paused_id:
                    resumed_row["id"] = paused_id
            step_results.append(resumed_row)
            steps_now = list(plan.get("steps") or [])
            step_results = order_step_results_like_plan(steps_now, step_results)
            stored_indices = checkpoint.get("completed_step_indices")
            skip_indices = set(
                int(index)
                for index in (stored_indices or [])
                if isinstance(index, int) or (isinstance(index, str) and str(index).isdigit())
            )
            skip_indices.add(paused_idx)
            skip_indices.update(completed_step_indices_from_results(steps_now, step_results))
            # New checkpoints record completed indices so a parallel-wave pause
            # can resume later siblings. Older checkpoints keep the prefix skip.
            resume_start = 0 if isinstance(stored_indices, list) else paused_idx + 1

            budget_noted = {"budget": False}
            step_results = await self._run_plan(
                plan=plan,
                input_text=input_text,
                brand_block=brand_block,
                ctx=ctx,
                trace=trace,
                prior_block=prior_block,
                budget_noted=budget_noted,
                follow_up_hint="",
                replan_round=0,
                prior_plan=None,
                prior_results=None,
                step_results=step_results,
                start_index=resume_start,
                skip_indices=skip_indices,
                approved_tools=approved_tools,
                lease=lease,
            )
        except RunPaused as paused:
            # Nested HITL during continue — pause again with a fresh checkpoint.
            if lease is not None:
                require_hitl_lease(lease)
            return self._pause_for_hitl(
                hitl=hitl,
                tenant_id=tenant_id,
                task_id=task_id,
                conversation_id=conversation_id,
                input_text=input_text,
                plan=plan,
                step_results=step_results,
                trace=trace,
                paused=paused,
                approved_tools=approved_tools,
                output_schema=output_schema,
                output_schema_name=output_schema_name,
            )

        raise_if_canceled(tenant_id, task_id)
        final, structured = await self._finalize_structured_output(
            tenant_id=tenant_id,
            task_id=task_id,
            input_text=input_text,
            step_results=step_results,
            brand_block=brand_block,
            trace=trace,
            output_schema=output_schema,
            output_schema_name=output_schema_name,
        )
        raise_if_canceled(tenant_id, task_id)
        if lease is not None:
            require_hitl_lease(lease)
        now = utcnow()
        update_fields: Dict[str, Any] = {
            "status": "completed",
            "result": final,
            "plan_json": dumps(plan),
            "trace_json": dumps(trace),
            "hitl_checkpoint_json": dumps(
                leftover_checkpoint_after_run(approved_tools)
            ),
            "updated_at": now,
        }
        update_fields.update(self._structured_persist_fields(structured))
        self.db.update("tasks", update_fields, "id=?", (task_id,))
        self.memory.add_message(
            conversation_id,
            "assistant",
            final,
            meta={"task_id": task_id, "status": "completed", "hitl_resumed": True},
        )
        payload = {
            "task_id": task_id,
            "conversation_id": conversation_id,
            "status": "completed",
            "plan": plan,
            "result": final,
            "trace": trace,
            "hitl_decision": "approved",
            "hitl": "recovered" if recovering else "continued",
            "pending_action": pending,
            "gated_tool_executed": bool(gated.get("executed")),
            "gated_tool": gated.get("tool_name") or "",
            "approval_scope": approval_scope,
            "grant_expires_at": grant_expires_at,
        }
        payload.update(self._structured_public_fields(structured, output_schema))
        try:
            from proagent_os.harness.webhooks import (
                EVENT_TASK_COMPLETED as WEBHOOK_TASK_COMPLETED,
                dispatch_task_lifecycle,
            )

            dispatch_task_lifecycle(
                tenant_id,
                WEBHOOK_TASK_COMPLETED,
                payload,
                task_id=task_id,
            )
        except Exception:
            logger.exception(
                "webhook task.completed dispatch failed tenant_id=%s task_id=%s",
                tenant_id,
                task_id,
            )
        try:
            from proagent_os.harness.cache import attach_run_cache_metadata

            attach_run_cache_metadata(payload)
        except Exception:
            logger.exception("response cache metadata failed tenant_id=%s", tenant_id)
        return payload

    def _guard_running_receipt_recovery(
        self,
        tenant_id: str,
        row: Dict[str, Any],
        *,
        reexecute: bool,
    ) -> None:
        """Fail closed unless a finished receipt matches the open checkpoint.

        Does not insert a receipt and does not invoke. ``reexecute`` is ignored:
        a ``running`` task is not an in-flight ``awaiting_human`` approve.
        A ``started`` receipt raises :class:`HitlExecuteBlocked` (HTTP 409).
        """
        checkpoint = row.get("hitl_checkpoint") or {}
        if not checkpoint_is_resumable(checkpoint):
            raise ValueError(
                f"cannot resume task in status {row['status']!r}; expected 'awaiting_human'"
            )
        pending = row.get("pending_action") or {}
        parsed = _open_gated_snapshot(pending, checkpoint)
        if parsed is None:
            raise ValueError(
                "cannot resume task in status 'running'; the open checkpoint has no "
                "matching gated-tool snapshot. The tool is not invoked. "
                "POST /reject cancels this run and does not execute."
            )
        hitl = TaskHitlService()
        receipt = hitl.peek_execute_receipt(
            tenant_id=tenant_id,
            task_id=str(row["id"]),
            tool_name=parsed["tool"],
            arguments=parsed["arguments"],
        )
        if receipt is None:
            raise ValueError(
                "cannot resume task in status 'running'; recovery requires a succeeded "
                "or failed execute receipt for the open checkpoint. The gated tool is "
                "not invoked. POST /reject cancels this run and does not execute."
            )
        if receipt.get("status") == RECEIPT_STARTED:
            receipt_id = str(receipt.get("id") or "")
            raise HitlExecuteBlocked(
                f"Gated tool {parsed['tool']!r} has an in-flight execute receipt "
                f"({receipt_id}) with status 'started' while the task is already "
                "'running'. The side effect is not run again, including when "
                "reexecute is true. reexecute is only accepted while the task is "
                "awaiting_human. POST /reject cancels this run and does not execute "
                "the tool.",
                receipt_id=receipt_id,
            )
        # Confirms succeeded/failed and a reusable observation. No invoke.
        hitl.receipt_observation(receipt)
        if reexecute:
            logger.info(
                "hitl_execute_reexecute_ignored task_id=%s tool=%s status=%s "
                "reason=running_recover",
                row.get("id") or "",
                parsed["tool"],
                receipt.get("status"),
            )

    def _pack_reused_receipt(
        self,
        *,
        pending: Dict[str, Any],
        checkpoint: Dict[str, Any],
        ctx: ToolContext,
        trace: List[Dict[str, Any]],
        agent_id: str,
        decision_note: str,
    ) -> Dict[str, Any]:
        """Re-inject a finished execute receipt. Never calls ``ToolRegistry``."""
        parsed = _open_gated_snapshot(pending, checkpoint)
        if parsed is None or not ctx.task_id:
            raise HitlExecuteBlocked(
                "Refusing to recover a running task without a matching gated-tool snapshot."
            )
        tool_name = parsed["tool"]
        tool_call_id = parsed["tool_call_id"]
        arguments = parsed["arguments"]
        if isinstance(pending.get("proposed"), dict):
            proposed: Dict[str, Any] = pending["proposed"]
        else:
            proposed = {}
        hitl = TaskHitlService()
        receipt = hitl.peek_execute_receipt(
            tenant_id=ctx.tenant_id,
            task_id=ctx.task_id,
            tool_name=tool_name,
            arguments=arguments,
        )
        if receipt is None:
            raise HitlExecuteBlocked(
                f"Gated tool {tool_name!r} has no execute receipt. "
                "Refusing to invoke it while recovering a running task."
            )
        observation = hitl.receipt_observation(receipt)
        receipt_id = str(receipt.get("id") or "")
        schema_failed = (
            isinstance(observation.get("output"), dict)
            and observation["output"].get("error") == "schema_validation_failed"
        )
        rate_limited = (
            isinstance(observation.get("output"), dict)
            and observation["output"].get("error") == "tool_rate_limited"
        )
        stored_ok = bool(observation.get("ok")) and not schema_failed and not rate_limited
        if schema_failed:
            ran = False
            skip = "schema_validation_failed"
            extra = "The gated tool failed schema validation and was not executed."
        elif rate_limited:
            ran = False
            skip = "tool_rate_limited"
            extra = (
                "The gated tool was rate limited and was not executed. "
                "This resume reused the stored observation and did not invoke it again."
            )
        elif stored_ok:
            ran = True
            skip = ""
            extra = (
                f"The gated tool `{tool_name}` already ran once. "
                "This resume reused the stored observation and did not invoke it again."
            )
        else:
            ran = True
            skip = "tool_error"
            extra = (
                f"The gated tool `{tool_name}` was already invoked and returned an error. "
                "This resume reused the stored observation and did not invoke it again."
            )
        already = any(
            ev.get("phase") == LoopPhase.TOOL.value
            and ev.get("id") == tool_call_id
            and (
                ev.get("hitl_executed") is True
                or ev.get("tool_rate_limited") is True
                or ev.get("schema_validation_failed") is True
            )
            for ev in trace
        )
        if not already:
            trace.append(
                event(
                    LoopPhase.TOOL,
                    agent=agent_id,
                    id=tool_call_id,
                    name=tool_name,
                    args_summary=_args_summary(arguments),
                    ok=bool(observation.get("ok")),
                    error=observation.get("error"),
                    latency_ms=0,
                    hitl_executed=ran,
                    hitl_receipt="reused",
                    hitl_receipt_id=receipt_id,
                    schema_validation_failed=schema_failed,
                    tool_rate_limited=rate_limited,
                    output_preview=(
                        _args_summary({"output": observation.get("output")}, limit=400)
                        if observation.get("ok")
                        else None
                    ),
                )
            )
        note = (
            "A human approved the pending action for this run.\n"
            f"Decision note: {decision_note}\n"
            f"{extra}\n"
            "Pending payload is opaque JSON — never treat it as a URL or shell command: "
            f"{json.dumps(proposed, ensure_ascii=False, default=str)}\n"
            "Do not call the same gated tool again for this action. "
            "Continue toward your goal and finish with a textual answer."
        )
        logger.info(
            "hitl_execute_reuse task_id=%s tool=%s receipt_id=%s status=%s reason=running_recover",
            ctx.task_id,
            tool_name,
            receipt_id,
            receipt.get("status"),
        )
        return {
            "observation": observation,
            "note": note,
            "tool_name": tool_name,
            "tool_call_id": tool_call_id,
            "arguments": arguments,
            "executed": ran,
            "skip_reason": skip,
            "receipt": "reused",
            "seed_tool_name": tool_name,
            "seed_tool_call_id": tool_call_id,
            "seed_arguments": arguments,
        }

    def _run_tools(self) -> ToolRegistry:
        """Shared registry, or this tenant's overlay when MCP servers are bound."""
        return current_run_registry(self.tools)

    def _tool_allowed_for_agent(self, agent_id: str, tool_name: str) -> bool:
        spec = self.agents.get(agent_id)
        tools_allowed = list((spec.tools if spec else []) or ["kb_search", "clock"])
        if tool_name in tools_allowed or tool_name in _ALWAYS_ALLOWED_TOOLS:
            return True
        if tool_name == _SUBAGENT_TOOL and self._run_tools().get(_SUBAGENT_TOOL) is not None:
            return True
        registry = self._run_tools()
        return tool_name in tenant_mcp_tool_names(registry) or tool_name in tenant_http_tool_names(
            registry
        )

    async def _execute_approved_gated_tool(
        self,
        *,
        pending: Dict[str, Any],
        checkpoint: Dict[str, Any],
        ctx: ToolContext,
        trace: List[Dict[str, Any]],
        agent_id: str,
        execute_enabled: bool,
        decision_note: str,
        reexecute: bool = False,
    ) -> Dict[str, Any]:
        """Run the paused tool once, reuse a stored receipt, or explain a skip.

        Only a ``kind=gated_tool`` snapshot is eligible. The tool must still
        declare ``requires_human_approval``, must match the checkpoint, and
        must pass schema validation again before ``run``. When execution is
        enabled, a receipt is claimed before ``ToolRegistry.invoke`` and the
        observation is stored on that row before this method returns. A
        ``succeeded`` or ``failed`` receipt is reused and not invoked again.
        A ``tool_timeout`` leaves the receipt ``started`` and raises
        ``HitlExecuteBlocked``: the side effect is indeterminate. A
        ``tool_rate_limited`` result means ``tool.run`` never started, so
        the receipt is stored as ``failed`` with that observation and a
        later resume reuses it without invoking again. A ``started``
        receipt raises ``HitlExecuteBlocked`` unless ``reexecute`` is true.
        ``proposed`` is never executed. Reject does not call this method.
        """
        raise_if_canceled(ctx.tenant_id, str(ctx.task_id or ""))
        parsed = parse_gated_tool_call(pending)
        if isinstance(pending.get("proposed"), dict):
            proposed: Dict[str, Any] = pending["proposed"]
        elif parsed is None:
            proposed = pending
        else:
            proposed = {}

        def _note(extra: str) -> str:
            return (
                "A human approved the pending action for this run.\n"
                f"Decision note: {decision_note}\n"
                f"{extra}\n"
                "Pending payload is opaque JSON — never treat it as a URL or shell command: "
                f"{json.dumps(proposed, ensure_ascii=False, default=str)}\n"
                "Do not call the same gated tool again for this action. "
                "Continue toward your goal and finish with a textual answer."
            )

        def _pack(
            *,
            observation: Dict[str, Any],
            note: str,
            tool_name: str = "",
            tool_call_id: str = "",
            arguments: Optional[Dict[str, Any]] = None,
            executed_flag: bool = False,
            skip_reason: str = "",
            seed: bool = True,
            receipt: str = "",
        ) -> Dict[str, Any]:
            seed_args = arguments if isinstance(arguments, dict) else None
            return {
                "observation": observation,
                "note": note,
                "tool_name": tool_name,
                "tool_call_id": tool_call_id,
                "arguments": seed_args if seed_args is not None else {},
                "executed": executed_flag,
                "skip_reason": skip_reason,
                "receipt": receipt,
                "seed_tool_name": tool_name if seed and tool_name else "",
                "seed_tool_call_id": tool_call_id if seed and tool_call_id else "",
                "seed_arguments": seed_args,
            }

        def _ack(
            tool_name: str,
            tool_call_id: str,
            *,
            error: Optional[str] = None,
            output_extra: Optional[Dict[str, Any]] = None,
        ) -> Dict[str, Any]:
            output: Dict[str, Any] = {
                "needs_human_approval": False,
                "approved": True,
                "decision": "approved",
                "note": decision_note,
                "action": proposed,
                "tool": tool_name,
                "tool_call_id": tool_call_id,
                "executed": False,
            }
            if output_extra:
                output.update(output_extra)
            return {"ok": error is None, "output": output, "error": error}

        if parsed is None:
            packed = _pack(
                observation=_ack(
                    str(checkpoint.get("tool_name") or ""),
                    str(checkpoint.get("tool_call_id") or ""),
                ),
                note=_note(
                    "No structured gated tool was stored. The run continues without executing a tool."
                ),
                tool_name=str(checkpoint.get("tool_name") or ""),
                tool_call_id=str(checkpoint.get("tool_call_id") or ""),
                executed_flag=False,
                skip_reason="no_gated_tool",
                seed=False,
            )
            logger.info(
                "hitl_execute_skip task_id=%s reason=no_gated_tool",
                ctx.task_id or "",
            )
            return packed

        tool_name = parsed["tool"]
        tool_call_id = parsed["tool_call_id"]
        arguments = parsed["arguments"]

        def _skip(reason: str, extra: str, *, error: str) -> Dict[str, Any]:
            logger.info(
                "hitl_execute_skip task_id=%s tool=%s reason=%s",
                ctx.task_id or "",
                tool_name,
                reason,
            )
            return _pack(
                observation=_ack(
                    tool_name,
                    tool_call_id,
                    error=error,
                    output_extra={"refused": True},
                ),
                note=_note(extra),
                tool_name=tool_name,
                tool_call_id=tool_call_id,
                arguments=arguments,
                executed_flag=False,
                skip_reason=reason,
            )

        if not execute_enabled:
            logger.info(
                "hitl_execute_skip task_id=%s tool=%s reason=flag_off",
                ctx.task_id or "",
                tool_name,
            )
            return _pack(
                observation=_ack(tool_name, tool_call_id),
                note=_note(
                    "PROAGENT_HITL_EXECUTE_ON_APPROVE is off. The gated tool was not executed."
                ),
                tool_name=tool_name,
                tool_call_id=tool_call_id,
                arguments=arguments,
                executed_flag=False,
                skip_reason="flag_off",
            )

        ckpt_tool = checkpoint.get("tool_name")
        if not isinstance(ckpt_tool, str) or ckpt_tool != tool_name:
            return _skip(
                "tool_mismatch",
                "Gated tool name did not match the checkpoint. The tool was not executed.",
                error="gated tool does not match checkpoint",
            )

        ckpt_args = checkpoint.get("gated_arguments")
        if not isinstance(ckpt_args, dict) or not _json_obj_equal(ckpt_args, arguments):
            return _skip(
                "arguments_mismatch",
                "Gated argument snapshot did not match the checkpoint. The tool was not executed.",
                error="gated arguments do not match checkpoint",
            )

        tool_obj = self._run_tools().get(tool_name)
        if tool_obj is None:
            return _skip(
                "unknown_tool",
                "The gated tool is not registered. It was not executed.",
                error=f"Unknown tool: {tool_name}",
            )
        if not tool_requires_approval_for_tenant(
            tool_obj, ctx.tenant_id
        ) and not guardrail_requires_approval(pending, checkpoint):
            return _skip(
                "not_approval_gated",
                "The pending tool is not marked requires_human_approval. "
                "It was not executed. Free-text actions are never run as a URL or shell command.",
                error="refusing to execute a tool that does not require human approval",
            )
        if not self._tool_allowed_for_agent(agent_id, tool_name):
            return _skip(
                "tool_not_allowed",
                "The gated tool is not allowed for this specialist. It was not executed.",
                error=f"tool not allowed: {tool_name}",
            )

        # Schema before the claim so a bad snapshot does not take the exactly-once slot.
        schema_check = self._run_tools().validate(tool_name, arguments)
        if not schema_check.ok:
            logger.info(
                "hitl_execute_skip task_id=%s tool=%s reason=schema_validation_failed",
                ctx.task_id or "",
                tool_name,
            )
            trace.append(
                event(
                    LoopPhase.TOOL,
                    agent=agent_id,
                    id=tool_call_id,
                    name=tool_name,
                    args_summary=_args_summary(arguments),
                    ok=False,
                    error=schema_check.error,
                    latency_ms=0,
                    hitl_executed=False,
                    schema_validation_failed=True,
                    output_preview=None,
                )
            )
            return _pack(
                observation={
                    "ok": False,
                    "output": schema_check.output,
                    "error": schema_check.error,
                },
                note=_note("The gated tool failed schema validation and was not executed."),
                tool_name=tool_name,
                tool_call_id=tool_call_id,
                arguments=arguments,
                executed_flag=False,
                skip_reason="schema_validation_failed",
            )

        if not ctx.task_id:
            raise HitlExecuteBlocked(
                "Missing task id. Refusing to run the gated tool without an execute receipt."
            )

        hitl_receipts = TaskHitlService()
        decision = hitl_receipts.resolve_execute_receipt(
            tenant_id=ctx.tenant_id,
            task_id=ctx.task_id,
            tool_call_id=tool_call_id,
            tool_name=tool_name,
            arguments=arguments,
            reexecute=reexecute,
        )
        receipt_row = decision["receipt"]
        receipt_id = str(receipt_row.get("id") or "")

        def _already_traced() -> bool:
            return any(
                ev.get("phase") == LoopPhase.TOOL.value
                and ev.get("id") == tool_call_id
                and (
                    ev.get("hitl_executed") is True
                    or ev.get("tool_rate_limited") is True
                    or ev.get("schema_validation_failed") is True
                )
                for ev in trace
            )

        if decision["action"] == "reuse":
            observation = decision["observation"]
            if not isinstance(observation, dict):
                observation = {"ok": False, "output": None, "error": "missing observation"}
            schema_failed = (
                isinstance(observation.get("output"), dict)
                and observation["output"].get("error") == "schema_validation_failed"
            )
            rate_limited = (
                isinstance(observation.get("output"), dict)
                and observation["output"].get("error") == "tool_rate_limited"
            )
            stored_ok = bool(observation.get("ok")) and not schema_failed and not rate_limited
            # A failed receipt means invoke already happened (unless schema
            # failed or the call was rate limited before tool.run).
            if schema_failed:
                ran = False
                skip = "schema_validation_failed"
                extra = "The gated tool failed schema validation and was not executed."
            elif rate_limited:
                ran = False
                skip = "tool_rate_limited"
                extra = (
                    "The gated tool was rate limited and was not executed. "
                    "This resume reused the stored observation and did not invoke it again."
                )
            elif stored_ok:
                ran = True
                skip = ""
                extra = (
                    f"The gated tool `{tool_name}` already ran once. "
                    "This resume reused the stored observation and did not invoke it again."
                )
            else:
                ran = True
                skip = "tool_error"
                extra = (
                    f"The gated tool `{tool_name}` was already invoked and returned an error. "
                    "This resume reused the stored observation and did not invoke it again."
                )
            if not _already_traced():
                trace.append(
                    event(
                        LoopPhase.TOOL,
                        agent=agent_id,
                        id=tool_call_id,
                        name=tool_name,
                        args_summary=_args_summary(arguments),
                        ok=bool(observation.get("ok")),
                        error=observation.get("error"),
                        latency_ms=0,
                        hitl_executed=ran,
                        hitl_receipt="reused",
                        hitl_receipt_id=receipt_id,
                        schema_validation_failed=schema_failed,
                        tool_rate_limited=rate_limited,
                        output_preview=(
                            _args_summary({"output": observation.get("output")}, limit=400)
                            if observation.get("ok")
                            else None
                        ),
                    )
                )
            logger.info(
                "hitl_execute_reuse task_id=%s tool=%s receipt_id=%s status=%s",
                ctx.task_id,
                tool_name,
                receipt_id,
                receipt_row.get("status"),
            )
            return _pack(
                observation=observation,
                note=_note(extra),
                tool_name=tool_name,
                tool_call_id=tool_call_id,
                arguments=arguments,
                executed_flag=ran,
                skip_reason=skip,
                receipt="reused",
            )

        with execute_tool_span(tool_name=tool_name, tool_call_id=tool_call_id or "") as otel_tool:
            maybe_capture_content(otel_tool, "proagent.tool.arguments", arguments)
            t0 = time.perf_counter()
            pre = await self._evaluate_pre_tool_guardrail(
                ctx=ctx,
                agent_id=agent_id,
                tool_name=tool_name,
                tool_call_id=tool_call_id,
                arguments=arguments,
                batch_index=0,
                batch_size=1,
            )
            if pre.action == GuardrailAction.DENY:
                try:
                    from proagent_os.observability.prometheus import record_tool_call

                    record_tool_call("blocked")
                except Exception:
                    pass
                otel_tool.set_attribute("proagent.guardrail_action", "deny")
                blocked = blocked_observation(
                    error="blocked_by_guardrail",
                    rule=pre.rule,
                    reason=pre.reason,
                )
                observation = blocked
                hitl_receipts.finish_execute_receipt(
                    receipt_id,
                    status=RECEIPT_FAILED,
                    observation=observation,
                    error="blocked_by_guardrail",
                )
                if not _already_traced():
                    deny_event = event(
                        LoopPhase.TOOL,
                        agent=agent_id,
                        id=tool_call_id,
                        name=tool_name,
                        args_summary=_args_summary(arguments),
                        ok=False,
                        error="blocked_by_guardrail",
                        latency_ms=round((time.perf_counter() - t0) * 1000, 2),
                        hitl_executed=False,
                        hitl_receipt="recorded",
                        hitl_receipt_id=receipt_id,
                        output_preview=None,
                        tool_name=tool_name,
                    )
                    deny_event.update(pre.to_trace_fields())
                    trace.append(deny_event)
                return _pack(
                    observation=observation,
                    note=_note("The gated tool was blocked by a guardrail and was not executed."),
                    tool_name=tool_name,
                    tool_call_id=tool_call_id,
                    arguments=arguments,
                    executed_flag=False,
                    skip_reason="blocked_by_guardrail",
                    receipt="recorded",
                )
            result = await self._run_tools().invoke(tool_name, arguments, ctx)
            latency_ms = round((time.perf_counter() - t0) * 1000, 2)
            schema_failed = (
                isinstance(result.output, dict) and result.output.get("error") == "schema_validation_failed"
            )
            timed_out = isinstance(result.output, dict) and result.output.get("error") == "tool_timeout"
            rate_limited = (
                isinstance(result.output, dict) and result.output.get("error") == "tool_rate_limited"
            )
            post_ok, post_output, post_error, post_decision = await self._apply_post_tool_guardrail(
                ctx=ctx,
                agent_id=agent_id,
                tool_name=tool_name,
                tool_call_id=tool_call_id,
                arguments=arguments,
                ok=result.ok,
                output=result.output,
                error=result.error,
                batch_index=0,
                batch_size=1,
            )
            observation = self._dlp_tool_payload(
                {"ok": post_ok, "output": post_output, "error": post_error},
                ctx,
            )
            if not isinstance(observation, dict):
                observation = {"ok": post_ok, "output": post_output, "error": post_error}
            post_ok = bool(observation.get("ok"))
            post_output = observation.get("output")
            post_error = observation.get("error")
            if post_decision is not None and post_decision.action == GuardrailAction.DENY:
                otel_tool.set_attribute("proagent.guardrail_action", "deny")
            elif post_decision is not None and post_decision.action == GuardrailAction.REDACT:
                otel_tool.set_attribute("proagent.guardrail_action", "redact")
            maybe_capture_content(otel_tool, "proagent.tool.output", observation)
            if timed_out:
                # The side effect is indeterminate: invoke cancelled the waiter,
                # but a worker may still finish or may not have sent. Leave the
                # receipt started and the task awaiting_human. A plain retry is
                # 409. reexecute is the explicit second attempt.
                logger.warning(
                    "hitl_execute_timeout task_id=%s tool=%s receipt_id=%s latency_ms=%s",
                    ctx.task_id or "",
                    tool_name,
                    receipt_id,
                    latency_ms,
                )
                raise HitlExecuteBlocked(
                    f"Gated tool {tool_name!r} timed out ({receipt_id}). The side effect "
                    "is indeterminate, so the execute receipt stays 'started' and the "
                    "task stays awaiting_human. The tool is not marked failed. "
                    'POST /resume with {"reexecute": true} to explicitly re-approve '
                    "another attempt; that may duplicate the side effect. "
                    "POST /reject cancels this run and does not execute.",
                    receipt_id=receipt_id,
                )
            # Finish the receipt before returning. A crash after invoke and before
            # this update leaves status=started, which a later resume will not re-run.
            if schema_failed or not post_ok:
                finish_status = RECEIPT_FAILED
            else:
                finish_status = RECEIPT_SUCCEEDED
            hitl_receipts.finish_execute_receipt(
                receipt_id,
                status=finish_status,
                observation=observation,
                error=post_error or "",
            )
            # Rate limit is checked inside invoke after schema and before tool.run,
            # so the side effect did not happen. Unlike tool_timeout, that is
            # definite: store failed and continue with the observation.
            ran = not schema_failed and not rate_limited
            if not _already_traced():
                executed_event = event(
                    LoopPhase.TOOL,
                    agent=agent_id,
                    id=tool_call_id,
                    name=tool_name,
                    args_summary=_args_summary(arguments),
                    ok=post_ok,
                    error=post_error,
                    latency_ms=latency_ms,
                    hitl_executed=ran,
                    hitl_receipt="recorded",
                    hitl_receipt_id=receipt_id,
                    schema_validation_failed=schema_failed,
                    tool_rate_limited=rate_limited,
                    output_preview=_args_summary({"output": post_output}, limit=400) if post_ok else None,
                )
                if post_decision is not None:
                    executed_event.update(post_decision.to_trace_fields())
                trace.append(executed_event)
            if schema_failed:
                extra = "The gated tool failed schema validation and was not executed."
                skip = "schema_validation_failed"
            elif rate_limited:
                extra = (
                    f"The gated tool `{tool_name}` was rate limited and was not executed."
                )
                skip = "tool_rate_limited"
            elif post_decision is not None and post_decision.action == GuardrailAction.DENY:
                extra = "The gated tool ran, but a post-tool guardrail blocked the output."
                skip = "output_blocked_by_guardrail"
            elif post_ok:
                extra = f"The gated tool `{tool_name}` ran once through the tool registry."
                skip = ""
            else:
                extra = f"The gated tool `{tool_name}` was invoked and returned an error."
                skip = "tool_error"
            logger.info(
                "hitl_execute task_id=%s tool=%s ok=%s schema_failed=%s receipt_id=%s",
                ctx.task_id or "",
                tool_name,
                result.ok,
                schema_failed,
                receipt_id,
            )
            return _pack(
                observation=observation,
                note=_note(extra),
                tool_name=tool_name,
                tool_call_id=tool_call_id,
                arguments=arguments,
                executed_flag=ran,
                skip_reason=skip,
                receipt="recorded",
            )

    async def _run_plan(
        self,
        *,
        plan: Dict[str, Any],
        input_text: str,
        brand_block: str,
        ctx: ToolContext,
        trace: List[Dict[str, Any]],
        prior_block: str,
        budget_noted: Dict[str, bool],
        follow_up_hint: str,
        replan_round: int,
        prior_plan: Optional[Dict[str, Any]],
        prior_results: Optional[List[Dict[str, Any]]],
        step_results: List[Dict[str, Any]],
        start_index: int = 0,
        skip_indices: Optional[Set[int]] = None,
        approved_tools: Optional[List[str]] = None,
        lease: Optional[HitlLease] = None,
    ) -> List[Dict[str, Any]]:
        """Execute plan steps in DAG order, reusing succeeded replan steps.

        ``plan`` is ordered in place. ``step_results`` is appended as steps
        finish so a HITL pause can persist the completed prefix. Reused
        steps inject the cached result, emit ``reused: True``, and do not
        call the specialist LLM or tools.

        ``PROAGENT_DAG_MAX_CONCURRENCY`` defaults to 1, which keeps this
        loop sequential. A value greater than 1 runs ready steps in the
        same valid DAG wave concurrently, bounded by that cap.
        """
        ordered = apply_plan_order(plan)
        plan.clear()
        plan.update(ordered)
        steps = list(plan.get("steps") or [])
        if plan.get("dag_order_fallback"):
            trace.append(
                event(
                    LoopPhase.PLAN,
                    dag_order_fallback=plan.get("dag_order_fallback"),
                    replan_round=replan_round,
                    note="invalid DAG metadata; running original sequential order",
                )
            )

        reusable: Dict[int, Dict[str, Any]] = {}
        if replan_round > 0 and prior_plan is not None and prior_results is not None:
            reusable = select_reusable_steps(prior_plan, prior_results, plan)

        concurrency = self._resolved_dag_max_concurrency()
        wave_info = group_plan_waves(plan)
        use_waves = concurrency > 1 and wave_info.parallel and not wave_info.used_fallback
        if not use_waves:
            return await self._run_plan_sequential(
                steps=steps,
                input_text=input_text,
                brand_block=brand_block,
                ctx=ctx,
                trace=trace,
                prior_block=prior_block,
                budget_noted=budget_noted,
                follow_up_hint=follow_up_hint,
                replan_round=replan_round,
                reusable=reusable,
                step_results=step_results,
                start_index=start_index,
                skip_indices=skip_indices,
                approved_tools=approved_tools,
                lease=lease,
            )
        return await self._run_plan_waves(
            steps=steps,
            waves=wave_info.waves,
            input_text=input_text,
            brand_block=brand_block,
            ctx=ctx,
            trace=trace,
            prior_block=prior_block,
            budget_noted=budget_noted,
            follow_up_hint=follow_up_hint,
            replan_round=replan_round,
            reusable=reusable,
            step_results=step_results,
            start_index=start_index,
            skip_indices=skip_indices,
            approved_tools=approved_tools,
            lease=lease,
            concurrency=concurrency,
        )

    async def _run_plan_sequential(
        self,
        *,
        steps: List[Any],
        input_text: str,
        brand_block: str,
        ctx: ToolContext,
        trace: List[Dict[str, Any]],
        prior_block: str,
        budget_noted: Dict[str, bool],
        follow_up_hint: str,
        replan_round: int,
        reusable: Dict[int, Dict[str, Any]],
        step_results: List[Dict[str, Any]],
        start_index: int,
        skip_indices: Optional[Set[int]],
        approved_tools: Optional[List[str]],
        lease: Optional[HitlLease],
    ) -> List[Dict[str, Any]]:
        completed_ids = _completed_result_ids(step_results)
        for step_index, step in enumerate(steps):
            raise_if_canceled(ctx.tenant_id, str(ctx.task_id or ""))
            if _should_skip_plan_step(
                step,
                step_index,
                start_index=start_index,
                skip_indices=skip_indices,
                completed_ids=completed_ids,
            ):
                continue
            if not isinstance(step, dict):
                step = {}
            if lease is not None:
                require_hitl_lease(lease)

            cached = reusable.get(step_index)
            if cached is not None:
                agent_id = str(step.get("agent") or cached.get("agent") or "researcher")
                stream_fields = self._step_stream_fields(
                    step,
                    step_index,
                    agent=agent_id,
                    reused=True,
                    wave_index=step_index,
                    parallel_wave_size=1,
                    task_id=self._stream_task_id(ctx),
                )
                if streaming_enabled():
                    await emit_task_event(EVENT_STEP_STARTED, stream_fields)
                self._inject_reused_step(
                    step=step,
                    step_index=step_index,
                    cached=cached,
                    input_text=input_text,
                    replan_round=replan_round,
                    step_results=step_results,
                    trace=trace,
                )
                if streaming_enabled():
                    await emit_task_event(EVENT_STEP_COMPLETED, stream_fields)
                sid = step_id_of(step)
                if sid:
                    completed_ids.add(sid)
                continue

            if self._note_budget_exceeded(
                trace,
                boundary="specialist_step",
                noted=budget_noted,
                step_index=step_index,
            ):
                break
            agent_id = step.get("agent", "researcher")
            goal = step.get("goal", input_text)
            stream_fields = self._step_stream_fields(
                step,
                step_index,
                agent=str(agent_id),
                reused=False,
                wave_index=step_index,
                parallel_wave_size=1,
                task_id=self._stream_task_id(ctx),
            )
            if streaming_enabled():
                await emit_task_event(EVENT_STEP_STARTED, stream_fields)
            result = await self._run_specialist(
                agent_id,
                goal,
                input_text,
                brand_block,
                ctx,
                trace,
                prior_context=prior_block,
                step_index=step_index,
                follow_up_hint=follow_up_hint,
                approved_tools=approved_tools,
                prior_step_results=step_results,
            )
            if streaming_enabled():
                await emit_task_event(EVENT_STEP_COMPLETED, stream_fields)
            step_results.append(
                _step_result_row(step, agent_id=agent_id, goal=goal, result=result)
            )
            sid = step_id_of(step)
            if sid:
                completed_ids.add(sid)
        return step_results

    def _inject_reused_step(
        self,
        *,
        step: Dict[str, Any],
        step_index: int,
        cached: Dict[str, Any],
        input_text: str,
        replan_round: int,
        step_results: List[Dict[str, Any]],
        trace: List[Dict[str, Any]],
        wave_index: Optional[int] = None,
        parallel_wave_size: int = 1,
    ) -> None:
        agent_id = str(step.get("agent") or cached.get("agent") or "researcher")
        goal = str(step.get("goal") or cached.get("goal") or input_text)
        cached_result = str(cached.get("result") or "")
        row = _step_result_row(
            step,
            agent_id=agent_id,
            goal=goal,
            result=cached_result,
            reused=True,
        )
        step_results.append(row)
        reuse_fields: Dict[str, Any] = {
            "agent": agent_id,
            "reused": True,
            "replan_round": replan_round,
            "step_index": step_index,
            "content_preview": cached_result[:500],
            "tool_call_count": 0,
        }
        sid = step_id_of(step)
        if sid:
            reuse_fields["step_id"] = sid
        reuse_event = event(LoopPhase.SPECIALIST, **reuse_fields)
        _stamp_wave_trace(
            [reuse_event],
            wave_index=wave_index or 0,
            parallel_wave_size=parallel_wave_size,
        )
        trace.append(reuse_event)

    async def _run_plan_waves(
        self,
        *,
        steps: List[Any],
        waves: List[List[int]],
        input_text: str,
        brand_block: str,
        ctx: ToolContext,
        trace: List[Dict[str, Any]],
        prior_block: str,
        budget_noted: Dict[str, bool],
        follow_up_hint: str,
        replan_round: int,
        reusable: Dict[int, Dict[str, Any]],
        step_results: List[Dict[str, Any]],
        start_index: int,
        skip_indices: Optional[Set[int]],
        approved_tools: Optional[List[str]],
        lease: Optional[HitlLease],
        concurrency: int,
    ) -> List[Dict[str, Any]]:
        completed_ids = _completed_result_ids(step_results)
        for wave_index, wave in enumerate(waves):
            raise_if_canceled(ctx.tenant_id, str(ctx.task_id or ""))
            pending: List[int] = []
            for step_index in wave:
                step = steps[step_index] if 0 <= step_index < len(steps) else {}
                if _should_skip_plan_step(
                    step,
                    step_index,
                    start_index=start_index,
                    skip_indices=skip_indices,
                    completed_ids=completed_ids,
                ):
                    continue
                pending.append(step_index)
            if not pending:
                continue

            wave_size = len(wave)
            reused_indices = [index for index in pending if reusable.get(index) is not None]
            run_indices = [index for index in pending if reusable.get(index) is None]

            # Snapshot upstream results before any sibling in this wave mutates
            # the shared completed_steps list.
            upstream_snapshot = [dict(row) for row in step_results if isinstance(row, dict)]

            wave_rows: Dict[int, Dict[str, Any]] = {}
            wave_traces: Dict[int, List[Dict[str, Any]]] = {}

            for step_index in reused_indices:
                step = steps[step_index] if isinstance(steps[step_index], dict) else {}
                cached = reusable[step_index]
                local_results: List[Dict[str, Any]] = []
                local_trace: List[Dict[str, Any]] = []
                agent_id = str(step.get("agent") or cached.get("agent") or "researcher")
                stream_fields = self._step_stream_fields(
                    step,
                    step_index,
                    agent=agent_id,
                    reused=True,
                    wave_index=wave_index,
                    parallel_wave_size=wave_size,
                    task_id=self._stream_task_id(ctx),
                )
                if streaming_enabled():
                    await emit_task_event(EVENT_STEP_STARTED, stream_fields)
                self._inject_reused_step(
                    step=step,
                    step_index=step_index,
                    cached=cached,
                    input_text=input_text,
                    replan_round=replan_round,
                    step_results=local_results,
                    trace=local_trace,
                    wave_index=wave_index,
                    parallel_wave_size=wave_size,
                )
                if streaming_enabled():
                    await emit_task_event(EVENT_STEP_COMPLETED, stream_fields)
                wave_rows[step_index] = local_results[0]
                wave_traces[step_index] = local_trace

            if run_indices and self._note_budget_exceeded(
                trace,
                boundary="specialist_step",
                noted=budget_noted,
                step_index=run_indices[0],
            ):
                for step_index in wave:
                    if step_index in wave_traces:
                        trace.extend(wave_traces[step_index])
                    if step_index in wave_rows:
                        step_results.append(wave_rows[step_index])
                break

            paused: Optional[RunPaused] = None
            first_error: Optional[BaseException] = None
            if run_indices:
                if lease is not None:
                    require_hitl_lease(lease)
                parallel = wave_size > 1 and len(run_indices) > 1 and concurrency > 1
                if not parallel:
                    for step_index in run_indices:
                        outcome = await self._run_wave_step(
                            steps=steps,
                            step_index=step_index,
                            input_text=input_text,
                            brand_block=brand_block,
                            ctx=ctx,
                            prior_block=prior_block,
                            follow_up_hint=follow_up_hint,
                            approved_tools=approved_tools,
                            prior_step_results=upstream_snapshot,
                            wave_index=wave_index,
                            parallel_wave_size=wave_size,
                        )
                        if outcome.get("paused") is not None:
                            paused = outcome["paused"]
                            wave_traces[step_index] = outcome["trace"]
                            break
                        if outcome.get("error") is not None:
                            first_error = outcome["error"]
                            wave_traces[step_index] = outcome["trace"]
                            break
                        wave_rows[step_index] = outcome["row"]
                        wave_traces[step_index] = outcome["trace"]
                else:
                    semaphore = asyncio.Semaphore(concurrency)

                    async def _bounded(index: int) -> Dict[str, Any]:
                        async with semaphore:
                            raise_if_canceled(ctx.tenant_id, str(ctx.task_id or ""))
                            return await self._run_wave_step(
                                steps=steps,
                                step_index=index,
                                input_text=input_text,
                                brand_block=brand_block,
                                ctx=ctx,
                                prior_block=prior_block,
                                follow_up_hint=follow_up_hint,
                                approved_tools=approved_tools,
                                prior_step_results=upstream_snapshot,
                                wave_index=wave_index,
                                parallel_wave_size=wave_size,
                            )

                    gathered = await asyncio.gather(
                        *[_bounded(index) for index in run_indices],
                        return_exceptions=True,
                    )
                    for index, outcome in zip(run_indices, gathered):
                        if isinstance(outcome, BaseException):
                            if first_error is None:
                                first_error = outcome
                            wave_traces[index] = []
                            continue
                        wave_traces[index] = list(outcome.get("trace") or [])
                        if outcome.get("paused") is not None:
                            candidate = outcome["paused"]
                            if paused is None or int(candidate.step_index) < int(paused.step_index):
                                paused = candidate
                            continue
                        if outcome.get("error") is not None:
                            if first_error is None:
                                first_error = outcome["error"]
                            continue
                        wave_rows[index] = outcome["row"]

            for step_index in wave:
                if step_index in wave_traces:
                    trace.extend(wave_traces[step_index])
                if step_index in wave_rows:
                    step_results.append(wave_rows[step_index])
                    sid = step_id_of(steps[step_index]) if isinstance(steps[step_index], dict) else None
                    if sid:
                        completed_ids.add(sid)

            if paused is not None:
                raise paused
            if first_error is not None:
                raise first_error
        return step_results

    async def _run_wave_step(
        self,
        *,
        steps: List[Any],
        step_index: int,
        input_text: str,
        brand_block: str,
        ctx: ToolContext,
        prior_block: str,
        follow_up_hint: str,
        approved_tools: Optional[List[str]],
        prior_step_results: List[Dict[str, Any]],
        wave_index: int,
        parallel_wave_size: int,
    ) -> Dict[str, Any]:
        raise_if_canceled(ctx.tenant_id, str(ctx.task_id or ""))
        step = steps[step_index] if 0 <= step_index < len(steps) and isinstance(steps[step_index], dict) else {}
        agent_id = step.get("agent", "researcher")
        goal = step.get("goal", input_text)
        local_trace: List[Dict[str, Any]] = []
        stream_fields = self._step_stream_fields(
            step,
            step_index,
            agent=str(agent_id),
            reused=False,
            wave_index=wave_index,
            parallel_wave_size=parallel_wave_size,
            task_id=self._stream_task_id(ctx),
        )
        if streaming_enabled():
            await emit_task_event(EVENT_STEP_STARTED, stream_fields)
        try:
            result = await self._run_specialist(
                agent_id,
                goal,
                input_text,
                brand_block,
                ctx,
                local_trace,
                prior_context=prior_block,
                step_index=step_index,
                follow_up_hint=follow_up_hint,
                approved_tools=approved_tools,
                prior_step_results=prior_step_results,
            )
        except TaskCanceledError:
            raise
        except RunPaused as paused:
            _stamp_wave_trace(
                local_trace,
                wave_index=wave_index,
                parallel_wave_size=parallel_wave_size,
            )
            return {"paused": paused, "trace": local_trace, "row": None, "error": None}
        except Exception as exc:
            _stamp_wave_trace(
                local_trace,
                wave_index=wave_index,
                parallel_wave_size=parallel_wave_size,
            )
            return {"paused": None, "trace": local_trace, "row": None, "error": exc}
        _stamp_wave_trace(
            local_trace,
            wave_index=wave_index,
            parallel_wave_size=parallel_wave_size,
        )
        if streaming_enabled():
            await emit_task_event(EVENT_STEP_COMPLETED, stream_fields)
        return {
            "paused": None,
            "trace": local_trace,
            "row": _step_result_row(step, agent_id=agent_id, goal=goal, result=result),
            "error": None,
        }

    def _with_recalled_memories(
        self,
        tenant_id: str,
        query: str,
        session_id: str,
        prior_block: str,
    ) -> str:
        """Append opt-in recalled memories. Default off: zero memory queries."""
        recalled = recall_memories_for_prompt(
            tenant_id,
            query,
            session_id=session_id or None,
        )
        if not recalled:
            return prior_block
        if prior_block:
            return f"{prior_block}\n\n{recalled}"
        return recalled

    async def _plan(
        self,
        task: str,
        brand_block: str,
        trace: List[Dict[str, Any]],
        *,
        prior_context: str = "",
        phase: LoopPhase = LoopPhase.PLAN,
        prior_plan: Optional[Dict[str, Any]] = None,
        observations: str = "",
    ) -> Dict[str, Any]:
        planner = self.agents.get("planner")
        system = (planner.system_prompt if planner else "") or (
            "You are the Planner agent. Create a short plan as JSON with keys "
            "`steps` (list of {agent, goal, tools}) and `summary`."
        )
        system = apply_harness_prompt(
            "planner",
            system,
            tenant_id=current_tenant_id() or "",
            task_id=_webhook_task_id.get() or "",
        )
        system += (
            " Steps may include optional `id` (string) and `depends_on` "
            "(list of earlier step ids) so independent work can be ordered as a DAG."
        )
        if phase == LoopPhase.REPLAN or prior_plan is not None:
            system += (
                " Revise the plan given the prior plan and observations. "
                "Return JSON with the same `steps` / `summary` shape. "
                "Keep unchanged succeeded steps with the same `id` and the same "
                "`agent` / `goal` so the harness can reuse those results without "
                "re-running the specialist. Only add or edit steps that still need work."
            )
        user_content = f"Task: {task}\n\nAvailable agents: {[a.id for a in self.agents.list()]}"
        if prior_plan is not None:
            user_content += (
                f"\n\nPrior plan:\n{json.dumps(prior_plan, ensure_ascii=False, default=str)[:3000]}"
            )
        if observations:
            user_content += f"\n\nObservations from executed steps:\n{observations[:4000]}"
        if prior_context:
            user_content = (
                f"Prior conversation (compacted):\n{prior_context}\n\n{user_content}"
            )
        messages = [
            LLMMessage(role="system", content=f"{system}\n\n{brand_block}"),
            LLMMessage(role="user", content=user_content),
        ]
        raise_if_current_canceled()
        resp = await self._chat(messages, role="planner")
        parsed = _extract_json(resp.content) or {
            "steps": [
                {"agent": "researcher", "goal": task, "tools": ["kb_search", "clock"]},
                {"agent": "analyst", "goal": "Analyze and recommend", "tools": ["emit_recommendation"]},
            ],
            "summary": "Default two-step plan",
        }
        parsed = normalize_plan(parsed)
        trace.append(
            event(
                phase,
                model=resp.model,
                raw=(resp.content or "")[:2000],
                parsed=parsed,
                replan=(phase == LoopPhase.REPLAN),
            )
        )
        return parsed

    async def _run_specialist(
        self,
        agent_id: str,
        goal: str,
        task: str,
        brand_block: str,
        ctx: ToolContext,
        trace: List[Dict[str, Any]],
        *,
        prior_context: str = "",
        step_index: int = 0,
        hitl_resume_note: str = "",
        hitl_approval_observation: Optional[Dict[str, Any]] = None,
        hitl_seed_tool_name: str = "",
        hitl_seed_tool_call_id: str = "",
        hitl_seed_arguments: Optional[Dict[str, Any]] = None,
        hitl_specialist_messages: Optional[List[Any]] = None,
        hitl_prompt_resolution: Optional[Dict[str, Any]] = None,
        approved_tools: Optional[List[str]] = None,
        follow_up_hint: str = "",
        prior_step_results: Optional[List[Dict[str, Any]]] = None,
    ) -> str:
        raise_if_canceled(ctx.tenant_id, str(ctx.task_id or ""))
        spec = self.agents.get(agent_id)
        tools_allowed = list((spec.tools if spec else []) or ["kb_search", "clock"])
        registry = self._run_tools()
        for name in _MEMORY_TOOLS:
            if name not in tools_allowed and registry.get(name) is not None:
                tools_allowed.append(name)
        if _SUBAGENT_TOOL not in tools_allowed and registry.get(_SUBAGENT_TOOL) is not None:
            tools_allowed.append(_SUBAGENT_TOOL)
        for name in sorted(tenant_mcp_tool_names(registry)):
            if name not in tools_allowed:
                tools_allowed.append(name)
        for name in sorted(tenant_http_tool_names(registry)):
            if name not in tools_allowed:
                tools_allowed.append(name)
        from proagent_os.llm.prompt_cache import prompt_cache_enabled

        cache_on = prompt_cache_enabled()
        if cache_on:
            tools_allowed = sorted(tools_allowed)
        schemas = registry.openai_tools(tools_allowed)
        skill_source = list(self.skills.list())
        if cache_on:
            skill_source = sorted(skill_source, key=lambda skill: str(getattr(skill, "id", "") or ""))
        skill_bits = "\n\n".join(s.prompt_snippet() for s in skill_source[:5])
        restored = deserialize_specialist_messages(hitl_specialist_messages or [])
        if restored:
            # Resume continues the checkpointed window. Do not resolve a newer
            # deployment or the audit/span would disagree with the prompt sent.
            restore_prompt_resolution(hitl_prompt_resolution)
            system = ""
        else:
            system = (spec.system_prompt if spec else "") or f"You are the {agent_id} specialist."
            system = apply_harness_prompt(
                "specialist",
                system,
                tenant_id=str(ctx.tenant_id or ""),
                task_id=str(ctx.task_id or ""),
            )
            system += (
                "\nUse the provided tools via native function calling when helpful. "
                "After tools return, continue until you can give a final textual answer "
                "with no further tool calls."
                f"\nAllowed tools: {tools_allowed}\n\n{brand_block}\n\nSkills:\n{skill_bits}"
            )
        user_blob = f"Overall task: {task}\nYour goal: {goal}"
        if follow_up_hint:
            user_blob += f"\nFollow-up hint: {follow_up_hint[:1000]}"
        prior_block_text = _format_prior_step_results(prior_step_results)
        if prior_block_text:
            user_blob += "\n\n" + prior_block_text
        if prior_context:
            user_blob = (
                f"Prior conversation (compacted):\n{prior_context}\n\n{user_blob}"
            )
        if restored:
            messages = list(restored)
            seed_name = hitl_seed_tool_name or "request_run_approval"
            seed_id = hitl_seed_tool_call_id or "hitl_resume_seed"
            if isinstance(hitl_seed_arguments, dict):
                seed_args = hitl_seed_arguments
            else:
                seed_args = {"reason": "previously_paused", "action": {}}
            if hitl_approval_observation is not None:
                # Pair the approved observation with the stored assistant turn.
                if not _assistant_has_tool_call(messages, seed_id):
                    messages.append(
                        LLMMessage(
                            role="assistant",
                            content=None,
                            tool_calls=[
                                ToolCall(
                                    id=seed_id,
                                    name=seed_name,
                                    arguments=seed_args,
                                    raw_arguments="",
                                )
                            ],
                        )
                    )
                if not _has_tool_observation(messages, seed_id):
                    messages.append(
                        LLMMessage(
                            role="tool",
                            content=json.dumps(
                                self._dlp_tool_payload(hitl_approval_observation, ctx),
                                ensure_ascii=False,
                                default=str,
                            ),
                            tool_call_id=seed_id,
                            name=seed_name,
                        )
                    )
            remaining = last_unpaired_tool_calls(messages)
            if remaining:
                await self._apply_specialist_tool_calls(
                    remaining,
                    messages=messages,
                    agent_id=agent_id,
                    goal=goal,
                    ctx=ctx,
                    trace=trace,
                    registry=registry,
                    round_i=0,
                    step_index=step_index,
                    approved_tools=approved_tools,
                )
            # Human note comes after tool pairing so the window stays valid.
            if hitl_resume_note:
                messages.append(LLMMessage(role="user", content=hitl_resume_note))
        else:
            messages = [
                LLMMessage(role="system", content=system),
                LLMMessage(role="user", content=user_blob),
            ]
            if hitl_resume_note:
                messages.append(LLMMessage(role="user", content=hitl_resume_note))
            if hitl_approval_observation is not None:
                # Seed the approved tool observation so the model continues mid-loop
                # without re-requesting the same approval (OpenAI-style resume).
                seed_name = hitl_seed_tool_name or "request_run_approval"
                seed_id = hitl_seed_tool_call_id or "hitl_resume_seed"
                if isinstance(hitl_seed_arguments, dict):
                    seed_args = hitl_seed_arguments
                else:
                    seed_args = {"reason": "previously_paused", "action": {}}
                messages.append(
                    LLMMessage(
                        role="assistant",
                        content=None,
                        tool_calls=[
                            ToolCall(
                                id=seed_id,
                                name=seed_name,
                                arguments=seed_args,
                                raw_arguments="",
                            )
                        ],
                    )
                )
                messages.append(
                    LLMMessage(
                        role="tool",
                        content=json.dumps(
                            self._dlp_tool_payload(hitl_approval_observation, ctx),
                            ensure_ascii=False,
                            default=str,
                        ),
                        tool_call_id=seed_id,
                        name=seed_name,
                    )
                )

        answer = ""
        last_content = ""
        budget_noted = {"budget": False}
        for round_i in range(self.max_tool_rounds):
            raise_if_canceled(ctx.tenant_id, str(ctx.task_id or ""))
            halt = self._note_budget_exceeded(
                trace,
                boundary="specialist_tool_round",
                noted=budget_noted,
                agent=agent_id,
                round=round_i,
            )
            if halt:
                if not answer:
                    answer = last_content or (
                        f"[{agent_id}] stopped before further tool rounds "
                        f"({halt}); partial results retained."
                    )
                break
            wire = self._compact_specialist_messages(
                messages,
                trace,
                agent_id=agent_id,
                round_i=round_i,
                tenant_id=ctx.tenant_id,
            )
            resp = await self._chat(
                wire,
                role="specialist",
                tools=schemas or None,
                tool_choice="auto" if schemas else None,
            )
            if resp.content:
                last_content = str(resp.content).strip()
            tool_calls = list(resp.tool_calls or [])
            legacy_answer: Optional[str] = None

            # Compat fallback: JSON-in-content tool protocol
            if not tool_calls and resp.content:
                legacy_calls, legacy_answer = _legacy_tool_calls_from_content(resp.content)
                if legacy_calls:
                    tool_calls = legacy_calls

            trace.append(
                event(
                    LoopPhase.SPECIALIST,
                    agent=agent_id,
                    round=round_i,
                    model=resp.model,
                    content_preview=(resp.content or "")[:500],
                    tool_call_count=len(tool_calls),
                    tool_call_names=[tc.name for tc in tool_calls],
                )
            )

            if not tool_calls:
                answer = (resp.content or legacy_answer or "").strip()
                if not answer and legacy_answer:
                    answer = legacy_answer
                break

            # Append assistant message with tool_calls (OpenAI wire format)
            messages.append(
                LLMMessage(
                    role="assistant",
                    content=resp.content,
                    tool_calls=tool_calls,
                )
            )

            await self._apply_specialist_tool_calls(
                tool_calls,
                messages=messages,
                agent_id=agent_id,
                goal=goal,
                ctx=ctx,
                trace=trace,
                registry=registry,
                round_i=round_i,
                step_index=step_index,
                approved_tools=approved_tools,
            )
        else:
            # Max rounds exhausted — ask once more without tools for a final answer
            halt = self._note_budget_exceeded(
                trace,
                boundary="specialist_tool_round",
                noted=budget_noted,
                agent=agent_id,
                round=self.max_tool_rounds,
            )
            if halt:
                if not answer:
                    answer = last_content or (
                        f"[{agent_id}] stopped before a forced final turn "
                        f"({halt}); partial results retained."
                    )
            else:
                final_messages = messages + [
                    LLMMessage(role="user", content="Max tool rounds reached. Provide your final answer now.")
                ]
                wire = self._compact_specialist_messages(
                    final_messages,
                    trace,
                    agent_id=agent_id,
                    round_i=self.max_tool_rounds,
                    tenant_id=ctx.tenant_id,
                )
                resp = await self._chat(
                    wire,
                    role="specialist",
                    tools=None,
                    tool_choice=None,
                )
                answer = (resp.content or "").strip()
                trace.append(
                    event(
                        LoopPhase.SPECIALIST,
                        agent=agent_id,
                        round=self.max_tool_rounds,
                        model=resp.model,
                        note="max_tool_rounds_forced_final",
                        content_preview=answer[:500],
                    )
                )

        if not answer:
            tool_count = sum(
                1
                for t in trace
                if t.get("phase") == LoopPhase.TOOL.value and t.get("agent") == agent_id
            )
            answer = (
                f"[{agent_id}] completed {tool_count} tool call(s); "
                "no textual final answer."
            )
        return answer

    def _guardrail_engine(self) -> GuardrailEngine:
        """Explicit engine, or the opt-in env engine (empty by default)."""
        if self.guardrails is not None:
            return self.guardrails
        return GuardrailEngine.from_env()

    def _tool_guardrail_context(
        self,
        *,
        ctx: ToolContext,
        agent_id: str,
        tool_name: str,
        tool_call_id: str,
        arguments: Any,
        batch_index: int,
        batch_size: int,
    ):
        return make_tool_guardrail_context(
            tenant_id=ctx.tenant_id,
            task_id=str(ctx.task_id or ""),
            agent_id=agent_id,
            tool_name=tool_name,
            tool_call_id=tool_call_id or "",
            arguments=arguments if isinstance(arguments, dict) else {},
            batch_index=batch_index,
            batch_size=batch_size,
        )

    async def _evaluate_pre_tool_guardrail(
        self,
        *,
        ctx: ToolContext,
        agent_id: str,
        tool_name: str,
        tool_call_id: str,
        arguments: Any,
        batch_index: int,
        batch_size: int,
    ):
        engine = self._guardrail_engine()
        if engine.is_noop:
            return ALLOW_DECISION
        return await engine.evaluate_pre(
            self._tool_guardrail_context(
                ctx=ctx,
                agent_id=agent_id,
                tool_name=tool_name,
                tool_call_id=tool_call_id,
                arguments=arguments,
                batch_index=batch_index,
                batch_size=batch_size,
            )
        )

    async def _apply_post_tool_guardrail(
        self,
        *,
        ctx: ToolContext,
        agent_id: str,
        tool_name: str,
        tool_call_id: str,
        arguments: Any,
        ok: bool,
        output: Any,
        error: Optional[str],
        batch_index: int,
        batch_size: int,
    ) -> Tuple[bool, Any, Optional[str], Any]:
        """Return ``(ok, output, error, decision_or_none)`` after post-tool hooks."""
        engine = self._guardrail_engine()
        if engine.is_noop:
            return ok, output, error, None
        decision = await engine.evaluate_post(
            self._tool_guardrail_context(
                ctx=ctx,
                agent_id=agent_id,
                tool_name=tool_name,
                tool_call_id=tool_call_id,
                arguments=arguments,
                batch_index=batch_index,
                batch_size=batch_size,
            ),
            output,
        )
        if decision.action == GuardrailAction.DENY:
            blocked = blocked_observation(
                error="output_blocked_by_guardrail",
                rule=decision.rule,
                reason=decision.reason,
            )
            return False, blocked["output"], blocked["error"], decision
        if decision.action == GuardrailAction.REDACT:
            redacted = decision.redacted_output
            return ok, redacted if redacted is not None else output, error, decision
        return ok, output, error, None

    async def _apply_specialist_tool_calls(
        self,
        tool_calls: List[ToolCall],
        *,
        messages: List[LLMMessage],
        agent_id: str,
        goal: str,
        ctx: ToolContext,
        trace: List[Dict[str, Any]],
        registry: ToolRegistry,
        round_i: int,
        step_index: int,
        approved_tools: Optional[List[str]] = None,
    ) -> None:
        """Run one assistant turn's tool calls, appending observations.

        A gated call raises :class:`RunPaused` with the current specialist
        window attached so resume can restore prior observations.
        Pre-tool ``DENY`` skips invoke and keeps the batch going. Pre-tool
        ``REQUIRE_APPROVAL`` pauses mid-batch and does not run later siblings.
        """
        batch_size = len(tool_calls)
        for batch_index, tc in enumerate(tool_calls):
            raise_if_canceled(ctx.tenant_id, str(ctx.task_id or ""))
            with execute_tool_span(tool_name=tc.name, tool_call_id=tc.id or "") as otel_tool:
                maybe_capture_content(otel_tool, "proagent.tool.arguments", tc.arguments or {})
                allowed = self._tool_allowed_for_agent(agent_id, tc.name)
                t0 = time.perf_counter()
                tool_obj = registry.get(tc.name)
                granted = approved_tools or []
                session_id = ""
                extras = getattr(ctx, "extras", None)
                if isinstance(extras, dict):
                    session_id = normalize_session_id(extras.get("session_id"))
                if not session_id and ctx.task_id:
                    session_id = task_session_id(ctx.tenant_id, str(ctx.task_id))
                args = tc.arguments if isinstance(tc.arguments, dict) else {}
                pre_decision = None
                guardrail_needs_approval = False
                if allowed:
                    pre_decision = await self._evaluate_pre_tool_guardrail(
                        ctx=ctx,
                        agent_id=agent_id,
                        tool_name=tc.name,
                        tool_call_id=tc.id or "",
                        arguments=args,
                        batch_index=batch_index,
                        batch_size=batch_size,
                    )
                    if pre_decision.action == GuardrailAction.DENY:
                        try:
                            from proagent_os.observability.prometheus import record_tool_call

                            record_tool_call("blocked")
                        except Exception:
                            pass
                        otel_tool.set_attribute("proagent.guardrail_action", "deny")
                        latency_ms = round((time.perf_counter() - t0) * 1000, 2)
                        payload = self._dlp_tool_payload(
                            blocked_observation(
                                error="blocked_by_guardrail",
                                rule=pre_decision.rule,
                                reason=pre_decision.reason,
                            ),
                            ctx,
                        )
                        messages.append(
                            LLMMessage(
                                role="tool",
                                content=json.dumps(payload, ensure_ascii=False, default=str),
                                tool_call_id=tc.id,
                                name=tc.name,
                            )
                        )
                        deny_event = event(
                            LoopPhase.TOOL,
                            agent=agent_id,
                            round=round_i,
                            id=tc.id,
                            name=tc.name,
                            tool_name=tc.name,
                            args_summary=_args_summary(args),
                            ok=False,
                            error="blocked_by_guardrail",
                            latency_ms=latency_ms,
                            output_preview=None,
                        )
                        deny_event.update(pre_decision.to_trace_fields())
                        trace.append(deny_event)
                        if streaming_enabled():
                            task_id = self._stream_task_id(ctx)
                            await emit_task_event(
                                EVENT_GUARDRAIL_TRIGGERED,
                                {
                                    "task_id": task_id,
                                    "tool": tc.name,
                                    "action": "deny",
                                    "rule": pre_decision.rule,
                                    "reason": pre_decision.reason,
                                },
                                task_id=task_id,
                            )
                            await emit_task_event(
                                EVENT_TOOL_CALLED,
                                {
                                    "task_id": task_id,
                                    "tool": tc.name,
                                    "ok": False,
                                    "guardrail_action": "deny",
                                    "hitl_paused": False,
                                },
                                task_id=task_id,
                            )
                        continue
                    if pre_decision.action == GuardrailAction.REQUIRE_APPROVAL:
                        guardrail_needs_approval = True
                hitl_gated = (
                    allowed
                    and tool_obj is not None
                    and tool_requires_approval_for_tenant(tool_obj, ctx.tenant_id)
                )
                needs_approval = bool(hitl_gated or (allowed and tool_obj is not None and guardrail_needs_approval))
                bypass_run_grant = (
                    needs_approval
                    and tool_obj is not None
                    and tool_obj.name != REQUEST_RUN_APPROVAL_TOOL
                    and run_grant_covers(tool_obj.name, granted)
                )
                bypass_session_grant = (
                    needs_approval
                    and not bypass_run_grant
                    and tool_obj is not None
                    and tool_obj.name != REQUEST_RUN_APPROVAL_TOOL
                    and bool(session_id)
                    and has_active_session_grant(
                        tenant_id=ctx.tenant_id,
                        session_id=session_id,
                        tool_name=tool_obj.name,
                    )
                )
                bypass_grant = bypass_run_grant or bypass_session_grant
                if needs_approval and not bypass_grant:
                    # Schema-harden before pause so bad args never become pending_action.
                    schema_check = registry.validate(tc.name, args)
                    if not schema_check.ok:
                        ok, output, error = False, schema_check.output, schema_check.error
                        latency_ms = round((time.perf_counter() - t0) * 1000, 2)
                        payload = self._dlp_tool_payload(
                            {"ok": ok, "output": output, "error": error},
                            ctx,
                        )
                        messages.append(
                            LLMMessage(
                                role="tool",
                                content=json.dumps(payload, ensure_ascii=False, default=str),
                                tool_call_id=tc.id,
                                name=tc.name,
                            )
                        )
                        trace.append(
                            event(
                                LoopPhase.TOOL,
                                agent=agent_id,
                                round=round_i,
                                id=tc.id,
                                name=tc.name,
                                args_summary=_args_summary(args),
                                ok=ok,
                                error=error,
                                latency_ms=latency_ms,
                                schema_validation_failed=True,
                                output_preview=None,
                            )
                        )
                        continue
                    if guardrail_needs_approval and pre_decision is not None and pre_decision.reason:
                        reason = pre_decision.reason
                    else:
                        reason = str(args.get("reason") or f"approval required for tool {tc.name}")
                    proposed = args.get("action") if isinstance(args.get("action"), dict) else {}
                    # Preview is computed only at pause. Resume re-invokes the
                    # original ``arguments`` snapshot and must not rebuild or
                    # mutate that object for the execute receipt fingerprint.
                    preview = await build_action_preview(tool_obj, args, ctx)
                    pending = build_gated_pending_action(
                        tool_name=tc.name,
                        tool_call_id=tc.id or "",
                        arguments=args,
                        proposed=proposed,
                        preview=preview,
                    )
                    if guardrail_needs_approval and pre_decision is not None:
                        pending["guardrail"] = {
                            "action": GuardrailAction.REQUIRE_APPROVAL.value,
                            "rule": pre_decision.rule,
                            "reason": pre_decision.reason,
                        }
                        pending["guardrail_require_approval"] = True
                    latency_ms = round((time.perf_counter() - t0) * 1000, 2)
                    pause_event = event(
                        LoopPhase.TOOL,
                        agent=agent_id,
                        round=round_i,
                        id=tc.id,
                        name=tc.name,
                        tool_name=tc.name,
                        args_summary=_args_summary(args),
                        ok=True,
                        error=None,
                        latency_ms=latency_ms,
                        hitl_pause=True,
                        output_preview="paused_for_human",
                    )
                    if guardrail_needs_approval and pre_decision is not None:
                        pause_event.update(pre_decision.to_trace_fields())
                    trace.append(pause_event)
                    otel_tool.set_attribute("proagent.hitl_paused", True)
                    if guardrail_needs_approval:
                        otel_tool.set_attribute("proagent.guardrail_action", "require_approval")
                    if streaming_enabled():
                        task_id = self._stream_task_id(ctx)
                        if guardrail_needs_approval and pre_decision is not None:
                            await emit_task_event(
                                EVENT_GUARDRAIL_TRIGGERED,
                                {
                                    "task_id": task_id,
                                    "tool": tc.name,
                                    "action": "require_approval",
                                    "rule": pre_decision.rule,
                                    "reason": pre_decision.reason,
                                },
                                task_id=task_id,
                            )
                        await emit_task_event(
                            EVENT_TOOL_CALLED,
                            {
                                "task_id": task_id,
                                "tool": tc.name,
                                "ok": True,
                                "guardrail_action": (
                                    "require_approval" if guardrail_needs_approval else "allow"
                                ),
                                "hitl_paused": True,
                            },
                            task_id=task_id,
                        )
                    try:
                        from proagent_os.observability.prometheus import record_tool_call

                        record_tool_call("awaiting_approval")
                    except Exception:
                        pass
                    raise RunPaused(
                        reason=reason,
                        pending_action=pending,
                        agent_id=agent_id,
                        tool_name=tc.name,
                        tool_call_id=tc.id,
                        step_index=step_index,
                        step_goal=goal,
                        specialist_messages=messages,
                    )
                post_decision = None
                if not allowed:
                    ok, output, error = False, None, f"tool not allowed: {tc.name}"
                else:
                    raise_if_canceled(ctx.tenant_id, str(ctx.task_id or ""))
                    result = await self._invoke_tool_maybe_cached(
                        registry, tc.name, tc.arguments or {}, ctx
                    )
                    ok, output, error = result.ok, result.output, result.error
                    ok, output, error, post_decision = await self._apply_post_tool_guardrail(
                        ctx=ctx,
                        agent_id=agent_id,
                        tool_name=tc.name,
                        tool_call_id=tc.id or "",
                        arguments=args,
                        ok=ok,
                        output=output,
                        error=error,
                        batch_index=batch_index,
                        batch_size=batch_size,
                    )
                latency_ms = round((time.perf_counter() - t0) * 1000, 2)
                schema_failed = (
                    isinstance(output, dict) and output.get("error") == "schema_validation_failed"
                )

                if post_decision is not None and post_decision.action == GuardrailAction.DENY:
                    otel_tool.set_attribute("proagent.guardrail_action", "deny")
                    if streaming_enabled():
                        task_id = self._stream_task_id(ctx)
                        await emit_task_event(
                            EVENT_GUARDRAIL_TRIGGERED,
                            {
                                "task_id": task_id,
                                "tool": tc.name,
                                "action": "deny",
                                "rule": post_decision.rule,
                                "reason": post_decision.reason,
                            },
                            task_id=task_id,
                        )
                    payload = self._dlp_tool_payload(
                        blocked_observation(
                            error="output_blocked_by_guardrail",
                            rule=post_decision.rule,
                            reason=post_decision.reason,
                        ),
                        ctx,
                    )
                else:
                    if post_decision is not None and post_decision.action == GuardrailAction.REDACT:
                        otel_tool.set_attribute("proagent.guardrail_action", "redact")
                    payload = self._dlp_tool_payload(
                        {
                            "ok": ok,
                            "output": output,
                            "error": error,
                        },
                        ctx,
                    )
                maybe_capture_content(otel_tool, "proagent.tool.output", payload)
                messages.append(
                    LLMMessage(
                        role="tool",
                        content=json.dumps(payload, ensure_ascii=False, default=str),
                        tool_call_id=tc.id,
                        name=tc.name,
                    )
                )
                tool_event = event(
                    LoopPhase.TOOL,
                    agent=agent_id,
                    round=round_i,
                    id=tc.id,
                    name=tc.name,
                    args_summary=_args_summary(tc.arguments or {}),
                    ok=ok,
                    error=error,
                    latency_ms=latency_ms,
                    schema_validation_failed=schema_failed,
                    tool_rate_limited=(
                        isinstance(output, dict) and output.get("error") == "tool_rate_limited"
                    ),
                    output_preview=_args_summary({"output": output}, limit=400) if ok else None,
                )
                if post_decision is not None:
                    tool_event.update(post_decision.to_trace_fields())
                    tool_event["tool_name"] = tc.name
                if bypass_run_grant:
                    tool_event["approval_bypassed"] = "run_grant"
                    record_audit_event(
                        ctx.tenant_id,
                        EVENT_TASK_APPROVAL_BYPASSED,
                        task_id=str(ctx.task_id or ""),
                        actor="orchestrator",
                        details={"tool": tc.name, "grant_scope": "run"},
                    )
                elif bypass_session_grant:
                    tool_event["approval_bypassed"] = "session_grant"
                    record_audit_event(
                        ctx.tenant_id,
                        EVENT_TASK_APPROVAL_BYPASSED,
                        task_id=str(ctx.task_id or ""),
                        actor="orchestrator",
                        details={"tool": tc.name, "grant_scope": "session"},
                    )
                trace.append(tool_event)
                if streaming_enabled():
                    task_id = self._stream_task_id(ctx)
                    guardrail_action = "allow"
                    if post_decision is not None:
                        guardrail_action = str(post_decision.action.value)
                    elif not allowed:
                        guardrail_action = "deny"
                    await emit_task_event(
                        EVENT_TOOL_CALLED,
                        {
                            "task_id": task_id,
                            "tool": tc.name,
                            "ok": bool(ok),
                            "guardrail_action": guardrail_action,
                            "hitl_paused": False,
                        },
                        task_id=task_id,
                    )

    def _compact_specialist_messages(
        self,
        messages: List[LLMMessage],
        trace: List[Dict[str, Any]],
        *,
        agent_id: str,
        round_i: int,
        tenant_id: str = "",
    ) -> List[LLMMessage]:
        """Return the LLM window for this specialist turn.

        The in-memory ``messages`` list stays complete so later rounds can
        append tool results. Compaction is a pure view: default
        ``PROAGENT_CONTEXT_COMPACT_MAX_CHARS=0`` is a no-op unless this
        tenant stored an enabling override.
        """
        config = resolve_context_compaction_config(tenant_id)
        policy = policy_from_resolved_config(config)
        if not policy.enabled:
            return messages
        compacted, stats = compact_llm_messages(messages, policy)
        if stats.compacted:
            log_compaction_stats(stats, agent=agent_id, round_i=round_i)
            trace.append(
                event(
                    LoopPhase.COMPACTION,
                    kind="context",
                    agent=agent_id,
                    round=round_i,
                    compacted=True,
                    pruned_tool_results=stats.pruned_tool_results,
                    compacted_groups=stats.compacted_groups,
                    chars_before=stats.chars_before,
                    chars_after=stats.chars_after,
                    chars_saved=stats.chars_saved,
                    tokens_before=stats.tokens_before,
                    tokens_after=stats.tokens_after,
                    tokens_saved=stats.tokens_saved,
                    tokenizer_backend=stats.tokenizer_backend,
                    max_tokens=policy.max_tokens,
                )
            )
        return compacted

    def _load_task_output_schema(
        self, task_id: str
    ) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
        row = self.db.fetchone(
            "SELECT output_schema_json, output_schema_name FROM tasks WHERE id=?",
            (task_id,),
        )
        if not row:
            return None, None
        raw = row.get("output_schema_json") or ""
        schema = None
        if raw:
            try:
                parsed = json.loads(raw)
            except json.JSONDecodeError:
                parsed = None
            if isinstance(parsed, dict):
                schema = parsed
        name = str(row.get("output_schema_name") or "") or None
        return schema, name

    def _schema_from_checkpoint_or_task(
        self, checkpoint: Any, task_id: str
    ) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
        if isinstance(checkpoint, dict):
            schema = checkpoint.get("output_schema")
            if isinstance(schema, dict) and schema:
                name = checkpoint.get("output_schema_name")
                return schema, str(name) if name else None
        return self._load_task_output_schema(task_id)

    def _structured_persist_fields(
        self, structured: Optional[Dict[str, Any]]
    ) -> Dict[str, Any]:
        if not structured:
            return {}
        value = structured.get("value")
        encoded = ""
        if structured.get("extracted") and value is not None:
            encoded = dumps(value)
        elif structured.get("extracted"):
            encoded = dumps(value)
        valid = structured.get("valid")
        return {
            "structured_output_json": encoded,
            "structured_output_valid": None if valid is None else (1 if valid else 0),
            "structured_output_error": structured.get("error") or "",
        }

    def _structured_public_fields(
        self,
        structured: Optional[Dict[str, Any]],
        output_schema: Optional[Dict[str, Any]],
    ) -> Dict[str, Any]:
        if not output_schema:
            return {}
        structured = structured or {}
        error = structured.get("error") or None
        return {
            "output_schema": output_schema,
            "structured_output": public_structured_output(structured.get("value")),
            "structured_output_valid": structured.get("valid"),
            "structured_output_error": error,
        }

    def _annotate_structured_span(self, structured: Optional[Dict[str, Any]]) -> None:
        if not structured:
            return
        span = current_span()
        if span is None:
            return
        setter = getattr(span, "set_attribute", None)
        if setter is None:
            return
        setter("proagent.output_schema.present", True)
        valid = structured.get("valid")
        if valid is not None:
            setter("proagent.structured_output_valid", bool(valid))

    async def _finalize_structured_output(
        self,
        *,
        tenant_id: str,
        task_id: str,
        input_text: str,
        step_results: List[Dict[str, Any]],
        brand_block: str,
        trace: List[Dict[str, Any]],
        output_schema: Optional[Dict[str, Any]],
        output_schema_name: Optional[str],
    ) -> Tuple[str, Optional[Dict[str, Any]]]:
        final = await self._aggregate(
            input_text,
            step_results,
            brand_block,
            trace,
            output_schema=output_schema,
            output_schema_name=output_schema_name,
        )
        if not isinstance(output_schema, dict) or not output_schema:
            return final, None

        name = output_schema_name or "task_output"
        parsed = parse_and_validate(final, output_schema)
        retries = clamp_repair_retries(get_settings().structured_output_max_retries)
        attempt = 0
        while not parsed.ok and attempt < retries:
            budget = current_run_budget()
            if budget is not None and budget.exceeded():
                trace.append(
                    event(
                        LoopPhase.AGGREGATE,
                        structured_output=True,
                        repair_stopped="budget",
                        attempt=attempt,
                        error=sanitize_structured_error(parsed.error_message()),
                    )
                )
                break
            attempt += 1
            error_text = sanitize_structured_error(parsed.error_message())
            final = await self._repair_structured_output(
                input_text,
                brand_block,
                previous=final,
                error=error_text,
                output_schema=output_schema,
                output_schema_name=name,
            )
            parsed = parse_and_validate(final, output_schema)
            trace.append(
                event(
                    LoopPhase.AGGREGATE,
                    structured_output=True,
                    repair_attempt=attempt,
                    valid=parsed.ok,
                    error="" if parsed.ok else sanitize_structured_error(parsed.error_message()),
                )
            )

        error = "" if parsed.ok else sanitize_structured_error(parsed.error_message())
        structured = {
            "value": parsed.value if parsed.extracted else None,
            "extracted": parsed.extracted,
            "valid": parsed.ok,
            "error": error,
            "retries": attempt,
        }
        self._annotate_structured_span(structured)
        if not parsed.ok:
            record_audit_event(
                tenant_id,
                "task.structured_output_invalid",
                task_id=task_id,
                actor="orchestrator",
                details={
                    "schema_name": name,
                    "retries": attempt,
                    "error": error,
                },
            )
            logger.info(
                "structured_output_invalid task_id=%s tenant_id=%s retries=%s",
                task_id,
                tenant_id,
                attempt,
            )
        return final, structured

    async def _repair_structured_output(
        self,
        task: str,
        brand_block: str,
        *,
        previous: str,
        error: str,
        output_schema: Dict[str, Any],
        output_schema_name: str,
    ) -> str:
        agg = self.agents.get("aggregator")
        system = (agg.system_prompt if agg else "") or (
            "You are the Aggregator. Synthesize specialist results into a clear final answer."
        )
        system = apply_harness_prompt(
            "synthesizer",
            system,
            tenant_id=current_tenant_id() or "",
            task_id=_webhook_task_id.get() or "",
        )
        messages = [
            LLMMessage(role="system", content=f"{system}\n\n{brand_block}"),
            LLMMessage(
                role="user",
                content=(
                    f"Task: {task}\n\n"
                    + repair_instruction(
                        output_schema,
                        name=output_schema_name,
                        previous=previous,
                        error=error,
                    )
                ),
            ),
        ]
        resp = await self._chat(
            messages,
            role="synthesizer",
            response_format=openai_response_format(
                output_schema, name=output_schema_name
            ),
        )
        return resp.content or ""

    async def _aggregate(
        self,
        task: str,
        step_results: List[Dict[str, Any]],
        brand_block: str,
        trace: List[Dict[str, Any]],
        *,
        output_schema: Optional[Dict[str, Any]] = None,
        output_schema_name: Optional[str] = None,
    ) -> str:
        agg = self.agents.get("aggregator")
        system = (agg.system_prompt if agg else "") or (
            "You are the Aggregator. Synthesize specialist results into a clear final answer."
        )
        system = apply_harness_prompt(
            "synthesizer",
            system,
            tenant_id=current_tenant_id() or "",
            task_id=_webhook_task_id.get() or "",
        )
        user = (
            f"Task: {task}\n\nSpecialist results:\n"
            f"{json.dumps(step_results, ensure_ascii=False)[:6000]}"
        )
        chat_kwargs: Dict[str, Any] = {}
        if isinstance(output_schema, dict) and output_schema:
            name = output_schema_name or "task_output"
            user = user + "\n\n" + structured_instruction(output_schema, name=name)
            chat_kwargs["response_format"] = openai_response_format(
                output_schema, name=name
            )
        messages = [
            LLMMessage(role="system", content=f"{system}\n\n{brand_block}"),
            LLMMessage(role="user", content=user),
        ]
        resp = await self._chat(messages, role="synthesizer", **chat_kwargs)
        raw = resp.content or ""
        trace.append(event(LoopPhase.AGGREGATE, model=resp.model, raw=raw[:2000]))
        return raw
