from __future__ import annotations

import asyncio
import logging
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence

logger = logging.getLogger("proagent.tools")

from proagent_os.professional.tools.rate_limit import (
    Clock,
    RateLimitRule,
    SlidingWindowRateLimiter,
    ToolRateLimitPolicy,
    parse_tool_rate_limits,
    rate_limit_error_message,
    rate_limit_observation,
    resolve_tool_rate_limit,
)
from proagent_os.professional.tools.timeout import (
    parse_tool_timeouts,
    resolve_tool_timeout_s,
    timeout_error_message,
    timeout_observation,
)
from proagent_os.professional.tools.strict_schema import (
    invalid_arguments_error,
    invalid_arguments_result_payload,
    prepare_tool_arguments,
    to_strict_openai_tool,
)
from proagent_os.professional.tools.validation import validate_tool_call


@dataclass
class ToolContext:
    tenant_id: str
    task_id: Optional[str] = None
    monitor_id: Optional[str] = None
    extras: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ToolResult:
    ok: bool
    output: Any
    error: Optional[str] = None


# Human-readable dry-run of a gated tool call. Stored on HITL pause only.
# Values must already be redacted by the caller that persists the preview.
ACTION_PREVIEW_RISK_LEVELS = frozenset({"low", "medium", "high", "critical"})
ACTION_PREVIEW_SOURCES = frozenset({"tool", "schema"})
ACTION_PREVIEW_SUMMARY_CHARS = 240


@dataclass
class ActionPreview:
    """Typed, bounded preview of a gated tool call for human reviewers.

    ``fields`` is a redacted key/value view of the validated arguments.
    ``source`` is ``tool`` when ``Tool.preview`` produced it and ``schema``
    when the automatic fallback built it. This object is never executed.
    """

    summary: str
    risk_level: str = "medium"
    reversible: Optional[bool] = None
    fields: Dict[str, Any] = field(default_factory=dict)
    source: str = "schema"

    def to_dict(self) -> Dict[str, Any]:
        risk = self.risk_level if self.risk_level in ACTION_PREVIEW_RISK_LEVELS else "medium"
        source = self.source if self.source in ACTION_PREVIEW_SOURCES else "schema"
        summary = self.summary if isinstance(self.summary, str) else str(self.summary or "")
        if len(summary) > ACTION_PREVIEW_SUMMARY_CHARS:
            summary = summary[: ACTION_PREVIEW_SUMMARY_CHARS - 3] + "..."
        reversible = self.reversible if isinstance(self.reversible, bool) else None
        fields = self.fields if isinstance(self.fields, dict) else {}
        return {
            "summary": summary,
            "risk_level": risk,
            "reversible": reversible,
            "fields": fields,
            "source": source,
        }


def coerce_action_preview(raw: Any, *, default_source: str = "schema") -> Optional[ActionPreview]:
    """Accept an ``ActionPreview`` or a dict. Invalid input returns ``None``."""
    if raw is None:
        return None
    if isinstance(raw, ActionPreview):
        preview = raw
    elif isinstance(raw, dict):
        reversible = raw.get("reversible")
        preview = ActionPreview(
            summary=str(raw.get("summary") or ""),
            risk_level=str(raw.get("risk_level") or "medium"),
            reversible=reversible if isinstance(reversible, bool) else None,
            fields=raw.get("fields") if isinstance(raw.get("fields"), dict) else {},
            source=str(raw.get("source") or default_source),
        )
    else:
        return None
    if preview.risk_level not in ACTION_PREVIEW_RISK_LEVELS:
        preview.risk_level = "medium"
    if preview.source not in ACTION_PREVIEW_SOURCES:
        preview.source = default_source if default_source in ACTION_PREVIEW_SOURCES else "schema"
    if not isinstance(preview.fields, dict):
        preview.fields = {}
    if not isinstance(preview.summary, str):
        preview.summary = str(preview.summary or "")
    return preview


class Tool(ABC):
    name: str
    description: str
    # When True, the orchestrator pauses the task run (awaiting_human) instead of
    # invoking ``run``. The pause stores a structured pending_action snapshot
    # (tool name + validated arguments). On approve, that snapshot may be
    # invoked once through ToolRegistry. Reject never calls ``run``. The
    # snapshot is not a URL or a shell command.
    requires_human_approval: bool = False
    # When True, the response cache may store this tool's result if the
    # tenant policy allows it. Mutating tools leave this false.
    read_only: bool = False
    # Optional per-tool bound in seconds. None falls back to the registry
    # default (PROAGENT_TOOL_TIMEOUT_S). 0 or <= 0 disables the timeout for
    # this tool unless PROAGENT_TOOL_TIMEOUTS names it. See docs/TOOLS.md.
    timeout_s: Optional[float] = None
    # Optional per-tool sliding-window cap. None (default) is unlimited unless
    # PROAGENT_TOOL_RATE_LIMITS names this tool. See docs/TOOLS.md.
    rate_limit: Optional[RateLimitRule] = None
    parameters: Dict[str, Any] = {
        "type": "object",
        "properties": {},
        "additionalProperties": True,
    }

    @abstractmethod
    async def run(self, arguments: Dict[str, Any], ctx: ToolContext) -> ToolResult:
        raise NotImplementedError

    async def preview(
        self, args: Dict[str, Any], ctx: ToolContext
    ) -> Optional[ActionPreview | Dict[str, Any]]:
        """Optional read-only dry-run of a gated call.

        Must not mutate ``args``, call ``run``, or perform I/O that changes
        external state. Returning ``None`` (the default) asks the HITL pause
        path to build a schema-driven preview. A raised exception is caught
        by that path and also falls back; a broken preview never blocks a
        pause.
        """
        del args, ctx
        return None

    def schema(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "parameters": self.parameters,
        }

    def openai_tool(self) -> Dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters or {"type": "object", "properties": {}},
            },
        }


class ToolRegistry:
    def __init__(
        self,
        *,
        strict_schema: bool = True,
        default_timeout_s: Optional[float] = None,
        timeout_overrides: Optional[Dict[str, float]] = None,
        rate_limit_policy: Optional[ToolRateLimitPolicy] = None,
        rate_limiter: Optional[SlidingWindowRateLimiter] = None,
        clock: Optional[Clock] = None,
        max_tracked_keys: Optional[int] = None,
        llm_strict_tools: Optional[bool] = None,
        tool_validate_args: Optional[bool] = None,
    ) -> None:
        self._tools: Dict[str, Tool] = {}
        # When True, invoke validates arguments against the tool's JSON schema
        # before run (OpenAI FunctionTool / Anthropic tool_use style).
        self.strict_schema = strict_schema
        # None means read PROAGENT_LLM_STRICT_TOOLS / PROAGENT_TOOL_VALIDATE_ARGS
        # on each export / invoke so tests can flip env without reconstructing.
        self.llm_strict_tools = llm_strict_tools
        self.tool_validate_args = tool_validate_args
        # None means read PROAGENT_TOOL_TIMEOUT_S / PROAGENT_TOOL_TIMEOUTS on
        # each invoke so tests can change env without reconstructing. An
        # explicit 0 disables the registry default.
        self.default_timeout_s = default_timeout_s
        self.timeout_overrides = timeout_overrides
        # None means read PROAGENT_TOOL_RATE_LIMITS on each invoke. Empty
        # policy plus Tool.rate_limit=None leaves the call unlimited.
        self.rate_limit_policy = rate_limit_policy
        if rate_limiter is not None:
            self.rate_limiter = rate_limiter
        else:
            limiter_kwargs: Dict[str, Any] = {}
            if clock is not None:
                limiter_kwargs["clock"] = clock
            if max_tracked_keys is not None:
                limiter_kwargs["max_tracked_keys"] = max_tracked_keys
            self.rate_limiter = SlidingWindowRateLimiter(**limiter_kwargs)
        # Optional shutdown hooks (MCP sessions). Empty for builtins.
        self._closers: List[Callable[[], None]] = []

    def effective_timeout_s(self, tool: Tool) -> Optional[float]:
        """Resolve the invoke bound. None means no wait_for timeout."""
        default_timeout_s = self.default_timeout_s
        overrides = self.timeout_overrides
        if default_timeout_s is None or overrides is None:
            from proagent_os.config import get_settings

            settings = get_settings()
            if default_timeout_s is None:
                default_timeout_s = settings.tool_timeout_s
            if overrides is None:
                overrides = parse_tool_timeouts(settings.tool_timeouts)
        return resolve_tool_timeout_s(
            tool.name,
            tool_timeout_s=getattr(tool, "timeout_s", None),
            default_timeout_s=default_timeout_s,
            overrides=overrides,
        )

    def effective_rate_limit(self, tool: Tool) -> Optional[RateLimitRule]:
        """Resolve the invoke cap. None means this call is unlimited."""
        policy = self.rate_limit_policy
        if policy is None:
            from proagent_os.config import get_settings

            policy = parse_tool_rate_limits(get_settings().tool_rate_limits)
        return resolve_tool_rate_limit(
            tool.name,
            tool_rate_limit=getattr(tool, "rate_limit", None),
            policy=policy,
        )

    def register(self, tool: Tool) -> None:
        # Snapshot the tool's own flag before the process-wide approval policy
        # may set requires_human_approval. Tenant replace-mode can drop the
        # global list; builtin and MCP flags recorded here still pause.
        tool.requires_human_approval_base = bool(  # type: ignore[attr-defined]
            getattr(tool, "requires_human_approval", False)
        )
        self._tools[tool.name] = tool

    def add_closer(self, fn: Callable[[], None]) -> None:
        """Register a shutdown hook. Used by the opt-in MCP adapter."""
        self._closers.append(fn)

    def close(self) -> None:
        """Run shutdown hooks once. A no-op when nothing was attached."""
        closers = self._closers
        self._closers = []
        for fn in closers:
            try:
                fn()
            except Exception:
                logger.exception("tool registry closer failed")

    def get(self, name: str) -> Optional[Tool]:
        return self._tools.get(name)

    def list(self) -> List[Dict[str, Any]]:
        return [t.schema() for t in self._tools.values()]

    def _settings_flag(self, stored: Optional[bool], attr: str) -> bool:
        if stored is not None:
            return bool(stored)
        from proagent_os.config import get_settings

        return bool(getattr(get_settings(), attr))

    def llm_strict_tools_enabled(self) -> bool:
        return self._settings_flag(self.llm_strict_tools, "llm_strict_tools")

    def tool_validate_args_enabled(self) -> bool:
        # Strict tool export implies the pre-invocation check so optional
        # ``null`` values from a constrained decoder never reach handlers.
        return self._settings_flag(self.tool_validate_args, "tool_validate_args") or (
            self.llm_strict_tools_enabled()
        )

    def _prepare_arguments(
        self, tool: Tool, arguments: Any
    ) -> tuple[Any, Optional[ToolResult]]:
        """Strip optional nulls and run the opt-in argument check.

        Returns ``(arguments, None)`` when the check is off or succeeds.
        Failures are ``invalid_arguments`` results and must not execute.
        """
        if not self.tool_validate_args_enabled():
            return arguments, None
        raw = arguments if arguments is not None else {}
        cleaned, err = prepare_tool_arguments(
            tool.parameters if isinstance(tool.parameters, dict) else {},
            raw,  # type: ignore[arg-type]
            strict_mode=self.llm_strict_tools_enabled(),
        )
        if err:
            return raw, ToolResult(
                ok=False,
                output=invalid_arguments_result_payload(tool.name, err),
                error=invalid_arguments_error(err),
            )
        return cleaned, None

    def openai_tools(
        self,
        names: Optional[Sequence[str]] = None,
        *,
        strict: Optional[bool] = None,
    ) -> List[Dict[str, Any]]:
        if names is None:
            exported = [t.openai_tool() for t in self._tools.values()]
        else:
            exported = []
            for name in names:
                tool = self._tools.get(name)
                if tool:
                    exported.append(tool.openai_tool())
        use_strict = self.llm_strict_tools_enabled() if strict is None else bool(strict)
        if not use_strict:
            return exported
        return [to_strict_openai_tool(item) for item in exported]

    def to_openai_tools(
        self,
        names: Optional[Sequence[str]] = None,
        *,
        strict: Optional[bool] = None,
    ) -> List[Dict[str, Any]]:
        """Alias for ``openai_tools`` (OpenAI function-tool export)."""
        return self.openai_tools(names, strict=strict)

    def validate(
        self,
        name: str,
        arguments: Any,
        *,
        strict: Optional[bool] = None,
    ) -> ToolResult:
        """Validate without executing. Unknown tool → error (same as invoke)."""
        tool = self.get(name)
        if not tool:
            return ToolResult(ok=False, output=None, error=f"Unknown tool: {name}")
        prepared, prep_error = self._prepare_arguments(tool, arguments)
        if prep_error is not None:
            return prep_error
        use_strict = self.strict_schema if strict is None else strict
        result, observation = validate_tool_call(
            name,
            prepared,
            tool.parameters,
            strict=use_strict,
        )
        if result.ok:
            return ToolResult(ok=True, output={"valid": True}, error=None)
        return ToolResult(ok=False, output=observation, error=result.error_message())

    async def invoke(self, name: str, arguments: Dict[str, Any], ctx: ToolContext) -> ToolResult:
        result = await self._invoke_impl(name, arguments, ctx)
        try:
            from proagent_os.observability.prometheus import record_tool_call

            record_tool_call("ok" if result.ok else "error")
        except Exception:
            pass
        return result

    async def _invoke_impl(self, name: str, arguments: Dict[str, Any], ctx: ToolContext) -> ToolResult:
        tool = self.get(name)
        if not tool:
            return ToolResult(ok=False, output=None, error=f"Unknown tool: {name}")
        # Fail fast on malformed args before schema validation, approval-side
        # effects, rate-limit quota, or the timeout budget.
        prepared, prep_error = self._prepare_arguments(
            tool, arguments if arguments is not None else {}
        )
        if prep_error is not None:
            return prep_error
        arguments = prepared if isinstance(prepared, dict) else (arguments or {})
        check = self.validate(name, arguments)
        if not check.ok:
            # Do not execute: no shell-out, no HTTP, no URL follow from bad args.
            # Schema failures also do not consume rate-limit quota.
            return check
        rule = self.effective_rate_limit(tool)
        if rule is not None:
            decision = self.rate_limiter.check(ctx.tenant_id, name, rule)
            if not decision.allowed:
                retry_after_s = float(decision.retry_after_s)
                logger.warning(
                    "tool_rate_limited name=%s tenant_id=%s limit=%s window_s=%s retry_after_s=%s",
                    name,
                    ctx.tenant_id,
                    rule.max_calls,
                    rule.window_s,
                    round(retry_after_s, 3),
                )
                return ToolResult(
                    ok=False,
                    output=rate_limit_observation(name, rule, retry_after_s),
                    error=rate_limit_error_message(name, rule, retry_after_s),
                )
        timeout_s = self.effective_timeout_s(tool)
        if timeout_s is not None:
            # MCP and other thread-offloaded tools read this so a cancelled
            # waiter can refuse to send after the registry deadline.
            ctx.extras["_invoke_deadline_monotonic"] = time.monotonic() + timeout_s
        try:
            if timeout_s is not None:
                try:
                    return await asyncio.wait_for(
                        tool.run(arguments or {}, ctx),
                        timeout=timeout_s,
                    )
                except TimeoutError:
                    # asyncio.TimeoutError is TimeoutError on 3.11+. wait_for
                    # raises this on its deadline. Outer CancelledError is
                    # not a TimeoutError and is re-raised below.
                    logger.warning(
                        "tool_timeout name=%s timeout_s=%s",
                        name,
                        timeout_s,
                    )
                    return ToolResult(
                        ok=False,
                        output=timeout_observation(name, timeout_s),
                        error=timeout_error_message(name, timeout_s),
                    )
            return await tool.run(arguments or {}, ctx)
        except asyncio.CancelledError:
            # Client disconnect or task cancel must not become a timeout
            # observation or a swallowed tool error.
            raise
        except Exception as exc:  # noqa: BLE001
            return ToolResult(ok=False, output=None, error=str(exc))
