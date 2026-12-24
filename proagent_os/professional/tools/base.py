from __future__ import annotations

import asyncio
import logging
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence

logger = logging.getLogger("proagent.tools")

from proagent_os.professional.tools.timeout import (
    parse_tool_timeouts,
    resolve_tool_timeout_s,
    timeout_error_message,
    timeout_observation,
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


class Tool(ABC):
    name: str
    description: str
    # When True, the orchestrator pauses the task run (awaiting_human) instead of
    # invoking ``run``. The pause stores a structured pending_action snapshot
    # (tool name + validated arguments). On approve, that snapshot may be
    # invoked once through ToolRegistry. Reject never calls ``run``. The
    # snapshot is not a URL or a shell command.
    requires_human_approval: bool = False
    # Optional per-tool bound in seconds. None falls back to the registry
    # default (PROAGENT_TOOL_TIMEOUT_S). 0 or <= 0 disables the timeout for
    # this tool unless PROAGENT_TOOL_TIMEOUTS names it. See docs/TOOLS.md.
    timeout_s: Optional[float] = None
    parameters: Dict[str, Any] = {
        "type": "object",
        "properties": {},
        "additionalProperties": True,
    }

    @abstractmethod
    async def run(self, arguments: Dict[str, Any], ctx: ToolContext) -> ToolResult:
        raise NotImplementedError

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
    ) -> None:
        self._tools: Dict[str, Tool] = {}
        # When True, invoke validates arguments against the tool's JSON schema
        # before run (OpenAI FunctionTool / Anthropic tool_use style).
        self.strict_schema = strict_schema
        # None means read PROAGENT_TOOL_TIMEOUT_S / PROAGENT_TOOL_TIMEOUTS on
        # each invoke so tests can change env without reconstructing. An
        # explicit 0 disables the registry default.
        self.default_timeout_s = default_timeout_s
        self.timeout_overrides = timeout_overrides
        # Optional shutdown hooks (MCP stdio sessions). Empty for builtins.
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

    def register(self, tool: Tool) -> None:
        self._tools[tool.name] = tool

    def add_closer(self, fn: Callable[[], None]) -> None:
        """Register a shutdown hook. Used by the opt-in MCP stdio adapter."""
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

    def openai_tools(self, names: Optional[Sequence[str]] = None) -> List[Dict[str, Any]]:
        if names is None:
            return [t.openai_tool() for t in self._tools.values()]
        out: List[Dict[str, Any]] = []
        for name in names:
            tool = self._tools.get(name)
            if tool:
                out.append(tool.openai_tool())
        return out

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
        use_strict = self.strict_schema if strict is None else strict
        result, observation = validate_tool_call(
            name,
            arguments,
            tool.parameters,
            strict=use_strict,
        )
        if result.ok:
            return ToolResult(ok=True, output={"valid": True}, error=None)
        return ToolResult(ok=False, output=observation, error=result.error_message())

    async def invoke(self, name: str, arguments: Dict[str, Any], ctx: ToolContext) -> ToolResult:
        tool = self.get(name)
        if not tool:
            return ToolResult(ok=False, output=None, error=f"Unknown tool: {name}")
        check = self.validate(name, arguments if arguments is not None else {})
        if not check.ok:
            # Do not execute: no shell-out, no HTTP, no URL follow from bad args.
            return check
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
