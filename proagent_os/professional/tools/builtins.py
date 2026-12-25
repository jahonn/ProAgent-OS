from __future__ import annotations

import asyncio
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

import httpx

from proagent_os.professional.kb.store import KnowledgeBase
from proagent_os.professional.tools.base import (
    ActionPreview,
    Tool,
    ToolContext,
    ToolRegistry,
    ToolResult,
)


class HttpFetchTool(Tool):
    name = "http_fetch"
    description = "Fetch a public HTTP(S) URL and return truncated text content."
    read_only = True
    parameters = {
        "type": "object",
        "properties": {
            "url": {"type": "string", "description": "HTTP(S) URL or fixture://name"},
        },
        "required": ["url"],
    }

    async def run(self, arguments: Dict[str, Any], ctx: ToolContext) -> ToolResult:
        url = arguments.get("url")
        if not url:
            return ToolResult(ok=False, output=None, error="url required")
        if url.startswith("fixture://"):
            return await asyncio.to_thread(self._read_fixture, url)
        async with httpx.AsyncClient(timeout=20.0, follow_redirects=True) as client:
            resp = await client.get(url, headers={"User-Agent": "ProAgentOS/0.1"})
            text = resp.text[:8000]
            return ToolResult(ok=True, output={"url": url, "status": resp.status_code, "text": text})

    def _read_fixture(self, url: str) -> ToolResult:
        name = url.replace("fixture://", "")
        path = Path("fixtures") / name
        if not path.exists():
            return ToolResult(ok=False, output=None, error=f"fixture not found: {name}")
        text = path.read_text(encoding="utf-8")
        return ToolResult(ok=True, output={"url": url, "status": 200, "text": text[:8000]})


class FileReadTool(Tool):
    name = "file_read"
    description = "Read a local text/markdown file under fixtures/ or data/ (sandboxed)."
    read_only = True
    parameters = {
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "Relative path under allowed roots"},
        },
        "required": ["path"],
    }

    async def run(self, arguments: Dict[str, Any], ctx: ToolContext) -> ToolResult:
        del ctx
        # Disk I/O must not block the event loop, or ToolRegistry.invoke
        # cannot enforce asyncio.wait_for on the deadline.
        return await asyncio.to_thread(self._run_sync, arguments)

    def _run_sync(self, arguments: Dict[str, Any]) -> ToolResult:
        path_str = arguments.get("path", "")
        path = Path(path_str)
        allowed_roots = [Path("fixtures").resolve(), Path("data").resolve(), Path("skills").resolve()]
        try:
            resolved = path.resolve()
        except Exception as exc:  # noqa: BLE001
            return ToolResult(ok=False, output=None, error=str(exc))
        if not any(str(resolved).startswith(str(root)) for root in allowed_roots):
            return ToolResult(ok=False, output=None, error="path outside allowed roots")
        if not resolved.exists() or not resolved.is_file():
            return ToolResult(ok=False, output=None, error="file not found")
        if resolved.suffix.lower() not in {".md", ".txt", ".json", ".yaml", ".yml", ".csv", ".html"}:
            return ToolResult(ok=False, output=None, error="unsupported file type")
        return ToolResult(ok=True, output={"path": str(path), "content": resolved.read_text(encoding="utf-8")[:20000]})


def _parse_kb_filters(raw: Any) -> Optional[Dict[str, Any]]:
    if raw is None or raw == "":
        return None
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str):
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            return None
        return parsed if isinstance(parsed, dict) else None
    return None


class KbSearchTool(Tool):
    name = "kb_search"
    description = (
        "Search the tenant knowledge base (BM25 by default; honors "
        "PROAGENT_KB_RETRIEVAL and PROAGENT_KB_RETRIEVAL_MODE)."
    )
    read_only = True
    parameters = {
        "type": "object",
        "properties": {
            "query": {"type": "string"},
            "top_k": {"type": "integer", "default": 5},
            "mode": {
                "type": "string",
                "enum": ["hybrid", "bm25", "vector"],
                "description": "Optional retrieval mode override: hybrid, bm25, or vector.",
            },
            "filters": {
                "type": "string",
                "description": (
                    "Optional JSON object of metadata filters, for example "
                    '{"source":"manual","tags":["ops"]}.'
                ),
            },
        },
        "required": ["query"],
    }

    async def run(self, arguments: Dict[str, Any], ctx: ToolContext) -> ToolResult:
        query = arguments.get("query", "")
        top_k = int(arguments.get("top_k", 5))
        mode = arguments.get("mode")
        filters = _parse_kb_filters(arguments.get("filters"))
        hits = await asyncio.to_thread(
            self._search, ctx.tenant_id, query, top_k, mode, filters
        )
        return ToolResult(ok=True, output={"query": query, "hits": hits})

    def _search(
        self,
        tenant_id: str,
        query: str,
        top_k: int,
        mode: Any = None,
        filters: Any = None,
    ) -> Any:
        kb = KnowledgeBase()
        mode_value = str(mode).strip() if mode else None
        filter_value = filters if isinstance(filters, dict) else None
        return kb.search(
            tenant_id,
            query,
            top_k=top_k,
            mode=mode_value,
            filters=filter_value,
        )


class MemorySearchTool(Tool):
    name = "memory_search"
    description = (
        "Search this tenant's long-term memories (and the current session's "
        "memories when a session is bound). Read-only."
    )
    read_only = True
    parameters = {
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "Keyword or CJK query"},
            "limit": {"type": "integer", "default": 5},
            "tags": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Optional tags that hits must all contain",
            },
        },
        "required": ["query"],
    }

    async def run(self, arguments: Dict[str, Any], ctx: ToolContext) -> ToolResult:
        from proagent_os.harness.memory import MemoryValidationError, search_memories

        query = str(arguments.get("query") or "").strip()
        if not query:
            return ToolResult(ok=False, output=None, error="query required")
        limit = arguments.get("limit", 5)
        tags = arguments.get("tags")
        session_id = ""
        extras = ctx.extras if isinstance(ctx.extras, dict) else {}
        session_id = str(extras.get("session_id") or "").strip() or None
        try:
            hits = await asyncio.to_thread(
                search_memories,
                ctx.tenant_id,
                query,
                session_id=session_id,
                tags=tags if isinstance(tags, list) else None,
                limit=int(limit) if limit is not None else 5,
                include_tenant_scope=True,
            )
        except (MemoryValidationError, TypeError, ValueError) as exc:
            return ToolResult(ok=False, output=None, error=str(exc))
        return ToolResult(ok=True, output={"query": query, "hits": hits})


class MemorySaveTool(Tool):
    name = "memory_save"
    description = (
        "Save or upsert a durable long-term memory for this tenant. "
        "Use scope=session to keep a fact on the current session only."
    )
    parameters = {
        "type": "object",
        "properties": {
            "content": {"type": "string"},
            "scope": {"type": "string", "enum": ["tenant", "session"], "default": "tenant"},
            "memory_key": {
                "type": "string",
                "description": "Optional named fact key; repeats update in place",
            },
            "tags": {"type": "array", "items": {"type": "string"}},
            "importance": {"type": "number", "default": 0.5},
            "ttl_s": {"type": "number", "description": "Optional TTL in seconds"},
        },
        "required": ["content"],
    }

    async def run(self, arguments: Dict[str, Any], ctx: ToolContext) -> ToolResult:
        from proagent_os.harness.memory import MemoryValidationError, save_memory

        extras = ctx.extras if isinstance(ctx.extras, dict) else {}
        bound_session = str(extras.get("session_id") or "").strip() or None
        scope = str(arguments.get("scope") or "tenant").strip().lower() or "tenant"
        session_id = bound_session if scope == "session" else None
        try:
            stored = await asyncio.to_thread(
                save_memory,
                ctx.tenant_id,
                content=arguments.get("content") or "",
                scope=scope,
                session_id=session_id,
                memory_key=arguments.get("memory_key"),
                tags=arguments.get("tags") if isinstance(arguments.get("tags"), list) else None,
                importance=arguments.get("importance", 0.5),
                source="tool",
                ttl_s=arguments.get("ttl_s"),
            )
        except (MemoryValidationError, TypeError, ValueError) as exc:
            return ToolResult(ok=False, output=None, error=str(exc))
        return ToolResult(ok=True, output=stored)


class ClockTool(Tool):
    name = "clock"
    description = "Return the current UTC timestamp."
    parameters = {"type": "object", "properties": {}}

    async def run(self, arguments: Dict[str, Any], ctx: ToolContext) -> ToolResult:
        now = datetime.now(timezone.utc)
        return ToolResult(
            ok=True,
            output={"utc": now.isoformat(), "unix": int(now.timestamp()), "timezone": "UTC"},
        )


class EmitRecommendationTool(Tool):
    name = "emit_recommendation"
    description = "Propose an actionable recommendation for human-in-the-loop approval."
    parameters = {
        "type": "object",
        "properties": {
            "title": {"type": "string"},
            "rationale": {"type": "string"},
            "action": {"type": "object"},
        },
        "required": ["title"],
    }

    async def run(self, arguments: Dict[str, Any], ctx: ToolContext) -> ToolResult:
        from proagent_os.proactive.recommendations import RecommendationService

        title = arguments.get("title") or "Untitled recommendation"
        rationale = arguments.get("rationale") or ""
        raw_action = arguments.get("action") or {}
        action = raw_action if isinstance(raw_action, dict) else {}
        rec = await asyncio.to_thread(
            RecommendationService().create,
            ctx.tenant_id,
            title=title,
            rationale=rationale,
            action=action,
            monitor_id=ctx.monitor_id,
            task_id=ctx.task_id,
        )
        return ToolResult(
            ok=True,
            output={"recommendation_id": rec["id"], "status": rec.get("status", "pending"), "title": title},
        )


class RequestRunApprovalTool(Tool):
    """Ask a human to confirm before this gate's body runs (run-level HITL).

    Distinct from ``emit_recommendation`` (proactive inbox). The orchestrator
    honors ``requires_human_approval`` and pauses before ``run``. On approve it
    calls ``run`` once through ToolRegistry. ``action`` is echoed as data. It
    is never fetched, shelled, or dispatched as another tool.
    """

    name = "request_run_approval"
    description = (
        "Pause this task run and ask a human to approve or reject a consequential "
        "action before continuing. Prefer this for run interruptions; use "
        "emit_recommendation for the separate proactive inbox."
    )
    requires_human_approval = True
    parameters = {
        "type": "object",
        "properties": {
            "reason": {"type": "string", "description": "Why human confirmation is needed"},
            "action": {
                "type": "object",
                "description": "Opaque proposed action JSON (never executed as URL/shell)",
            },
        },
        "required": ["reason"],
    }

    async def preview(
        self, args: Dict[str, Any], ctx: ToolContext
    ) -> Optional[ActionPreview | Dict[str, Any]]:
        """Read-only summary of the approval gate. Does not record or execute."""
        del ctx
        payload = args if isinstance(args, dict) else {}
        reason = str(payload.get("reason") or "human_approval_required")
        raw_action = payload.get("action")
        action = raw_action if isinstance(raw_action, dict) else {}
        risk = payload.get("risk_level")
        if not isinstance(risk, str) or not risk.strip():
            risk = action.get("risk_level") if isinstance(action.get("risk_level"), str) else ""
        risk_level = str(risk).strip().lower() if isinstance(risk, str) else ""
        if risk_level not in {"low", "medium", "high", "critical"}:
            risk_level = "high"
        kind = action.get("kind") or action.get("type")
        summary = f"Approve request_run_approval: {reason}"
        if kind:
            summary = f"{summary} ({kind})"
        fields: Dict[str, Any] = {"reason": reason}
        if action:
            fields["action"] = action
        reversible = payload.get("reversible")
        if not isinstance(reversible, bool):
            reversible = action.get("reversible") if isinstance(action.get("reversible"), bool) else None
        return ActionPreview(
            summary=summary,
            risk_level=risk_level,
            reversible=reversible if isinstance(reversible, bool) else None,
            fields=fields,
            source="tool",
        )

    async def run(self, arguments: Dict[str, Any], ctx: ToolContext) -> ToolResult:
        """Record the gate after human approve.

        The orchestrator invokes this only on approve (or a direct registry
        call). ``action`` stays opaque JSON: no HTTP, no shell, no nested tool.
        """
        reason = arguments.get("reason") or "human_approval_required"
        raw_action = arguments.get("action") or {}
        action = raw_action if isinstance(raw_action, dict) else {"_dropped_non_object": True}
        return ToolResult(
            ok=True,
            output={
                "needs_human_approval": False,
                "approved": True,
                "reason": str(reason),
                "action": action,
                "task_id": ctx.task_id,
                "executed": True,
                "side_effect": "approval_recorded",
            },
        )


def _apply_global_approval_policy(registry: ToolRegistry) -> None:
    """Mark tools named by ``PROAGENT_TOOL_APPROVAL_REQUIRED``. Empty is a no-op."""
    from proagent_os.config import get_settings
    from proagent_os.professional.tools.approval import (
        apply_tool_approval_policy,
        parse_tool_approval_required,
        registry_tools,
    )

    policy = parse_tool_approval_required(get_settings().tool_approval_required)
    apply_tool_approval_policy(registry_tools(registry), policy)


def build_builtin_registry(*, strict_schema: bool | None = None) -> ToolRegistry:
    """Register built-in tools.

    ``strict_schema`` defaults to ``Settings.tool_schema_strict`` (env
    ``PROAGENT_TOOL_SCHEMA_STRICT``, default True). Pass an explicit bool in
    tests to avoid reading settings.

    ``PROAGENT_TOOL_APPROVAL_REQUIRED`` (default empty) may mark matching
    builtins as ``requires_human_approval``. ``request_run_approval`` stays
    gated either way.

    ``PROAGENT_TOOL_TIMEOUT_S`` (default 30) and optional
    ``PROAGENT_TOOL_TIMEOUTS`` are copied onto the registry. ``invoke``
    bounds ``tool.run`` with that policy. ``0`` disables the default.

    ``PROAGENT_TOOL_RATE_LIMITS`` (default empty) is copied onto the
    registry. Empty plus ``Tool.rate_limit is None`` leaves invoke unlimited.

    ``PROAGENT_LLM_STRICT_TOOLS`` (default false) rewrites compatible
    OpenAI tool exports with ``strict: true``. ``PROAGENT_TOOL_VALIDATE_ARGS``
    (default false) runs the extra pre-invocation argument check; enabling
    strict tools also turns that check on.
    """
    from proagent_os.config import get_settings
    from proagent_os.professional.tools.rate_limit import parse_tool_rate_limits
    from proagent_os.professional.tools.timeout import parse_tool_timeouts

    settings = get_settings()
    if strict_schema is None:
        strict_schema = bool(settings.tool_schema_strict)
    registry = ToolRegistry(
        strict_schema=strict_schema,
        default_timeout_s=settings.tool_timeout_s,
        timeout_overrides=parse_tool_timeouts(settings.tool_timeouts),
        rate_limit_policy=parse_tool_rate_limits(settings.tool_rate_limits),
        llm_strict_tools=bool(settings.llm_strict_tools),
        tool_validate_args=bool(settings.tool_validate_args),
    )
    for tool in (
        HttpFetchTool(),
        FileReadTool(),
        KbSearchTool(),
        MemorySearchTool(),
        MemorySaveTool(),
        ClockTool(),
        EmitRecommendationTool(),
        RequestRunApprovalTool(),
    ):
        registry.register(tool)
    from proagent_os.harness.subagent import DelegateSubagentTool, subagent_enabled

    if subagent_enabled(settings):
        registry.register(DelegateSubagentTool())
    _apply_global_approval_policy(registry)
    return registry


def build_tool_registry(*, strict_schema: bool | None = None) -> ToolRegistry:
    """Built-in tools, plus MCP tools when ``PROAGENT_MCP_ENABLED`` is set.

    The MCP adapter is imported only when the flag is on. Default off does not
    start a subprocess or open an HTTP session. Call ``registry.close()`` on
    shutdown to stop sessions.
    After MCP tools are registered, the global approval policy is applied again
    so names such as ``mcp_notes_search`` or ``mcp_*`` can gate remote tools.
    """
    registry = build_builtin_registry(strict_schema=strict_schema)
    from proagent_os.config import get_settings

    settings = get_settings()
    if settings.mcp_enabled:
        from proagent_os.professional.tools.mcp_client import attach_mcp_servers

        attach_mcp_servers(registry, settings)
    _apply_global_approval_policy(registry)
    return registry
