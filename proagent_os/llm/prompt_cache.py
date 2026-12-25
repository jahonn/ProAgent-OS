"""Opt-in prompt caching request hints for OpenAI-compatible chat payloads.

``PROAGENT_PROMPT_CACHE_MODE=off`` (default) leaves the historical wire
format unchanged so strict OpenAI-compatible endpoints keep working.
``openai_key`` attaches a deterministic ``prompt_cache_key``.
``anthropic_ephemeral`` marks stable system prefix messages and the last
tool definition with ``cache_control: {"type": "ephemeral"}``.

When a mode is enabled, tool schemas and system-prefix bytes are
canonicalized so the cached prefix stays stable across turns.
"""

from __future__ import annotations

import hashlib
import logging
from contextvars import ContextVar, Token
from copy import deepcopy
from typing import Any, Dict, List, Mapping, Optional, Sequence

from proagent_os.config import get_settings
from proagent_os.metering import current_tenant_id

logger = logging.getLogger("proagent.llm.prompt_cache")

PROMPT_CACHE_MODES = frozenset({"off", "openai_key", "anthropic_ephemeral"})
_CACHE_CONTROL_EPHEMERAL = {"type": "ephemeral"}
_PROMPT_CACHE_KEY_MAX = 64

_cache_role: ContextVar[str] = ContextVar("proagent_prompt_cache_role", default="")


def bind_prompt_cache_role(role: str) -> Token[str]:
    return _cache_role.set(str(role or "").strip())


def unbind_prompt_cache_role(token: Token[str]) -> None:
    _cache_role.reset(token)


def current_prompt_cache_role() -> str:
    return str(_cache_role.get() or "").strip()


def prompt_cache_mode() -> str:
    try:
        mode = str(get_settings().prompt_cache_mode or "off").strip().lower()
    except Exception:
        return "off"
    return mode if mode in PROMPT_CACHE_MODES else "off"


def prompt_cache_enabled() -> bool:
    return prompt_cache_mode() != "off"


def prompt_cache_status() -> Optional[Dict[str, Any]]:
    """Non-sensitive health payload. ``None`` when caching is off."""
    mode = prompt_cache_mode()
    if mode == "off":
        return None
    try:
        settings = get_settings()
        prefix = str(getattr(settings, "prompt_cache_key_prefix", "") or "")
        read_mult = float(getattr(settings, "llm_cache_read_multiplier", 0.5) or 0.5)
        write_mult = float(getattr(settings, "llm_cache_write_multiplier", 1.0) or 1.0)
    except Exception:
        prefix = ""
        read_mult = 0.5
        write_mult = 1.0
    return {
        "enabled": True,
        "mode": mode,
        "key_prefix_configured": bool(prefix),
        "cache_read_multiplier": read_mult,
        "cache_write_multiplier": write_mult,
    }


def infer_prompt_cache_role(messages: Sequence[Any]) -> str:
    """Best-effort role from the bound harness role or the system prompt."""
    bound = current_prompt_cache_role()
    if bound:
        return _slug(bound)
    for message in messages or []:
        role = str(getattr(message, "role", "") or "")
        if role != "system":
            continue
        text = str(getattr(message, "content", None) or "").strip().lower()
        first = text.split("\n", 1)[0]
        if "planner" in first or "you are the planner" in text:
            return "planner"
        if "aggregator" in first or "you are the aggregator" in text:
            return "synthesizer"
        if "sufficiency judge" in text:
            return "judge"
        if "evaluation judge" in text:
            return "judge"
        if "researcher" in first:
            return "researcher"
        if "analyst" in first:
            return "analyst"
        if first:
            return _slug(first[:48])
        return "system"
    return "chat"


def build_prompt_cache_key(
    messages: Sequence[Any],
    *,
    role: Optional[str] = None,
) -> str:
    """Deterministic cache key scoped to tenant + role/agent."""
    try:
        prefix = str(get_settings().prompt_cache_key_prefix or "")
    except Exception:
        prefix = ""
    tenant = current_tenant_id() or "none"
    scope = _slug(role or infer_prompt_cache_role(messages) or "chat")
    raw = f"{prefix}{tenant}:{scope}"
    if len(raw) <= _PROMPT_CACHE_KEY_MAX:
        return raw
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]
    trimmed_prefix = prefix[: max(0, _PROMPT_CACHE_KEY_MAX - 17)]
    return f"{trimmed_prefix}{digest}"[:_PROMPT_CACHE_KEY_MAX]


def canonicalize_jsonish(value: Any) -> Any:
    """Return a copy with dict keys sorted so serialized bytes stay stable."""
    if isinstance(value, dict):
        return {str(key): canonicalize_jsonish(value[key]) for key in sorted(value, key=str)}
    if isinstance(value, list):
        return [canonicalize_jsonish(item) for item in value]
    if isinstance(value, tuple):
        return [canonicalize_jsonish(item) for item in value]
    return value


def _tool_sort_name(tool: Any) -> str:
    if not isinstance(tool, dict):
        return ""
    fn = tool.get("function")
    if isinstance(fn, dict) and fn.get("name"):
        return str(fn.get("name") or "")
    return str(tool.get("name") or "")


def stabilize_tools(tools: Optional[Sequence[Any]]) -> List[Dict[str, Any]]:
    """Sort tools by name and canonicalize nested schema keys."""
    items = [item for item in (tools or []) if isinstance(item, dict)]
    ordered = sorted(items, key=_tool_sort_name)
    return [canonicalize_jsonish(deepcopy(item)) for item in ordered]


def apply_prompt_cache_hints(
    payload: Dict[str, Any],
    messages: Sequence[Any],
    tools: Optional[Sequence[Any]] = None,
) -> Dict[str, Any]:
    """Mutate ``payload`` with opt-in cache hints. No-op when mode is off."""
    mode = prompt_cache_mode()
    if mode == "off":
        return payload
    if tools:
        payload["tools"] = stabilize_tools(tools)
    if mode == "openai_key":
        payload["prompt_cache_key"] = build_prompt_cache_key(messages)
        return payload
    if mode == "anthropic_ephemeral":
        payload["messages"] = _anthropic_cached_messages(payload.get("messages") or [])
        marked_tools = payload.get("tools")
        if isinstance(marked_tools, list) and marked_tools:
            last = marked_tools[-1]
            if isinstance(last, dict):
                last = dict(last)
                last["cache_control"] = dict(_CACHE_CONTROL_EPHEMERAL)
                marked_tools[-1] = last
                payload["tools"] = marked_tools
        return payload
    return payload


def _anthropic_cached_messages(messages: Sequence[Any]) -> List[Dict[str, Any]]:
    serialized: List[Dict[str, Any]] = []
    last_system = -1
    for index, raw in enumerate(messages or []):
        item = dict(raw) if isinstance(raw, Mapping) else {"role": "user", "content": str(raw)}
        serialized.append(item)
        if str(item.get("role") or "") == "system":
            last_system = index
    if last_system < 0:
        return serialized
    target = dict(serialized[last_system])
    target["content"] = _system_content_with_cache_control(target.get("content"))
    serialized[last_system] = target
    return serialized


def _system_content_with_cache_control(content: Any) -> List[Dict[str, Any]]:
    if isinstance(content, list):
        blocks: List[Dict[str, Any]] = []
        for item in content:
            if isinstance(item, dict):
                blocks.append(dict(item))
            else:
                blocks.append({"type": "text", "text": str(item)})
        if not blocks:
            blocks = [{"type": "text", "text": ""}]
        last = dict(blocks[-1])
        last.setdefault("type", "text")
        last["cache_control"] = dict(_CACHE_CONTROL_EPHEMERAL)
        blocks[-1] = last
        return blocks
    text = "" if content is None else str(content)
    return [
        {
            "type": "text",
            "text": text,
            "cache_control": dict(_CACHE_CONTROL_EPHEMERAL),
        }
    ]


def _slug(value: str) -> str:
    text = "".join(ch.lower() if ch.isalnum() else "-" for ch in str(value or "").strip())
    while "--" in text:
        text = text.replace("--", "-")
    return text.strip("-") or "chat"
