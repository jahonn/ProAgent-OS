"""Opt-in operator policy that marks registered tools as requiring HITL.

Default is empty: no extra tool is gated, and ``request_run_approval`` keeps
its builtin flag. When a name matches, the registry sets
``requires_human_approval`` so the existing pause → checkpoint → approve →
execute-once receipt path runs. This module does not invoke tools and does
not import the MCP adapter.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Iterable, List, Sequence

logger = logging.getLogger("proagent.tools")

_MAX_TOKENS = 64
_EXACT = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,63}$")
_PREFIX = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,62}$")


@dataclass(frozen=True)
class ToolApprovalPolicy:
    """Parsed ``PROAGENT_TOOL_APPROVAL_REQUIRED``. Empty means no extra gates."""

    match_all: bool = False
    exact: frozenset[str] = frozenset()
    prefixes: tuple[str, ...] = ()

    @property
    def is_empty(self) -> bool:
        return not self.match_all and not self.exact and not self.prefixes

    def matches(self, tool_name: str) -> bool:
        if not isinstance(tool_name, str) or not tool_name:
            return False
        if self.match_all:
            return True
        if tool_name in self.exact:
            return True
        return any(tool_name.startswith(prefix) for prefix in self.prefixes)


def parse_tool_approval_required(raw: object) -> ToolApprovalPolicy:
    """Parse a comma-separated policy. Invalid tokens are skipped, not raised.

    Tokens:

    * empty / whitespace — no extra gates
    * ``*`` — every registered tool
    * exact registered name (``http_fetch``, ``mcp_notes_search``)
    * prefix ending in ``*`` (``mcp_*`` matches names that start with ``mcp_``)

    Unknown names are kept; they simply match nothing until that tool exists.
    """
    if raw is None:
        return ToolApprovalPolicy()
    if not isinstance(raw, str):
        logger.warning("PROAGENT_TOOL_APPROVAL_REQUIRED is not a string; ignoring")
        return ToolApprovalPolicy()
    text = raw.strip()
    if not text:
        return ToolApprovalPolicy()

    match_all = False
    exact: set[str] = set()
    prefixes: List[str] = []
    seen_prefix: set[str] = set()
    tokens = [part.strip() for part in text.split(",")]
    if len(tokens) > _MAX_TOKENS:
        logger.warning(
            "PROAGENT_TOOL_APPROVAL_REQUIRED lists %s tokens; using the first %s",
            len(tokens),
            _MAX_TOKENS,
        )
        tokens = tokens[:_MAX_TOKENS]
    for token in tokens:
        if not token:
            continue
        if token == "*":
            match_all = True
            continue
        if token.endswith("*"):
            prefix = token[:-1]
            if _PREFIX.fullmatch(prefix) is None:
                logger.warning(
                    "PROAGENT_TOOL_APPROVAL_REQUIRED token %r is not a usable prefix; skipping",
                    token,
                )
                continue
            if prefix not in seen_prefix:
                seen_prefix.add(prefix)
                prefixes.append(prefix)
            continue
        if _EXACT.fullmatch(token) is None:
            logger.warning(
                "PROAGENT_TOOL_APPROVAL_REQUIRED token %r is not a usable tool name; skipping",
                token,
            )
            continue
        exact.add(token)
    return ToolApprovalPolicy(
        match_all=match_all,
        exact=frozenset(exact),
        prefixes=tuple(prefixes),
    )


def apply_tool_approval_policy(tools: Iterable[object], policy: ToolApprovalPolicy) -> int:
    """Set ``requires_human_approval`` on matching tools. Never clears a True flag.

    Returns how many tools were newly marked. ``request_run_approval`` stays
    gated even when the policy is empty.
    """
    if policy.is_empty:
        return 0
    marked = 0
    for tool in tools:
        name = getattr(tool, "name", None)
        if not isinstance(name, str) or not policy.matches(name):
            continue
        if getattr(tool, "requires_human_approval", False):
            continue
        try:
            tool.requires_human_approval = True  # type: ignore[attr-defined]
        except Exception:
            logger.warning("could not mark tool %s as requiring approval", name)
            continue
        marked += 1
    return marked


def registry_tools(registry: object) -> Sequence[object]:
    """Tools currently on a ``ToolRegistry``. Missing internals yield []."""
    stored = getattr(registry, "_tools", None)
    if not isinstance(stored, dict):
        return []
    return list(stored.values())
