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
import sqlite3
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Sequence

logger = logging.getLogger("proagent.tools")

_MAX_TOKENS = 64
_MAX_TENANT_PATTERNS = 100
_MAX_PATTERN_CHARS = 128
_EXACT = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,63}$")
_PREFIX = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,62}$")
_MODES = frozenset({"merge", "replace"})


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


def parse_tool_approval_required(
    raw: object, *, max_tokens: int = _MAX_TOKENS
) -> ToolApprovalPolicy:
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
    cap = max_tokens if isinstance(max_tokens, int) and max_tokens > 0 else _MAX_TOKENS
    if len(tokens) > cap:
        logger.warning(
            "PROAGENT_TOOL_APPROVAL_REQUIRED lists %s tokens; using the first %s",
            len(tokens),
            cap,
        )
        tokens = tokens[:cap]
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


def is_usable_approval_pattern(token: str) -> bool:
    """True when ``token`` is ``*``, an exact tool name, or a prefix glob."""
    if not isinstance(token, str) or not token:
        return False
    if token == "*":
        return True
    if token.endswith("*"):
        return _PREFIX.fullmatch(token[:-1]) is not None
    return _EXACT.fullmatch(token) is not None


def normalize_approval_patterns(patterns: object) -> List[str]:
    """Validate and normalize a tenant pattern list.

    Raises ``ValueError`` for a non-list, empty or non-string items, more
    than 100 items, items longer than 128 characters, or tokens the matcher
    cannot use. Duplicates are dropped; order is preserved.
    """
    if not isinstance(patterns, list):
        raise ValueError("patterns must be a list of strings")
    if len(patterns) > _MAX_TENANT_PATTERNS:
        raise ValueError(f"patterns cannot exceed {_MAX_TENANT_PATTERNS} items")
    normalized: List[str] = []
    seen: set[str] = set()
    for item in patterns:
        if not isinstance(item, str):
            raise ValueError("each pattern must be a non-empty string")
        token = item.strip()
        if not token:
            raise ValueError("each pattern must be a non-empty string")
        if len(token) > _MAX_PATTERN_CHARS:
            raise ValueError(
                f"each pattern must be at most {_MAX_PATTERN_CHARS} characters"
            )
        if not is_usable_approval_pattern(token):
            raise ValueError(f"pattern {token!r} is not a usable tool name or prefix")
        if token not in seen:
            seen.add(token)
            normalized.append(token)
    return normalized


def policy_from_patterns(patterns: Sequence[str]) -> ToolApprovalPolicy:
    """Build a policy from already-normalized pattern strings."""
    if not patterns:
        return ToolApprovalPolicy()
    return parse_tool_approval_required(
        ",".join(patterns), max_tokens=_MAX_TENANT_PATTERNS
    )


def patterns_from_policy(policy: ToolApprovalPolicy) -> List[str]:
    """Serialize a parsed policy back to matcher tokens."""
    tokens: List[str] = []
    if policy.match_all:
        tokens.append("*")
    tokens.extend(sorted(policy.exact))
    tokens.extend(f"{prefix}*" for prefix in policy.prefixes)
    return tokens


def union_tool_approval_policies(
    left: ToolApprovalPolicy, right: ToolApprovalPolicy
) -> ToolApprovalPolicy:
    """Union of two policies. ``*`` on either side matches every tool."""
    prefixes: List[str] = []
    seen: set[str] = set()
    for prefix in tuple(left.prefixes) + tuple(right.prefixes):
        if prefix not in seen:
            seen.add(prefix)
            prefixes.append(prefix)
    return ToolApprovalPolicy(
        match_all=bool(left.match_all or right.match_all),
        exact=frozenset(set(left.exact) | set(right.exact)),
        prefixes=tuple(prefixes),
    )


def current_global_approval_policy() -> ToolApprovalPolicy:
    """Process-wide ``PROAGENT_TOOL_APPROVAL_REQUIRED`` policy."""
    from proagent_os.config import get_settings

    return parse_tool_approval_required(get_settings().tool_approval_required)


def get_tenant_approval_policy(tenant_id: str) -> Optional[Dict[str, Any]]:
    """Return the stored override, or ``None`` when the tenant uses global defaults.

    A corrupt row is treated as missing so a bad write cannot drop the
    process-wide baseline.
    """
    from proagent_os.db import get_db, loads

    if not isinstance(tenant_id, str) or not tenant_id:
        return None
    row = get_db().fetchone(
        """
        SELECT tenant_id, mode, patterns_json, updated_at, updated_by
        FROM tenant_approval_policies WHERE tenant_id=?
        """,
        (tenant_id,),
    )
    if row is None:
        return None
    raw_patterns = loads(row.get("patterns_json") or "", None)
    try:
        patterns = normalize_approval_patterns(raw_patterns)
    except ValueError:
        logger.warning(
            "tenant_approval_policy_corrupt tenant_id=%s; falling back to global",
            tenant_id,
        )
        return None
    mode = row.get("mode") if row.get("mode") in _MODES else "merge"
    return {
        "tenant_id": row["tenant_id"],
        "mode": mode,
        "patterns": patterns,
        "updated_at": row.get("updated_at") or "",
        "updated_by": row.get("updated_by") or "",
    }


def upsert_tenant_approval_policy(
    tenant_id: str,
    *,
    mode: str,
    patterns: Sequence[str],
    updated_by: str = "",
) -> Dict[str, Any]:
    """Insert or replace one tenant override.

    Raises ``KeyError`` when the tenant does not exist and ``ValueError``
    when ``mode`` or ``patterns`` are not usable.
    """
    from proagent_os.db import dumps, get_db, utcnow

    if mode not in _MODES:
        raise ValueError("mode must be merge or replace")
    normalized = normalize_approval_patterns(list(patterns))
    found = get_db().fetchone("SELECT id FROM tenants WHERE id=?", (tenant_id,))
    if found is None:
        raise KeyError(tenant_id)
    now = utcnow()
    actor = updated_by if isinstance(updated_by, str) else ""
    try:
        with get_db().connect() as conn:
            conn.execute(
                """
                INSERT INTO tenant_approval_policies (
                    tenant_id, mode, patterns_json, updated_at, updated_by
                ) VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(tenant_id) DO UPDATE SET
                    mode=excluded.mode,
                    patterns_json=excluded.patterns_json,
                    updated_at=excluded.updated_at,
                    updated_by=excluded.updated_by
                """,
                (tenant_id, mode, dumps(normalized), now, actor),
            )
    except sqlite3.IntegrityError as exc:
        raise KeyError(tenant_id) from exc
    stored = get_tenant_approval_policy(tenant_id)
    if stored is None:
        raise KeyError(tenant_id)
    return stored


def delete_tenant_approval_policy(tenant_id: str) -> bool:
    """Drop the override so the tenant returns to global defaults.

    Returns True when a row was removed. Raises ``KeyError`` when the
    tenant does not exist.
    """
    from proagent_os.db import get_db

    found = get_db().fetchone("SELECT id FROM tenants WHERE id=?", (tenant_id,))
    if found is None:
        raise KeyError(tenant_id)
    with get_db().connect() as conn:
        cur = conn.execute(
            "DELETE FROM tenant_approval_policies WHERE tenant_id=?",
            (tenant_id,),
        )
        return cur.rowcount > 0


def resolve_tool_approval_policy(
    global_policy: ToolApprovalPolicy,
    tenant_id: str,
    store: object = None,
) -> ToolApprovalPolicy:
    """Effective HITL pattern policy for one tenant.

    No override returns ``global_policy`` unchanged. ``merge`` unions the
    global patterns with the tenant list. ``replace`` uses the tenant list
    only, including an empty list.
    """
    getter = getattr(store, "get_tenant_approval_policy", None) if store is not None else None
    if callable(getter):
        override = getter(tenant_id)
    else:
        override = get_tenant_approval_policy(tenant_id)
    if not override:
        return global_policy
    patterns = override.get("patterns") if isinstance(override, dict) else None
    if not isinstance(patterns, list):
        patterns = []
    tenant_policy = policy_from_patterns([p for p in patterns if isinstance(p, str)])
    mode = override.get("mode") if isinstance(override, dict) else "merge"
    if mode == "replace":
        return tenant_policy
    return union_tool_approval_policies(global_policy, tenant_policy)


def effective_approval_policy_for_tenant(tenant_id: str) -> ToolApprovalPolicy:
    """Resolve the live global policy with any stored tenant override."""
    return resolve_tool_approval_policy(current_global_approval_policy(), tenant_id)


def tool_requires_approval_for_tenant(tool: object, tenant_id: str) -> bool:
    """True when this tenant's run must pause before invoking ``tool``.

    Builtin and MCP flags snapshotted at registration always pause. The
    process-wide list and any tenant override are evaluated at call time so
    two tenants can disagree about the same registered tool.
    """
    if tool is None:
        return False
    if bool(getattr(tool, "requires_human_approval_base", False)):
        return True
    name = getattr(tool, "name", None)
    if not isinstance(name, str) or not name:
        return False
    return effective_approval_policy_for_tenant(tenant_id).matches(name)
