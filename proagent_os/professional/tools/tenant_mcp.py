"""Per-tenant Streamable HTTP MCP servers and isolated sessions.

Tenant rows store a URL and optional non-secret headers. Bearer tokens are
never written to SQLite: ``auth_env_var`` names an environment variable whose
value is sent as ``Authorization: Bearer <val>`` at connect time.

``stdio`` is not accepted. A tenant cannot spawn a host subprocess. URLs are
checked with the same SSRF / private-IP / DNS-rebinding rules as the global
MCP client, both when the row is saved and when a session connects.

Sessions are keyed by ``(tenant_id, server_name)``. A run builds a lightweight
tool view that overlays that tenant's enabled MCP tools on the shared
``ToolRegistry`` without mutating it. Tenant A never sees Tenant B's tools.
When a tenant has no enabled servers, resolution returns the shared registry
and makes no network calls.
"""

from __future__ import annotations

import json
import logging
import os
import re
import threading
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence

from proagent_os.db import dumps, get_db, loads, utcnow
from proagent_os.professional.tools.base import Tool, ToolRegistry

logger = logging.getLogger("proagent.mcp")


def _mcp():
    """Import the MCP adapter only when a tenant server is saved or used.

    Lazy import keeps the default mock path from loading the adapter, and
    always binds the current ``mcp_client`` module (tests may pop it).
    """
    from proagent_os.professional.tools import mcp_client

    return mcp_client

SERVER_NAME_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}$")
AUTH_ENV_VAR_RE = re.compile(r"^[A-Z][A-Z0-9_]{0,63}$")
TOOL_PREFIX_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,62}$")
_MAX_SERVERS_PER_TENANT = 16
_MAX_HEADERS = 32
_MAX_APPROVAL_TOOLS = 64
_MAX_HEADER_NAME = 128
_MAX_HEADER_VALUE = 1024
_FORBIDDEN_HEADERS = frozenset({"host", "content-length", "transfer-encoding"})
_SECRET_HEADER_MARKERS = (
    "authorization",
    "api_key",
    "apikey",
    "token",
    "secret",
    "password",
    "cookie",
    "credential",
)
_REDACTED = "[redacted]"

_RUN_REGISTRY: ContextVar[Optional[ToolRegistry]] = ContextVar(
    "tenant_mcp_run_registry", default=None
)


class TenantMcpError(ValueError):
    """Invalid tenant MCP server configuration."""


def allow_private_mcp_hosts() -> bool:
    """Process-wide operator gate. Tenants cannot opt in themselves."""
    from proagent_os.config import get_settings

    return bool(get_settings().mcp_http_allow_private_hosts)


def default_tool_prefix(name: str) -> str:
    """``mcp_<sanitized name>_``, matching global MCP registry naming."""
    cleaned = re.sub(r"[^A-Za-z0-9_]+", "_", name).strip("_")[:24]
    if not cleaned:
        cleaned = "server"
    return f"mcp_{cleaned}_"


def effective_tool_prefix(name: str, tool_prefix: str) -> str:
    prefix = (tool_prefix or "").strip()
    if prefix:
        return prefix
    return default_tool_prefix(name)


def tenant_registry_tool_name(server_name: str, remote: str, tool_prefix: str = "") -> Optional[str]:
    """Map a tenant server + remote tool to a registry name (max 64 chars)."""
    prefix = effective_tool_prefix(server_name, tool_prefix)
    remote_part = re.sub(r"[^A-Za-z0-9_]+", "_", remote).strip("_")[:35]
    if not remote_part:
        return None
    if not (tool_prefix or "").strip():
        server_part = re.sub(r"[^A-Za-z0-9_]+", "_", server_name).strip("_")[:24]
        if not server_part:
            return None
        name = f"mcp_{server_part}_{remote_part}"
    else:
        name = f"{prefix}{remote_part}" if prefix.endswith("_") else f"{prefix}_{remote_part}"
    if len(name) > 64 or re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name) is None:
        return None
    return name


def _is_secret_header(name: str) -> bool:
    lowered = name.strip().lower().replace("-", "_")
    return any(marker in lowered for marker in _SECRET_HEADER_MARKERS)


def redact_headers(headers: Mapping[str, Any]) -> Dict[str, str]:
    """Copy headers with secret-like values replaced. Never returns raw tokens."""
    redacted: Dict[str, str] = {}
    for key, value in headers.items():
        name = str(key)
        if _is_secret_header(name):
            redacted[name] = _REDACTED
        else:
            redacted[name] = str(value) if value is not None else ""
    return redacted


def normalize_server_name(name: str) -> str:
    text = (name or "").strip()
    if SERVER_NAME_RE.fullmatch(text) is None:
        raise TenantMcpError(
            "server name must match ^[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}$"
        )
    return text


def _normalize_auth_env_var(raw: Any) -> str:
    if raw is None:
        return ""
    if not isinstance(raw, str):
        raise TenantMcpError("auth_env_var must be a string")
    text = raw.strip()
    if not text:
        return ""
    if AUTH_ENV_VAR_RE.fullmatch(text) is None:
        raise TenantMcpError(
            "auth_env_var must match ^[A-Z][A-Z0-9_]{0,63}$"
        )
    return text


def _normalize_tool_prefix(raw: Any) -> str:
    if raw is None:
        return ""
    if not isinstance(raw, str):
        raise TenantMcpError("tool_prefix must be a string")
    text = raw.strip()
    if not text:
        return ""
    if TOOL_PREFIX_RE.fullmatch(text) is None:
        raise TenantMcpError(
            "tool_prefix must be empty or match ^[A-Za-z_][A-Za-z0-9_]{0,62}$"
        )
    return text


def _normalize_timeout(raw: Any) -> float:
    try:
        value = float(raw)
    except (TypeError, ValueError) as exc:
        raise TenantMcpError("timeout_s must be a number") from exc
    if value < 1.0 or value > 120.0:
        raise TenantMcpError("timeout_s must be between 1.0 and 120.0")
    return value


def _normalize_approval_tools(raw: Any) -> List[str]:
    if raw is None:
        return []
    if not isinstance(raw, list) or len(raw) > _MAX_APPROVAL_TOOLS:
        raise TenantMcpError(
            f"approval_tools must be a list of at most {_MAX_APPROVAL_TOOLS} strings"
        )
    names: List[str] = []
    seen: set[str] = set()
    for item in raw:
        if not isinstance(item, str) or not item.strip() or "\x00" in item:
            raise TenantMcpError("approval_tools entries must be non-empty strings")
        token = item.strip()
        if token not in seen:
            seen.add(token)
            names.append(token)
    return names


def normalize_headers(raw: Any) -> Dict[str, str]:
    """Validate extra headers. Hop-by-hop names are rejected."""
    if raw is None:
        return {}
    if not isinstance(raw, dict) or len(raw) > _MAX_HEADERS:
        raise TenantMcpError(f"headers must be an object of at most {_MAX_HEADERS} strings")
    headers: Dict[str, str] = {}
    for key, value in raw.items():
        if not isinstance(key, str) or not key.strip():
            raise TenantMcpError("header names must be non-empty strings")
        name = key.strip()
        if len(name) > _MAX_HEADER_NAME or "\x00" in name or "\r" in name or "\n" in name:
            raise TenantMcpError("header name is not usable")
        if name.lower() in _FORBIDDEN_HEADERS:
            raise TenantMcpError(
                f"header {name!r} is not allowed (host, content-length, transfer-encoding)"
            )
        if not isinstance(value, str) or "\x00" in value or "\r" in value or "\n" in value:
            raise TenantMcpError("header values must be strings without CR/LF")
        if len(value) > _MAX_HEADER_VALUE:
            raise TenantMcpError("header value is too long")
        headers[name] = value
    return headers


def validate_tenant_mcp_url(url: str) -> str:
    """Return a usable Streamable HTTP URL or raise ``TenantMcpError``.

    Rejects non-http(s) schemes (including stdio-style values) and, unless
    ``PROAGENT_MCP_HTTP_ALLOW_PRIVATE_HOSTS`` is true, private / metadata /
    loopback addresses.
    """
    if not isinstance(url, str) or not url.strip() or "\x00" in url:
        raise TenantMcpError("url must be a non-empty http(s) Streamable HTTP endpoint")
    text = url.strip()
    lowered = text.lower()
    if lowered.startswith("stdio:") or lowered.startswith("command:"):
        raise TenantMcpError("tenant MCP servers must use Streamable HTTP, not stdio")
    mcp = _mcp()
    try:
        return mcp.validate_mcp_http_url(text, allow_private_url=allow_private_mcp_hosts())
    except mcp.McpClientError as exc:
        raise TenantMcpError(str(exc)) from exc


def _require_tenant(tenant_id: str) -> None:
    if not isinstance(tenant_id, str) or not tenant_id:
        raise KeyError(tenant_id)
    found = get_db().fetchone("SELECT id FROM tenants WHERE id=?", (tenant_id,))
    if found is None:
        raise KeyError(tenant_id)


def _row_headers(row: Mapping[str, Any]) -> Dict[str, str]:
    parsed = loads(str(row.get("headers_json") or ""), {})
    if not isinstance(parsed, dict):
        return {}
    out: Dict[str, str] = {}
    for key, value in parsed.items():
        if isinstance(key, str) and isinstance(value, str):
            out[key] = value
    return out


def _row_approval_tools(row: Mapping[str, Any]) -> List[str]:
    parsed = loads(str(row.get("approval_tools_json") or ""), [])
    if not isinstance(parsed, list):
        return []
    return [item for item in parsed if isinstance(item, str) and item]


def public_server_dict(row: Mapping[str, Any]) -> Dict[str, Any]:
    """Safe API / audit view. Header secrets and env values are omitted."""
    name = str(row.get("name") or "")
    prefix = str(row.get("tool_prefix") or "")
    return {
        "tenant_id": str(row.get("tenant_id") or ""),
        "name": name,
        "url": str(row.get("url") or ""),
        "enabled": bool(int(row.get("enabled") or 0)),
        "tool_prefix": prefix,
        "effective_tool_prefix": effective_tool_prefix(name, prefix),
        "require_approval": bool(int(row.get("require_approval") or 0)),
        "approval_tools": _row_approval_tools(row),
        "timeout_s": float(row.get("timeout_s") or 15.0),
        "auth_env_var": str(row.get("auth_env_var") or ""),
        "headers": redact_headers(_row_headers(row)),
        "updated_at": str(row.get("updated_at") or ""),
        "updated_by": str(row.get("updated_by") or ""),
    }


def _fetch_row(tenant_id: str, name: str) -> Optional[Dict[str, Any]]:
    return get_db().fetchone(
        """
        SELECT tenant_id, name, url, enabled, tool_prefix, require_approval,
               approval_tools_json, timeout_s, auth_env_var, headers_json,
               updated_at, updated_by
        FROM tenant_mcp_servers
        WHERE tenant_id=? AND name=?
        """,
        (tenant_id, name),
    )


def list_tenant_mcp_servers(tenant_id: str) -> List[Dict[str, Any]]:
    """Safe server dicts for one tenant. Missing tenant raises ``KeyError``."""
    _require_tenant(tenant_id)
    rows = get_db().fetchall(
        """
        SELECT tenant_id, name, url, enabled, tool_prefix, require_approval,
               approval_tools_json, timeout_s, auth_env_var, headers_json,
               updated_at, updated_by
        FROM tenant_mcp_servers
        WHERE tenant_id=?
        ORDER BY name ASC
        """,
        (tenant_id,),
    )
    return [public_server_dict(row) for row in rows]


def get_tenant_mcp_server(tenant_id: str, name: str) -> Optional[Dict[str, Any]]:
    """Safe server dict, or ``None`` when the row is missing."""
    _require_tenant(tenant_id)
    try:
        slug = normalize_server_name(name)
    except TenantMcpError:
        return None
    row = _fetch_row(tenant_id, slug)
    if row is None:
        return None
    return public_server_dict(row)


def _list_enabled_rows(tenant_id: str) -> List[Dict[str, Any]]:
    if not isinstance(tenant_id, str) or not tenant_id:
        return []
    try:
        rows = get_db().fetchall(
            """
            SELECT tenant_id, name, url, enabled, tool_prefix, require_approval,
                   approval_tools_json, timeout_s, auth_env_var, headers_json,
                   updated_at, updated_by
            FROM tenant_mcp_servers
            WHERE tenant_id=? AND enabled=1
            ORDER BY name ASC
            """,
            (tenant_id,),
        )
    except Exception:
        logger.exception("failed to list tenant MCP servers tenant_id=%s", tenant_id)
        return []
    return list(rows or [])


def upsert_tenant_mcp_server(
    tenant_id: str,
    name: str,
    *,
    url: str,
    enabled: bool = True,
    tool_prefix: str = "",
    require_approval: bool = False,
    approval_tools: Optional[Sequence[str]] = None,
    timeout_s: float = 15.0,
    auth_env_var: str = "",
    headers: Optional[Mapping[str, str]] = None,
    updated_by: str = "",
) -> Dict[str, Any]:
    """Insert or replace one tenant MCP server.

    Validates tenant existence, name slug, URL SSRF, bounds, and
    ``auth_env_var``. Invalidates any cached session for ``(tenant_id, name)``.
    """
    _require_tenant(tenant_id)
    slug = normalize_server_name(name)
    existing = _fetch_row(tenant_id, slug)
    if existing is None:
        count_row = get_db().fetchone(
            "SELECT COUNT(*) AS n FROM tenant_mcp_servers WHERE tenant_id=?",
            (tenant_id,),
        )
        count = int((count_row or {}).get("n") or 0)
        if count >= _MAX_SERVERS_PER_TENANT:
            raise TenantMcpError(
                f"a tenant may configure at most {_MAX_SERVERS_PER_TENANT} MCP servers"
            )
    safe_url = validate_tenant_mcp_url(url)
    prefix = _normalize_tool_prefix(tool_prefix)
    tools = _normalize_approval_tools(list(approval_tools or []))
    timeout = _normalize_timeout(timeout_s)
    env_name = _normalize_auth_env_var(auth_env_var)
    safe_headers = normalize_headers(dict(headers or {}))
    now = utcnow()
    actor = updated_by if isinstance(updated_by, str) else ""
    with get_db().connect() as conn:
        conn.execute(
            """
            INSERT INTO tenant_mcp_servers (
                tenant_id, name, url, enabled, tool_prefix, require_approval,
                approval_tools_json, timeout_s, auth_env_var, headers_json,
                updated_at, updated_by
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(tenant_id, name) DO UPDATE SET
                url=excluded.url,
                enabled=excluded.enabled,
                tool_prefix=excluded.tool_prefix,
                require_approval=excluded.require_approval,
                approval_tools_json=excluded.approval_tools_json,
                timeout_s=excluded.timeout_s,
                auth_env_var=excluded.auth_env_var,
                headers_json=excluded.headers_json,
                updated_at=excluded.updated_at,
                updated_by=excluded.updated_by
            """,
            (
                tenant_id,
                slug,
                safe_url,
                1 if enabled else 0,
                prefix,
                1 if require_approval else 0,
                dumps(tools),
                timeout,
                env_name,
                dumps(safe_headers),
                now,
                actor,
            ),
        )
    get_tenant_mcp_manager().invalidate(tenant_id, slug)
    stored = get_tenant_mcp_server(tenant_id, slug)
    if stored is None:
        raise KeyError(tenant_id)
    return stored


def delete_tenant_mcp_server(tenant_id: str, name: str) -> bool:
    """Delete the row and close/evict the cached session.

    Returns True when a row was removed. Raises ``KeyError`` when the tenant
    does not exist.
    """
    _require_tenant(tenant_id)
    slug = normalize_server_name(name)
    with get_db().connect() as conn:
        cur = conn.execute(
            "DELETE FROM tenant_mcp_servers WHERE tenant_id=? AND name=?",
            (tenant_id, slug),
        )
        deleted = cur.rowcount > 0
    get_tenant_mcp_manager().invalidate(tenant_id, slug)
    return deleted


def audit_details_for_server(server: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    """Audit payload with redacted headers and no resolved env values."""
    if not server:
        return {}
    return {
        "name": server.get("name"),
        "url": server.get("url"),
        "enabled": server.get("enabled"),
        "tool_prefix": server.get("tool_prefix"),
        "require_approval": server.get("require_approval"),
        "approval_tools": list(server.get("approval_tools") or []),
        "timeout_s": server.get("timeout_s"),
        "auth_env_var": server.get("auth_env_var") or "",
        "headers": redact_headers(server.get("headers") or {}),
    }


def _runtime_headers(row: Mapping[str, Any]) -> Dict[str, str]:
    headers = dict(_row_headers(row))
    env_name = str(row.get("auth_env_var") or "").strip()
    if env_name:
        value = os.environ.get(env_name, "")
        if value:
            headers["Authorization"] = f"Bearer {value}"
        else:
            logger.warning(
                "tenant MCP server %s/%s auth_env_var %s is unset",
                row.get("tenant_id"),
                row.get("name"),
                env_name,
            )
    return headers


def _config_fingerprint(row: Mapping[str, Any]) -> str:
    payload = {
        "url": row.get("url"),
        "enabled": int(row.get("enabled") or 0),
        "tool_prefix": row.get("tool_prefix") or "",
        "require_approval": int(row.get("require_approval") or 0),
        "approval_tools_json": row.get("approval_tools_json") or "[]",
        "timeout_s": float(row.get("timeout_s") or 15.0),
        "auth_env_var": row.get("auth_env_var") or "",
        "headers_json": row.get("headers_json") or "{}",
        "allow_private": allow_private_mcp_hosts(),
    }
    return json.dumps(payload, sort_keys=True, default=str)


@dataclass
class _CachedTenantSession:
    fingerprint: str
    session: Any
    remote_tools: List[Dict[str, Any]]
    spec_name: str
    tool_prefix: str
    require_approval: bool
    approval_tools: frozenset[str]


class TenantMcpManager:
    """Process-wide cache of per-(tenant, server) Streamable HTTP sessions."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._sessions: Dict[tuple[str, str], _CachedTenantSession] = {}

    def invalidate(self, tenant_id: str, name: str) -> None:
        key = (tenant_id, name)
        with self._lock:
            cached = self._sessions.pop(key, None)
        if cached is not None:
            _close_session(cached.session)

    def close_all(self) -> None:
        with self._lock:
            cached = list(self._sessions.values())
            self._sessions.clear()
        for item in cached:
            _close_session(item.session)

    def session_for(self, row: Mapping[str, Any]) -> Optional[_CachedTenantSession]:
        tenant_id = str(row.get("tenant_id") or "")
        name = str(row.get("name") or "")
        fingerprint = _config_fingerprint(row)
        key = (tenant_id, name)
        with self._lock:
            cached = self._sessions.get(key)
            if cached is not None and cached.fingerprint == fingerprint:
                return cached
            stale = cached
            if stale is not None:
                self._sessions.pop(key, None)
        if stale is not None:
            _close_session(stale.session)

        url = str(row.get("url") or "")
        mcp = _mcp()
        try:
            mcp.validate_mcp_http_url(url, allow_private_url=allow_private_mcp_hosts())
        except mcp.McpClientError as exc:
            logger.warning(
                "tenant MCP server %s/%s blocked at connect: %s",
                tenant_id,
                name,
                exc,
            )
            return None

        spec = mcp.McpServerSpec(
            name=name,
            transport="streamable_http",
            url=url,
            headers=_runtime_headers(row),
            allow_private_url=allow_private_mcp_hosts(),
            require_approval=bool(int(row.get("require_approval") or 0)),
            approval_tools=frozenset(_row_approval_tools(row)),
        )
        timeout_s = float(row.get("timeout_s") or 15.0)
        session = mcp.McpHttpSession(spec, timeout_s=timeout_s)
        try:
            session.start()
            remote_tools = session.list_tools()
        except mcp.McpClientError as exc:
            logger.warning(
                "tenant MCP server %s/%s unavailable: %s",
                tenant_id,
                name,
                exc,
            )
            session.close()
            return None
        except Exception:
            logger.exception(
                "tenant MCP server %s/%s discovery failed",
                tenant_id,
                name,
            )
            session.close()
            return None

        cached = _CachedTenantSession(
            fingerprint=fingerprint,
            session=session,
            remote_tools=remote_tools,
            spec_name=name,
            tool_prefix=str(row.get("tool_prefix") or ""),
            require_approval=spec.require_approval,
            approval_tools=spec.approval_tools,
        )
        with self._lock:
            previous = self._sessions.get(key)
            self._sessions[key] = cached
        if previous is not None and previous is not cached:
            _close_session(previous.session)
        return cached


_MANAGER: Optional[TenantMcpManager] = None
_MANAGER_LOCK = threading.Lock()


def get_tenant_mcp_manager() -> TenantMcpManager:
    global _MANAGER
    with _MANAGER_LOCK:
        if _MANAGER is None:
            _MANAGER = TenantMcpManager()
        return _MANAGER


def close_tenant_mcp_manager() -> None:
    """Close every cached tenant MCP session. Safe to call more than once."""
    global _MANAGER
    with _MANAGER_LOCK:
        manager = _MANAGER
        _MANAGER = None
    if manager is not None:
        manager.close_all()


def _close_session(session: Any) -> None:
    try:
        session.close()
    except Exception:
        logger.exception("failed to close tenant MCP session %s", session.spec.name)


def _overlay_registry(base: ToolRegistry, extra_tools: Sequence[Tool]) -> ToolRegistry:
    """Copy ``base`` tool map and add ``extra_tools``. Does not mutate ``base``."""
    view = ToolRegistry(
        strict_schema=base.strict_schema,
        default_timeout_s=base.default_timeout_s,
        timeout_overrides=base.timeout_overrides,
        rate_limit_policy=base.rate_limit_policy,
        rate_limiter=base.rate_limiter,
        llm_strict_tools=base.llm_strict_tools,
        tool_validate_args=base.tool_validate_args,
    )
    stored = getattr(base, "_tools", None)
    if isinstance(stored, dict):
        for name, tool in stored.items():
            view._tools[name] = tool
    extra_names: List[str] = []
    for tool in extra_tools:
        if view.get(tool.name) is not None:
            logger.warning(
                "tenant MCP tool %s skipped; name already registered",
                tool.name,
            )
            continue
        view.register(tool)
        extra_names.append(tool.name)
    view._tenant_mcp_tool_names = frozenset(extra_names)  # type: ignore[attr-defined]
    return view


def tenant_mcp_tool_names(registry: object) -> frozenset[str]:
    names = getattr(registry, "_tenant_mcp_tool_names", None)
    if isinstance(names, frozenset):
        return names
    if isinstance(names, (set, list, tuple)):
        return frozenset(str(item) for item in names)
    return frozenset()


def current_run_registry(fallback: ToolRegistry) -> ToolRegistry:
    current = _RUN_REGISTRY.get()
    return current if current is not None else fallback


@contextmanager
def bind_tenant_mcp_tools(tenant_id: str, base_registry: ToolRegistry) -> Iterator[ToolRegistry]:
    """Bind the per-run overlay for ``tenant_id``. Restores the previous view."""
    view = resolve_tenant_mcp_tools(tenant_id, base_registry)
    from proagent_os.professional.tools.http_tools import resolve_tenant_http_tools

    view = resolve_tenant_http_tools(tenant_id, view)
    token = _RUN_REGISTRY.set(view)
    try:
        yield view
    finally:
        _RUN_REGISTRY.reset(token)


def resolve_tenant_mcp_tools(tenant_id: str, base_registry: ToolRegistry) -> ToolRegistry:
    """Overlay this tenant's enabled MCP tools on ``base_registry``.

    Returns ``base_registry`` unchanged when the tenant has no enabled
    servers (zero network). Discovery failures skip that server and do not
    crash the run. The shared registry is never mutated.
    """
    rows = _list_enabled_rows(tenant_id)
    if not rows:
        return base_registry
    manager = get_tenant_mcp_manager()
    extra: List[Tool] = []
    seen: set[str] = set()
    base_names = set(getattr(base_registry, "_tools", {}) or {})
    for row in rows:
        cached = manager.session_for(row)
        if cached is None:
            continue
        for item in cached.remote_tools:
            remote = item.get("name")
            if not isinstance(remote, str) or not remote.strip():
                continue
            remote = remote.strip()
            reg_name = tenant_registry_tool_name(
                cached.spec_name, remote, cached.tool_prefix
            )
            if reg_name is None:
                logger.warning(
                    "tenant MCP tool %s/%s skipped; name is not usable",
                    cached.spec_name,
                    remote,
                )
                continue
            if reg_name in seen or reg_name in base_names:
                logger.warning("tenant MCP tool %s skipped; name already registered", reg_name)
                continue
            seen.add(reg_name)
            gated = cached.require_approval or remote in cached.approval_tools
            mcp = _mcp()
            extra.append(
                mcp.McpProxyTool(
                    registry_name=reg_name,
                    description=mcp._description(
                        cached.spec_name, remote, item.get("description")
                    ),
                    parameters=mcp._parameters(item.get("inputSchema")),
                    session=cached.session,
                    remote_name=remote,
                    requires_human_approval=gated,
                )
            )
    if not extra:
        return base_registry
    return _overlay_registry(base_registry, extra)
