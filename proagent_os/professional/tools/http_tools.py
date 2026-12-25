"""Per-tenant custom HTTP and OpenAPI 3.x tool plugins.

Opt-in via ``PROAGENT_CUSTOM_HTTP_TOOLS_ENABLED`` (default false). Stored
tool names match ``^[a-z][a-z0-9_]{1,63}$``. The agent-facing registry name
is always ``http_<name>`` so a tenant tool cannot collide with builtins such
as ``http_fetch`` or with MCP tools named ``mcp_*``. Collisions with any
already-registered name are rejected on save and skipped at overlay time.

Secret header values live in ``secret_headers_json`` and are never returned
by list/get. Redirects are not followed (``follow_redirects=False``); a 3xx
response is an error. DNS is resolved before the request and every address
must pass the SSRF policy unless the operator enables private nets.
"""

from __future__ import annotations

import ipaddress
import json
import logging
import re
import socket
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple
from urllib.parse import parse_qsl, quote, urlencode, urlparse, urlunparse

import httpx
import yaml

from proagent_os.db import dumps, get_db, loads, new_id, utcnow
from proagent_os.professional.tools.base import (
    ActionPreview,
    Tool,
    ToolContext,
    ToolRegistry,
    ToolResult,
)

logger = logging.getLogger("proagent.http_tools")

TOOL_NAME_RE = re.compile(r"^[a-z][a-z0-9_]{1,63}$")
REGISTRY_PREFIX = "http_"
ALLOWED_METHODS = frozenset({"GET", "POST", "PUT", "PATCH", "DELETE"})
MUTATING_METHODS = frozenset({"POST", "PUT", "PATCH", "DELETE"})
PARAM_LOCATIONS = frozenset({"path", "query", "body", "header"})
_PLACEHOLDER_RE = re.compile(r"\{([a-zA-Z_][a-zA-Z0-9_]*)\}")
_MAX_HEADERS = 32
_MAX_HEADER_NAME = 128
_MAX_HEADER_VALUE = 4096
_MAX_DESCRIPTION = 2000
_MAX_URL = 2048
_MAX_SCHEMA_CHARS = 32_000
_FORBIDDEN_HEADERS = frozenset({"host", "content-length", "transfer-encoding"})
_RESERVED_REGISTRY_NAMES = frozenset(
    {
        "http_fetch",
        "file_read",
        "kb_search",
        "memory_search",
        "memory_save",
        "clock",
        "emit_recommendation",
        "request_run_approval",
        "delegate_subagent",
    }
)
_TRUNCATION_MARKER = "\n...[truncated]"
_REDACTED = "[redacted]"

# Tests may install an ``httpx.MockTransport`` so pytest never opens a socket.
_TEST_HTTP_TRANSPORT: Optional[httpx.BaseTransport] = None
_TEST_ASYNC_TRANSPORT: Optional[httpx.AsyncBaseTransport] = None


class HttpToolError(ValueError):
    """Invalid custom HTTP tool configuration or blocked request."""


def custom_http_tools_enabled() -> bool:
    from proagent_os.config import get_settings

    return bool(get_settings().custom_http_tools_enabled)


def allow_private_nets() -> bool:
    from proagent_os.config import get_settings

    return bool(get_settings().custom_http_tools_allow_private_nets)


def allow_http_scheme() -> bool:
    from proagent_os.config import get_settings

    return bool(get_settings().custom_http_tools_allow_http)


def default_timeout_seconds() -> float:
    from proagent_os.config import get_settings

    return float(get_settings().custom_http_tools_default_timeout_seconds)


def max_response_bytes() -> int:
    from proagent_os.config import get_settings

    return int(get_settings().custom_http_tools_max_response_bytes)


def max_per_tenant() -> int:
    from proagent_os.config import get_settings

    return int(get_settings().custom_http_tools_max_per_tenant)


def registry_tool_name(name: str) -> str:
    """Map a stored tool name to the collision-free registry name ``http_<name>``."""
    return f"{REGISTRY_PREFIX}{name}"


def stored_name_from_registry(registry_name: str) -> Optional[str]:
    if not isinstance(registry_name, str) or not registry_name.startswith(REGISTRY_PREFIX):
        return None
    stored = registry_name[len(REGISTRY_PREFIX) :]
    if TOOL_NAME_RE.fullmatch(stored) is None:
        return None
    return stored


def _ip_is_blocked(ip: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    mapped = ip.ipv4_mapped if isinstance(ip, ipaddress.IPv6Address) else None
    if mapped is not None:
        return _ip_is_blocked(mapped)
    return bool(
        ip.is_loopback
        or ip.is_private
        or ip.is_link_local
        or ip.is_multicast
        or ip.is_unspecified
        or ip.is_reserved
    )


def _host_header(hostname: str, port: Optional[int], scheme: str) -> str:
    try:
        literal = ipaddress.ip_address(hostname)
        host = f"[{hostname}]" if literal.version == 6 else hostname
    except ValueError:
        host = hostname
    default = 443 if scheme == "https" else 80
    if port and port != default:
        return f"{host}:{port}"
    return host


def resolve_http_tool_connect_ip(url: str, *, allow_private: Optional[bool] = None) -> str:
    """Resolve ``url`` and return one address that is safe to connect to."""
    if allow_private is None:
        allow_private = allow_private_nets()
    parsed = urlparse((url or "").strip())
    host = parsed.hostname
    if not host:
        raise HttpToolError("url is missing a host")
    scheme = (parsed.scheme or "").lower()
    port = parsed.port or (443 if scheme == "https" else 80)
    try:
        literal = ipaddress.ip_address(host)
    except ValueError:
        literal = None
    addresses: List[str] = []
    if literal is not None:
        addresses.append(str(literal))
    else:
        try:
            infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
        except socket.gaierror as exc:
            raise HttpToolError(f"url host could not be resolved: {exc}") from exc
        for info in infos:
            sockaddr = info[4]
            if sockaddr:
                addresses.append(str(sockaddr[0]))
    if not addresses:
        raise HttpToolError("url host could not be resolved")
    chosen: Optional[str] = None
    for raw in addresses:
        try:
            resolved = ipaddress.ip_address(raw)
        except ValueError as exc:
            raise HttpToolError("url resolved to an unusable address") from exc
        if not allow_private and _ip_is_blocked(resolved):
            raise HttpToolError("url host is not a public address")
        if chosen is None:
            chosen = str(resolved)
    if chosen is None:
        raise HttpToolError("url host could not be resolved")
    return chosen


def _template_for_validation(url_template: str) -> str:
    return _PLACEHOLDER_RE.sub("placeholder", url_template)


def validate_url_template(url_template: str) -> str:
    """Return a usable URL template or raise ``HttpToolError``."""
    if not isinstance(url_template, str) or not url_template.strip() or "\x00" in url_template:
        raise HttpToolError("url_template must be a non-empty http(s) URL")
    text = url_template.strip()
    if len(text) > _MAX_URL:
        raise HttpToolError("url_template is too long")
    probe = _template_for_validation(text)
    parsed = urlparse(probe)
    scheme = (parsed.scheme or "").lower()
    allowed = {"https"}
    if allow_http_scheme():
        allowed.add("http")
    if scheme not in allowed:
        if scheme == "http":
            raise HttpToolError("url_template must use https unless PROAGENT_CUSTOM_HTTP_TOOLS_ALLOW_HTTP=true")
        raise HttpToolError("url_template scheme must be https")
    if not parsed.hostname:
        raise HttpToolError("url_template is missing a host")
    if parsed.username or parsed.password:
        raise HttpToolError("url_template must not include userinfo")
    resolve_http_tool_connect_ip(probe)
    return text


def normalize_tool_name(name: str) -> str:
    text = (name or "").strip()
    if TOOL_NAME_RE.fullmatch(text) is None:
        raise HttpToolError("name must match ^[a-z][a-z0-9_]{1,63}$")
    registry = registry_tool_name(text)
    if registry in _RESERVED_REGISTRY_NAMES or registry.startswith("mcp_"):
        raise HttpToolError(f"tool name {registry!r} collides with a built-in or MCP tool")
    return text


def normalize_method(method: Any) -> str:
    if not isinstance(method, str) or not method.strip():
        raise HttpToolError("method is required")
    value = method.strip().upper()
    if value not in ALLOWED_METHODS:
        raise HttpToolError("method must be GET, POST, PUT, PATCH, or DELETE")
    return value


def default_requires_approval(method: str) -> bool:
    return method in MUTATING_METHODS


def normalize_headers(raw: Any, *, field_name: str = "headers") -> Dict[str, str]:
    if raw is None:
        return {}
    if not isinstance(raw, dict) or len(raw) > _MAX_HEADERS:
        raise HttpToolError(f"{field_name} must be an object of at most {_MAX_HEADERS} strings")
    headers: Dict[str, str] = {}
    for key, value in raw.items():
        if not isinstance(key, str) or not key.strip():
            raise HttpToolError(f"{field_name} names must be non-empty strings")
        name = key.strip()
        if len(name) > _MAX_HEADER_NAME or "\x00" in name or "\r" in name or "\n" in name:
            raise HttpToolError(f"{field_name} name is not usable")
        if name.lower() in _FORBIDDEN_HEADERS:
            raise HttpToolError(
                f"header {name!r} is not allowed (host, content-length, transfer-encoding)"
            )
        if not isinstance(value, str) or "\x00" in value or "\r" in value or "\n" in value:
            raise HttpToolError(f"{field_name} values must be strings without CR/LF")
        if len(value) > _MAX_HEADER_VALUE:
            raise HttpToolError(f"{field_name} value is too long")
        headers[name] = value
    return headers


def _normalize_timeout(raw: Any) -> float:
    if raw is None or raw == "":
        return default_timeout_seconds()
    try:
        value = float(raw)
    except (TypeError, ValueError) as exc:
        raise HttpToolError("timeout_seconds must be a number") from exc
    if value < 0.1 or value > 120.0:
        raise HttpToolError("timeout_seconds must be between 0.1 and 120.0")
    return value


def _normalize_schema(raw: Any) -> Dict[str, Any]:
    if raw is None or raw == "":
        return {"type": "object", "properties": {}, "additionalProperties": False}
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise HttpToolError("parameters_schema must be a JSON object") from exc
    if not isinstance(raw, dict):
        raise HttpToolError("parameters_schema must be a JSON object")
    schema = dict(raw)
    schema.setdefault("type", "object")
    if schema.get("type") != "object":
        raise HttpToolError("parameters_schema type must be object")
    props = schema.get("properties")
    if props is None:
        schema["properties"] = {}
    elif not isinstance(props, dict):
        raise HttpToolError("parameters_schema.properties must be an object")
    encoded = dumps(schema)
    if len(encoded) > _MAX_SCHEMA_CHARS:
        raise HttpToolError("parameters_schema is too large")
    return schema


def path_placeholders(url_template: str) -> List[str]:
    seen: List[str] = []
    for match in _PLACEHOLDER_RE.finditer(url_template or ""):
        name = match.group(1)
        if name not in seen:
            seen.append(name)
    return seen


def default_param_locations(
    *,
    method: str,
    url_template: str,
    schema: Mapping[str, Any],
    explicit: Optional[Mapping[str, Any]] = None,
) -> Dict[str, str]:
    properties = schema.get("properties") if isinstance(schema, Mapping) else {}
    if not isinstance(properties, dict):
        properties = {}
    names = list(properties.keys())
    for placeholder in path_placeholders(url_template):
        if placeholder not in names:
            names.append(placeholder)
    locations: Dict[str, str] = {}
    explicit_map = dict(explicit or {})
    path_names = set(path_placeholders(url_template))
    for name in names:
        if not isinstance(name, str) or not name:
            continue
        raw = explicit_map.get(name)
        if raw is not None:
            if not isinstance(raw, str) or raw not in PARAM_LOCATIONS:
                raise HttpToolError("param_locations values must be path, query, body, or header")
            locations[name] = raw
            continue
        if name in path_names:
            locations[name] = "path"
        elif method in {"GET", "DELETE"}:
            locations[name] = "query"
        else:
            locations[name] = "body"
    for key, raw in explicit_map.items():
        if key in locations:
            continue
        if not isinstance(key, str) or not key:
            raise HttpToolError("param_locations keys must be non-empty strings")
        if not isinstance(raw, str) or raw not in PARAM_LOCATIONS:
            raise HttpToolError("param_locations values must be path, query, body, or header")
        locations[key] = raw
    return locations


def _normalize_locations(raw: Any) -> Dict[str, str]:
    if raw is None or raw == "":
        return {}
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise HttpToolError("param_locations must be a JSON object") from exc
    if not isinstance(raw, dict):
        raise HttpToolError("param_locations must be an object")
    out: Dict[str, str] = {}
    for key, value in raw.items():
        if not isinstance(key, str) or not key.strip():
            raise HttpToolError("param_locations keys must be non-empty strings")
        if not isinstance(value, str) or value not in PARAM_LOCATIONS:
            raise HttpToolError("param_locations values must be path, query, body, or header")
        out[key.strip()] = value
    return out


def _require_tenant(tenant_id: str) -> None:
    if not isinstance(tenant_id, str) or not tenant_id:
        raise KeyError(tenant_id)
    found = get_db().fetchone("SELECT id FROM tenants WHERE id=?", (tenant_id,))
    if found is None:
        raise KeyError(tenant_id)


def _row_json_dict(row: Mapping[str, Any], field: str) -> Dict[str, Any]:
    parsed = loads(str(row.get(field) or ""), {})
    return parsed if isinstance(parsed, dict) else {}


def _row_headers(row: Mapping[str, Any], field: str) -> Dict[str, str]:
    parsed = _row_json_dict(row, field)
    out: Dict[str, str] = {}
    for key, value in parsed.items():
        if isinstance(key, str) and isinstance(value, str):
            out[key] = value
    return out


def public_tool_dict(row: Mapping[str, Any]) -> Dict[str, Any]:
    """Safe API view. Secret header values are omitted."""
    name = str(row.get("name") or "")
    secret_headers = _row_headers(row, "secret_headers_json")
    schema = _row_json_dict(row, "parameters_schema_json")
    locations = _row_json_dict(row, "param_locations_json")
    return {
        "id": str(row.get("id") or ""),
        "tenant_id": str(row.get("tenant_id") or ""),
        "name": name,
        "registry_name": registry_tool_name(name) if name else "",
        "description": str(row.get("description") or ""),
        "method": str(row.get("method") or ""),
        "url_template": str(row.get("url_template") or ""),
        "headers": _row_headers(row, "headers_json"),
        "secret_header_names": sorted(secret_headers.keys()),
        "parameters_schema": schema,
        "param_locations": locations,
        "timeout_seconds": float(row.get("timeout_seconds") or default_timeout_seconds()),
        "requires_approval": bool(int(row.get("requires_approval") or 0)),
        "enabled": bool(int(row.get("enabled") or 0)),
        "created_at": str(row.get("created_at") or ""),
        "updated_at": str(row.get("updated_at") or ""),
    }


_SELECT_COLS = """
    id, tenant_id, name, description, method, url_template, headers_json,
    secret_headers_json, parameters_schema_json, param_locations_json,
    timeout_seconds, requires_approval, enabled, created_at, updated_at
"""


def _fetch_row(tenant_id: str, tool_id: str) -> Optional[Dict[str, Any]]:
    return get_db().fetchone(
        f"SELECT {_SELECT_COLS} FROM tenant_http_tools WHERE tenant_id=? AND id=?",
        (tenant_id, tool_id),
    )


def _fetch_row_by_name(tenant_id: str, name: str) -> Optional[Dict[str, Any]]:
    return get_db().fetchone(
        f"SELECT {_SELECT_COLS} FROM tenant_http_tools WHERE tenant_id=? AND name=?",
        (tenant_id, name),
    )


def list_http_tools(tenant_id: str) -> List[Dict[str, Any]]:
    _require_tenant(tenant_id)
    rows = get_db().fetchall(
        f"""
        SELECT {_SELECT_COLS}
        FROM tenant_http_tools
        WHERE tenant_id=?
        ORDER BY name ASC
        """,
        (tenant_id,),
    )
    return [public_tool_dict(row) for row in rows]


def get_http_tool(tenant_id: str, tool_id: str) -> Optional[Dict[str, Any]]:
    _require_tenant(tenant_id)
    row = _fetch_row(tenant_id, tool_id)
    if row is None:
        return None
    return public_tool_dict(row)


def _list_enabled_rows(tenant_id: str) -> List[Dict[str, Any]]:
    if not custom_http_tools_enabled():
        return []
    if not isinstance(tenant_id, str) or not tenant_id:
        return []
    try:
        rows = get_db().fetchall(
            f"""
            SELECT {_SELECT_COLS}
            FROM tenant_http_tools
            WHERE tenant_id=? AND enabled=1
            ORDER BY name ASC
            """,
            (tenant_id,),
        )
    except Exception:
        logger.exception("failed to list tenant HTTP tools tenant_id=%s", tenant_id)
        return []
    return list(rows or [])


def _count_tools(tenant_id: str) -> int:
    row = get_db().fetchone(
        "SELECT COUNT(*) AS n FROM tenant_http_tools WHERE tenant_id=?",
        (tenant_id,),
    )
    return int((row or {}).get("n") or 0)


def _assert_no_registry_collision(registry_name: str, *, base_names: Optional[Iterable[str]] = None) -> None:
    if registry_name in _RESERVED_REGISTRY_NAMES:
        raise HttpToolError(f"tool name {registry_name!r} collides with a built-in tool")
    if base_names and registry_name in set(base_names):
        raise HttpToolError(f"tool name {registry_name!r} collides with a registered tool")


def create_http_tool(
    tenant_id: str,
    *,
    name: str,
    url_template: str,
    method: str = "GET",
    description: str = "",
    headers: Optional[Mapping[str, str]] = None,
    secret_headers: Optional[Mapping[str, str]] = None,
    parameters_schema: Any = None,
    param_locations: Any = None,
    timeout_seconds: Any = None,
    requires_approval: Optional[bool] = None,
    enabled: bool = True,
    overwrite: bool = False,
) -> Dict[str, Any]:
    _require_tenant(tenant_id)
    slug = normalize_tool_name(name)
    verb = normalize_method(method)
    safe_url = validate_url_template(url_template)
    desc = description if isinstance(description, str) else str(description or "")
    if len(desc) > _MAX_DESCRIPTION:
        raise HttpToolError("description is too long")
    safe_headers = normalize_headers(dict(headers or {}), field_name="headers")
    safe_secrets = normalize_headers(dict(secret_headers or {}), field_name="secret_headers")
    schema = _normalize_schema(parameters_schema)
    locations = default_param_locations(
        method=verb,
        url_template=safe_url,
        schema=schema,
        explicit=_normalize_locations(param_locations),
    )
    timeout = _normalize_timeout(timeout_seconds)
    gated = default_requires_approval(verb) if requires_approval is None else bool(requires_approval)
    existing = _fetch_row_by_name(tenant_id, slug)
    if existing is not None and not overwrite:
        raise HttpToolError(f"tool name {slug!r} already exists")
    if existing is None and _count_tools(tenant_id) >= max_per_tenant():
        raise HttpToolError(f"a tenant may configure at most {max_per_tenant()} HTTP tools")
    _assert_no_registry_collision(registry_tool_name(slug))
    now = utcnow()
    tool_id = str(existing["id"]) if existing is not None else new_id("htt")
    created_at = str(existing["created_at"]) if existing is not None else now
    with get_db().connect() as conn:
        conn.execute(
            """
            INSERT INTO tenant_http_tools (
                id, tenant_id, name, description, method, url_template,
                headers_json, secret_headers_json, parameters_schema_json,
                param_locations_json, timeout_seconds, requires_approval,
                enabled, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(tenant_id, name) DO UPDATE SET
                description=excluded.description,
                method=excluded.method,
                url_template=excluded.url_template,
                headers_json=excluded.headers_json,
                secret_headers_json=excluded.secret_headers_json,
                parameters_schema_json=excluded.parameters_schema_json,
                param_locations_json=excluded.param_locations_json,
                timeout_seconds=excluded.timeout_seconds,
                requires_approval=excluded.requires_approval,
                enabled=excluded.enabled,
                updated_at=excluded.updated_at
            """,
            (
                tool_id,
                tenant_id,
                slug,
                desc,
                verb,
                safe_url,
                dumps(safe_headers),
                dumps(safe_secrets),
                dumps(schema),
                dumps(locations),
                timeout,
                1 if gated else 0,
                1 if enabled else 0,
                created_at,
                now,
            ),
        )
    stored = get_http_tool(tenant_id, tool_id)
    if stored is None:
        raise KeyError(tool_id)
    return stored


def update_http_tool(
    tenant_id: str,
    tool_id: str,
    *,
    name: Optional[str] = None,
    url_template: Optional[str] = None,
    method: Optional[str] = None,
    description: Optional[str] = None,
    headers: Optional[Mapping[str, str]] = None,
    secret_headers: Optional[Mapping[str, str]] = None,
    parameters_schema: Any = None,
    param_locations: Any = None,
    timeout_seconds: Any = None,
    requires_approval: Optional[bool] = None,
    enabled: Optional[bool] = None,
    secret_headers_provided: bool = False,
    headers_provided: bool = False,
    schema_provided: bool = False,
    locations_provided: bool = False,
) -> Dict[str, Any]:
    _require_tenant(tenant_id)
    row = _fetch_row(tenant_id, tool_id)
    if row is None:
        raise KeyError(tool_id)
    slug = normalize_tool_name(name) if name is not None else str(row["name"])
    if slug != str(row["name"]):
        clash = _fetch_row_by_name(tenant_id, slug)
        if clash is not None and str(clash["id"]) != tool_id:
            raise HttpToolError(f"tool name {slug!r} already exists")
    verb = normalize_method(method) if method is not None else str(row["method"])
    safe_url = (
        validate_url_template(url_template)
        if url_template is not None
        else str(row["url_template"])
    )
    if description is None:
        desc = str(row.get("description") or "")
    else:
        desc = description if isinstance(description, str) else str(description)
        if len(desc) > _MAX_DESCRIPTION:
            raise HttpToolError("description is too long")
    safe_headers = (
        normalize_headers(dict(headers or {}), field_name="headers")
        if headers_provided
        else _row_headers(row, "headers_json")
    )
    existing_secrets = _row_headers(row, "secret_headers_json")
    if secret_headers_provided:
        incoming = normalize_headers(dict(secret_headers or {}), field_name="secret_headers")
        merged = dict(existing_secrets)
        merged.update(incoming)
        safe_secrets = merged
    else:
        safe_secrets = existing_secrets
    schema = (
        _normalize_schema(parameters_schema)
        if schema_provided
        else _normalize_schema(_row_json_dict(row, "parameters_schema_json"))
    )
    explicit = (
        _normalize_locations(param_locations)
        if locations_provided
        else _normalize_locations(_row_json_dict(row, "param_locations_json"))
    )
    locations = default_param_locations(
        method=verb,
        url_template=safe_url,
        schema=schema,
        explicit=explicit,
    )
    timeout = (
        _normalize_timeout(timeout_seconds)
        if timeout_seconds is not None
        else float(row.get("timeout_seconds") or default_timeout_seconds())
    )
    if requires_approval is None:
        gated = bool(int(row.get("requires_approval") or 0))
        if method is not None and requires_approval is None:
            # Keep the stored flag unless the caller also omitted it on a method
            # change from GET to mutating; mutating methods default gated when
            # the previous method was GET and the stored flag was the GET default.
            if verb in MUTATING_METHODS and str(row.get("method") or "") == "GET" and not gated:
                gated = True
    else:
        gated = bool(requires_approval)
    is_enabled = bool(int(row.get("enabled") or 0)) if enabled is None else bool(enabled)
    _assert_no_registry_collision(registry_tool_name(slug))
    now = utcnow()
    with get_db().connect() as conn:
        conn.execute(
            """
            UPDATE tenant_http_tools SET
                name=?, description=?, method=?, url_template=?,
                headers_json=?, secret_headers_json=?, parameters_schema_json=?,
                param_locations_json=?, timeout_seconds=?, requires_approval=?,
                enabled=?, updated_at=?
            WHERE tenant_id=? AND id=?
            """,
            (
                slug,
                desc,
                verb,
                safe_url,
                dumps(safe_headers),
                dumps(safe_secrets),
                dumps(schema),
                dumps(locations),
                timeout,
                1 if gated else 0,
                1 if is_enabled else 0,
                now,
                tenant_id,
                tool_id,
            ),
        )
    stored = get_http_tool(tenant_id, tool_id)
    if stored is None:
        raise KeyError(tool_id)
    return stored


def delete_http_tool(tenant_id: str, tool_id: str) -> bool:
    _require_tenant(tenant_id)
    with get_db().connect() as conn:
        cur = conn.execute(
            "DELETE FROM tenant_http_tools WHERE tenant_id=? AND id=?",
            (tenant_id, tool_id),
        )
        return cur.rowcount > 0


def audit_details_for_tool(tool: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    if not tool:
        return {}
    return {
        "id": tool.get("id"),
        "name": tool.get("name"),
        "registry_name": tool.get("registry_name"),
        "method": tool.get("method"),
        "url_template": tool.get("url_template"),
        "requires_approval": tool.get("requires_approval"),
        "enabled": tool.get("enabled"),
        "secret_header_names": list(tool.get("secret_header_names") or []),
        "headers": dict(tool.get("headers") or {}),
    }


def _scrub_secrets(text: str, secrets: Iterable[str]) -> str:
    out = text
    for secret in secrets:
        if secret and secret in out:
            out = out.replace(secret, _REDACTED)
    return out


def _reject_path_param(value: str) -> str:
    if "/" in value or "\\" in value or ".." in value:
        raise HttpToolError("path parameters must not contain '/', '\\\\', or '..'")
    return quote(value, safe="")


def bind_request(
    row: Mapping[str, Any],
    arguments: Mapping[str, Any],
) -> Tuple[str, str, Dict[str, str], Optional[Any]]:
    """Return ``(method, url, headers, json_body)`` for one invocation."""
    method = str(row.get("method") or "GET").upper()
    template = str(row.get("url_template") or "")
    schema = _row_json_dict(row, "parameters_schema_json")
    locations = default_param_locations(
        method=method,
        url_template=template,
        schema=schema,
        explicit=_row_json_dict(row, "param_locations_json"),
    )
    path_values: Dict[str, str] = {}
    query_values: List[Tuple[str, str]] = []
    header_values: Dict[str, str] = {}
    body_values: Dict[str, Any] = {}
    args = dict(arguments or {})
    for key, location in locations.items():
        if key not in args or args[key] is None:
            if location == "path":
                raise HttpToolError(f"missing path parameter {key!r}")
            continue
        value = args[key]
        if location == "path":
            path_values[key] = _reject_path_param(str(value))
        elif location == "query":
            query_values.append((key, str(value)))
        elif location == "header":
            header_values[key] = str(value)
        else:
            body_values[key] = value
    url = template
    for key, encoded in path_values.items():
        url = url.replace("{" + key + "}", encoded)
    if _PLACEHOLDER_RE.search(url):
        raise HttpToolError("url_template still has unbound path placeholders")
    parsed = urlparse(url)
    existing_query = parse_qsl(parsed.query, keep_blank_values=True)
    merged_query = existing_query + query_values
    url = urlunparse(parsed._replace(query=urlencode(merged_query, doseq=True)))
    headers = {}
    headers.update(_row_headers(row, "headers_json"))
    headers.update(_row_headers(row, "secret_headers_json"))
    headers.update(header_values)
    json_body: Optional[Any] = None
    if method in MUTATING_METHODS and (body_values or method in {"POST", "PUT", "PATCH"}):
        # A single ``body`` argument is the raw JSON payload (array/primitive
        # OpenAPI request bodies). Object properties stay a JSON object.
        if list(body_values.keys()) == ["body"]:
            json_body = body_values["body"]
        else:
            json_body = body_values
        headers.setdefault("Content-Type", "application/json")
    return method, url, headers, json_body


def _truncate_bytes(data: bytes, limit: int) -> Tuple[str, bool]:
    truncated = len(data) > limit
    chunk = data[:limit]
    text = chunk.decode("utf-8", errors="replace")
    if truncated:
        text = text + _TRUNCATION_MARKER
    return text, truncated


def _append_capped(buf: bytearray, chunk: bytes, limit: int) -> bool:
    """Append ``chunk`` up to ``limit`` bytes. True when more data remains."""
    if not chunk:
        return False
    remaining = limit - len(buf)
    if remaining <= 0:
        return True
    if len(chunk) > remaining:
        buf.extend(chunk[:remaining])
        return True
    buf.extend(chunk)
    return False


def _read_stream_capped(chunks: Iterable[bytes], limit: int) -> Tuple[bytes, bool]:
    """Read at most ``limit + 1`` bytes so truncation can be detected."""
    buf = bytearray()
    cap = limit + 1
    for chunk in chunks:
        if _append_capped(buf, chunk, cap):
            break
        if len(buf) >= cap:
            break
    truncated = len(buf) > limit
    return bytes(buf[:limit] if truncated else buf), truncated


def _apply_outbound_dlp(payload: Any, ctx: ToolContext) -> Any:
    try:
        from proagent_os.harness.dlp import (
            DlpBlockedError,
            SURFACE_TOOL_OUTPUT,
            apply_surface,
            current_dlp_session,
        )
    except Exception:
        return payload
    try:
        return apply_surface(
            payload,
            tenant_id=ctx.tenant_id,
            surface=SURFACE_TOOL_OUTPUT,
            session=current_dlp_session(),
            task_id=str(ctx.task_id or ""),
        )
    except DlpBlockedError:
        raise
    except Exception:
        logger.exception("custom HTTP tool DLP outbound scrub failed")
        return payload


class CustomHttpTool(Tool):
    """Runtime adapter for one tenant HTTP tool row."""

    def __init__(self, row: Mapping[str, Any]) -> None:
        self._row = dict(row)
        stored = str(row.get("name") or "")
        self.name = registry_tool_name(stored)
        self.description = str(row.get("description") or f"Custom HTTP tool {stored}")
        method = str(row.get("method") or "GET").upper()
        self.method = method
        self.read_only = method == "GET"
        self.requires_human_approval = bool(int(row.get("requires_approval") or 0))
        timeout = float(row.get("timeout_seconds") or default_timeout_seconds())
        self.timeout_s = timeout
        schema = _row_json_dict(row, "parameters_schema_json")
        if not schema:
            schema = {"type": "object", "properties": {}, "additionalProperties": True}
        self.parameters = schema

    async def preview(
        self, args: Dict[str, Any], ctx: ToolContext
    ) -> Optional[ActionPreview | Dict[str, Any]]:
        del ctx
        fields = {str(k): args[k] for k in list(args)[:12]}
        return ActionPreview(
            summary=f"{self.method} {self._row.get('url_template')}",
            risk_level="low" if self.method == "GET" else "high",
            reversible=self.method == "GET",
            fields=fields,
            source="tool",
        )

    async def run(self, arguments: Dict[str, Any], ctx: ToolContext) -> ToolResult:
        secrets = list(_row_headers(self._row, "secret_headers_json").values())
        try:
            method, url, headers, json_body = bind_request(self._row, arguments or {})
            secret_headers = _row_headers(self._row, "secret_headers_json")
            secret_names = {name.lower() for name in secret_headers}
            outbound = {
                "url": url,
                "headers": {
                    key: value
                    for key, value in headers.items()
                    if key.lower() not in secret_names
                },
                "body": json_body,
            }
            scrubbed = _apply_outbound_dlp(outbound, ctx)
            if isinstance(scrubbed, dict):
                url = str(scrubbed.get("url") or url)
                if "body" in scrubbed:
                    json_body = scrubbed.get("body")
                scrubbed_headers = scrubbed.get("headers")
                if isinstance(scrubbed_headers, dict):
                    for key, value in scrubbed_headers.items():
                        if not isinstance(key, str) or key.lower() in secret_names:
                            continue
                        headers[key] = "" if value is None else str(value)
            validate_url_template(_template_for_validation(url) if "{" in url else url)
            connect_ip = resolve_http_tool_connect_ip(url)
            timeout = float(self._row.get("timeout_seconds") or default_timeout_seconds())
            limit = max_response_bytes()
            request_headers = dict(headers)
            parsed = urlparse(url)
            original_host = parsed.hostname or ""
            dial_url = url
            extensions: Dict[str, Any] = {}
            transport = _TEST_ASYNC_TRANSPORT
            if transport is None and _TEST_HTTP_TRANSPORT is not None:
                transport = None
            if _TEST_HTTP_TRANSPORT is None and _TEST_ASYNC_TRANSPORT is None:
                request_headers["Host"] = _host_header(original_host, parsed.port, parsed.scheme)
                extensions["sni_hostname"] = original_host
                dial_url = urlunparse(parsed._replace(netloc=_dial_netloc(connect_ip, parsed)))
            async with httpx.AsyncClient(
                timeout=timeout,
                follow_redirects=False,
                transport=_TEST_ASYNC_TRANSPORT,
            ) as client:
                if _TEST_HTTP_TRANSPORT is not None and _TEST_ASYNC_TRANSPORT is None:
                    # MockTransport is sync; issue the request through a sync client
                    # so tests never open a socket.
                    with httpx.Client(
                        timeout=timeout,
                        follow_redirects=False,
                        transport=_TEST_HTTP_TRANSPORT,
                    ) as sync_client:
                        with sync_client.stream(
                            method,
                            url,
                            headers=request_headers,
                            json=json_body,
                        ) as response:
                            status_code = response.status_code
                            is_redirect = response.is_redirect
                            raw, truncated = _read_stream_capped(
                                response.iter_bytes(), limit
                            )
                else:
                    async with client.stream(
                        method,
                        dial_url,
                        headers=request_headers,
                        json=json_body,
                        extensions=extensions or None,
                    ) as response:
                        status_code = response.status_code
                        is_redirect = response.is_redirect
                        buf = bytearray()
                        cap = limit + 1
                        async for chunk in response.aiter_bytes():
                            if _append_capped(buf, chunk, cap):
                                break
                            if len(buf) >= cap:
                                break
                        truncated = len(buf) > limit
                        raw = bytes(buf[:limit] if truncated else buf)
            if is_redirect or 300 <= status_code < 400:
                return ToolResult(
                    ok=False,
                    output={"status": status_code, "url": url},
                    error="redirects are disabled for custom HTTP tools",
                )
            text, truncated_text = _truncate_bytes(raw, limit)
            truncated = truncated or truncated_text
            if truncated and not text.endswith(_TRUNCATION_MARKER):
                text = text + _TRUNCATION_MARKER
            text = _scrub_secrets(text, secrets)
            payload = {
                "status": status_code,
                "url": url,
                "text": text,
                "truncated": truncated,
            }
            ok = 200 <= status_code < 300
            return ToolResult(
                ok=ok,
                output=payload,
                error=None if ok else f"HTTP {status_code}",
            )
        except HttpToolError as exc:
            return ToolResult(ok=False, output=None, error=_scrub_secrets(str(exc), secrets))
        except Exception as exc:  # noqa: BLE001
            message = _scrub_secrets(str(exc), secrets)
            return ToolResult(ok=False, output=None, error=message)


def _dial_netloc(connect_ip: str, parsed: Any) -> str:
    host = f"[{connect_ip}]" if ":" in connect_ip else connect_ip
    if parsed.port:
        return f"{host}:{parsed.port}"
    return host


def _overlay_registry(base: ToolRegistry, extra_tools: Sequence[Tool]) -> ToolRegistry:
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
            logger.warning("tenant HTTP tool %s skipped; name already registered", tool.name)
            continue
        view.register(tool)
        extra_names.append(tool.name)
    existing = getattr(base, "_tenant_http_tool_names", frozenset())
    if not isinstance(existing, frozenset):
        existing = frozenset()
    view._tenant_http_tool_names = existing | frozenset(extra_names)  # type: ignore[attr-defined]
    mcp_names = getattr(base, "_tenant_mcp_tool_names", None)
    if mcp_names is not None:
        view._tenant_mcp_tool_names = mcp_names  # type: ignore[attr-defined]
    return view


def tenant_http_tool_names(registry: object) -> frozenset[str]:
    names = getattr(registry, "_tenant_http_tool_names", None)
    if isinstance(names, frozenset):
        return names
    if isinstance(names, (set, list, tuple)):
        return frozenset(str(item) for item in names)
    return frozenset()


def resolve_tenant_http_tools(tenant_id: str, base_registry: ToolRegistry) -> ToolRegistry:
    """Overlay this tenant's enabled HTTP tools. Disabled flag returns ``base``."""
    if not custom_http_tools_enabled():
        return base_registry
    rows = _list_enabled_rows(tenant_id)
    if not rows:
        return base_registry
    extra: List[Tool] = []
    base_names = set(getattr(base_registry, "_tools", {}) or {})
    seen: set[str] = set()
    for row in rows:
        name = str(row.get("name") or "")
        try:
            slug = normalize_tool_name(name)
        except HttpToolError:
            logger.warning("tenant HTTP tool %s skipped; name is not usable", name)
            continue
        reg_name = registry_tool_name(slug)
        if reg_name in seen or reg_name in base_names:
            logger.warning("tenant HTTP tool %s skipped; name already registered", reg_name)
            continue
        seen.add(reg_name)
        extra.append(CustomHttpTool(row))
    if not extra:
        return base_registry
    return _overlay_registry(base_registry, extra)


def _sanitize_openapi_name(raw: str, prefix: str = "") -> Optional[str]:
    text = (raw or "").strip().lower()
    text = re.sub(r"[^a-z0-9_]+", "_", text).strip("_")
    if prefix:
        pref = re.sub(r"[^a-z0-9_]+", "_", prefix.strip().lower()).strip("_")
        if pref:
            text = f"{pref}_{text}" if text else pref
    if not text:
        return None
    if text[0].isdigit():
        text = f"op_{text}"
    if TOOL_NAME_RE.fullmatch(text) is None:
        text = text[:64]
        if TOOL_NAME_RE.fullmatch(text) is None:
            return None
    try:
        return normalize_tool_name(text)
    except HttpToolError:
        return None


def parse_openapi_spec(spec: Any) -> Dict[str, Any]:
    if isinstance(spec, dict):
        parsed = spec
    elif isinstance(spec, str):
        text = spec.strip()
        if not text:
            raise HttpToolError("OpenAPI spec is empty")
        try:
            loaded = json.loads(text)
        except json.JSONDecodeError:
            try:
                loaded = yaml.safe_load(text)
            except yaml.YAMLError as exc:
                raise HttpToolError("OpenAPI spec is not valid JSON or YAML") from exc
        if not isinstance(loaded, dict):
            raise HttpToolError("OpenAPI spec must be an object")
        parsed = loaded
    else:
        raise HttpToolError("OpenAPI spec must be a JSON object or a JSON/YAML string")
    version = str(parsed.get("openapi") or parsed.get("swagger") or "")
    if version.startswith("2"):
        raise HttpToolError("OpenAPI 3.x is required; Swagger 2.0 is not supported")
    if version and not version.startswith("3"):
        raise HttpToolError("OpenAPI 3.x is required")
    if not version:
        raise HttpToolError("OpenAPI spec is missing the openapi version field")
    paths = parsed.get("paths")
    if not isinstance(paths, dict) or not paths:
        raise HttpToolError("OpenAPI spec has no paths")
    return parsed


def _openapi_base_url(spec: Mapping[str, Any], override: Optional[str]) -> str:
    if isinstance(override, str) and override.strip():
        return override.strip().rstrip("/")
    servers = spec.get("servers")
    if isinstance(servers, list) and servers:
        first = servers[0]
        if isinstance(first, dict) and isinstance(first.get("url"), str) and first["url"].strip():
            return first["url"].strip().rstrip("/")
    raise HttpToolError("base_url is required when the OpenAPI spec has no servers[0].url")


def _schema_from_openapi(schema: Any) -> Dict[str, Any]:
    if not isinstance(schema, dict):
        return {"type": "string"}
    out: Dict[str, Any] = {}
    for key in ("type", "description", "enum", "format", "items", "properties", "required", "additionalProperties"):
        if key in schema:
            out[key] = schema[key]
    if "type" not in out:
        if "properties" in out:
            out["type"] = "object"
        else:
            out["type"] = "string"
    return out


def _collect_operation_params(
    path: str,
    path_item: Mapping[str, Any],
    operation: Mapping[str, Any],
    method: str,
) -> Tuple[Dict[str, Any], Dict[str, str], str]:
    properties: Dict[str, Any] = {}
    required: List[str] = []
    locations: Dict[str, str] = {}
    combined: List[Any] = []
    for source in (path_item.get("parameters"), operation.get("parameters")):
        if isinstance(source, list):
            combined.extend(source)
    for item in combined:
        if not isinstance(item, dict):
            continue
        name = item.get("name")
        location = str(item.get("in") or "")
        if not isinstance(name, str) or not name:
            continue
        if location == "cookie":
            continue
        mapped = location if location in PARAM_LOCATIONS else "query"
        if location == "path":
            mapped = "path"
        properties[name] = _schema_from_openapi(item.get("schema") or {"type": "string"})
        if item.get("description") and "description" not in properties[name]:
            properties[name]["description"] = item.get("description")
        locations[name] = mapped
        if item.get("required") or mapped == "path":
            if name not in required:
                required.append(name)
    body = operation.get("requestBody")
    if isinstance(body, dict):
        content = body.get("content") if isinstance(body.get("content"), dict) else {}
        json_body = None
        if isinstance(content, dict):
            json_body = content.get("application/json") or next(iter(content.values()), None)
        schema = {}
        if isinstance(json_body, dict):
            schema = json_body.get("schema") if isinstance(json_body.get("schema"), dict) else {}
        if isinstance(schema, dict) and schema.get("type") == "object" and isinstance(schema.get("properties"), dict):
            for prop_name, prop_schema in schema["properties"].items():
                if not isinstance(prop_name, str):
                    continue
                properties[prop_name] = _schema_from_openapi(prop_schema)
                locations[prop_name] = "body"
            for req in schema.get("required") or []:
                if isinstance(req, str) and req not in required:
                    required.append(req)
        elif schema:
            properties["body"] = _schema_from_openapi(schema)
            locations["body"] = "body"
            if body.get("required"):
                required.append("body")
    template_path = path
    # OpenAPI uses {param}; keep as-is.
    schema_obj: Dict[str, Any] = {
        "type": "object",
        "properties": properties,
        "additionalProperties": False,
    }
    if required:
        schema_obj["required"] = required
    return schema_obj, locations, template_path


def import_openapi_tools(
    tenant_id: str,
    spec: Any,
    *,
    base_url: Optional[str] = None,
    headers: Optional[Mapping[str, str]] = None,
    secret_headers: Optional[Mapping[str, str]] = None,
    name_prefix: str = "",
    dry_run: bool = False,
    overwrite: bool = False,
) -> Dict[str, Any]:
    _require_tenant(tenant_id)
    parsed = parse_openapi_spec(spec)
    root = _openapi_base_url(parsed, base_url)
    validate_url_template(root + "/")
    planned: List[Dict[str, Any]] = []
    skipped: List[Dict[str, Any]] = []
    paths = parsed.get("paths") or {}
    for path, path_item in paths.items():
        if not isinstance(path, str) or not isinstance(path_item, dict):
            continue
        for method, operation in path_item.items():
            verb = str(method).upper()
            if verb not in ALLOWED_METHODS or not isinstance(operation, dict):
                continue
            op_id = operation.get("operationId") or f"{verb.lower()}_{path}"
            slug = _sanitize_openapi_name(str(op_id), prefix=name_prefix)
            if slug is None:
                skipped.append({"path": path, "method": verb, "reason": "unusable operation name"})
                continue
            schema, locations, _ = _collect_operation_params(path, path_item, operation, verb)
            url_template = root + (path if path.startswith("/") else f"/{path}")
            description = str(operation.get("summary") or operation.get("description") or slug)
            planned.append(
                {
                    "name": slug,
                    "registry_name": registry_tool_name(slug),
                    "description": description[:_MAX_DESCRIPTION],
                    "method": verb,
                    "url_template": url_template,
                    "parameters_schema": schema,
                    "param_locations": locations,
                    "requires_approval": verb != "GET",
                    "headers": dict(headers or {}),
                    "secret_header_names": sorted((secret_headers or {}).keys()),
                }
            )
    created: List[Dict[str, Any]] = []
    if dry_run:
        return {
            "dry_run": True,
            "overwrite": overwrite,
            "tools": planned,
            "skipped": skipped,
            "created": [],
        }
    existing_count = _count_tools(tenant_id)
    for item in planned:
        exists = _fetch_row_by_name(tenant_id, item["name"])
        if exists is not None and not overwrite:
            skipped.append({"name": item["name"], "reason": "already exists"})
            continue
        if exists is None and existing_count >= max_per_tenant():
            skipped.append({"name": item["name"], "reason": "tenant tool limit reached"})
            continue
        stored = create_http_tool(
            tenant_id,
            name=item["name"],
            url_template=item["url_template"],
            method=item["method"],
            description=item["description"],
            headers=headers,
            secret_headers=secret_headers,
            parameters_schema=item["parameters_schema"],
            param_locations=item["param_locations"],
            requires_approval=item["requires_approval"],
            overwrite=overwrite,
        )
        if exists is None:
            existing_count += 1
        created.append(stored)
    return {
        "dry_run": False,
        "overwrite": overwrite,
        "tools": planned,
        "skipped": skipped,
        "created": created,
    }
