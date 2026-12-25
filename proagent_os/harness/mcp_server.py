"""MCP Streamable HTTP server adapter for ProAgent OS.

Zero-dependency mapping between ProAgent OS tenant APIs and MCP JSON-RPC
(protocol ``2025-03-26``): initialize, tools, and resources. HTTP routing
lives in ``proagent_os.api.mcp_server``. Secrets, raw HITL arguments, and
cross-tenant ids stay off tool results and resource payloads.
"""

from __future__ import annotations

import json
import logging
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from proagent_os import __version__
from proagent_os.db import get_db, loads
from proagent_os.harness.hitl import public_hitl_action_preview
from proagent_os.harness.replay import redact_secrets
from proagent_os.rbac import Permission, has_permission

logger = logging.getLogger("proagent.mcp_server")

MCP_PROTOCOL_VERSION = "2025-03-26"
MCP_SERVER_NAME = "proagent-os"
MCP_RPC_PATH = "/api/v1/mcp"

JSONRPC_PARSE_ERROR = -32700
JSONRPC_INVALID_REQUEST = -32600
JSONRPC_METHOD_NOT_FOUND = -32601
JSONRPC_INVALID_PARAMS = -32602
JSONRPC_INTERNAL_ERROR = -32603
MCP_FORBIDDEN = -32003
MCP_NOT_FOUND = -32001

SUPPORTED_METHODS = frozenset(
    {
        "initialize",
        "notifications/initialized",
        "ping",
        "tools/list",
        "tools/call",
        "resources/list",
        "resources/read",
    }
)

TOOL_RUN_TASK = "proagent_run_task"
TOOL_GET_TASK = "proagent_get_task"
TOOL_SEARCH_KB = "proagent_search_kb"
TOOL_LIST_SKILLS = "proagent_list_skills"
TOOL_RECALL_MEMORY = "proagent_recall_memory"
TOOL_SAVE_MEMORY = "proagent_save_memory"

RESOURCE_SKILLS = "proagent://skills"
RESOURCE_KB_DOCUMENTS = "proagent://kb/documents"
RESOURCE_KB_DOCUMENT_PREFIX = "proagent://kb/documents/"

# Existing REST routes gate KB, skills, and memories with task.read / task.write.
# rbac.py has no dedicated kb.read / skill.read / memory.* permissions.
TOOL_PERMISSIONS: Dict[str, Permission] = {
    TOOL_RUN_TASK: Permission.TASK_WRITE,
    TOOL_GET_TASK: Permission.TASK_READ,
    TOOL_SEARCH_KB: Permission.TASK_READ,
    TOOL_LIST_SKILLS: Permission.TASK_READ,
    TOOL_RECALL_MEMORY: Permission.TASK_READ,
    TOOL_SAVE_MEMORY: Permission.TASK_WRITE,
}

RESOURCE_PERMISSIONS: Dict[str, Permission] = {
    RESOURCE_SKILLS: Permission.TASK_READ,
    RESOURCE_KB_DOCUMENTS: Permission.TASK_READ,
}


class McpError(Exception):
    """JSON-RPC / MCP protocol error with a stable numeric code."""

    def __init__(
        self,
        code: int,
        message: str,
        *,
        data: Any = None,
        request_id: Any = None,
    ) -> None:
        self.code = int(code)
        self.message = str(message)
        self.data = data
        self.request_id = request_id
        super().__init__(self.message)


def jsonrpc_result(request_id: Any, result: Any) -> Dict[str, Any]:
    return {"jsonrpc": "2.0", "id": request_id, "result": result}


def jsonrpc_error(
    request_id: Any,
    code: int,
    message: str,
    *,
    data: Any = None,
) -> Dict[str, Any]:
    error: Dict[str, Any] = {"code": int(code), "message": str(message)}
    if data is not None:
        error["data"] = data
    return {"jsonrpc": "2.0", "id": request_id, "error": error}


def parse_jsonrpc_body(raw: bytes | str) -> Any:
    """Parse a JSON-RPC payload. Raises ``McpError`` ``-32700`` on failure."""
    if isinstance(raw, bytes):
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise McpError(JSONRPC_PARSE_ERROR, "Parse error") from exc
    else:
        text = str(raw or "")
    if not text.strip():
        raise McpError(JSONRPC_PARSE_ERROR, "Parse error")
    try:
        return json.loads(text)
    except json.JSONDecodeError as exc:
        raise McpError(JSONRPC_PARSE_ERROR, "Parse error") from exc


def is_jsonrpc_notification(payload: Any) -> bool:
    """True when ``payload`` is a JSON-RPC notification (no ``id`` member)."""
    return isinstance(payload, dict) and "id" not in payload


def validate_jsonrpc_envelope(
    payload: Any,
    *,
    allow_notification: bool = False,
) -> Tuple[Any, str, Any]:
    """Return ``(id, method, params)`` for a JSON-RPC 2.0 request object."""
    if not isinstance(payload, dict):
        raise McpError(JSONRPC_INVALID_REQUEST, "Invalid Request")
    request_id = payload.get("id", None)
    if payload.get("jsonrpc") != "2.0":
        raise McpError(
            JSONRPC_INVALID_REQUEST,
            "Invalid Request",
            request_id=request_id,
        )
    method = payload.get("method")
    if not isinstance(method, str) or not method.strip():
        raise McpError(
            JSONRPC_INVALID_REQUEST,
            "Invalid Request",
            request_id=request_id,
        )
    if "id" not in payload:
        if not allow_notification:
            raise McpError(JSONRPC_INVALID_REQUEST, "Invalid Request")
    elif request_id is not None and not isinstance(request_id, (str, int)):
        raise McpError(
            JSONRPC_INVALID_REQUEST,
            "Invalid Request",
            request_id=None,
        )
    params = payload.get("params", {})
    if params is None:
        params = {}
    if not isinstance(params, dict):
        raise McpError(
            JSONRPC_INVALID_PARAMS,
            "Invalid params",
            request_id=request_id,
        )
    return request_id, method.strip(), params


def initialize_result(client_protocol: Any = None) -> Dict[str, Any]:
    """MCP initialize result. Client protocolVersion is accepted and ignored."""
    _ = client_protocol
    return {
        "protocolVersion": MCP_PROTOCOL_VERSION,
        "capabilities": {
            "tools": {"listChanged": False},
            "resources": {"listChanged": False},
        },
        "serverInfo": {
            "name": MCP_SERVER_NAME,
            "version": str(__version__ or "0.1.1"),
        },
    }


def principal_allows(principal: Mapping[str, Any], permission: Permission) -> bool:
    """Role plus scoped-key check without raising HTTPException."""
    role = str(principal.get("role") or "")
    if not has_permission(role, permission):
        return False
    scopes = principal.get("scopes")
    if scopes is not None and permission.value not in {str(item) for item in scopes}:
        return False
    return True


def _tool_schema(
    name: str,
    description: str,
    properties: Dict[str, Any],
    required: Sequence[str],
) -> Dict[str, Any]:
    return {
        "name": name,
        "description": description,
        "inputSchema": {
            "type": "object",
            "properties": properties,
            "required": list(required),
            "additionalProperties": False,
        },
    }


ALL_TOOLS: Tuple[Dict[str, Any], ...] = (
    _tool_schema(
        TOOL_RUN_TASK,
        "Run a goal through the ProAgent OS planner-specialist orchestrator. "
        "Honors tenant quotas, DLP, the prompt registry, and HITL pauses.",
        {
            "goal": {
                "type": "string",
                "description": "Task goal or user request to execute.",
                "minLength": 1,
            },
            "conversation_id": {
                "type": "string",
                "description": "Optional tenant-owned conversation id to continue.",
            },
            "session_id": {
                "type": "string",
                "description": "Optional session id for HITL session grants.",
            },
            "blocking": {
                "type": "boolean",
                "description": "When true (default), wait for a terminal or HITL status. "
                "When false, enqueue background execution and return immediately.",
                "default": True,
            },
        },
        ("goal",),
    ),
    _tool_schema(
        TOOL_GET_TASK,
        "Fetch status, output, and a safe HITL action preview for a tenant-owned task.",
        {
            "task_id": {
                "type": "string",
                "description": "Task id returned by proagent_run_task.",
                "minLength": 1,
            },
        },
        ("task_id",),
    ),
    _tool_schema(
        TOOL_SEARCH_KB,
        "Search the tenant knowledge base with hybrid FTS5 BM25 + vector RRF "
        "and return cited snippets.",
        {
            "query": {
                "type": "string",
                "description": "Search query.",
                "minLength": 1,
            },
            "limit": {
                "type": "integer",
                "description": "Maximum hits to return (1-20).",
                "minimum": 1,
                "maximum": 20,
                "default": 5,
            },
            "tags": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Optional document tags that must all match.",
            },
            "metadata": {
                "type": "object",
                "description": "Optional metadata key/value filters.",
                "additionalProperties": True,
            },
        },
        ("query",),
    ),
    _tool_schema(
        TOOL_LIST_SKILLS,
        "List skills in the loaded vertical and skill registry.",
        {},
        (),
    ),
    _tool_schema(
        TOOL_RECALL_MEMORY,
        "Search or list the tenant's persistent long-term agent memories.",
        {
            "query": {
                "type": "string",
                "description": "Optional relevance query. Empty lists recent memories.",
            },
            "limit": {
                "type": "integer",
                "description": "Maximum memories to return.",
                "minimum": 1,
                "maximum": 50,
                "default": 5,
            },
        },
        (),
    ),
    _tool_schema(
        TOOL_SAVE_MEMORY,
        "Save a durable fact or preference into the tenant's long-term memory. "
        "Tenant DLP scrubbing or blocking applies when a policy is enabled.",
        {
            "content": {
                "type": "string",
                "description": "Fact or preference to store.",
                "minLength": 1,
            },
            "kind": {
                "type": "string",
                "description": "Optional memory kind stored as a tag.",
            },
            "tags": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Optional memory tags.",
            },
            "importance": {
                "type": "number",
                "description": "Importance from 0.0 to 1.0.",
                "minimum": 0.0,
                "maximum": 1.0,
                "default": 0.5,
            },
        },
        ("content",),
    ),
)


def list_tools_for_principal(principal: Mapping[str, Any]) -> List[Dict[str, Any]]:
    """Advertise only tools the authenticated principal may call."""
    visible: List[Dict[str, Any]] = []
    for tool in ALL_TOOLS:
        permission = TOOL_PERMISSIONS[str(tool["name"])]
        if principal.get("is_admin") and permission != Permission.TASK_READ:
            continue
        if principal_allows(principal, permission):
            visible.append(dict(tool))
    return visible


def require_tool_permission(principal: Mapping[str, Any], tool_name: str) -> Permission:
    permission = TOOL_PERMISSIONS.get(tool_name)
    if permission is None:
        raise McpError(JSONRPC_INVALID_PARAMS, f"Unknown tool: {tool_name}")
    if principal.get("is_admin"):
        # Admin may inspect a task by id. Tenant-scoped tools need a tenant key.
        if tool_name == TOOL_GET_TASK and principal_allows(principal, Permission.TASK_READ):
            return permission
        raise McpError(MCP_FORBIDDEN, "Use a tenant API key")
    if not principal_allows(principal, permission):
        raise McpError(MCP_FORBIDDEN, "Forbidden")
    return permission


def tool_result_payload(data: Any, *, is_error: bool = False) -> Dict[str, Any]:
    """MCP tools/call result with a JSON text block."""
    safe = redact_secrets(data)
    try:
        text = json.dumps(safe, ensure_ascii=False, default=str)
    except (TypeError, ValueError):
        text = str(safe)
    return {
        "content": [{"type": "text", "text": text}],
        "isError": bool(is_error),
    }


def tool_error_result(message: str, *, extra: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    payload: Dict[str, Any] = {"error": str(message)}
    if extra:
        payload.update(dict(extra))
    return tool_result_payload(payload, is_error=True)


def _safe_text(value: Any, *, limit: int = 4000) -> str:
    redacted = redact_secrets(value)
    text = redacted if isinstance(redacted, str) else str(redacted or "")
    if len(text) > limit:
        return text[: max(0, limit - 3)] + "..."
    return text


def _decode_json_field(raw: Any, default: Any) -> Any:
    if isinstance(raw, (dict, list)):
        return raw
    if raw is None or raw == "":
        return default
    return loads(raw, default)


def load_task_row(task_id: str) -> Optional[Dict[str, Any]]:
    row = get_db().fetchone("SELECT * FROM tasks WHERE id=?", (task_id,))
    if not row:
        return None
    decoded = dict(row)
    decoded["pending_action"] = _decode_json_field(decoded.get("pending_action_json"), {})
    decoded["plan"] = _decode_json_field(decoded.get("plan_json"), [])
    return decoded


def owned_task_row(
    task_id: str,
    tenant_id: str,
    *,
    is_admin: bool = False,
) -> Dict[str, Any]:
    """Return a tenant-owned task. Cross-tenant ids look missing."""
    row = load_task_row(task_id)
    if row is None:
        raise McpError(MCP_NOT_FOUND, "Task not found")
    if not is_admin and str(row.get("tenant_id") or "") != str(tenant_id or ""):
        raise McpError(MCP_NOT_FOUND, "Task not found")
    return row


def public_task_view(row: Mapping[str, Any]) -> Dict[str, Any]:
    """Safe task snapshot for MCP clients. HITL previews never include secrets."""
    status = str(row.get("status") or "")
    pending = row.get("pending_action")
    if not isinstance(pending, dict):
        pending = _decode_json_field(row.get("pending_action_json"), {})
    preview = public_hitl_action_preview(
        pending if isinstance(pending, dict) else {},
        status=status,
    )
    payload: Dict[str, Any] = {
        "task_id": str(row.get("id") or row.get("task_id") or ""),
        "status": status,
        "result": _safe_text(row.get("result") or "", limit=8000),
        "conversation_id": str(row.get("conversation_id") or "") or None,
        "session_id": str(row.get("session_id") or "") or None,
        "pause_reason": _safe_text(row.get("pause_reason") or "", limit=400) or None,
        "created_at": str(row.get("created_at") or ""),
        "updated_at": str(row.get("updated_at") or ""),
    }
    if status == "awaiting_human":
        payload["awaiting_human"] = True
        payload["hitl_action_preview"] = preview
        payload["message"] = "Human approval required before this task can continue."
    else:
        payload["awaiting_human"] = False
        payload["hitl_action_preview"] = None
    redacted = redact_secrets(payload)
    return redacted if isinstance(redacted, dict) else payload


def skill_catalog(skills: Sequence[Any]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for skill in skills:
        skill_id = str(getattr(skill, "id", "") or "").strip()
        if not skill_id:
            continue
        meta = getattr(skill, "metadata", None) or {}
        raw_tags = meta.get("tags") if isinstance(meta, Mapping) else None
        tags: List[str] = []
        if isinstance(raw_tags, str):
            tags = [part.strip() for part in raw_tags.replace(";", ",").split(",") if part.strip()]
        elif isinstance(raw_tags, (list, tuple)):
            tags = [str(item).strip() for item in raw_tags if str(item).strip()]
        if skill_id not in tags:
            tags.append(skill_id)
        rows.append(
            {
                "id": skill_id,
                "name": _safe_text(getattr(skill, "name", "") or skill_id, limit=200),
                "description": _safe_text(getattr(skill, "description", "") or "", limit=500),
                "tags": tags,
            }
        )
    return rows


def list_resources_for_principal(principal: Mapping[str, Any]) -> List[Dict[str, Any]]:
    resources: List[Dict[str, Any]] = []
    if principal_allows(principal, Permission.TASK_READ) and not (
        principal.get("is_admin")
    ):
        resources.append(
            {
                "uri": RESOURCE_SKILLS,
                "name": "ProAgent OS skills",
                "description": "JSON catalog of skills loaded for this process.",
                "mimeType": "application/json",
            }
        )
        resources.append(
            {
                "uri": RESOURCE_KB_DOCUMENTS,
                "name": "Tenant knowledge-base documents",
                "description": "Metadata for documents in the caller's tenant KB.",
                "mimeType": "application/json",
            }
        )
    elif principal.get("is_admin") and principal_allows(principal, Permission.TASK_READ):
        resources.append(
            {
                "uri": RESOURCE_SKILLS,
                "name": "ProAgent OS skills",
                "description": "JSON catalog of skills loaded for this process.",
                "mimeType": "application/json",
            }
        )
    return resources


def parse_resource_uri(uri: Any) -> Tuple[str, Optional[str]]:
    text = str(uri or "").strip()
    if not text:
        raise McpError(JSONRPC_INVALID_PARAMS, "Invalid params: uri is required")
    if text == RESOURCE_SKILLS:
        return "skills", None
    if text == RESOURCE_KB_DOCUMENTS:
        return "kb_documents", None
    if text.startswith(RESOURCE_KB_DOCUMENT_PREFIX):
        doc_id = text[len(RESOURCE_KB_DOCUMENT_PREFIX) :].strip()
        if not doc_id or "/" in doc_id:
            raise McpError(MCP_NOT_FOUND, "Resource not found")
        return "kb_document", doc_id
    raise McpError(MCP_NOT_FOUND, "Resource not found")


def require_resource_permission(principal: Mapping[str, Any], kind: str) -> None:
    if not principal_allows(principal, Permission.TASK_READ):
        raise McpError(MCP_FORBIDDEN, "Forbidden")
    if kind != "skills" and principal.get("is_admin"):
        raise McpError(MCP_FORBIDDEN, "Use a tenant API key")


def kb_document_metadata(tenant_id: str) -> List[Dict[str, Any]]:
    from proagent_os.services import get_services

    rows = get_services().kb.list_documents(tenant_id)
    public: List[Dict[str, Any]] = []
    for row in rows:
        public.append(
            {
                "id": str(row.get("id") or ""),
                "title": _safe_text(row.get("title") or "", limit=300),
                "source": _safe_text(row.get("source") or "", limit=300),
                "created_at": str(row.get("created_at") or ""),
                "chars": int(row.get("chars") or 0),
            }
        )
    return public


def read_kb_document(tenant_id: str, doc_id: str) -> Dict[str, Any]:
    row = get_db().fetchone(
        "SELECT id, tenant_id, source, title, content, metadata_json, tags_json, created_at "
        "FROM kb_documents WHERE id=? AND tenant_id=?",
        (doc_id, tenant_id),
    )
    if row is None:
        raise McpError(MCP_NOT_FOUND, "Resource not found")
    meta = loads(row.get("metadata_json") or "{}", {}) or {}
    tags = loads(row.get("tags_json") or "[]", []) or []
    payload = {
        "id": str(row.get("id") or ""),
        "title": _safe_text(row.get("title") or "", limit=300),
        "source": _safe_text(row.get("source") or "", limit=300),
        "content": _safe_text(row.get("content") or "", limit=20000),
        "metadata": meta if isinstance(meta, dict) else {},
        "tags": tags if isinstance(tags, list) else [],
        "created_at": str(row.get("created_at") or ""),
    }
    redacted = redact_secrets(payload)
    return redacted if isinstance(redacted, dict) else payload


def resource_contents(uri: str, payload: Any) -> Dict[str, Any]:
    try:
        text = json.dumps(redact_secrets(payload), ensure_ascii=False, default=str)
    except (TypeError, ValueError):
        text = str(payload)
    return {
        "contents": [
            {
                "uri": uri,
                "mimeType": "application/json",
                "text": text,
            }
        ]
    }


def apply_memory_dlp(tenant_id: str, content: str) -> str:
    """Scrub or block memory content with the tenant DLP policy when enabled."""
    from proagent_os.harness.dlp import (
        DlpBlockedError,
        MODE_BLOCK,
        MODE_WARN,
        load_policy,
        scrub_value,
    )

    policy = load_policy(tenant_id)
    if policy is None or not policy.enabled:
        return content
    scrubbed, result = scrub_value(
        content,
        policy=policy,
        tenant_id=tenant_id,
        surface="",
    )
    if result.match_count and policy.mode == MODE_BLOCK:
        raise DlpBlockedError(
            surface="memory",
            detectors=result.detectors_triggered,
            match_count=result.match_count,
            mode=result.mode,
        )
    if policy.mode == MODE_WARN:
        return content
    return scrubbed if isinstance(scrubbed, str) else content


def scrub_outbound(tenant_id: str, payload: Any) -> Any:
    """Apply secret redaction and tenant DLP tool-output scrubbing."""
    redacted = redact_secrets(payload)
    if not tenant_id:
        return redacted
    try:
        from proagent_os.harness.dlp import scrub_tool_output

        return scrub_tool_output(redacted, tenant_id=tenant_id)
    except Exception as exc:
        from proagent_os.harness.dlp import DlpBlockedError

        if isinstance(exc, DlpBlockedError):
            raise
        logger.debug("mcp dlp outbound scrub skipped", exc_info=True)
        return redacted


def annotate_mcp_span(method: str, tool: str = "") -> None:
    """Set MCP server attributes on the active OTel span when tracing is on."""
    try:
        from proagent_os.observability.otel import current_span

        span = current_span()
        setter = getattr(span, "set_attribute", None) if span is not None else None
        if callable(setter):
            setter("proagent.mcp_server.method", str(method or ""))
            if tool:
                setter("proagent.mcp_server.tool", str(tool))
    except Exception:
        logger.debug("mcp server span annotate skipped", exc_info=True)


def require_mapping_args(arguments: Any) -> Dict[str, Any]:
    if arguments is None:
        return {}
    if not isinstance(arguments, dict):
        raise McpError(JSONRPC_INVALID_PARAMS, "Invalid params: arguments must be an object")
    return arguments


def require_nonempty_str(arguments: Mapping[str, Any], key: str) -> str:
    value = arguments.get(key)
    if not isinstance(value, str) or not value.strip():
        raise McpError(JSONRPC_INVALID_PARAMS, f"Invalid params: {key} is required")
    return value.strip()


def optional_str(arguments: Mapping[str, Any], key: str) -> Optional[str]:
    if key not in arguments or arguments.get(key) is None:
        return None
    value = arguments.get(key)
    if not isinstance(value, str):
        raise McpError(JSONRPC_INVALID_PARAMS, f"Invalid params: {key} must be a string")
    text = value.strip()
    return text or None


def optional_bool(arguments: Mapping[str, Any], key: str, default: bool) -> bool:
    if key not in arguments or arguments.get(key) is None:
        return default
    value = arguments.get(key)
    if isinstance(value, bool):
        return value
    raise McpError(JSONRPC_INVALID_PARAMS, f"Invalid params: {key} must be a boolean")


def optional_int(
    arguments: Mapping[str, Any],
    key: str,
    default: int,
    *,
    minimum: int,
    maximum: int,
) -> int:
    if key not in arguments or arguments.get(key) is None:
        return default
    value = arguments.get(key)
    if isinstance(value, bool) or not isinstance(value, int):
        raise McpError(JSONRPC_INVALID_PARAMS, f"Invalid params: {key} must be an integer")
    if value < minimum:
        return minimum
    if value > maximum:
        return maximum
    return value


def optional_float(
    arguments: Mapping[str, Any],
    key: str,
    default: float,
    *,
    minimum: float,
    maximum: float,
) -> float:
    if key not in arguments or arguments.get(key) is None:
        return default
    value = arguments.get(key)
    if isinstance(value, bool):
        raise McpError(JSONRPC_INVALID_PARAMS, f"Invalid params: {key} must be a number")
    if not isinstance(value, (int, float)):
        raise McpError(JSONRPC_INVALID_PARAMS, f"Invalid params: {key} must be a number")
    parsed = float(value)
    if parsed < minimum:
        return minimum
    if parsed > maximum:
        return maximum
    return parsed


def optional_str_list(arguments: Mapping[str, Any], key: str) -> Optional[List[str]]:
    if key not in arguments or arguments.get(key) is None:
        return None
    value = arguments.get(key)
    if not isinstance(value, list) or any(not isinstance(item, str) for item in value):
        raise McpError(JSONRPC_INVALID_PARAMS, f"Invalid params: {key} must be an array of strings")
    return [item.strip() for item in value if item.strip()]


def optional_object(arguments: Mapping[str, Any], key: str) -> Optional[Dict[str, Any]]:
    if key not in arguments or arguments.get(key) is None:
        return None
    value = arguments.get(key)
    if not isinstance(value, dict):
        raise McpError(JSONRPC_INVALID_PARAMS, f"Invalid params: {key} must be an object")
    return dict(value)
