"""Agent2Agent (A2A) protocol adapter for ProAgent OS.

Zero-dependency mapping between ProAgent OS tasks and the A2A 0.2.x JSON-RPC
surface: Agent Card discovery, Task / Message serialization, inbound goal
extraction, and JSON-RPC 2.0 error envelopes. HTTP routing lives in
``proagent_os.api.a2a``. Secrets, tenant ids, and raw HITL arguments stay
off public Agent Cards and A2A Task objects.
"""

from __future__ import annotations

import json
import logging
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple
from uuid import uuid4

from proagent_os import __version__
from proagent_os.db import get_db, loads, utcnow
from proagent_os.harness.hitl import public_hitl_action_preview
from proagent_os.harness.replay import redact_secrets
from proagent_os.harness.structured_output import public_structured_output

logger = logging.getLogger("proagent.a2a")

A2A_PROTOCOL_VERSION = "0.2.5"
A2A_RPC_PATH = "/api/v1/a2a"
A2A_AGENT_NAME = "ProAgent OS"
A2A_AGENT_DESCRIPTION = (
    "Self-hosted multi-tenant agent harness with planner-specialist execution, "
    "HITL approval gates, tool guardrails, and MCP."
)

JSONRPC_PARSE_ERROR = -32700
JSONRPC_INVALID_REQUEST = -32600
JSONRPC_METHOD_NOT_FOUND = -32601
JSONRPC_INVALID_PARAMS = -32602
JSONRPC_INTERNAL_ERROR = -32603
A2A_TASK_NOT_FOUND = -32001
A2A_TASK_NOT_CANCELABLE = -32002
A2A_FORBIDDEN = -32003

SEND_METHODS = frozenset({"message/send", "tasks/send"})
STREAM_METHODS = frozenset({"message/stream", "tasks/sendSubscribe"})
GET_METHODS = frozenset({"tasks/get"})
CANCEL_METHODS = frozenset({"tasks/cancel"})
SUPPORTED_METHODS = SEND_METHODS | STREAM_METHODS | GET_METHODS | CANCEL_METHODS

_STATUS_TO_A2A = {
    "pending": "submitted",
    "queued": "submitted",
    "running": "working",
    "in_progress": "working",
    "awaiting_human": "input-required",
    "completed": "completed",
    "done": "completed",
    "failed": "failed",
    "error": "failed",
    "canceled": "canceled",
    "cancelled": "canceled",
    "rejected": "rejected",
}

_TERMINAL_A2A = frozenset({"completed", "failed", "canceled", "rejected"})


class A2AError(Exception):
    """JSON-RPC / A2A protocol error with a stable numeric code."""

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

    def as_error(self) -> Dict[str, Any]:
        body: Dict[str, Any] = {"code": self.code, "message": self.message}
        if self.data is not None:
            body["data"] = self.data
        return body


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
    """Parse a JSON-RPC payload. Raises ``A2AError`` ``-32700`` on failure."""
    if isinstance(raw, bytes):
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise A2AError(JSONRPC_PARSE_ERROR, "Parse error") from exc
    else:
        text = str(raw or "")
    if not text.strip():
        raise A2AError(JSONRPC_PARSE_ERROR, "Parse error")
    try:
        return json.loads(text)
    except json.JSONDecodeError as exc:
        raise A2AError(JSONRPC_PARSE_ERROR, "Parse error") from exc


def validate_jsonrpc_envelope(payload: Any) -> Tuple[Any, str, Any]:
    """Return ``(id, method, params)`` for a JSON-RPC 2.0 request object."""
    if not isinstance(payload, dict):
        raise A2AError(JSONRPC_INVALID_REQUEST, "Invalid Request")
    request_id = payload.get("id", None)
    if payload.get("jsonrpc") != "2.0":
        raise A2AError(
            JSONRPC_INVALID_REQUEST,
            "Invalid Request",
            request_id=request_id,
        )
    method = payload.get("method")
    if not isinstance(method, str) or not method.strip():
        raise A2AError(
            JSONRPC_INVALID_REQUEST,
            "Invalid Request",
            request_id=request_id,
        )
    if "id" not in payload:
        raise A2AError(JSONRPC_INVALID_REQUEST, "Invalid Request")
    if request_id is not None and not isinstance(request_id, (str, int)):
        raise A2AError(
            JSONRPC_INVALID_REQUEST,
            "Invalid Request",
            request_id=None,
        )
    params = payload.get("params", {})
    if params is None:
        params = {}
    if not isinstance(params, dict):
        raise A2AError(
            JSONRPC_INVALID_PARAMS,
            "Invalid params",
            request_id=request_id,
        )
    return request_id, method.strip(), params


def map_task_state_to_a2a(status: Any) -> str:
    """Map a ProAgent OS task status onto an A2A ``TaskState`` string."""
    key = str(status or "").strip().lower()
    return _STATUS_TO_A2A.get(key, "unknown")


def resolve_a2a_rpc_url(*, public_url: str = "", request_base_url: str = "") -> str:
    """Agent Card JSON-RPC endpoint URL.

    ``PROAGENT_A2A_PUBLIC_URL`` wins when set. A bare origin is rewritten to
    ``{origin}/api/v1/a2a``. Otherwise the request base URL is used.
    """
    override = str(public_url or "").strip().rstrip("/")
    if override:
        if override.endswith(A2A_RPC_PATH):
            return override
        return override + A2A_RPC_PATH
    base = str(request_base_url or "").strip().rstrip("/")
    if not base:
        return A2A_RPC_PATH
    return base + A2A_RPC_PATH


def _skill_tags(skill: Any) -> List[str]:
    meta = getattr(skill, "metadata", None) or {}
    raw = meta.get("tags") if isinstance(meta, Mapping) else None
    tags: List[str] = []
    if isinstance(raw, str):
        tags = [part.strip() for part in raw.replace(";", ",").split(",") if part.strip()]
    elif isinstance(raw, (list, tuple)):
        tags = [str(item).strip() for item in raw if str(item).strip()]
    skill_id = str(getattr(skill, "id", "") or "").strip()
    if skill_id and skill_id not in tags:
        tags.append(skill_id)
    if not tags:
        tags = ["proagent"]
    return tags


def build_agent_card(
    *,
    url: str,
    skills: Optional[Sequence[Any]] = None,
    version: str = "",
) -> Dict[str, Any]:
    """Build a public, spec-shaped A2A Agent Card. No tenant secrets."""
    skill_rows: List[Dict[str, Any]] = []
    for skill in skills or ():
        skill_id = str(getattr(skill, "id", "") or "").strip()
        if not skill_id:
            continue
        skill_rows.append(
            {
                "id": skill_id,
                "name": str(getattr(skill, "name", "") or skill_id),
                "description": str(getattr(skill, "description", "") or skill_id),
                "tags": _skill_tags(skill),
            }
        )
    if not skill_rows:
        skill_rows.append(
            {
                "id": "task",
                "name": "Task execution",
                "description": "Run a ProAgent OS planner-specialist task.",
                "tags": ["task", "proagent"],
            }
        )
    card = {
        "protocolVersion": A2A_PROTOCOL_VERSION,
        "name": A2A_AGENT_NAME,
        "description": A2A_AGENT_DESCRIPTION,
        "url": str(url or A2A_RPC_PATH),
        "preferredTransport": "JSONRPC",
        "version": str(version or __version__ or "0.1.1"),
        "capabilities": {
            "streaming": True,
            "pushNotifications": False,
            "stateTransitionHistory": True,
        },
        "authentication": {
            "schemes": ["Bearer", "ApiKey"],
        },
        "securitySchemes": {
            "bearer": {
                "type": "http",
                "scheme": "bearer",
                "description": "Tenant API key or scoped key as Authorization: Bearer",
            },
            "apiKey": {
                "type": "apiKey",
                "in": "header",
                "name": "X-API-Key",
                "description": "Tenant API key or scoped key",
            },
        },
        "security": [{"bearer": []}, {"apiKey": []}],
        "defaultInputModes": ["text/plain", "application/json"],
        "defaultOutputModes": ["text/plain", "application/json"],
        "skills": skill_rows,
    }
    # Do not run redact_secrets() over the whole card: the redactor treats the
    # protocol key ``apiKey`` as a secret and would replace the security scheme
    # object with "[redacted]". Skill text is still scrubbed field-by-field.
    for skill in card["skills"]:
        skill["name"] = _safe_text(skill.get("name") or "", limit=200)
        skill["description"] = _safe_text(skill.get("description") or "", limit=500)
    return card


def _part_kind(part: Mapping[str, Any]) -> str:
    raw = part.get("kind")
    if raw is None:
        raw = part.get("type")
    return str(raw or "").strip().lower()


def _data_part_to_text(data: Any) -> str:
    if isinstance(data, str):
        return data
    if isinstance(data, Mapping):
        for key in ("goal", "input", "text", "query", "prompt"):
            value = data.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()
        try:
            return json.dumps(data, ensure_ascii=False, default=str)
        except (TypeError, ValueError):
            return str(data)
    if data is None:
        return ""
    try:
        return json.dumps(data, ensure_ascii=False, default=str)
    except (TypeError, ValueError):
        return str(data)


def extract_goal_from_a2a_params(params: Any) -> Dict[str, Any]:
    """Extract a ProAgent OS goal plus context / blocking flags from A2A params.

    Accepts ``kind`` or legacy ``type`` on parts. Raises ``A2AError``
    ``-32602`` when the message or usable parts are missing.
    """
    if not isinstance(params, dict):
        raise A2AError(JSONRPC_INVALID_PARAMS, "Invalid params")
    message = params.get("message")
    if not isinstance(message, dict):
        raise A2AError(JSONRPC_INVALID_PARAMS, "Invalid params: message is required")
    parts = message.get("parts")
    if not isinstance(parts, list) or not parts:
        raise A2AError(JSONRPC_INVALID_PARAMS, "Invalid params: message.parts is required")

    chunks: List[str] = []
    for part in parts:
        if not isinstance(part, dict):
            continue
        kind = _part_kind(part)
        if kind in {"", "text"} and isinstance(part.get("text"), str):
            text = part.get("text") or ""
            if text.strip():
                chunks.append(text)
            continue
        if kind == "data" or "data" in part:
            rendered = _data_part_to_text(part.get("data"))
            if rendered.strip():
                chunks.append(rendered)
    goal = "\n".join(chunk.strip() for chunk in chunks if str(chunk).strip()).strip()
    if not goal:
        raise A2AError(
            JSONRPC_INVALID_PARAMS,
            "Invalid params: message.parts must include text or data",
        )

    context_id = (
        str(message.get("contextId") or params.get("contextId") or "").strip() or None
    )
    task_id = str(message.get("taskId") or params.get("id") or "").strip() or None
    metadata = params.get("metadata") if isinstance(params.get("metadata"), dict) else {}
    message_meta = message.get("metadata") if isinstance(message.get("metadata"), dict) else {}
    configuration = (
        params.get("configuration") if isinstance(params.get("configuration"), dict) else {}
    )
    blocking = True
    if "blocking" in configuration:
        blocking = bool(configuration.get("blocking"))
    session_id = None
    conversation_id = None
    if isinstance(metadata, dict):
        raw_session = metadata.get("session_id") or metadata.get("sessionId")
        if isinstance(raw_session, str) and raw_session.strip():
            session_id = raw_session.strip()
        raw_conv = metadata.get("conversation_id") or metadata.get("conversationId")
        if isinstance(raw_conv, str) and raw_conv.strip():
            conversation_id = raw_conv.strip()
    return {
        "goal": goal,
        "context_id": context_id,
        "session_id": session_id,
        "conversation_id": conversation_id,
        "task_id": task_id,
        "metadata": dict(metadata),
        "message_metadata": dict(message_meta),
        "configuration": dict(configuration),
        "blocking": blocking,
        "message_id": str(message.get("messageId") or "") or None,
    }


def _iso_timestamp(value: Any) -> str:
    text = str(value or "").strip()
    return text or utcnow()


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


def _hitl_summary(row: Mapping[str, Any]) -> str:
    pending = row.get("pending_action")
    if not isinstance(pending, dict):
        pending = _decode_json_field(row.get("pending_action_json"), {})
    preview = public_hitl_action_preview(
        pending if isinstance(pending, dict) else {},
        status=str(row.get("status") or ""),
    )
    reason = _safe_text(row.get("pause_reason") or "", limit=400)
    parts: List[str] = ["Human approval required before this task can continue."]
    if reason:
        parts.append(reason)
    if isinstance(preview, dict):
        summary = _safe_text(preview.get("summary") or "", limit=400)
        if summary:
            parts.append(summary)
        tool = ""
        if isinstance(pending, dict):
            tool = str(pending.get("tool") or "").strip()
        if tool:
            parts.append(f"Paused tool: {tool}")
    return " ".join(parts)


def _usage_summary(tenant_id: str, task_id: str) -> Optional[Dict[str, Any]]:
    if not tenant_id or not task_id:
        return None
    try:
        row = get_db().fetchone(
            """
            SELECT COALESCE(SUM(prompt_tokens), 0) AS prompt_tokens,
                   COALESCE(SUM(completion_tokens), 0) AS completion_tokens,
                   COALESCE(SUM(total_tokens), 0) AS total_tokens,
                   COALESCE(SUM(cost_usd), 0.0) AS cost_usd
            FROM tenant_usage_ledger
            WHERE tenant_id=? AND task_id=?
            """,
            (tenant_id, task_id),
        )
    except Exception:
        logger.debug("a2a usage summary skipped task_id=%s", task_id, exc_info=True)
        return None
    if row is None:
        return None
    total = int(row.get("total_tokens") or 0)
    cost = float(row.get("cost_usd") or 0.0)
    if total <= 0 and cost <= 0:
        return None
    return {
        "prompt_tokens": int(row.get("prompt_tokens") or 0),
        "completion_tokens": int(row.get("completion_tokens") or 0),
        "total_tokens": total,
        "cost_usd": cost,
    }


def _status_message(
    *,
    task_id: str,
    context_id: str,
    state: str,
    row: Mapping[str, Any],
) -> Dict[str, Any]:
    if state == "input-required":
        text = _hitl_summary(row)
    elif state == "failed":
        text = _safe_text(row.get("result") or row.get("pause_reason") or "Task failed")
    elif state == "canceled":
        text = "Task canceled"
    elif state == "completed":
        text = _safe_text(row.get("result") or "Task completed")
    elif state == "working":
        text = "Task is running"
    else:
        text = "Task submitted"
    return {
        "role": "agent",
        "parts": [{"kind": "text", "text": text}],
        "messageId": f"msg_{uuid4().hex[:12]}",
        "taskId": task_id,
        "contextId": context_id,
        "kind": "message",
    }


def _artifacts_for_row(row: Mapping[str, Any], *, state: str) -> List[Dict[str, Any]]:
    if state != "completed":
        return []
    parts: List[Dict[str, Any]] = []
    result = _safe_text(row.get("result") or "", limit=16000)
    if result:
        parts.append({"kind": "text", "text": result})
    structured = row.get("structured_output")
    if structured is None:
        raw = row.get("structured_output_json") or ""
        parsed = loads(raw, None) if raw else None
        structured = public_structured_output(parsed)
    if structured is not None:
        safe = redact_secrets(structured)
        if isinstance(safe, dict):
            parts.append({"kind": "data", "data": safe})
        elif isinstance(safe, list):
            parts.append({"kind": "data", "data": {"items": safe}})
        else:
            parts.append({"kind": "data", "data": {"value": safe}})
    if not parts:
        parts.append({"kind": "text", "text": ""})
    return [
        {
            "artifactId": f"artifact_{row.get('id') or 'result'}",
            "name": "result",
            "parts": parts,
        }
    ]


def task_to_a2a_object(row: Mapping[str, Any]) -> Dict[str, Any]:
    """Convert a ProAgent OS task record into an A2A ``Task`` object."""
    task_id = str(row.get("id") or row.get("task_id") or "")
    session_id = str(row.get("session_id") or "").strip()
    conversation_id = str(row.get("conversation_id") or "").strip()
    context_id = session_id or conversation_id or task_id
    status = str(row.get("status") or "")
    state = map_task_state_to_a2a(status)
    timestamp = _iso_timestamp(row.get("updated_at") or row.get("created_at"))
    metadata: Dict[str, Any] = {"proagent_status": status}
    usage = _usage_summary(str(row.get("tenant_id") or ""), task_id)
    if usage:
        metadata["usage"] = usage
    payload = {
        "id": task_id,
        "contextId": context_id,
        "status": {
            "state": state,
            "timestamp": timestamp,
            "message": _status_message(
                task_id=task_id,
                context_id=context_id,
                state=state,
                row=row,
            ),
        },
        "artifacts": _artifacts_for_row(row, state=state),
        "kind": "task",
        "metadata": metadata,
    }
    redacted = redact_secrets(payload)
    return redacted if isinstance(redacted, dict) else payload


def load_task_row(task_id: str) -> Optional[Dict[str, Any]]:
    row = get_db().fetchone("SELECT * FROM tasks WHERE id=?", (task_id,))
    if not row:
        return None
    decoded = dict(row)
    decoded["pending_action"] = _decode_json_field(decoded.get("pending_action_json"), {})
    structured_raw = decoded.get("structured_output_json") or ""
    parsed = loads(structured_raw, None) if structured_raw else None
    decoded["structured_output"] = public_structured_output(parsed)
    return decoded


def _owned_conversation_id(tenant_id: str, conversation_id: Any) -> Optional[str]:
    cid = str(conversation_id or "").strip()
    if not cid or not tenant_id:
        return None
    row = get_db().fetchone(
        "SELECT id FROM conversations WHERE id=? AND tenant_id=?",
        (cid, tenant_id),
    )
    if row is None:
        return None
    return str(row["id"])


def resolve_run_context(tenant_id: str, extracted: Mapping[str, Any]) -> Dict[str, Any]:
    """Map an A2A ``contextId`` onto a tenant-owned conversation.

    Follow-up messages reuse the prior conversation so planner/specialist
    turns stay attached. A client-minted context that is not a conversation
    id is stored as ``session_id`` and later lookups reuse that session's
    conversation. Cross-tenant conversation ids are ignored.
    """
    resolved = dict(extracted)
    tenant_id = str(tenant_id or "")
    context_id = str(resolved.get("context_id") or "").strip()
    session_id = str(resolved.get("session_id") or "").strip() or None
    conversation_id = _owned_conversation_id(tenant_id, resolved.get("conversation_id"))

    if conversation_id is None and context_id:
        conversation_id = _owned_conversation_id(tenant_id, context_id)
        if conversation_id is None:
            prior = get_db().fetchone(
                """
                SELECT conversation_id, session_id FROM tasks
                WHERE tenant_id=? AND (id=? OR conversation_id=? OR session_id=?)
                ORDER BY created_at DESC LIMIT 1
                """,
                (tenant_id, context_id, context_id, context_id),
            )
            if prior is not None:
                conversation_id = _owned_conversation_id(
                    tenant_id, prior.get("conversation_id")
                )
                prior_session = str(prior.get("session_id") or "").strip()
                if not session_id and prior_session:
                    session_id = prior_session
            elif not session_id:
                session_id = context_id

    if conversation_id is None and session_id:
        prior = get_db().fetchone(
            """
            SELECT conversation_id FROM tasks
            WHERE tenant_id=? AND session_id=?
            ORDER BY created_at DESC LIMIT 1
            """,
            (tenant_id, session_id),
        )
        if prior is not None:
            conversation_id = _owned_conversation_id(
                tenant_id, prior.get("conversation_id")
            )

    resolved["conversation_id"] = conversation_id
    resolved["session_id"] = session_id
    return resolved


def persist_failed_if_active(tenant_id: str, task_id: str, error: str) -> None:
    """Mark a still-active task failed so A2A get/stream agree after a crash."""
    if not tenant_id or not task_id:
        return
    row = get_db().fetchone(
        "SELECT status FROM tasks WHERE id=? AND tenant_id=?",
        (task_id, tenant_id),
    )
    if row is None:
        return
    status = str(row.get("status") or "")
    if status not in {"pending", "queued", "running", "in_progress"}:
        return
    get_db().update(
        "tasks",
        {
            "status": "failed",
            "result": _safe_text(error or "Task failed", limit=4000),
            "updated_at": utcnow(),
        },
        "id=? AND tenant_id=?",
        (task_id, tenant_id),
    )


def force_failed_a2a_task(task: Mapping[str, Any], error: str) -> Dict[str, Any]:
    """Overlay a failed A2A status when the persisted row is still non-terminal."""
    payload = dict(task)
    status = dict(payload.get("status") or {})
    status["state"] = "failed"
    status["timestamp"] = utcnow()
    message = dict(status.get("message") or {})
    message["role"] = "agent"
    message["parts"] = [{"kind": "text", "text": _safe_text(error or "Task failed")}]
    message["kind"] = "message"
    status["message"] = message
    payload["status"] = status
    payload["artifacts"] = []
    metadata = dict(payload.get("metadata") or {})
    metadata["proagent_status"] = "failed"
    payload["metadata"] = metadata
    return payload


def owned_task_row(task_id: str, tenant_id: str) -> Dict[str, Any]:
    """Return a tenant-owned task or raise ``-32001`` (cross-tenant looks missing)."""
    row = load_task_row(task_id)
    if row is None or str(row.get("tenant_id") or "") != str(tenant_id or ""):
        raise A2AError(A2A_TASK_NOT_FOUND, "Task not found")
    return row


def status_update_event(
    task: Mapping[str, Any],
    *,
    final: bool,
) -> Dict[str, Any]:
    status = task.get("status") if isinstance(task.get("status"), dict) else {}
    return {
        "taskId": task.get("id"),
        "contextId": task.get("contextId"),
        "kind": "status-update",
        "status": status,
        "final": bool(final),
    }


def artifact_update_event(task: Mapping[str, Any], artifact: Mapping[str, Any]) -> Dict[str, Any]:
    return {
        "taskId": task.get("id"),
        "contextId": task.get("contextId"),
        "kind": "artifact-update",
        "artifact": dict(artifact),
        "append": False,
        "lastChunk": True,
    }


def is_terminal_a2a_state(state: str) -> bool:
    return str(state or "") in _TERMINAL_A2A or str(state or "") == "input-required"


def annotate_a2a_span(method: str) -> None:
    """Set ``proagent.a2a.method`` on the active OTel span when tracing is on."""
    try:
        from proagent_os.observability.otel import current_span

        span = current_span()
        setter = getattr(span, "set_attribute", None) if span is not None else None
        if callable(setter):
            setter("proagent.a2a.method", str(method or ""))
    except Exception:
        logger.debug("a2a span annotate skipped", exc_info=True)


def public_skill_list(skills: Iterable[Any]) -> List[Any]:
    return list(skills)
