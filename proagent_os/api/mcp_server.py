"""MCP Streamable HTTP JSON-RPC route.

``POST /api/v1/mcp`` returns HTTP 404 when ``PROAGENT_MCP_SERVER_ENABLED`` is
false. When enabled, the endpoint requires tenant auth and speaks MCP
JSON-RPC 2.0. Notifications (no ``id``) return HTTP 202 with an empty body.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any, Dict, Optional

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse, Response

from proagent_os.auth import require_tenant
from proagent_os.config import get_settings
from proagent_os.harness.audit import EVENT_MCP_SERVER_RPC, record_principal_audit_event
from proagent_os.harness.background import BackgroundQueueFull, BackgroundRunnerClosed
from proagent_os.harness.dlp import DlpBlockedError
from proagent_os.harness.mcp_server import (
    JSONRPC_INTERNAL_ERROR,
    JSONRPC_INVALID_PARAMS,
    JSONRPC_METHOD_NOT_FOUND,
    MCP_FORBIDDEN,
    MCP_NOT_FOUND,
    RESOURCE_KB_DOCUMENTS,
    RESOURCE_SKILLS,
    SUPPORTED_METHODS,
    TOOL_GET_TASK,
    TOOL_LIST_SKILLS,
    TOOL_RECALL_MEMORY,
    TOOL_RUN_TASK,
    TOOL_SAVE_MEMORY,
    TOOL_SEARCH_KB,
    McpError,
    annotate_mcp_span,
    apply_memory_dlp,
    initialize_result,
    is_jsonrpc_notification,
    jsonrpc_error,
    jsonrpc_result,
    kb_document_metadata,
    list_resources_for_principal,
    list_tools_for_principal,
    optional_bool,
    optional_float,
    optional_int,
    optional_object,
    optional_str,
    optional_str_list,
    owned_task_row,
    parse_jsonrpc_body,
    parse_resource_uri,
    public_task_view,
    read_kb_document,
    require_mapping_args,
    require_nonempty_str,
    require_resource_permission,
    require_tool_permission,
    resource_contents,
    scrub_outbound,
    skill_catalog,
    tool_error_result,
    tool_result_payload,
    validate_jsonrpc_envelope,
)
from proagent_os.harness.memory import (
    MemoryValidationError,
    list_memories,
    save_memory,
    search_memories,
)
from proagent_os.harness.quotas import TenantQuotaExceeded, check_tenant_quota
from proagent_os.harness.session_grants import normalize_session_id
from proagent_os.professional.kb.embeddings import EmbeddingsError
from proagent_os.services import get_services

logger = logging.getLogger("proagent.mcp_server.api")

router = APIRouter()


def _mcp_server_enabled() -> bool:
    return bool(get_settings().mcp_server_enabled)


def _require_mcp_server_enabled() -> None:
    if not _mcp_server_enabled():
        raise HTTPException(status_code=404, detail="Not Found")


def _rpc_error(exc: McpError, request_id: Any = None) -> JSONResponse:
    rid = exc.request_id if exc.request_id is not None else request_id
    return JSONResponse(content=jsonrpc_error(rid, exc.code, exc.message, data=exc.data))


def _record_audit(tenant: dict, method: str, *, tool: str = "", task_id: str = "") -> None:
    details: Dict[str, Any] = {"method": method}
    if tool:
        details["tool"] = tool
    try:
        record_principal_audit_event(
            tenant,
            EVENT_MCP_SERVER_RPC,
            tenant_id=str(tenant.get("id") or ""),
            task_id=task_id,
            details=details,
        )
    except Exception:
        logger.debug("mcp server audit skipped method=%s", method, exc_info=True)


def _session_id(raw: Optional[str]) -> Optional[str]:
    if not raw:
        return None
    normalized = normalize_session_id(raw)
    if not normalized:
        raise McpError(JSONRPC_INVALID_PARAMS, "Invalid params: session_id is invalid")
    return normalized


def _owned_conversation_id(tenant_id: str, conversation_id: Optional[str]) -> Optional[str]:
    cid = str(conversation_id or "").strip()
    if not cid:
        return None
    from proagent_os.db import get_db

    row = get_db().fetchone(
        "SELECT id FROM conversations WHERE id=? AND tenant_id=?",
        (cid, tenant_id),
    )
    if row is None:
        raise McpError(JSONRPC_INVALID_PARAMS, "Invalid params: conversation_id is invalid")
    return str(row["id"])


def _enforce_quota(tenant: dict) -> None:
    tenant_id = str(tenant.get("id") or "")
    try:
        check_tenant_quota(tenant_id)
    except TenantQuotaExceeded as exc:
        raise HTTPException(
            status_code=429,
            detail=exc.as_detail(),
            headers={"Retry-After": str(exc.retry_after_s)},
        ) from None


def _dlp_tool_error(exc: DlpBlockedError) -> Dict[str, Any]:
    detail = exc.public_detail()
    return tool_error_result(
        "DLP blocked this request",
        extra={
            "error": "dlp_blocked",
            "surface": detail.get("surface"),
            "mode": detail.get("mode"),
            "match_count": detail.get("match_count"),
            "detectors": detail.get("detectors"),
        },
    )


async def _call_run_task(tenant: dict, arguments: Dict[str, Any]) -> Dict[str, Any]:
    require_tool_permission(tenant, TOOL_RUN_TASK)
    goal = require_nonempty_str(arguments, "goal")
    conversation_id = _owned_conversation_id(
        str(tenant["id"]),
        optional_str(arguments, "conversation_id"),
    )
    session_id = _session_id(optional_str(arguments, "session_id"))
    blocking = optional_bool(arguments, "blocking", True)
    _enforce_quota(tenant)
    tenant_id = str(tenant["id"])
    if blocking:
        try:
            result = await get_services().orchestrator.run_task(
                tenant_id,
                goal,
                conversation_id=conversation_id,
                session_id=session_id,
            )
        except DlpBlockedError as exc:
            return _dlp_tool_error(exc)
        task_id = str((result or {}).get("task_id") or (result or {}).get("id") or "")
        row = owned_task_row(task_id, tenant_id)
        payload = public_task_view(row)
        if result and result.get("status"):
            payload["status"] = str(result.get("status") or payload.get("status") or "")
        return tool_result_payload(scrub_outbound(tenant_id, payload))
    try:
        accepted = await get_services().background.submit(
            tenant_id,
            goal,
            conversation_id=conversation_id,
            session_id=session_id,
        )
    except BackgroundQueueFull as exc:
        raise HTTPException(429, exc.detail) from None
    except BackgroundRunnerClosed as exc:
        raise HTTPException(503, exc.detail) from None
    except DlpBlockedError as exc:
        return _dlp_tool_error(exc)
    task_id = str(accepted.get("task_id") or accepted.get("id") or "")
    row = owned_task_row(task_id, tenant_id)
    payload = public_task_view(row)
    payload["background"] = True
    return tool_result_payload(scrub_outbound(tenant_id, payload))


def _call_get_task(tenant: dict, arguments: Dict[str, Any]) -> Dict[str, Any]:
    require_tool_permission(tenant, TOOL_GET_TASK)
    task_id = require_nonempty_str(arguments, "task_id")
    try:
        row = owned_task_row(
            task_id,
            str(tenant.get("id") or ""),
            is_admin=bool(tenant.get("is_admin")),
        )
    except McpError as exc:
        if exc.code == MCP_NOT_FOUND:
            return tool_error_result("Task not found")
        raise
    tenant_id = str(row.get("tenant_id") or tenant.get("id") or "")
    return tool_result_payload(scrub_outbound(tenant_id, public_task_view(row)))


async def _call_search_kb(tenant: dict, arguments: Dict[str, Any]) -> Dict[str, Any]:
    require_tool_permission(tenant, TOOL_SEARCH_KB)
    query = require_nonempty_str(arguments, "query")
    limit = optional_int(arguments, "limit", 5, minimum=1, maximum=20)
    tags = optional_str_list(arguments, "tags")
    metadata = optional_object(arguments, "metadata")
    filters: Dict[str, Any] = {}
    if tags:
        filters["tags"] = tags
    if metadata:
        filters.update(metadata)
    tenant_id = str(tenant["id"])
    try:
        # Hybrid search may call the OpenAI embeddings HTTP client (blocking).
        hits = await asyncio.to_thread(
            get_services().kb.search,
            tenant_id,
            query,
            top_k=limit,
            mode="hybrid",
            filters=filters or None,
        )
    except EmbeddingsError as exc:
        return tool_error_result(str(exc))
    except ValueError as exc:
        raise McpError(JSONRPC_INVALID_PARAMS, f"Invalid params: {exc}") from None
    except DlpBlockedError as exc:
        return _dlp_tool_error(exc)
    snippets = []
    for hit in hits:
        snippets.append(
            {
                "doc_id": hit.get("doc_id") or hit.get("document_id"),
                "title": hit.get("title"),
                "source": hit.get("source"),
                "snippet": hit.get("snippet") or hit.get("content"),
                "score": hit.get("score"),
                "chunk_id": hit.get("chunk_id"),
                "retrieval_methods": hit.get("retrieval_methods"),
            }
        )
    payload = {"query": query, "hits": snippets}
    return tool_result_payload(scrub_outbound(tenant_id, payload))


def _call_list_skills(tenant: dict, arguments: Dict[str, Any]) -> Dict[str, Any]:
    require_tool_permission(tenant, TOOL_LIST_SKILLS)
    _ = arguments
    catalog = skill_catalog(list(get_services().skills.list()))
    tenant_id = str(tenant.get("id") or "")
    return tool_result_payload(scrub_outbound(tenant_id, {"skills": catalog}))


def _call_recall_memory(tenant: dict, arguments: Dict[str, Any]) -> Dict[str, Any]:
    require_tool_permission(tenant, TOOL_RECALL_MEMORY)
    query = optional_str(arguments, "query")
    limit = optional_int(arguments, "limit", 5, minimum=1, maximum=50)
    tenant_id = str(tenant["id"])
    try:
        if query:
            items = search_memories(tenant_id, query, limit=min(limit, 20))
        else:
            items = list_memories(tenant_id, limit=limit)
    except MemoryValidationError as exc:
        raise McpError(JSONRPC_INVALID_PARAMS, f"Invalid params: {exc}") from None
    return tool_result_payload(scrub_outbound(tenant_id, {"memories": items}))


def _call_save_memory(tenant: dict, arguments: Dict[str, Any]) -> Dict[str, Any]:
    require_tool_permission(tenant, TOOL_SAVE_MEMORY)
    content = require_nonempty_str(arguments, "content")
    kind = optional_str(arguments, "kind")
    tags = optional_str_list(arguments, "tags") or []
    if kind and kind not in tags:
        tags = [kind, *tags]
    importance = optional_float(arguments, "importance", 0.5, minimum=0.0, maximum=1.0)
    tenant_id = str(tenant["id"])
    try:
        scrubbed = apply_memory_dlp(tenant_id, content)
        stored = save_memory(
            tenant_id,
            content=scrubbed,
            tags=tags,
            importance=importance,
            source="api",
        )
    except DlpBlockedError as exc:
        return _dlp_tool_error(exc)
    except MemoryValidationError as exc:
        raise McpError(JSONRPC_INVALID_PARAMS, f"Invalid params: {exc}") from None
    return tool_result_payload(scrub_outbound(tenant_id, stored))


async def _dispatch_tool(tenant: dict, params: Dict[str, Any]) -> Dict[str, Any]:
    name = params.get("name")
    if not isinstance(name, str) or not name.strip():
        raise McpError(JSONRPC_INVALID_PARAMS, "Invalid params: name is required")
    tool_name = name.strip()
    arguments = require_mapping_args(params.get("arguments"))
    annotate_mcp_span("tools/call", tool_name)
    if tool_name == TOOL_RUN_TASK:
        return await _call_run_task(tenant, arguments)
    if tool_name == TOOL_GET_TASK:
        return _call_get_task(tenant, arguments)
    if tool_name == TOOL_SEARCH_KB:
        return await _call_search_kb(tenant, arguments)
    if tool_name == TOOL_LIST_SKILLS:
        return _call_list_skills(tenant, arguments)
    if tool_name == TOOL_RECALL_MEMORY:
        return _call_recall_memory(tenant, arguments)
    if tool_name == TOOL_SAVE_MEMORY:
        return _call_save_memory(tenant, arguments)
    raise McpError(JSONRPC_INVALID_PARAMS, f"Unknown tool: {tool_name}")


async def _dispatch_tool_safe(tenant: dict, params: Dict[str, Any]) -> Dict[str, Any]:
    try:
        return await _dispatch_tool(tenant, params)
    except McpError as exc:
        if exc.code in {MCP_FORBIDDEN, MCP_NOT_FOUND}:
            return tool_error_result(exc.message)
        raise


def _dispatch_resources_read(tenant: dict, params: Dict[str, Any]) -> Dict[str, Any]:
    uri = params.get("uri")
    kind, doc_id = parse_resource_uri(uri)
    require_resource_permission(tenant, kind)
    uri_text = str(uri).strip()
    tenant_id = str(tenant.get("id") or "")
    if kind == "skills":
        catalog = skill_catalog(list(get_services().skills.list()))
        return resource_contents(
            uri_text,
            scrub_outbound(tenant_id, {"skills": catalog}),
        )
    if kind == "kb_documents":
        return resource_contents(
            RESOURCE_KB_DOCUMENTS,
            scrub_outbound(tenant_id, {"documents": kb_document_metadata(tenant_id)}),
        )
    if kind == "kb_document" and doc_id:
        try:
            document = read_kb_document(tenant_id, doc_id)
        except McpError:
            raise
        return resource_contents(uri_text, scrub_outbound(tenant_id, document))
    raise McpError(MCP_NOT_FOUND, "Resource not found")


@router.post("")
async def mcp_jsonrpc(request: Request) -> Any:
    """Authenticated MCP Streamable HTTP JSON-RPC 2.0 endpoint."""
    _require_mcp_server_enabled()
    tenant = await require_tenant(
        authorization=request.headers.get("authorization"),
        x_api_key=request.headers.get("x-api-key"),
    )
    raw = await request.body()
    request_id: Any = None
    method = ""
    tool_name = ""
    try:
        payload = parse_jsonrpc_body(raw)
        if is_jsonrpc_notification(payload):
            _request_id, method, _params = validate_jsonrpc_envelope(
                payload,
                allow_notification=True,
            )
            annotate_mcp_span(method)
            _record_audit(tenant, method)
            return Response(status_code=202)
        request_id, method, params = validate_jsonrpc_envelope(payload)
        annotate_mcp_span(method)
        if method not in SUPPORTED_METHODS:
            raise McpError(
                JSONRPC_METHOD_NOT_FOUND,
                "Method not found",
                request_id=request_id,
            )

        if method == "initialize":
            _record_audit(tenant, method)
            client_version = params.get("protocolVersion")
            return jsonrpc_result(request_id, initialize_result(client_version))

        if method == "notifications/initialized":
            # A request with an id is unusual; still ack with an empty result.
            _record_audit(tenant, method)
            return jsonrpc_result(request_id, {})

        if method == "ping":
            _record_audit(tenant, method)
            return jsonrpc_result(request_id, {})

        if method == "tools/list":
            _record_audit(tenant, method)
            return jsonrpc_result(
                request_id,
                {"tools": list_tools_for_principal(tenant)},
            )

        if method == "tools/call":
            raw_name = params.get("name")
            tool_name = raw_name.strip() if isinstance(raw_name, str) else ""
            result = await _dispatch_tool_safe(tenant, params)
            task_id = ""
            try:
                content = (result.get("content") or [{}])[0]
                text = content.get("text") if isinstance(content, dict) else ""
                if isinstance(text, str) and '"task_id"' in text:
                    import json as _json

                    parsed = _json.loads(text)
                    if isinstance(parsed, dict):
                        task_id = str(parsed.get("task_id") or "")
            except Exception:
                task_id = ""
            _record_audit(tenant, method, tool=tool_name, task_id=task_id)
            return jsonrpc_result(request_id, result)

        if method == "resources/list":
            _record_audit(tenant, method)
            return jsonrpc_result(
                request_id,
                {"resources": list_resources_for_principal(tenant)},
            )

        if method == "resources/read":
            result = _dispatch_resources_read(tenant, params)
            _record_audit(tenant, method)
            return jsonrpc_result(request_id, result)

        raise McpError(JSONRPC_METHOD_NOT_FOUND, "Method not found", request_id=request_id)
    except McpError as exc:
        if exc.request_id is None:
            exc.request_id = request_id
        if method:
            _record_audit(tenant, method, tool=tool_name)
        return _rpc_error(exc, request_id)
    except DlpBlockedError as exc:
        logger.info("mcp server dlp blocked method=%s tool=%s", method, tool_name)
        if method == "tools/call":
            _record_audit(tenant, method, tool=tool_name)
            return jsonrpc_result(request_id, _dlp_tool_error(exc))
        return JSONResponse(
            content=jsonrpc_error(
                request_id,
                JSONRPC_INTERNAL_ERROR,
                "DLP blocked this request",
                data=exc.public_detail(),
            )
        )
    except HTTPException:
        raise
    except Exception:
        logger.exception("mcp server jsonrpc internal error")
        return JSONResponse(
            content=jsonrpc_error(request_id, JSONRPC_INTERNAL_ERROR, "Internal error")
        )
