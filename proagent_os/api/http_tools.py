"""Tenant-scoped custom HTTP / OpenAPI tool management routes.

``/api/v1/tools/http`` returns HTTP 404 when
``PROAGENT_CUSTOM_HTTP_TOOLS_ENABLED`` is false. Reads require
``http_tools.read``. Mutations require ``http_tools.write``. Every endpoint
also applies ``enforce_if_scoped``. Secret header values are never returned.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

from fastapi import APIRouter, HTTPException

from proagent_os.auth import TenantDep, enforce, enforce_if_scoped
from proagent_os.harness.audit import record_principal_audit_event
from proagent_os.models.schemas import HttpToolCreate, HttpToolImportOpenAPI, HttpToolUpdate
from proagent_os.professional.tools.http_tools import (
    HttpToolError,
    audit_details_for_tool,
    create_http_tool,
    custom_http_tools_enabled,
    delete_http_tool,
    get_http_tool,
    import_openapi_tools,
    list_http_tools,
    update_http_tool,
)
from proagent_os.rbac import Permission

router = APIRouter()

EVENT_HTTP_TOOL_CREATED = "http_tool.created"
EVENT_HTTP_TOOL_UPDATED = "http_tool.updated"
EVENT_HTTP_TOOL_DELETED = "http_tool.deleted"
EVENT_HTTP_TOOL_IMPORTED = "http_tool.imported"


def _require_enabled() -> None:
    if not custom_http_tools_enabled():
        raise HTTPException(404, "custom HTTP tools are disabled")


def _require_tenant(tenant: dict) -> str:
    if tenant.get("is_admin"):
        raise HTTPException(400, "Use a tenant API key")
    return str(tenant["id"])


def _require_reader(tenant: dict) -> str:
    _require_enabled()
    tenant_id = _require_tenant(tenant)
    enforce(tenant, Permission.HTTP_TOOLS_READ)
    enforce_if_scoped(tenant, Permission.HTTP_TOOLS_READ)
    return tenant_id


def _require_writer(tenant: dict) -> str:
    _require_enabled()
    tenant_id = _require_tenant(tenant)
    enforce(tenant, Permission.HTTP_TOOLS_WRITE)
    enforce_if_scoped(tenant, Permission.HTTP_TOOLS_WRITE)
    return tenant_id


def _raise_validation(exc: HttpToolError) -> None:
    raise HTTPException(422, str(exc)) from exc


@router.get("")
def list_tools(tenant: TenantDep) -> dict:
    tenant_id = _require_reader(tenant)
    try:
        tools = list_http_tools(tenant_id)
    except KeyError:
        raise HTTPException(404, "tenant not found") from None
    return {"tenant_id": tenant_id, "tools": tools}


@router.post("")
def create_tool(body: HttpToolCreate, tenant: TenantDep) -> dict:
    tenant_id = _require_writer(tenant)
    try:
        stored = create_http_tool(
            tenant_id,
            name=body.name,
            url_template=body.url_template,
            method=body.method,
            description=body.description or "",
            headers=body.headers,
            secret_headers=body.secret_headers,
            parameters_schema=body.parameters_schema,
            param_locations=body.param_locations,
            timeout_seconds=body.timeout_seconds,
            requires_approval=body.requires_approval,
            enabled=True if body.enabled is None else bool(body.enabled),
        )
    except KeyError:
        raise HTTPException(404, "tenant not found") from None
    except HttpToolError as exc:
        _raise_validation(exc)
        raise
    record_principal_audit_event(
        tenant,
        EVENT_HTTP_TOOL_CREATED,
        tenant_id=tenant_id,
        details=audit_details_for_tool(stored),
    )
    return stored


@router.post("/import-openapi")
def import_openapi(body: HttpToolImportOpenAPI, tenant: TenantDep) -> dict:
    tenant_id = _require_writer(tenant)
    spec: Any = body.spec if body.spec is not None else body.spec_text
    if isinstance(spec, str) and not spec.strip() and body.spec_text:
        spec = body.spec_text
    if spec is None:
        raise HTTPException(422, "spec is required")
    try:
        result = import_openapi_tools(
            tenant_id,
            spec,
            base_url=body.base_url,
            headers=body.headers,
            secret_headers=body.secret_headers,
            name_prefix=body.name_prefix or "",
            dry_run=bool(body.dry_run),
            overwrite=bool(body.overwrite),
        )
    except KeyError:
        raise HTTPException(404, "tenant not found") from None
    except HttpToolError as exc:
        _raise_validation(exc)
        raise
    if not body.dry_run:
        record_principal_audit_event(
            tenant,
            EVENT_HTTP_TOOL_IMPORTED,
            tenant_id=tenant_id,
            details={
                "created": [item.get("name") for item in result.get("created") or []],
                "skipped": result.get("skipped") or [],
                "overwrite": bool(body.overwrite),
            },
        )
    return result


@router.get("/{tool_id}")
def get_tool(tool_id: str, tenant: TenantDep) -> dict:
    tenant_id = _require_reader(tenant)
    try:
        stored = get_http_tool(tenant_id, tool_id)
    except KeyError:
        raise HTTPException(404, "tenant not found") from None
    if stored is None:
        raise HTTPException(404, "http tool not found")
    return stored


@router.patch("/{tool_id}")
def patch_tool(tool_id: str, body: HttpToolUpdate, tenant: TenantDep) -> dict:
    tenant_id = _require_writer(tenant)
    payload = body.model_dump(exclude_unset=True)
    try:
        stored = update_http_tool(
            tenant_id,
            tool_id,
            name=payload.get("name"),
            url_template=payload.get("url_template"),
            method=payload.get("method"),
            description=payload.get("description"),
            headers=payload.get("headers"),
            secret_headers=payload.get("secret_headers"),
            parameters_schema=payload.get("parameters_schema"),
            param_locations=payload.get("param_locations"),
            timeout_seconds=payload.get("timeout_seconds"),
            requires_approval=payload.get("requires_approval"),
            enabled=payload.get("enabled"),
            secret_headers_provided="secret_headers" in payload,
            headers_provided="headers" in payload,
            schema_provided="parameters_schema" in payload,
            locations_provided="param_locations" in payload,
        )
    except KeyError:
        raise HTTPException(404, "http tool not found") from None
    except HttpToolError as exc:
        _raise_validation(exc)
        raise
    record_principal_audit_event(
        tenant,
        EVENT_HTTP_TOOL_UPDATED,
        tenant_id=tenant_id,
        details=audit_details_for_tool(stored),
    )
    return stored


@router.delete("/{tool_id}")
def remove_tool(tool_id: str, tenant: TenantDep) -> dict:
    tenant_id = _require_writer(tenant)
    previous: Optional[Dict[str, Any]] = None
    try:
        previous = get_http_tool(tenant_id, tool_id)
        deleted = delete_http_tool(tenant_id, tool_id)
    except KeyError:
        raise HTTPException(404, "tenant not found") from None
    if not deleted or previous is None:
        raise HTTPException(404, "http tool not found")
    record_principal_audit_event(
        tenant,
        EVENT_HTTP_TOOL_DELETED,
        tenant_id=tenant_id,
        details=audit_details_for_tool(previous),
    )
    return {"tenant_id": tenant_id, "id": tool_id, "deleted": True}
