"""Tenant-scoped response / tool-result cache policy, stats, and invalidation.

Reads require ``cache.read``. Mutations require ``cache.write``. Every
endpoint also applies ``enforce_if_scoped`` so a named scoped key must carry
the matching permission. The admin key cannot address a tenant cache.
Missing or cross-tenant entry ids return 404. Listed previews are DLP-scrubbed.
"""

from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, HTTPException, Query

from proagent_os.auth import TenantDep, enforce, enforce_if_scoped
from proagent_os.harness.audit import (
    EVENT_CACHE_ENTRY_DELETED,
    EVENT_CACHE_INVALIDATED,
    EVENT_CACHE_POLICY_UPDATED,
    record_principal_audit_event,
)
from proagent_os.harness.cache import (
    CacheError,
    CacheNotFound,
    delete_entry,
    get_policy_payload,
    get_stats_payload,
    invalidate_entries,
    list_entries,
    upsert_policy,
)
from proagent_os.models.schemas import CachePolicyUpdate
from proagent_os.rbac import Permission

router = APIRouter()


def _require_tenant(tenant: dict) -> str:
    if tenant.get("is_admin"):
        raise HTTPException(400, "Use a tenant API key")
    return str(tenant["id"])


def _require_reader(tenant: dict) -> str:
    tenant_id = _require_tenant(tenant)
    enforce(tenant, Permission.CACHE_READ)
    enforce_if_scoped(tenant, Permission.CACHE_READ)
    return tenant_id


def _require_writer(tenant: dict) -> str:
    tenant_id = _require_tenant(tenant)
    enforce(tenant, Permission.CACHE_WRITE)
    enforce_if_scoped(tenant, Permission.CACHE_WRITE)
    return tenant_id


def _raise_validation(exc: CacheError) -> None:
    raise HTTPException(422, str(exc)) from exc


@router.get("/policy")
def read_policy(tenant: TenantDep) -> dict:
    tenant_id = _require_reader(tenant)
    return get_policy_payload(tenant_id)


@router.put("/policy")
def write_policy(body: CachePolicyUpdate, tenant: TenantDep) -> dict:
    tenant_id = _require_writer(tenant)
    try:
        upsert_policy(
            tenant_id,
            enabled=body.enabled,
            llm_cache_enabled=body.llm_cache_enabled,
            tool_cache_enabled=body.tool_cache_enabled,
            semantic_enabled=body.semantic_enabled,
            similarity_threshold=body.similarity_threshold,
            default_ttl_seconds=body.default_ttl_seconds,
            max_entries=body.max_entries,
            cacheable_tools=body.cacheable_tools,
            excluded_tools=body.excluded_tools,
        )
    except KeyError:
        raise HTTPException(404, "tenant not found") from None
    except CacheError as exc:
        _raise_validation(exc)
        raise
    payload = get_policy_payload(tenant_id)
    record_principal_audit_event(
        tenant,
        EVENT_CACHE_POLICY_UPDATED,
        tenant_id=tenant_id,
        details={
            "enabled": payload.get("enabled"),
            "llm_cache_enabled": payload.get("llm_cache_enabled"),
            "tool_cache_enabled": payload.get("tool_cache_enabled"),
            "semantic_enabled": payload.get("semantic_enabled"),
            "similarity_threshold": payload.get("similarity_threshold"),
            "default_ttl_seconds": payload.get("default_ttl_seconds"),
            "max_entries": payload.get("max_entries"),
        },
    )
    return payload


@router.get("/stats")
def read_stats(tenant: TenantDep) -> dict:
    tenant_id = _require_reader(tenant)
    return get_stats_payload(tenant_id)


@router.get("/entries")
def read_entries(
    tenant: TenantDep,
    namespace: Optional[str] = Query(default=None),
    scope_key: Optional[str] = Query(default=None),
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
) -> dict:
    tenant_id = _require_reader(tenant)
    try:
        return list_entries(
            tenant_id,
            namespace=namespace or "",
            scope_key=scope_key or "",
            limit=limit,
            offset=offset,
        )
    except CacheError as exc:
        _raise_validation(exc)
        raise


@router.delete("/entries")
def invalidate_all(
    tenant: TenantDep,
    namespace: Optional[str] = Query(default=None),
    scope_key: Optional[str] = Query(default=None),
) -> dict:
    tenant_id = _require_writer(tenant)
    try:
        result = invalidate_entries(
            tenant_id,
            namespace=namespace or "",
            scope_key=scope_key or "",
        )
    except CacheError as exc:
        _raise_validation(exc)
        raise
    record_principal_audit_event(
        tenant,
        EVENT_CACHE_INVALIDATED,
        tenant_id=tenant_id,
        details={
            "deleted": result.get("deleted"),
            "namespace": result.get("namespace"),
            "scope_key": result.get("scope_key"),
        },
    )
    return result


@router.delete("/entries/{entry_id}")
def delete_one(entry_id: str, tenant: TenantDep) -> dict:
    tenant_id = _require_writer(tenant)
    try:
        result = delete_entry(tenant_id, entry_id)
    except CacheNotFound:
        raise HTTPException(404, "cache entry not found") from None
    record_principal_audit_event(
        tenant,
        EVENT_CACHE_ENTRY_DELETED,
        tenant_id=tenant_id,
        details={"id": result.get("id"), "namespace": result.get("namespace")},
    )
    return result
