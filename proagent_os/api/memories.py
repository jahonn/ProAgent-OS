"""Tenant-scoped long-term agent memory CRUD and relevance search.

Reads require ``task.read``. Writes require ``task.write``. The admin key
cannot address a tenant memory store; callers use a tenant API key.
Missing or cross-tenant ids return 404.
"""

from __future__ import annotations

from typing import List, Optional

from fastapi import APIRouter, HTTPException, Query

from proagent_os.auth import TenantDep, enforce
from proagent_os.harness.memory import (
    MemoryValidationError,
    delete_memory,
    get_memory,
    list_memories,
    save_memory,
    search_memories,
)
from proagent_os.models.schemas import MemoryCreate
from proagent_os.rbac import Permission

router = APIRouter()


def _require_tenant_memory_reader(tenant: dict) -> str:
    if tenant.get("is_admin"):
        raise HTTPException(400, "Use a tenant API key")
    enforce(tenant, Permission.TASK_READ)
    return str(tenant["id"])


def _require_tenant_memory_writer(tenant: dict) -> str:
    if tenant.get("is_admin"):
        raise HTTPException(400, "Use a tenant API key")
    enforce(tenant, Permission.TASK_WRITE)
    return str(tenant["id"])


def _raise_validation(exc: MemoryValidationError) -> None:
    raise HTTPException(422, str(exc)) from exc


@router.post("")
def create_memory(body: MemoryCreate, tenant: TenantDep) -> dict:
    tenant_id = _require_tenant_memory_writer(tenant)
    try:
        return save_memory(
            tenant_id,
            content=body.content,
            scope=body.scope,
            session_id=body.session_id,
            memory_key=body.memory_key,
            tags=body.tags,
            importance=body.importance,
            source="api",
            ttl_s=body.ttl_s,
        )
    except MemoryValidationError as exc:
        _raise_validation(exc)
        raise


@router.get("")
def list_tenant_memories(
    tenant: TenantDep,
    scope: Optional[str] = None,
    session_id: Optional[str] = None,
    tag: Optional[str] = None,
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
) -> dict:
    tenant_id = _require_tenant_memory_reader(tenant)
    try:
        items = list_memories(
            tenant_id,
            scope=scope,
            session_id=session_id,
            tag=tag,
            limit=limit,
            offset=offset,
        )
    except MemoryValidationError as exc:
        _raise_validation(exc)
        raise
    return {"items": items, "limit": limit, "offset": offset}


@router.get("/search")
def search_tenant_memories(
    tenant: TenantDep,
    q: str = Query(..., min_length=1),
    session_id: Optional[str] = None,
    tags: Optional[List[str]] = Query(default=None),
    limit: int = Query(default=5, ge=1, le=20),
    include_tenant_scope: bool = True,
) -> dict:
    tenant_id = _require_tenant_memory_reader(tenant)
    try:
        hits = search_memories(
            tenant_id,
            q,
            session_id=session_id,
            tags=tags,
            limit=limit,
            include_tenant_scope=include_tenant_scope,
        )
    except MemoryValidationError as exc:
        _raise_validation(exc)
        raise
    return {"query": q, "hits": hits}


@router.get("/{memory_id}")
def read_memory(memory_id: str, tenant: TenantDep) -> dict:
    tenant_id = _require_tenant_memory_reader(tenant)
    row = get_memory(tenant_id, memory_id)
    if row is None:
        raise HTTPException(404, "memory not found")
    return row


@router.delete("/{memory_id}")
def remove_memory(memory_id: str, tenant: TenantDep) -> dict:
    tenant_id = _require_tenant_memory_writer(tenant)
    deleted = delete_memory(tenant_id, memory_id)
    if not deleted:
        raise HTTPException(404, "memory not found")
    return {"id": memory_id, "deleted": True}
