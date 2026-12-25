"""Tenant-scoped versioned prompt registry.

Reads require ``prompt.read``. Mutations require ``prompt.write``. Every
endpoint also applies ``enforce_if_scoped`` so a named scoped key must carry
the matching permission. The admin key cannot address a tenant prompt store.
Missing or cross-tenant names return 404.
"""

from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, HTTPException

from proagent_os.auth import TenantDep, enforce, enforce_if_scoped
from proagent_os.harness.audit import resolve_audit_actor
from proagent_os.harness.prompts import (
    PromptNotFound,
    PromptRegistryError,
    create_prompt_version,
    delete_prompt,
    get_prompt_version,
    list_prompt_versions,
    list_prompts,
    promote_prompt_version,
    resolve_prompt,
    rollback_prompt,
    set_prompt_canary,
    validate_prompt_name,
)
from proagent_os.models.schemas import (
    PromptCanaryUpdate,
    PromptPromote,
    PromptResolveRequest,
    PromptRollback,
    PromptVersionCreate,
)
from proagent_os.rbac import Permission

router = APIRouter()


def _require_tenant(tenant: dict) -> str:
    if tenant.get("is_admin"):
        raise HTTPException(400, "Use a tenant API key")
    return str(tenant["id"])


def _require_reader(tenant: dict) -> str:
    tenant_id = _require_tenant(tenant)
    enforce(tenant, Permission.PROMPT_READ)
    enforce_if_scoped(tenant, Permission.PROMPT_READ)
    return tenant_id


def _require_writer(tenant: dict) -> str:
    tenant_id = _require_tenant(tenant)
    enforce(tenant, Permission.PROMPT_WRITE)
    enforce_if_scoped(tenant, Permission.PROMPT_WRITE)
    return tenant_id


def _actor_kwargs(tenant: dict) -> dict:
    return {
        "actor": resolve_audit_actor(tenant),
        "role": str(tenant.get("role") or ""),
        "auth_method": str(tenant.get("auth_method") or ""),
    }


def _raise_validation(exc: PromptRegistryError) -> None:
    raise HTTPException(422, str(exc)) from exc


def _raise_not_found(exc: PromptNotFound) -> None:
    raise HTTPException(404, str(exc) or "prompt not found") from exc


def _safe_name(name: str) -> str:
    try:
        return validate_prompt_name(name)
    except PromptRegistryError as exc:
        _raise_validation(exc)
        raise


@router.post("/{name}/versions")
def create_version(name: str, body: PromptVersionCreate, tenant: TenantDep) -> dict:
    tenant_id = _require_writer(tenant)
    prompt_name = _safe_name(name)
    try:
        return create_prompt_version(
            tenant_id,
            prompt_name,
            body.template,
            variables=body.variables,
            metadata=body.metadata,
            created_by=body.created_by or resolve_audit_actor(tenant),
            activate=bool(body.activate),
            **_actor_kwargs(tenant),
        )
    except PromptRegistryError as exc:
        _raise_validation(exc)
        raise
    except PromptNotFound as exc:
        _raise_not_found(exc)
        raise


@router.get("")
def list_tenant_prompts(tenant: TenantDep) -> dict:
    tenant_id = _require_reader(tenant)
    return {"items": list_prompts(tenant_id)}


@router.get("/{name}/versions")
def list_versions(name: str, tenant: TenantDep) -> dict:
    tenant_id = _require_reader(tenant)
    prompt_name = _safe_name(name)
    items = list_prompt_versions(tenant_id, prompt_name)
    if not items:
        raise HTTPException(404, "prompt not found")
    return {"name": prompt_name, "items": items}


@router.get("/{name}/versions/{version}")
def read_version(name: str, version: int, tenant: TenantDep) -> dict:
    tenant_id = _require_reader(tenant)
    prompt_name = _safe_name(name)
    try:
        return get_prompt_version(tenant_id, prompt_name, version)
    except PromptRegistryError as exc:
        _raise_validation(exc)
        raise
    except PromptNotFound as exc:
        _raise_not_found(exc)
        raise


@router.post("/{name}/promote")
def promote_version(name: str, body: PromptPromote, tenant: TenantDep) -> dict:
    tenant_id = _require_writer(tenant)
    prompt_name = _safe_name(name)
    try:
        return promote_prompt_version(
            tenant_id, prompt_name, body.version, **_actor_kwargs(tenant)
        )
    except PromptRegistryError as exc:
        _raise_validation(exc)
        raise
    except PromptNotFound as exc:
        _raise_not_found(exc)
        raise


@router.post("/{name}/rollback")
def rollback_version(
    name: str,
    tenant: TenantDep,
    body: Optional[PromptRollback] = None,
) -> dict:
    tenant_id = _require_writer(tenant)
    prompt_name = _safe_name(name)
    target = None if body is None else body.version
    try:
        return rollback_prompt(
            tenant_id, prompt_name, target, **_actor_kwargs(tenant)
        )
    except PromptRegistryError as exc:
        # Spec: missing previous version is 400/422.
        raise HTTPException(400, str(exc)) from exc
    except PromptNotFound as exc:
        _raise_not_found(exc)
        raise


@router.put("/{name}/canary")
def update_canary(name: str, body: PromptCanaryUpdate, tenant: TenantDep) -> dict:
    tenant_id = _require_writer(tenant)
    prompt_name = _safe_name(name)
    try:
        return set_prompt_canary(
            tenant_id,
            prompt_name,
            body.version,
            body.percent,
            **_actor_kwargs(tenant),
        )
    except PromptRegistryError as exc:
        _raise_validation(exc)
        raise
    except PromptNotFound as exc:
        _raise_not_found(exc)
        raise


@router.post("/{name}/resolve")
def preview_resolve(
    name: str,
    tenant: TenantDep,
    body: Optional[PromptResolveRequest] = None,
) -> dict:
    tenant_id = _require_reader(tenant)
    prompt_name = _safe_name(name)
    payload = body or PromptResolveRequest()
    try:
        resolved = resolve_prompt(
            tenant_id,
            prompt_name,
            seed=payload.seed,
            fallback=payload.fallback,
            variables=payload.variables,
        )
    except PromptRegistryError as exc:
        _raise_validation(exc)
        raise
    return resolved.as_dict()


@router.delete("/{name}")
def remove_prompt(name: str, tenant: TenantDep) -> dict:
    tenant_id = _require_writer(tenant)
    prompt_name = _safe_name(name)
    try:
        return delete_prompt(tenant_id, prompt_name, **_actor_kwargs(tenant))
    except PromptRegistryError as exc:
        _raise_validation(exc)
        raise
    except PromptNotFound as exc:
        _raise_not_found(exc)
        raise
