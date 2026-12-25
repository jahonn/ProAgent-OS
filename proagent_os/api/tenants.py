from __future__ import annotations

import logging
from typing import Any

from fastapi import APIRouter, HTTPException

from proagent_os.auth import AdminDep, TenantDep, enforce, enforce_if_scoped
from proagent_os.db import get_db, new_id, utcnow
from proagent_os.harness.audit import (
    EVENT_API_KEY_CREATED,
    EVENT_API_KEY_REVOKED,
    EVENT_API_KEY_ROTATED,
    EVENT_QUOTA_DELETED,
    EVENT_QUOTA_UPDATED,
    EVENT_TENANT_APPROVAL_POLICY_DELETED,
    EVENT_TENANT_APPROVAL_POLICY_UPDATED,
    EVENT_TENANT_CONTEXT_POLICY_DELETED,
    EVENT_TENANT_CONTEXT_POLICY_UPDATED,
    EVENT_TENANT_MCP_SERVER_DELETED,
    EVENT_TENANT_MCP_SERVER_UPDATED,
    clamp_audit_limit,
    list_tenant_audit_events,
    record_principal_audit_event,
)
from proagent_os.harness.quotas import (
    delete_tenant_quota,
    get_tenant_usage_summary,
    quota_public_payload,
    upsert_tenant_quota,
)
from proagent_os.harness.context_policy import (
    delete_tenant_context_policy,
    get_tenant_context_policy,
    resolve_context_compaction_config,
    set_tenant_context_policy,
)
from proagent_os.keys import audit_issued, log_key_action, mint_api_key, revoke_tenant_key, rotate_tenant_key
from proagent_os.models.schemas import (
    ApiKeyRevokeOut,
    ApiKeyRotateOut,
    TenantApprovalPolicyUpdate,
    TenantContextPolicyUpdate,
    TenantCreate,
    TenantMcpServerUpdate,
    TenantOut,
    TenantQuotaUpdate,
    TenantRoleUpdate,
    TenantScopedKeyCreate,
    TenantScopedKeyRotate,
    TenantUpdate,
)
from proagent_os.professional.brand.store import BrandStore
from proagent_os.professional.tools.approval import (
    current_global_approval_policy,
    delete_tenant_approval_policy,
    get_tenant_approval_policy,
    normalize_approval_patterns,
    patterns_from_policy,
    resolve_tool_approval_policy,
    upsert_tenant_approval_policy,
)
from proagent_os.professional.tools.tenant_mcp import (
    TenantMcpError,
    audit_details_for_server,
    delete_tenant_mcp_server,
    get_tenant_mcp_server,
    list_tenant_mcp_servers,
    upsert_tenant_mcp_server,
)
from proagent_os.rbac import Permission, Role, load_role_overrides, set_tenant_role
from proagent_os.tenant_api_keys import (
    TenantApiKeyError,
    assert_scopes_allowed,
    clamp_grace_period_s,
    create_tenant_key,
    get_tenant_key,
    list_tenant_keys,
    parse_scopes,
    revoke_tenant_key_row,
    rotate_tenant_key_row,
)

router = APIRouter()
logger = logging.getLogger("proagent.tenants")

_ME_FIELDS = (
    "id",
    "name",
    "goals",
    "constraints",
    "tone",
    "created_at",
    "api_key",
    "key_status",
    "role",
)


def _missing_tenant(exc: KeyError) -> HTTPException:
    return HTTPException(404, "tenant not found")


def _audit_actor(principal: dict) -> str:
    """Prefer OIDC ``sub``; API-key callers fall back to the tenant id."""
    return str(principal.get("sub") or principal.get("id") or "")


def _require_tenant_scope(tenant_id: str, principal: dict) -> None:
    """404 when the tenant is missing or a non-admin key names another tenant."""
    found = get_db().fetchone("SELECT id FROM tenants WHERE id=?", (tenant_id,))
    if found is None:
        raise HTTPException(404, "tenant not found")
    if not principal.get("is_admin") and principal.get("id") != tenant_id:
        raise HTTPException(404, "tenant not found")


def _approval_policy_payload(tenant_id: str) -> dict:
    override = get_tenant_approval_policy(tenant_id)
    global_policy = current_global_approval_policy()
    effective = resolve_tool_approval_policy(global_policy, tenant_id)
    return {
        "tenant_id": tenant_id,
        "override": override,
        "mode": None if override is None else override["mode"],
        "patterns": [] if override is None else list(override["patterns"]),
        "effective_patterns": patterns_from_policy(effective),
        "global_patterns": patterns_from_policy(global_policy),
        "updated_at": None if override is None else override["updated_at"],
        "updated_by": None if override is None else override["updated_by"],
    }


def _context_policy_payload(tenant_id: str) -> dict:
    override = get_tenant_context_policy(tenant_id)
    effective = resolve_context_compaction_config(tenant_id)
    public_effective = {
        "enabled": effective["enabled"],
        "max_tokens": effective["max_tokens"],
        "max_context_chars": effective["max_context_chars"],
        "keep_recent_groups": effective["keep_recent_groups"],
        "observation_max_chars": effective["observation_max_chars"],
        "preview_chars": effective["preview_chars"],
        "tokenizer": effective["tokenizer"],
        "tokenizer_backend": effective["tokenizer_backend"],
    }
    return {
        "tenant_id": tenant_id,
        "override": override,
        "effective": public_effective,
    }


@router.post("", response_model=TenantOut)
def create_tenant(body: TenantCreate, admin: AdminDep) -> dict:
    enforce(admin, Permission.TENANT_CREATE)
    tid = new_id("ten")
    api_key = mint_api_key()
    created_at = utcnow()
    with get_db().connect() as conn:
        conn.execute(
            """
            INSERT INTO tenants (id, name, api_key, goals, constraints, tone, created_at, key_status)
            VALUES (?, ?, ?, ?, ?, ?, ?, 'active')
            """,
            (tid, body.name, api_key, body.goals, body.constraints, body.tone, created_at),
        )
        prefix, digest = audit_issued(
            conn, tenant_id=tid, actor="admin", api_key=api_key, created_at=created_at
        )
    log_key_action(event="issued", tenant_id=tid, actor="admin", prefix=prefix, digest=digest)
    row = get_db().fetchone("SELECT * FROM tenants WHERE id=?", (tid,))
    return row  # type: ignore[return-value]


@router.get("/me")
def get_me(tenant: TenantDep) -> dict:
    if tenant.get("is_admin"):
        return tenant
    return {k: tenant[k] for k in _ME_FIELDS if k in tenant}


@router.patch("/me")
def update_me(body: TenantUpdate, tenant: TenantDep) -> dict:
    if tenant.get("is_admin"):
        raise HTTPException(400, "Admin has no brand profile; use a tenant key")
    enforce_if_scoped(tenant, Permission.TENANT_BRAND_WRITE)
    store = BrandStore()
    updated = store.update(tenant["id"], goals=body.goals, constraints=body.constraints, tone=body.tone)
    return updated.__dict__ if updated else {}


def _require_me_tenant(tenant: dict) -> str:
    if tenant.get("is_admin"):
        raise HTTPException(400, "Admin has no tenant quota; use a tenant key")
    return str(tenant["id"])


@router.get("/me/usage")
def get_my_usage(tenant: TenantDep) -> dict:
    """Return this tenant's UTC day/month token, cost, and task usage."""
    tenant_id = _require_me_tenant(tenant)
    enforce(tenant, Permission.TENANT_POLICY_READ)
    return get_tenant_usage_summary(tenant_id)


@router.get("/me/quota")
def get_my_quota(tenant: TenantDep) -> dict:
    """Return the opt-in quota, or ``configured: false`` when unlimited."""
    tenant_id = _require_me_tenant(tenant)
    enforce(tenant, Permission.TENANT_POLICY_READ)
    return quota_public_payload(tenant_id)


@router.put("/me/quota")
def put_my_quota(body: TenantQuotaUpdate, tenant: TenantDep) -> dict:
    """Create or replace this tenant's daily/monthly spend quotas."""
    tenant_id = _require_me_tenant(tenant)
    enforce(tenant, Permission.TENANT_POLICY_WRITE)
    try:
        stored = upsert_tenant_quota(
            tenant_id,
            daily_max_tokens=body.daily_max_tokens,
            monthly_max_tokens=body.monthly_max_tokens,
            daily_max_cost_usd=body.daily_max_cost_usd,
            monthly_max_cost_usd=body.monthly_max_cost_usd,
            daily_max_tasks=body.daily_max_tasks,
            monthly_max_tasks=body.monthly_max_tasks,
        )
    except KeyError as exc:
        raise _missing_tenant(exc) from None
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from None
    logger.info(
        "tenant_quota_updated tenant_id=%s actor=%s daily_max_tasks=%s monthly_max_tasks=%s",
        tenant_id,
        _audit_actor(tenant),
        stored.get("daily_max_tasks"),
        stored.get("monthly_max_tasks"),
    )
    record_principal_audit_event(
        tenant,
        EVENT_QUOTA_UPDATED,
        tenant_id=tenant_id,
        details={
            "daily_max_tokens": stored.get("daily_max_tokens"),
            "monthly_max_tokens": stored.get("monthly_max_tokens"),
            "daily_max_cost_usd": stored.get("daily_max_cost_usd"),
            "monthly_max_cost_usd": stored.get("monthly_max_cost_usd"),
            "daily_max_tasks": stored.get("daily_max_tasks"),
            "monthly_max_tasks": stored.get("monthly_max_tasks"),
        },
    )
    return quota_public_payload(tenant_id)


@router.delete("/me/quota")
def delete_my_quota(tenant: TenantDep) -> dict:
    """Drop the quota so this tenant is unlimited again."""
    tenant_id = _require_me_tenant(tenant)
    enforce(tenant, Permission.TENANT_POLICY_WRITE)
    previous = quota_public_payload(tenant_id)
    try:
        deleted = delete_tenant_quota(tenant_id)
    except KeyError as exc:
        raise _missing_tenant(exc) from None
    logger.info(
        "tenant_quota_deleted tenant_id=%s actor=%s deleted=%s",
        tenant_id,
        _audit_actor(tenant),
        deleted,
    )
    record_principal_audit_event(
        tenant,
        EVENT_QUOTA_DELETED,
        tenant_id=tenant_id,
        details={
            "daily_max_tokens": previous.get("daily_max_tokens"),
            "monthly_max_tokens": previous.get("monthly_max_tokens"),
            "daily_max_cost_usd": previous.get("daily_max_cost_usd"),
            "monthly_max_cost_usd": previous.get("monthly_max_cost_usd"),
            "daily_max_tasks": previous.get("daily_max_tasks"),
            "monthly_max_tasks": previous.get("monthly_max_tasks"),
        },
    )
    return quota_public_payload(tenant_id)


@router.post("/me/api-key/rotate", response_model=ApiKeyRotateOut)
def rotate_my_api_key(tenant: TenantDep) -> dict:
    if tenant.get("is_admin"):
        raise HTTPException(400, "Admin has no tenant API key; rotate a tenant by id")
    if tenant.get("scopes") is not None:
        raise HTTPException(403, "Scoped API keys cannot rotate the tenant primary key")
    enforce(tenant, Permission.API_KEY_ROTATE_SELF)
    return rotate_tenant_key(tenant["id"], actor=tenant["id"])


@router.post("/me/api-key/revoke", response_model=ApiKeyRevokeOut)
def revoke_my_api_key(tenant: TenantDep) -> dict:
    if tenant.get("is_admin"):
        raise HTTPException(400, "Admin has no tenant API key; revoke a tenant by id")
    if tenant.get("scopes") is not None:
        raise HTTPException(403, "Scoped API keys cannot revoke the tenant primary key")
    enforce(tenant, Permission.API_KEY_REVOKE_SELF)
    return revoke_tenant_key(tenant["id"], actor=tenant["id"])


def _require_me_key_manager(tenant: dict) -> str:
    if tenant.get("is_admin"):
        raise HTTPException(400, "Use a tenant API key")
    enforce(tenant, Permission.API_KEY_MANAGE)
    return str(tenant["id"])


def _key_audit_details(record: dict, **extra: Any) -> dict:
    details = {
        "key_id": record.get("id"),
        "key_prefix": record.get("key_prefix"),
        "name": record.get("name"),
        "scopes": list(record.get("scopes") or []),
    }
    details.update(extra)
    return details


@router.post("/me/keys")
def create_my_scoped_key(body: TenantScopedKeyCreate, tenant: TenantDep) -> dict:
    """Mint a named scoped key. The raw ``api_key`` is returned once."""
    tenant_id = _require_me_key_manager(tenant)
    try:
        scopes = assert_scopes_allowed(tenant, body.scopes)
        created = create_tenant_key(
            tenant_id,
            name=body.name,
            scopes=scopes,
            ttl_s=body.ttl_s,
            expires_at=body.expires_at,
        )
    except PermissionError as exc:
        raise HTTPException(403, str(exc)) from None
    except TenantApiKeyError as exc:
        raise HTTPException(422, str(exc)) from None
    record_principal_audit_event(
        tenant,
        EVENT_API_KEY_CREATED,
        tenant_id=tenant_id,
        details=_key_audit_details(created),
    )
    return created


@router.get("/me/keys")
def list_my_scoped_keys(tenant: TenantDep) -> dict:
    """List this tenant's scoped keys. Hashes and raw secrets are omitted."""
    tenant_id = _require_me_key_manager(tenant)
    return {"tenant_id": tenant_id, "keys": list_tenant_keys(tenant_id)}


@router.post("/me/keys/{key_id}/rotate")
def rotate_my_scoped_key(
    key_id: str,
    tenant: TenantDep,
    body: TenantScopedKeyRotate | None = None,
) -> dict:
    """Mint a replacement scoped key. Optional grace keeps the old key alive."""
    tenant_id = _require_me_key_manager(tenant)
    payload = body or TenantScopedKeyRotate()
    try:
        grace = clamp_grace_period_s(payload.grace_period_s)
        next_scopes = None
        if payload.scopes is not None:
            next_scopes = assert_scopes_allowed(tenant, payload.scopes)
        else:
            existing = get_tenant_key(tenant_id, key_id)
            if existing is not None:
                assert_scopes_allowed(tenant, parse_scopes(existing.get("scopes_json") or "[]"))
        rotated = rotate_tenant_key_row(
            tenant_id,
            key_id,
            grace_period_s=grace,
            name=payload.name,
            scopes=next_scopes,
        )
    except KeyError:
        raise HTTPException(404, "api key not found") from None
    except PermissionError as exc:
        raise HTTPException(403, str(exc)) from None
    except TenantApiKeyError as exc:
        raise HTTPException(422, str(exc)) from None
    record_principal_audit_event(
        tenant,
        EVENT_API_KEY_ROTATED,
        tenant_id=tenant_id,
        details=_key_audit_details(
            rotated,
            grace_period_s=rotated.get("grace_period_s"),
            previous_key_id=key_id,
            previous_status=(rotated.get("previous") or {}).get("status"),
        ),
    )
    return rotated


@router.delete("/me/keys/{key_id}")
def revoke_my_scoped_key(key_id: str, tenant: TenantDep) -> dict:
    """Immediately revoke one scoped key. Cross-tenant ids return 404."""
    tenant_id = _require_me_key_manager(tenant)
    try:
        revoked = revoke_tenant_key_row(tenant_id, key_id)
    except KeyError:
        raise HTTPException(404, "api key not found") from None
    record_principal_audit_event(
        tenant,
        EVENT_API_KEY_REVOKED,
        tenant_id=tenant_id,
        details=_key_audit_details(revoked),
    )
    return revoked


@router.post("/{tenant_id}/api-key/rotate", response_model=ApiKeyRotateOut)
def rotate_tenant_api_key(tenant_id: str, admin: AdminDep) -> dict:
    enforce(admin, Permission.API_KEY_ROTATE_ANY)
    try:
        return rotate_tenant_key(tenant_id, actor="admin")
    except KeyError as exc:
        raise _missing_tenant(exc) from None


@router.post("/{tenant_id}/api-key/revoke", response_model=ApiKeyRevokeOut)
def revoke_tenant_api_key(tenant_id: str, admin: AdminDep) -> dict:
    enforce(admin, Permission.API_KEY_REVOKE_ANY)
    try:
        return revoke_tenant_key(tenant_id, actor="admin")
    except KeyError as exc:
        raise _missing_tenant(exc) from None


@router.put("/{tenant_id}/role")
def put_tenant_role(tenant_id: str, body: TenantRoleUpdate, admin: AdminDep) -> dict:
    """Set the API-key role. Does not change an OIDC token's ``role`` claim."""
    enforce(admin, Permission.TENANT_LIST)
    try:
        return set_tenant_role(tenant_id, body.role)
    except KeyError as exc:
        raise _missing_tenant(exc) from None


@router.get("/{tenant_id}/approval-policy")
def get_tenant_approval_policy_route(tenant_id: str, tenant: TenantDep) -> dict:
    """Return the tenant override, global patterns, and the effective list."""
    _require_tenant_scope(tenant_id, tenant)
    enforce(tenant, Permission.TENANT_POLICY_READ)
    return _approval_policy_payload(tenant_id)


@router.put("/{tenant_id}/approval-policy")
def put_tenant_approval_policy_route(
    tenant_id: str, body: TenantApprovalPolicyUpdate, tenant: TenantDep
) -> dict:
    """Save a tenant override.

    ``merge`` unions tenant patterns with ``PROAGENT_TOOL_APPROVAL_REQUIRED``
    and cannot drop the process-wide baseline. ``replace`` uses the tenant
    list only, including ``[]`` to disable global gating, and requires admin.
    """
    _require_tenant_scope(tenant_id, tenant)
    enforce(tenant, Permission.TENANT_POLICY_WRITE)
    if body.mode == "replace" and not tenant.get("is_admin"):
        raise HTTPException(
            403,
            "mode replace requires admin; it can drop the global approval baseline",
        )
    try:
        patterns = normalize_approval_patterns(body.patterns)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from None
    actor = _audit_actor(tenant)
    try:
        upsert_tenant_approval_policy(
            tenant_id, mode=body.mode, patterns=patterns, updated_by=actor
        )
    except KeyError as exc:
        raise _missing_tenant(exc) from None
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from None
    logger.info(
        "tenant_approval_policy_updated tenant_id=%s actor=%s mode=%s count=%s",
        tenant_id,
        actor,
        body.mode,
        len(patterns),
    )
    record_principal_audit_event(
        tenant,
        EVENT_TENANT_APPROVAL_POLICY_UPDATED,
        tenant_id=tenant_id,
        details={"mode": body.mode, "patterns": list(patterns)},
    )
    return _approval_policy_payload(tenant_id)


@router.delete("/{tenant_id}/approval-policy")
def delete_tenant_approval_policy_route(tenant_id: str, tenant: TenantDep) -> dict:
    """Drop the override so this tenant uses the global defaults again."""
    _require_tenant_scope(tenant_id, tenant)
    enforce(tenant, Permission.TENANT_POLICY_WRITE)
    actor = _audit_actor(tenant)
    previous = get_tenant_approval_policy(tenant_id)
    try:
        deleted = delete_tenant_approval_policy(tenant_id)
    except KeyError as exc:
        raise _missing_tenant(exc) from None
    logger.info(
        "tenant_approval_policy_deleted tenant_id=%s actor=%s deleted=%s",
        tenant_id,
        actor,
        deleted,
    )
    record_principal_audit_event(
        tenant,
        EVENT_TENANT_APPROVAL_POLICY_DELETED,
        tenant_id=tenant_id,
        details={
            "mode": None if previous is None else previous.get("mode"),
            "patterns": [] if previous is None else list(previous.get("patterns") or []),
        },
    )
    return _approval_policy_payload(tenant_id)


@router.get("/{tenant_id}/context-policy")
def get_tenant_context_policy_route(tenant_id: str, tenant: TenantDep) -> dict:
    """Return the tenant override and the effective compaction config."""
    _require_tenant_scope(tenant_id, tenant)
    enforce(tenant, Permission.TENANT_POLICY_READ)
    return _context_policy_payload(tenant_id)


@router.put("/{tenant_id}/context-policy")
def put_tenant_context_policy_route(
    tenant_id: str, body: TenantContextPolicyUpdate, tenant: TenantDep
) -> dict:
    """Save a tenant context-compaction override.

    ``null`` on a nullable field inherits the process-wide default.
    ``enabled=false`` disables compaction for this tenant even when the
    global budget is on.
    """
    _require_tenant_scope(tenant_id, tenant)
    enforce(tenant, Permission.TENANT_POLICY_WRITE)
    actor = _audit_actor(tenant)
    try:
        stored = set_tenant_context_policy(
            tenant_id,
            enabled=body.enabled,
            max_tokens=body.max_tokens,
            keep_recent_groups=body.keep_recent_groups,
            observation_max_chars=body.observation_max_chars,
            tokenizer=body.tokenizer,
            updated_by=actor,
        )
    except KeyError as exc:
        raise _missing_tenant(exc) from None
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from None
    logger.info(
        "tenant_context_policy_updated tenant_id=%s actor=%s enabled=%s max_tokens=%s tokenizer=%s",
        tenant_id,
        actor,
        stored.get("enabled"),
        stored.get("max_tokens"),
        stored.get("tokenizer"),
    )
    record_principal_audit_event(
        tenant,
        EVENT_TENANT_CONTEXT_POLICY_UPDATED,
        tenant_id=tenant_id,
        details={
            "enabled": stored.get("enabled"),
            "max_tokens": stored.get("max_tokens"),
            "keep_recent_groups": stored.get("keep_recent_groups"),
            "observation_max_chars": stored.get("observation_max_chars"),
            "tokenizer": stored.get("tokenizer"),
        },
    )
    return _context_policy_payload(tenant_id)


@router.delete("/{tenant_id}/context-policy")
def delete_tenant_context_policy_route(tenant_id: str, tenant: TenantDep) -> dict:
    """Drop the override so this tenant uses the global defaults again."""
    _require_tenant_scope(tenant_id, tenant)
    enforce(tenant, Permission.TENANT_POLICY_WRITE)
    actor = _audit_actor(tenant)
    previous = get_tenant_context_policy(tenant_id)
    try:
        deleted = delete_tenant_context_policy(tenant_id)
    except KeyError as exc:
        raise _missing_tenant(exc) from None
    logger.info(
        "tenant_context_policy_deleted tenant_id=%s actor=%s deleted=%s",
        tenant_id,
        actor,
        deleted,
    )
    record_principal_audit_event(
        tenant,
        EVENT_TENANT_CONTEXT_POLICY_DELETED,
        tenant_id=tenant_id,
        details={
            "enabled": None if previous is None else previous.get("enabled"),
            "max_tokens": None if previous is None else previous.get("max_tokens"),
            "keep_recent_groups": None if previous is None else previous.get("keep_recent_groups"),
            "observation_max_chars": None
            if previous is None
            else previous.get("observation_max_chars"),
            "tokenizer": None if previous is None else previous.get("tokenizer"),
        },
    )
    return _context_policy_payload(tenant_id)


@router.get("/{tenant_id}/mcp-servers")
def list_tenant_mcp_servers_route(tenant_id: str, tenant: TenantDep) -> dict:
    """Return this tenant's MCP servers. Secrets and env values are omitted."""
    _require_tenant_scope(tenant_id, tenant)
    enforce(tenant, Permission.TENANT_POLICY_READ)
    try:
        servers = list_tenant_mcp_servers(tenant_id)
    except KeyError as exc:
        raise _missing_tenant(exc) from None
    return {"tenant_id": tenant_id, "servers": servers}


@router.put("/{tenant_id}/mcp-servers/{server_name}")
def put_tenant_mcp_server_route(
    tenant_id: str, server_name: str, body: TenantMcpServerUpdate, tenant: TenantDep
) -> dict:
    """Create or replace one Streamable HTTP MCP server for this tenant."""
    _require_tenant_scope(tenant_id, tenant)
    enforce(tenant, Permission.TENANT_POLICY_WRITE)
    actor = _audit_actor(tenant)
    try:
        stored = upsert_tenant_mcp_server(
            tenant_id,
            server_name,
            url=body.url,
            enabled=body.enabled,
            tool_prefix=body.tool_prefix,
            require_approval=body.require_approval,
            approval_tools=body.approval_tools,
            timeout_s=body.timeout_s,
            auth_env_var=body.auth_env_var,
            headers=body.headers,
            updated_by=actor,
        )
    except KeyError as exc:
        raise _missing_tenant(exc) from None
    except TenantMcpError as exc:
        raise HTTPException(422, str(exc)) from None
    logger.info(
        "tenant_mcp_server_updated tenant_id=%s actor=%s name=%s enabled=%s",
        tenant_id,
        actor,
        stored.get("name"),
        stored.get("enabled"),
    )
    record_principal_audit_event(
        tenant,
        EVENT_TENANT_MCP_SERVER_UPDATED,
        tenant_id=tenant_id,
        details=audit_details_for_server(stored),
    )
    return stored


@router.delete("/{tenant_id}/mcp-servers/{server_name}")
def delete_tenant_mcp_server_route(
    tenant_id: str, server_name: str, tenant: TenantDep
) -> dict:
    """Remove one tenant MCP server. Missing rows return 404."""
    _require_tenant_scope(tenant_id, tenant)
    enforce(tenant, Permission.TENANT_POLICY_WRITE)
    actor = _audit_actor(tenant)
    previous = None
    try:
        previous = get_tenant_mcp_server(tenant_id, server_name)
        deleted = delete_tenant_mcp_server(tenant_id, server_name)
    except KeyError as exc:
        raise _missing_tenant(exc) from None
    except TenantMcpError as exc:
        raise HTTPException(422, str(exc)) from None
    if not deleted or previous is None:
        raise HTTPException(404, "mcp server not found")
    logger.info(
        "tenant_mcp_server_deleted tenant_id=%s actor=%s name=%s",
        tenant_id,
        actor,
        server_name,
    )
    record_principal_audit_event(
        tenant,
        EVENT_TENANT_MCP_SERVER_DELETED,
        tenant_id=tenant_id,
        details=audit_details_for_server(previous),
    )
    return {"tenant_id": tenant_id, "name": server_name, "deleted": True}


@router.get("/{tenant_id}/audit")
def get_tenant_audit_route(
    tenant_id: str,
    tenant: TenantDep,
    limit: int = 100,
    event_type: str | None = None,
) -> dict:
    """Return durable tenant audit events, newest first.

    Cross-tenant access matches ``GET /api/v1/tenants/{tenant_id}/approval-policy``:
    a missing tenant or a non-admin key naming another tenant returns 404.
    Requires ``task.read``.
    """
    _require_tenant_scope(tenant_id, tenant)
    enforce(tenant, Permission.TASK_READ)
    events = list_tenant_audit_events(
        tenant_id,
        event_type=event_type,
        limit=clamp_audit_limit(limit),
    )
    return {"tenant_id": tenant_id, "events": events}


@router.get("")
def list_tenants(admin: AdminDep) -> list:
    enforce(admin, Permission.TENANT_LIST)
    rows = get_db().fetchall(
        "SELECT id, name, goals, constraints, tone, key_status, created_at FROM tenants ORDER BY created_at DESC"
    )
    overrides = load_role_overrides()
    for row in rows:
        row["role"] = overrides.get(row["id"], Role.TENANT_OPERATOR.value)
    return rows
