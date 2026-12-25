"""Tenant-scoped DLP policy and dry-run scan routes.

Reads require ``dlp.read``. Mutations require ``dlp.write``. Every endpoint
also applies ``enforce_if_scoped`` so a named scoped key must carry the
matching permission. The admin key cannot address a tenant DLP policy.
"""

from __future__ import annotations

from fastapi import APIRouter, HTTPException

from proagent_os.auth import TenantDep, enforce, enforce_if_scoped
from proagent_os.harness.audit import record_principal_audit_event
from proagent_os.harness.dlp import (
    EVENT_DLP_POLICY_DELETED,
    EVENT_DLP_POLICY_UPDATED,
    DlpError,
    delete_policy,
    dry_run_scan,
    get_policy_payload,
    upsert_policy,
)
from proagent_os.models.schemas import DlpPolicyUpdate, DlpTestRequest
from proagent_os.rbac import Permission

router = APIRouter()


def _require_tenant(tenant: dict) -> str:
    if tenant.get("is_admin"):
        raise HTTPException(400, "Use a tenant API key")
    return str(tenant["id"])


def _require_reader(tenant: dict) -> str:
    tenant_id = _require_tenant(tenant)
    enforce(tenant, Permission.DLP_READ)
    enforce_if_scoped(tenant, Permission.DLP_READ)
    return tenant_id


def _require_writer(tenant: dict) -> str:
    tenant_id = _require_tenant(tenant)
    enforce(tenant, Permission.DLP_WRITE)
    enforce_if_scoped(tenant, Permission.DLP_WRITE)
    return tenant_id


def _raise_validation(exc: DlpError) -> None:
    raise HTTPException(422, str(exc)) from exc


@router.get("/policy")
def read_policy(tenant: TenantDep) -> dict:
    tenant_id = _require_reader(tenant)
    return get_policy_payload(tenant_id)


@router.put("/policy")
def write_policy(body: DlpPolicyUpdate, tenant: TenantDep) -> dict:
    tenant_id = _require_writer(tenant)
    custom_rules = None
    if body.custom_rules is not None:
        custom_rules = [rule.model_dump() for rule in body.custom_rules]
    try:
        upsert_policy(
            tenant_id,
            enabled=body.enabled,
            mode=body.mode,
            detectors=body.detectors,
            custom_rules=custom_rules,
            scopes=body.scopes,
        )
    except KeyError:
        raise HTTPException(404, "tenant not found") from None
    except DlpError as exc:
        _raise_validation(exc)
        raise
    payload = get_policy_payload(tenant_id)
    record_principal_audit_event(
        tenant,
        EVENT_DLP_POLICY_UPDATED,
        tenant_id=tenant_id,
        details={
            "enabled": payload.get("enabled"),
            "mode": payload.get("mode"),
            "detectors": payload.get("detectors"),
            "scopes": payload.get("scopes"),
            "custom_rule_count": len(payload.get("custom_rules") or []),
        },
    )
    return payload


@router.delete("/policy")
def reset_policy(tenant: TenantDep) -> dict:
    tenant_id = _require_writer(tenant)
    try:
        delete_policy(tenant_id)
    except KeyError:
        raise HTTPException(404, "tenant not found") from None
    record_principal_audit_event(
        tenant,
        EVENT_DLP_POLICY_DELETED,
        tenant_id=tenant_id,
        details={"enabled": False},
    )
    return get_policy_payload(tenant_id)


@router.post("/test")
def test_policy(body: DlpTestRequest, tenant: TenantDep) -> dict:
    tenant_id = _require_reader(tenant)
    custom_rules = None
    if body.custom_rules is not None:
        custom_rules = [rule.model_dump() for rule in body.custom_rules]
    try:
        return dry_run_scan(
            body.text,
            tenant_id=tenant_id,
            mode=body.mode,
            detectors=body.detectors,
            custom_rules=custom_rules,
        )
    except DlpError as exc:
        _raise_validation(exc)
        raise
