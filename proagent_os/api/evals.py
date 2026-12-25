"""Tenant-scoped automated eval suites, runs, and prompt-regression gates.

Reads require ``eval.read``. Mutations require ``eval.write``. Every
endpoint also applies ``enforce_if_scoped`` so a named scoped key must carry
the matching permission. The admin key cannot address a tenant eval store.
Missing or cross-tenant ids return 404. Returned previews and case text pass
through outbound DLP scrubbing when the tenant policy is enabled.
"""

from __future__ import annotations

from typing import Any, Optional

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import JSONResponse

from proagent_os.auth import TenantDep, enforce, enforce_if_scoped
from proagent_os.harness.audit import (
    EVENT_QUOTA_EXCEEDED,
    record_principal_audit_event,
    resolve_audit_actor,
)
from proagent_os.harness.quotas import TenantQuotaExceeded
from proagent_os.harness.evals import (
    DEFAULT_LIST_LIMIT,
    EvalError,
    EvalNotFound,
    compare_runs,
    create_case,
    create_suite,
    delete_case,
    delete_suite,
    get_run,
    get_suite,
    import_cases_from_feedback,
    list_cases,
    list_runs,
    list_suites,
    run_suite,
    scrub_eval_payload,
)
from proagent_os.models.schemas import (
    EvalCaseCreate,
    EvalImportFromFeedback,
    EvalRunCreate,
    EvalSuiteCreate,
)
from proagent_os.rbac import Permission

router = APIRouter()


def _require_tenant(tenant: dict) -> str:
    if tenant.get("is_admin"):
        raise HTTPException(400, "Use a tenant API key")
    return str(tenant["id"])


def _require_reader(tenant: dict) -> str:
    tenant_id = _require_tenant(tenant)
    enforce(tenant, Permission.EVAL_READ)
    enforce_if_scoped(tenant, Permission.EVAL_READ)
    return tenant_id


def _require_writer(tenant: dict) -> str:
    tenant_id = _require_tenant(tenant)
    enforce(tenant, Permission.EVAL_WRITE)
    enforce_if_scoped(tenant, Permission.EVAL_WRITE)
    return tenant_id


def _actor_kwargs(tenant: dict) -> dict:
    return {
        "actor": resolve_audit_actor(tenant),
        "role": str(tenant.get("role") or ""),
        "auth_method": str(tenant.get("auth_method") or ""),
    }


def _raise_validation(exc: EvalError) -> None:
    raise HTTPException(422, str(exc)) from exc


def _raise_not_found(detail: str = "not found") -> None:
    raise HTTPException(404, detail)


def _scrub(tenant_id: str, payload: Any) -> Any:
    return scrub_eval_payload(tenant_id, payload)


@router.post("/suites", status_code=201)
def create_eval_suite(body: EvalSuiteCreate, tenant: TenantDep) -> dict:
    tenant_id = _require_writer(tenant)
    try:
        created = create_suite(
            tenant_id,
            body.name,
            description=body.description,
            prompt_key=body.prompt_key,
            graders=body.graders,
            thresholds=body.thresholds,
            **_actor_kwargs(tenant),
        )
    except EvalError as exc:
        _raise_validation(exc)
        raise
    return _scrub(tenant_id, created)


@router.get("/suites")
def list_eval_suites(
    tenant: TenantDep,
    limit: int = Query(default=DEFAULT_LIST_LIMIT, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
) -> dict:
    tenant_id = _require_reader(tenant)
    return {"items": _scrub(tenant_id, list_suites(tenant_id, limit=limit, offset=offset))}


@router.get("/suites/{suite_id}")
def read_eval_suite(suite_id: str, tenant: TenantDep) -> dict:
    tenant_id = _require_reader(tenant)
    try:
        return _scrub(tenant_id, get_suite(tenant_id, suite_id))
    except EvalNotFound:
        _raise_not_found("suite not found")
        raise


@router.delete("/suites/{suite_id}")
def remove_eval_suite(suite_id: str, tenant: TenantDep) -> dict:
    tenant_id = _require_writer(tenant)
    try:
        return delete_suite(tenant_id, suite_id, **_actor_kwargs(tenant))
    except EvalNotFound:
        _raise_not_found("suite not found")
        raise


@router.post("/suites/{suite_id}/cases", status_code=201)
def create_eval_case(suite_id: str, body: EvalCaseCreate, tenant: TenantDep) -> dict:
    tenant_id = _require_writer(tenant)
    try:
        created = create_case(
            tenant_id,
            suite_id,
            body.goal,
            expected_output=body.expected_output,
            expected_tools=body.expected_tools,
            assertions=body.assertions,
            metadata=body.metadata,
            source_task_id=body.source_task_id,
            **_actor_kwargs(tenant),
        )
    except EvalNotFound:
        _raise_not_found("suite not found")
        raise
    except EvalError as exc:
        _raise_validation(exc)
        raise
    return _scrub(tenant_id, created)


@router.get("/suites/{suite_id}/cases")
def list_eval_cases(
    suite_id: str,
    tenant: TenantDep,
    limit: int = Query(default=DEFAULT_LIST_LIMIT, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
) -> dict:
    tenant_id = _require_reader(tenant)
    try:
        items = list_cases(tenant_id, suite_id, limit=limit, offset=offset)
    except EvalNotFound:
        _raise_not_found("suite not found")
        raise
    return {"suite_id": suite_id, "items": _scrub(tenant_id, items)}


@router.delete("/suites/{suite_id}/cases/{case_id}")
def remove_eval_case(suite_id: str, case_id: str, tenant: TenantDep) -> dict:
    tenant_id = _require_writer(tenant)
    try:
        return delete_case(
            tenant_id, suite_id, case_id, **_actor_kwargs(tenant)
        )
    except EvalNotFound:
        _raise_not_found("case not found")
        raise


@router.post("/suites/{suite_id}/cases/import-from-feedback")
def import_eval_cases(
    suite_id: str,
    tenant: TenantDep,
    body: Optional[EvalImportFromFeedback] = None,
) -> dict:
    tenant_id = _require_writer(tenant)
    payload = body or EvalImportFromFeedback()
    try:
        imported = import_cases_from_feedback(
            tenant_id,
            suite_id,
            min_rating=payload.min_rating,
            max_rating=payload.max_rating,
            thumbs=payload.thumbs,
            label=payload.label,
            only_with_expected_output=bool(payload.only_with_expected_output),
            since=payload.since,
            limit=payload.limit,
            **_actor_kwargs(tenant),
        )
    except EvalNotFound:
        _raise_not_found("suite not found")
        raise
    except EvalError as exc:
        _raise_validation(exc)
        raise
    return _scrub(tenant_id, imported)


@router.post("/suites/{suite_id}/runs", status_code=201)
async def create_eval_run(
    suite_id: str,
    tenant: TenantDep,
    body: Optional[EvalRunCreate] = None,
) -> Any:
    tenant_id = _require_writer(tenant)
    payload = body or EvalRunCreate()
    try:
        run = await run_suite(
            tenant_id,
            suite_id,
            prompt_version=payload.prompt_version,
            baseline_run_id=payload.baseline_run_id,
            **_actor_kwargs(tenant),
        )
    except EvalNotFound:
        _raise_not_found("suite not found")
        raise
    except EvalError as exc:
        _raise_validation(exc)
        raise
    except TenantQuotaExceeded as exc:
        try:
            record_principal_audit_event(
                tenant,
                EVENT_QUOTA_EXCEEDED,
                tenant_id=tenant_id,
                details={
                    "window": exc.window,
                    "metric": exc.metric,
                    "limit": exc.limit,
                    "used": exc.used,
                },
            )
        except Exception:
            pass
        return JSONResponse(
            status_code=429,
            content=exc.as_detail(),
            headers={"Retry-After": str(exc.retry_after_s)},
        )
    return _scrub(tenant_id, run)


@router.get("/suites/{suite_id}/runs")
def list_eval_runs(
    suite_id: str,
    tenant: TenantDep,
    limit: int = Query(default=DEFAULT_LIST_LIMIT, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
) -> dict:
    tenant_id = _require_reader(tenant)
    try:
        items = list_runs(tenant_id, suite_id, limit=limit, offset=offset)
    except EvalNotFound:
        _raise_not_found("suite not found")
        raise
    return {"suite_id": suite_id, "items": _scrub(tenant_id, items)}


@router.get("/runs/{run_id}")
def read_eval_run(run_id: str, tenant: TenantDep) -> dict:
    tenant_id = _require_reader(tenant)
    try:
        return _scrub(tenant_id, get_run(tenant_id, run_id))
    except EvalNotFound:
        _raise_not_found("run not found")
        raise


@router.get("/runs/{run_id}/compare/{baseline_run_id}")
def compare_eval_runs(run_id: str, baseline_run_id: str, tenant: TenantDep) -> dict:
    tenant_id = _require_reader(tenant)
    try:
        return compare_runs(tenant_id, run_id, baseline_run_id)
    except EvalNotFound:
        _raise_not_found("run not found")
        raise
    except EvalError as exc:
        _raise_validation(exc)
        raise
