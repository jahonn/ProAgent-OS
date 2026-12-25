"""Tenant-scoped task feedback, quality summary, and eval dataset export.

Reads require ``feedback.read``. Mutations require ``feedback.write``. Every
endpoint also applies ``enforce_if_scoped`` so a named scoped key must carry
the matching permission. The admin key cannot address a tenant feedback store.
Missing or cross-tenant tasks and feedback ids return 404.
"""

from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import StreamingResponse

from proagent_os.auth import TenantDep, enforce, enforce_if_scoped
from proagent_os.harness.audit import resolve_audit_actor
from proagent_os.harness.feedback import (
    DEFAULT_EXPORT_LIMIT,
    DEFAULT_LIST_LIMIT,
    FeedbackError,
    FeedbackNotFound,
    delete_feedback,
    export_feedback_dataset,
    iter_jsonl,
    list_task_feedback,
    list_tenant_feedback,
    record_feedback,
    summarize_feedback,
)
from proagent_os.models.schemas import TaskFeedbackCreate
from proagent_os.rbac import Permission

router = APIRouter()
task_router = APIRouter()


def _require_tenant(tenant: dict) -> str:
    if tenant.get("is_admin"):
        raise HTTPException(400, "Use a tenant API key")
    return str(tenant["id"])


def _require_reader(tenant: dict) -> str:
    tenant_id = _require_tenant(tenant)
    enforce(tenant, Permission.FEEDBACK_READ)
    enforce_if_scoped(tenant, Permission.FEEDBACK_READ)
    return tenant_id


def _require_writer(tenant: dict) -> str:
    tenant_id = _require_tenant(tenant)
    enforce(tenant, Permission.FEEDBACK_WRITE)
    enforce_if_scoped(tenant, Permission.FEEDBACK_WRITE)
    return tenant_id


def _actor_kwargs(tenant: dict) -> dict:
    return {
        "actor": resolve_audit_actor(tenant),
        "role": str(tenant.get("role") or ""),
        "auth_method": str(tenant.get("auth_method") or ""),
    }


def _raise_validation(exc: FeedbackError) -> None:
    raise HTTPException(422, str(exc)) from exc


def _raise_not_found(detail: str = "not found") -> None:
    raise HTTPException(404, detail)


@task_router.post("/{task_id}/feedback", status_code=201)
def create_task_feedback(
    task_id: str, body: TaskFeedbackCreate, tenant: TenantDep
) -> dict:
    tenant_id = _require_writer(tenant)
    try:
        return record_feedback(
            tenant_id,
            task_id,
            rating=body.rating,
            thumbs=body.thumbs,
            label=body.label,
            comment=body.comment,
            expected_output=body.expected_output,
            source=body.source,
            metadata=body.metadata,
            **_actor_kwargs(tenant),
        )
    except FeedbackNotFound:
        _raise_not_found("task not found")
        raise
    except FeedbackError as exc:
        _raise_validation(exc)
        raise


@task_router.get("/{task_id}/feedback")
def read_task_feedback(
    task_id: str,
    tenant: TenantDep,
    limit: int = Query(default=DEFAULT_LIST_LIMIT, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
) -> dict:
    tenant_id = _require_reader(tenant)
    try:
        items = list_task_feedback(tenant_id, task_id, limit=limit, offset=offset)
    except FeedbackNotFound:
        _raise_not_found("task not found")
        raise
    return {"task_id": task_id, "items": items}


@router.get("/summary")
def read_feedback_summary(
    tenant: TenantDep,
    since: Optional[str] = Query(default=None),
    until: Optional[str] = Query(default=None),
    source: Optional[str] = Query(default=None),
    label: Optional[str] = Query(default=None),
) -> dict:
    tenant_id = _require_reader(tenant)
    try:
        return summarize_feedback(
            tenant_id, since=since, until=until, source=source, label=label
        )
    except FeedbackError as exc:
        _raise_validation(exc)
        raise


@router.get("/export")
def export_feedback(
    tenant: TenantDep,
    format: str = Query(default="eval_jsonl"),
    min_rating: Optional[int] = Query(default=None, ge=1, le=5),
    max_rating: Optional[int] = Query(default=None, ge=1, le=5),
    thumbs: Optional[int] = Query(default=None),
    label: Optional[str] = Query(default=None),
    only_with_expected_output: bool = Query(default=False),
    since: Optional[str] = Query(default=None),
    limit: int = Query(default=DEFAULT_EXPORT_LIMIT, ge=1, le=5000),
    apply_dlp: bool = Query(default=True),
) -> StreamingResponse:
    tenant_id = _require_reader(tenant)
    try:
        records = export_feedback_dataset(
            tenant_id,
            format=format,
            min_rating=min_rating,
            max_rating=max_rating,
            thumbs=thumbs,
            label=label,
            only_with_expected_output=only_with_expected_output,
            since=since,
            limit=limit,
            apply_dlp=apply_dlp,
        )
    except FeedbackError as exc:
        _raise_validation(exc)
        raise
    return StreamingResponse(
        iter_jsonl(records),
        media_type="application/x-ndjson",
    )


@router.get("")
def list_feedback(
    tenant: TenantDep,
    label: Optional[str] = Query(default=None),
    source: Optional[str] = Query(default=None),
    min_rating: Optional[int] = Query(default=None, ge=1, le=5),
    max_rating: Optional[int] = Query(default=None, ge=1, le=5),
    thumbs: Optional[int] = Query(default=None),
    since: Optional[str] = Query(default=None),
    limit: int = Query(default=DEFAULT_LIST_LIMIT, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
) -> dict:
    tenant_id = _require_reader(tenant)
    try:
        items = list_tenant_feedback(
            tenant_id,
            label=label,
            source=source,
            min_rating=min_rating,
            max_rating=max_rating,
            thumbs=thumbs,
            since=since,
            limit=limit,
            offset=offset,
        )
    except FeedbackError as exc:
        _raise_validation(exc)
        raise
    return {"items": items}


@router.delete("/{feedback_id}")
def remove_feedback(feedback_id: str, tenant: TenantDep) -> dict:
    tenant_id = _require_writer(tenant)
    try:
        deleted = delete_feedback(tenant_id, feedback_id, **_actor_kwargs(tenant))
    except FeedbackNotFound:
        _raise_not_found("feedback not found")
        raise
    return {"deleted": True, "id": deleted["id"]}
