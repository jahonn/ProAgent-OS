"""Per-tenant recurring cron / interval task schedules.

Reads require ``task.read``. Create/update/delete/pause/resume require
``task.write``. Manual trigger requires ``task.run``. The admin key cannot
address a tenant schedule store. Missing or cross-tenant ids return 404.
"""

from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, HTTPException, Query

from proagent_os.auth import TenantDep, enforce
from proagent_os.harness.audit import (
    EVENT_SCHEDULE_CREATED,
    EVENT_SCHEDULE_DELETED,
    EVENT_SCHEDULE_PAUSED,
    EVENT_SCHEDULE_RESUMED,
    EVENT_SCHEDULE_UPDATED,
    record_principal_audit_event,
)
from proagent_os.models.schemas import (
    TaskScheduleCreate,
    TaskScheduleTrigger,
    TaskScheduleUpdate,
)
from proagent_os.proactive.scheduler import (
    ScheduleNotFound,
    ScheduleValidationError,
    create_schedule,
    delete_schedule,
    get_schedule,
    list_schedules,
    pause_schedule,
    resume_schedule,
    trigger_schedule,
    update_schedule,
)
from proagent_os.rbac import Permission

router = APIRouter()


def _require_tenant(tenant: dict) -> str:
    if tenant.get("is_admin"):
        raise HTTPException(400, "Use a tenant API key")
    return str(tenant["id"])


def _require_reader(tenant: dict) -> str:
    tenant_id = _require_tenant(tenant)
    enforce(tenant, Permission.TASK_READ)
    return tenant_id


def _require_writer(tenant: dict) -> str:
    tenant_id = _require_tenant(tenant)
    enforce(tenant, Permission.TASK_WRITE)
    return tenant_id


def _require_runner(tenant: dict) -> str:
    tenant_id = _require_tenant(tenant)
    enforce(tenant, Permission.TASK_RUN)
    return tenant_id


def _raise_validation(exc: ScheduleValidationError) -> None:
    raise HTTPException(422, str(exc)) from exc


def _audit(tenant: dict, event_type: str, schedule_id: str, **details: object) -> None:
    payload = {"schedule_id": schedule_id, **details}
    try:
        record_principal_audit_event(tenant, event_type, details=payload)
    except Exception:
        pass


@router.post("")
def create_task_schedule(body: TaskScheduleCreate, tenant: TenantDep) -> dict:
    tenant_id = _require_writer(tenant)
    try:
        created = create_schedule(
            tenant_id,
            name=body.name,
            goal=body.goal,
            context=body.context,
            session_id=body.session_id,
            cron_expr=body.cron_expr,
            interval_seconds=body.interval_seconds,
            timezone_name=body.timezone,
            overlap_policy=body.overlap_policy,
            max_runs=body.max_runs,
            enabled=body.enabled,
        )
    except ScheduleValidationError as exc:
        _raise_validation(exc)
        raise
    _audit(tenant, EVENT_SCHEDULE_CREATED, created["id"], name=created["name"])
    return created


@router.get("")
def list_task_schedules(
    tenant: TenantDep,
    enabled: Optional[bool] = Query(default=None),
) -> dict:
    tenant_id = _require_reader(tenant)
    items = list_schedules(tenant_id, enabled=enabled)
    return {"items": items}


@router.get("/{schedule_id}")
def read_task_schedule(schedule_id: str, tenant: TenantDep) -> dict:
    tenant_id = _require_reader(tenant)
    try:
        return get_schedule(tenant_id, schedule_id)
    except ScheduleNotFound:
        raise HTTPException(404, "schedule not found") from None


@router.patch("/{schedule_id}")
def patch_task_schedule(schedule_id: str, body: TaskScheduleUpdate, tenant: TenantDep) -> dict:
    tenant_id = _require_writer(tenant)
    fields_set = set(body.model_fields_set)
    try:
        updated = update_schedule(
            tenant_id,
            schedule_id,
            name=body.name,
            goal=body.goal,
            context=body.context,
            session_id=body.session_id,
            cron_expr=body.cron_expr,
            interval_seconds=body.interval_seconds,
            timezone_name=body.timezone,
            overlap_policy=body.overlap_policy,
            max_runs=body.max_runs,
            enabled=body.enabled,
            fields_set=fields_set,
        )
    except ScheduleNotFound:
        raise HTTPException(404, "schedule not found") from None
    except ScheduleValidationError as exc:
        _raise_validation(exc)
        raise
    _audit(tenant, EVENT_SCHEDULE_UPDATED, schedule_id)
    return updated


@router.delete("/{schedule_id}")
def remove_task_schedule(schedule_id: str, tenant: TenantDep) -> dict:
    tenant_id = _require_writer(tenant)
    deleted = delete_schedule(tenant_id, schedule_id)
    if not deleted:
        raise HTTPException(404, "schedule not found")
    _audit(tenant, EVENT_SCHEDULE_DELETED, schedule_id)
    return {"id": schedule_id, "deleted": True}


@router.post("/{schedule_id}/pause")
def pause_task_schedule(schedule_id: str, tenant: TenantDep) -> dict:
    tenant_id = _require_writer(tenant)
    try:
        paused = pause_schedule(tenant_id, schedule_id)
    except ScheduleNotFound:
        raise HTTPException(404, "schedule not found") from None
    _audit(tenant, EVENT_SCHEDULE_PAUSED, schedule_id)
    return paused


@router.post("/{schedule_id}/resume")
def resume_task_schedule(schedule_id: str, tenant: TenantDep) -> dict:
    tenant_id = _require_writer(tenant)
    try:
        resumed = resume_schedule(tenant_id, schedule_id)
    except ScheduleNotFound:
        raise HTTPException(404, "schedule not found") from None
    except ScheduleValidationError as exc:
        _raise_validation(exc)
        raise
    _audit(tenant, EVENT_SCHEDULE_RESUMED, schedule_id)
    return resumed


@router.post("/{schedule_id}/trigger")
async def trigger_task_schedule(
    schedule_id: str,
    tenant: TenantDep,
    body: Optional[TaskScheduleTrigger] = None,
) -> dict:
    tenant_id = _require_runner(tenant)
    force = bool(body.force) if body is not None else False
    try:
        return await trigger_schedule(tenant_id, schedule_id, force=force, scheduled=False)
    except ScheduleNotFound:
        raise HTTPException(404, "schedule not found") from None
    except ScheduleValidationError as exc:
        _raise_validation(exc)
        raise
