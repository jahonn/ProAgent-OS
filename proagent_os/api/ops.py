"""Opt-in admin SQLite backup, listing, and WAL checkpoint routes.

``PROAGENT_ADMIN_OPS_ENABLED`` defaults to false, so these paths return
HTTP 404. When enabled, the admin role (``ops.write``) is required.
Named scoped keys must also carry ``ops.write``.
"""

from __future__ import annotations

import asyncio
from typing import Annotated, Optional

from fastapi import APIRouter, Depends, Header, HTTPException
from pydantic import BaseModel, Field

from proagent_os.auth import enforce, enforce_if_scoped, require_tenant
from proagent_os.config import get_settings
from proagent_os.ops.sqlite_ops import (
    MemoryDatabaseError,
    OpsError,
    hot_backup,
    list_backups,
    wal_checkpoint,
)
from proagent_os.rbac import Permission

router = APIRouter()


class BackupRequest(BaseModel):
    filename: Optional[str] = Field(default=None, max_length=120)


class CheckpointRequest(BaseModel):
    mode: Optional[str] = Field(default="PASSIVE", max_length=16)


async def require_ops_principal(
    authorization: Annotated[Optional[str], Header()] = None,
    x_api_key: Annotated[Optional[str], Header()] = None,
) -> dict:
    """404 when the feature is off, then authenticate and authorize."""
    if not get_settings().admin_ops_enabled:
        raise HTTPException(status_code=404, detail="Not Found")
    tenant = await require_tenant(authorization, x_api_key)
    enforce(tenant, Permission.OPS_WRITE)
    enforce_if_scoped(tenant, Permission.OPS_WRITE)
    return tenant


OpsDep = Annotated[dict, Depends(require_ops_principal)]


@router.post("/db/backup")
async def create_backup(tenant: OpsDep, body: BackupRequest | None = None) -> dict:
    filename = body.filename if body is not None else None
    try:
        return await asyncio.to_thread(hot_backup, filename)
    except MemoryDatabaseError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from None
    except OpsError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from None


@router.post("/db/checkpoint")
async def checkpoint_db(tenant: OpsDep, body: CheckpointRequest | None = None) -> dict:
    mode = body.mode if body is not None and body.mode else "PASSIVE"
    try:
        return await asyncio.to_thread(wal_checkpoint, mode)
    except MemoryDatabaseError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from None
    except OpsError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from None


@router.get("/db/backups")
def get_backups(tenant: OpsDep) -> dict:
    return {"backups": list_backups()}
