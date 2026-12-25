"""Session-wide HITL tool approval grants.

A grant is keyed by ``(tenant_id, session_id, tool_name)`` and lives in
``session_tool_grants`` (migration ``0014``). It outlives one task: a later
task that shares the same tenant and non-empty ``session_id`` may skip the
HITL pause for that exact tool until the grant expires or is revoked.

Isolation is strict. A grant for ``(tenant_a, sess_1, tool_x)`` never matches
``tenant_b``, ``sess_2``, or a task whose ``session_id`` is empty. Pre-tool
``DENY`` guardrails are evaluated before this lookup and are never bypassed.
"""

from __future__ import annotations

import logging
import re
import sqlite3
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Union

from proagent_os.config import get_settings
from proagent_os.db import get_db, new_id, utcnow
from proagent_os.harness.hitl import REQUEST_RUN_APPROVAL_TOOL

logger = logging.getLogger("proagent.session_grants")

DEFAULT_SESSION_GRANT_TTL_S = 3600
MIN_SESSION_GRANT_TTL_S = 60
DEFAULT_SESSION_GRANT_MAX_TTL_S = 86_400
_TOOL_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,63}$")
_SESSION_ID_RE = re.compile(r"^[A-Za-z0-9_.:-]{1,128}$")
_MAX_SESSION_ID_LEN = 128

ConnLike = Union[sqlite3.Connection, Any]


def normalize_session_id(raw: Any) -> str:
    """Return a stripped session id, or ``''`` when missing / invalid."""
    if not isinstance(raw, str):
        return ""
    text = raw.strip()
    if not text or len(text) > _MAX_SESSION_ID_LEN:
        return ""
    if _SESSION_ID_RE.match(text) is None:
        return ""
    return text


def normalize_grant_tool_name(raw: Any) -> str:
    """Return a grantable tool name, or ``''``. ``request_run_approval`` is never granted."""
    if not isinstance(raw, str):
        return ""
    name = raw.strip()
    if _TOOL_NAME_RE.match(name) is None:
        return ""
    if name == REQUEST_RUN_APPROVAL_TOOL:
        return ""
    return name


def _parse_int(value: Any, default: int) -> int:
    if value is None or value == "":
        return default
    if isinstance(value, bool):
        return default
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return default
        try:
            value = int(text)
        except ValueError:
            try:
                value = int(float(text))
            except ValueError:
                return default
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def resolve_session_grant_max_ttl_s(settings: Any = None) -> int:
    """Upper bound for a session grant TTL. Invalid values fall back to 86400."""
    cfg = settings if settings is not None else get_settings()
    parsed = _parse_int(
        getattr(cfg, "hitl_session_grant_max_ttl_s", DEFAULT_SESSION_GRANT_MAX_TTL_S),
        DEFAULT_SESSION_GRANT_MAX_TTL_S,
    )
    if parsed < MIN_SESSION_GRANT_TTL_S:
        return MIN_SESSION_GRANT_TTL_S
    return parsed


def session_grants_enabled(settings: Any = None) -> bool:
    """False when ``PROAGENT_HITL_SESSION_GRANT_TTL_S`` is 0 (disabled)."""
    cfg = settings if settings is not None else get_settings()
    parsed = _parse_int(
        getattr(cfg, "hitl_session_grant_ttl_s", DEFAULT_SESSION_GRANT_TTL_S),
        DEFAULT_SESSION_GRANT_TTL_S,
    )
    return parsed > 0


def resolve_session_grant_ttl_s(
    override: Any = None,
    *,
    settings: Any = None,
) -> int:
    """Return a bounded TTL in seconds.

    ``PROAGENT_HITL_SESSION_GRANT_TTL_S=0`` disables session grants and this
    helper returns 0. Otherwise the default is 3600. An optional resume
    ``grant_ttl_s`` override is clamped to
    ``[60, PROAGENT_HITL_SESSION_GRANT_MAX_TTL_S]``.
    """
    cfg = settings if settings is not None else get_settings()
    max_ttl = resolve_session_grant_max_ttl_s(cfg)
    default_ttl = _parse_int(
        getattr(cfg, "hitl_session_grant_ttl_s", DEFAULT_SESSION_GRANT_TTL_S),
        DEFAULT_SESSION_GRANT_TTL_S,
    )
    if default_ttl <= 0:
        return 0
    if default_ttl < MIN_SESSION_GRANT_TTL_S:
        default_ttl = MIN_SESSION_GRANT_TTL_S
    if default_ttl > max_ttl:
        default_ttl = max_ttl
    if override is None or override == "":
        return default_ttl
    parsed = _parse_int(override, default_ttl)
    if parsed < MIN_SESSION_GRANT_TTL_S:
        return MIN_SESSION_GRANT_TTL_S
    if parsed > max_ttl:
        return max_ttl
    return parsed


def _now_iso(now: Optional[str] = None) -> str:
    if isinstance(now, str) and now.strip():
        return now.strip()
    return utcnow()


def _parse_iso(value: str) -> Optional[datetime]:
    text = (value or "").strip()
    if not text:
        return None
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _expires_at(now_iso: str, ttl_s: int) -> str:
    parsed = _parse_iso(now_iso) or datetime.now(timezone.utc)
    return (parsed + timedelta(seconds=int(ttl_s))).isoformat()


def _is_active_row(row: Dict[str, Any], now_iso: str) -> bool:
    if not row:
        return False
    revoked = row.get("revoked_at")
    if isinstance(revoked, str) and revoked.strip():
        return False
    expires = str(row.get("expires_at") or "")
    expires_dt = _parse_iso(expires)
    now_dt = _parse_iso(now_iso)
    if expires_dt is None or now_dt is None:
        return False
    return expires_dt > now_dt


def _row_dict(row: Any) -> Dict[str, Any]:
    if row is None:
        return {}
    if isinstance(row, dict):
        return dict(row)
    try:
        return dict(row)
    except Exception:
        return {}


def _execute(conn: ConnLike, sql: str, params: tuple = ()) -> sqlite3.Cursor:
    return conn.execute(sql, params)


def _fetchone(conn: ConnLike, sql: str, params: tuple = ()) -> Optional[Dict[str, Any]]:
    row = conn.execute(sql, params).fetchone()
    if row is None:
        return None
    return _row_dict(row)


def _fetchall(conn: ConnLike, sql: str, params: tuple = ()) -> List[Dict[str, Any]]:
    return [_row_dict(row) for row in conn.execute(sql, params).fetchall()]


def _with_conn(conn: Optional[ConnLike]):
    if conn is not None:
        return None
    return get_db().connect()


def public_session_grant(row: Dict[str, Any]) -> Dict[str, Any]:
    """Safe list payload: names and timestamps, never tool arguments."""
    return {
        "id": str(row.get("id") or ""),
        "tenant_id": str(row.get("tenant_id") or ""),
        "session_id": str(row.get("session_id") or ""),
        "tool_name": str(row.get("tool_name") or ""),
        "granted_by": str(row.get("granted_by") or ""),
        "source_task_id": str(row.get("source_task_id") or ""),
        "created_at": str(row.get("created_at") or ""),
        "expires_at": str(row.get("expires_at") or ""),
    }


def grant_session_tool(
    conn: Optional[ConnLike] = None,
    *,
    tenant_id: str,
    session_id: str,
    tool_name: str,
    granted_by: str,
    source_task_id: str,
    ttl_s: Any = None,
    now: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """Upsert an active grant with a bounded TTL.

    Returns the stored row, or ``None`` when session grants are disabled,
    the session id is empty, or the tool cannot be granted.
    """
    tenant = str(tenant_id or "").strip()
    session = normalize_session_id(session_id)
    tool = normalize_grant_tool_name(tool_name)
    if not tenant or not session or not tool:
        return None
    ttl = resolve_session_grant_ttl_s(ttl_s)
    if ttl <= 0:
        logger.info(
            "session_grant_skipped_disabled tenant_id=%s session_id=%s tool=%s",
            tenant,
            session,
            tool,
        )
        return None
    stamp = _now_iso(now)
    expires = _expires_at(stamp, ttl)
    grant_id = new_id("sg")
    owned = _with_conn(conn)
    target = owned.__enter__() if owned is not None else conn
    try:
        existing = _fetchone(
            target,
            "SELECT * FROM session_tool_grants "
            "WHERE tenant_id=? AND session_id=? AND tool_name=?",
            (tenant, session, tool),
        )
        if existing:
            _execute(
                target,
                """
                UPDATE session_tool_grants
                SET granted_by=?, source_task_id=?, created_at=?, expires_at=?,
                    revoked_at=NULL
                WHERE tenant_id=? AND session_id=? AND tool_name=?
                """,
                (
                    str(granted_by or ""),
                    str(source_task_id or ""),
                    stamp,
                    expires,
                    tenant,
                    session,
                    tool,
                ),
            )
            grant_id = str(existing.get("id") or grant_id)
        else:
            _execute(
                target,
                """
                INSERT INTO session_tool_grants (
                    id, tenant_id, session_id, tool_name, granted_by,
                    source_task_id, created_at, expires_at, revoked_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, NULL)
                """,
                (
                    grant_id,
                    tenant,
                    session,
                    tool,
                    str(granted_by or ""),
                    str(source_task_id or ""),
                    stamp,
                    expires,
                ),
            )
        stored = _fetchone(
            target,
            "SELECT * FROM session_tool_grants WHERE id=?",
            (grant_id,),
        )
    finally:
        if owned is not None:
            owned.__exit__(None, None, None)
    logger.info(
        "session_grant_upsert tenant_id=%s session_id=%s tool=%s expires_at=%s source_task_id=%s",
        tenant,
        session,
        tool,
        expires,
        source_task_id or "",
    )
    return stored


def list_active_session_grants(
    conn: Optional[ConnLike] = None,
    *,
    tenant_id: str,
    session_id: str,
    now: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Active (non-revoked, non-expired) grants for ``(tenant_id, session_id)``."""
    tenant = str(tenant_id or "").strip()
    session = normalize_session_id(session_id)
    if not tenant or not session:
        return []
    stamp = _now_iso(now)
    owned = _with_conn(conn)
    target = owned.__enter__() if owned is not None else conn
    try:
        rows = _fetchall(
            target,
            "SELECT * FROM session_tool_grants "
            "WHERE tenant_id=? AND session_id=? "
            "ORDER BY tool_name ASC, created_at ASC",
            (tenant, session),
        )
    finally:
        if owned is not None:
            owned.__exit__(None, None, None)
    return [row for row in rows if _is_active_row(row, stamp)]


def has_active_session_grant(
    conn: Optional[ConnLike] = None,
    *,
    tenant_id: str,
    session_id: str,
    tool_name: str,
    now: Optional[str] = None,
) -> bool:
    """True when this exact tenant/session/tool grant is active."""
    tenant = str(tenant_id or "").strip()
    session = normalize_session_id(session_id)
    tool = normalize_grant_tool_name(tool_name)
    if not tenant or not session or not tool:
        return False
    stamp = _now_iso(now)
    owned = _with_conn(conn)
    target = owned.__enter__() if owned is not None else conn
    try:
        row = _fetchone(
            target,
            "SELECT * FROM session_tool_grants "
            "WHERE tenant_id=? AND session_id=? AND tool_name=?",
            (tenant, session, tool),
        )
    finally:
        if owned is not None:
            owned.__exit__(None, None, None)
    return _is_active_row(row or {}, stamp)


def revoke_session_grant(
    conn: Optional[ConnLike] = None,
    *,
    tenant_id: str,
    session_id: str,
    tool_name: Optional[str] = None,
    now: Optional[str] = None,
) -> int:
    """Revoke one tool grant, or every grant for ``(tenant_id, session_id)``.

    Returns the number of rows newly revoked. Already-revoked or missing
    rows are left unchanged.
    """
    tenant = str(tenant_id or "").strip()
    session = normalize_session_id(session_id)
    if not tenant or not session:
        return 0
    stamp = _now_iso(now)
    tool = None
    if tool_name is not None and str(tool_name).strip():
        tool = normalize_grant_tool_name(tool_name)
        if not tool:
            return 0
    owned = _with_conn(conn)
    target = owned.__enter__() if owned is not None else conn
    try:
        if tool:
            cur = _execute(
                target,
                """
                UPDATE session_tool_grants
                SET revoked_at=?
                WHERE tenant_id=? AND session_id=? AND tool_name=?
                  AND (revoked_at IS NULL OR revoked_at='')
                """,
                (stamp, tenant, session, tool),
            )
        else:
            cur = _execute(
                target,
                """
                UPDATE session_tool_grants
                SET revoked_at=?
                WHERE tenant_id=? AND session_id=?
                  AND (revoked_at IS NULL OR revoked_at='')
                """,
                (stamp, tenant, session),
            )
        changed = int(cur.rowcount or 0)
    finally:
        if owned is not None:
            owned.__exit__(None, None, None)
    logger.info(
        "session_grant_revoke tenant_id=%s session_id=%s tool=%s revoked=%s",
        tenant,
        session,
        tool or "*",
        changed,
    )
    return changed


def active_session_grant_tool_names(
    conn: Optional[ConnLike] = None,
    *,
    tenant_id: str,
    session_id: str,
    now: Optional[str] = None,
) -> List[str]:
    """Sorted tool names with an active grant for this tenant and session."""
    names = [
        str(row.get("tool_name") or "")
        for row in list_active_session_grants(
            conn, tenant_id=tenant_id, session_id=session_id, now=now
        )
    ]
    return sorted({name for name in names if name})


def task_session_id(tenant_id: str, task_id: str) -> str:
    """Read ``tasks.session_id`` for this tenant. Empty when missing."""
    if not tenant_id or not task_id:
        return ""
    row = get_db().fetchone(
        "SELECT tenant_id, session_id FROM tasks WHERE id=?",
        (task_id,),
    )
    if not row or str(row.get("tenant_id") or "") != str(tenant_id):
        return ""
    return normalize_session_id(row.get("session_id"))
