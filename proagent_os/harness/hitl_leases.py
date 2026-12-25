"""Cross-process HITL run leases and monotonic fencing tokens.

SQLite is the shared store for the API and any extra workers. A lease row in
``hitl_run_leases`` (migration ``0010``) says which process is currently
continuing or deciding a task. ``BEGIN IMMEDIATE`` serializes acquire so two
workers cannot both take the same ``task_id``. ``fence_token`` increments on
every successful acquire or takeover. Renew and release match
``(task_id, owner_id, fence_token)`` so a stalled worker cannot extend or drop
a newer worker's lease, and cannot write the task row after it was fenced out.

TTL comes from ``PROAGENT_HITL_LEASE_TTL_S`` (default 60 seconds, minimum 1).
Invalid values fall back to the default. Callers may pass ``ttl_s`` for tests.
"""

from __future__ import annotations

import asyncio
import logging
import os
import socket
import sqlite3
from contextlib import asynccontextmanager, contextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, AsyncIterator, Dict, Iterator, Optional
from uuid import uuid4

from proagent_os.db import get_db

logger = logging.getLogger("proagent.hitl")

DEFAULT_HITL_LEASE_TTL_S = 60.0
MIN_HITL_LEASE_TTL_S = 1.0
LEASE_CONFLICT_MESSAGE = (
    "task resume/reject already in progress on another worker; retry after lease expires"
)


class HitlLeaseConflict(Exception):
    """Another live worker holds an unexpired lease for this task."""

    def __init__(
        self,
        task_id: str,
        *,
        owner_id: str,
        expires_at: str,
        fence_token: int,
    ) -> None:
        self.task_id = task_id
        self.owner_id = owner_id
        self.expires_at = expires_at
        self.fence_token = int(fence_token)
        super().__init__(LEASE_CONFLICT_MESSAGE)


class HitlLeaseLost(Exception):
    """This worker no longer holds the lease. Do not write task state."""

    def __init__(
        self,
        task_id: str,
        *,
        owner_id: str = "",
        fence_token: int = 0,
    ) -> None:
        self.task_id = task_id
        self.owner_id = owner_id
        self.fence_token = int(fence_token)
        super().__init__(
            f"HITL run lease lost for task {task_id}; another worker took over"
        )


@dataclass(frozen=True)
class HitlLease:
    task_id: str
    owner_id: str
    fence_token: int
    acquired_at: str
    expires_at: str
    ttl_s: float = DEFAULT_HITL_LEASE_TTL_S


def default_owner_id() -> str:
    """Process identifier: hostname:pid:uuid. Not a secret."""
    host = socket.gethostname() or "unknown"
    return f"{host}:{os.getpid()}:{uuid4().hex}"


def resolve_hitl_lease_ttl_s(ttl_s: Optional[float] = None) -> float:
    """Return a usable TTL. Explicit ``ttl_s`` wins; else env / settings.

    Invalid, empty, or non-numeric values fall back to 60 seconds. Values
    below 1 second are raised to the 1 second minimum.
    """
    if ttl_s is not None:
        return _clamp_ttl(ttl_s, fallback=DEFAULT_HITL_LEASE_TTL_S)
    raw: Any = None
    try:
        from proagent_os.config import get_settings

        raw = get_settings().hitl_lease_ttl_s
    except Exception:
        raw = os.environ.get("PROAGENT_HITL_LEASE_TTL_S")
    return _clamp_ttl(raw, fallback=DEFAULT_HITL_LEASE_TTL_S)


def _clamp_ttl(value: Any, *, fallback: float) -> float:
    if value is None or value == "":
        return fallback
    if isinstance(value, bool):
        return fallback
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return fallback
    if parsed != parsed:  # NaN
        return fallback
    if parsed < MIN_HITL_LEASE_TTL_S:
        return MIN_HITL_LEASE_TTL_S
    return parsed


def _as_utc(now: Optional[datetime] = None) -> datetime:
    if now is None:
        return datetime.now(timezone.utc)
    if now.tzinfo is None:
        return now.replace(tzinfo=timezone.utc)
    return now.astimezone(timezone.utc)


def _iso(moment: datetime) -> str:
    return _as_utc(moment).isoformat()


def _parse_iso(raw: str) -> Optional[datetime]:
    text = (raw or "").strip()
    if not text:
        return None
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        return None
    return _as_utc(parsed)


def _row_to_lease(row: Dict[str, Any], *, ttl_s: float) -> HitlLease:
    return HitlLease(
        task_id=str(row.get("task_id") or ""),
        owner_id=str(row.get("owner_id") or ""),
        fence_token=int(row.get("fence_token") or 0),
        acquired_at=str(row.get("acquired_at") or ""),
        expires_at=str(row.get("expires_at") or ""),
        ttl_s=ttl_s,
    )


def _public_lease(row: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "task_id": str(row.get("task_id") or ""),
        "owner_id": str(row.get("owner_id") or ""),
        "fence_token": int(row.get("fence_token") or 0),
        "acquired_at": str(row.get("acquired_at") or ""),
        "expires_at": str(row.get("expires_at") or ""),
    }


def acquire_hitl_lease(
    task_id: str,
    *,
    owner_id: str | None = None,
    ttl_s: float | None = None,
    now: datetime | None = None,
) -> HitlLease:
    """Take the lease for ``task_id``, or raise :class:`HitlLeaseConflict`.

    The write runs in ``BEGIN IMMEDIATE`` so two concurrent workers cannot
    both insert or both take over. A missing row is inserted with
    ``fence_token = 1``. An expired row is taken over with
    ``fence_token + 1``. An unexpired row raises.
    """
    if not task_id:
        raise ValueError("task_id is required to acquire a HITL lease")
    owner = (owner_id or "").strip() or default_owner_id()
    ttl = resolve_hitl_lease_ttl_s(ttl_s)
    moment = _as_utc(now)
    acquired_at = _iso(moment)
    expires_at = _iso(moment + timedelta(seconds=ttl))
    db = get_db()
    with db.connect() as conn:
        conn.execute("PRAGMA busy_timeout = 5000")
        conn.execute("BEGIN IMMEDIATE")
        row = conn.execute(
            "SELECT task_id, owner_id, fence_token, acquired_at, expires_at "
            "FROM hitl_run_leases WHERE task_id=?",
            (task_id,),
        ).fetchone()
        if row is None:
            try:
                conn.execute(
                    """
                    INSERT INTO hitl_run_leases (
                        task_id, owner_id, fence_token, acquired_at, expires_at
                    ) VALUES (?, ?, 1, ?, ?)
                    """,
                    (task_id, owner, acquired_at, expires_at),
                )
            except sqlite3.IntegrityError:
                raced = conn.execute(
                    "SELECT task_id, owner_id, fence_token, acquired_at, expires_at "
                    "FROM hitl_run_leases WHERE task_id=?",
                    (task_id,),
                ).fetchone()
                if raced is None:
                    raise
                raise HitlLeaseConflict(
                    task_id,
                    owner_id=str(raced["owner_id"] or ""),
                    expires_at=str(raced["expires_at"] or ""),
                    fence_token=int(raced["fence_token"] or 0),
                ) from None
            stored = conn.execute(
                "SELECT task_id, owner_id, fence_token, acquired_at, expires_at "
                "FROM hitl_run_leases WHERE task_id=?",
                (task_id,),
            ).fetchone()
            if stored is None:
                raise RuntimeError("HITL lease insert did not persist")
            lease = _row_to_lease(dict(stored), ttl_s=ttl)
            logger.info(
                "hitl_lease_acquired task_id=%s owner_id=%s fence_token=%s expires_at=%s",
                lease.task_id,
                lease.owner_id,
                lease.fence_token,
                lease.expires_at,
            )
            return lease

        current = dict(row)
        current_expires = _parse_iso(str(current.get("expires_at") or ""))
        expired = current_expires is None or current_expires <= moment
        if not expired:
            raise HitlLeaseConflict(
                task_id,
                owner_id=str(current.get("owner_id") or ""),
                expires_at=str(current.get("expires_at") or ""),
                fence_token=int(current.get("fence_token") or 0),
            )
        next_token = int(current.get("fence_token") or 0) + 1
        cur = conn.execute(
            """
            UPDATE hitl_run_leases
            SET owner_id=?, fence_token=?, acquired_at=?, expires_at=?
            WHERE task_id=? AND fence_token=?
            """,
            (
                owner,
                next_token,
                acquired_at,
                expires_at,
                task_id,
                int(current.get("fence_token") or 0),
            ),
        )
        if cur.rowcount != 1:
            raced = conn.execute(
                "SELECT owner_id, expires_at, fence_token FROM hitl_run_leases WHERE task_id=?",
                (task_id,),
            ).fetchone()
            raise HitlLeaseConflict(
                task_id,
                owner_id=str((raced["owner_id"] if raced else "") or ""),
                expires_at=str((raced["expires_at"] if raced else "") or ""),
                fence_token=int((raced["fence_token"] if raced else 0) or 0),
            )
        lease = HitlLease(
            task_id=task_id,
            owner_id=owner,
            fence_token=next_token,
            acquired_at=acquired_at,
            expires_at=expires_at,
            ttl_s=ttl,
        )
        logger.info(
            "hitl_lease_takeover task_id=%s owner_id=%s fence_token=%s expires_at=%s",
            lease.task_id,
            lease.owner_id,
            lease.fence_token,
            lease.expires_at,
        )
        return lease


def renew_hitl_lease(
    task_id: str,
    fence_token: int,
    *,
    owner_id: str,
    ttl_s: float | None = None,
    now: datetime | None = None,
) -> bool:
    """Extend ``expires_at`` only when owner and fence token still match."""
    if not task_id or not owner_id:
        return False
    ttl = resolve_hitl_lease_ttl_s(ttl_s)
    moment = _as_utc(now)
    expires_at = _iso(moment + timedelta(seconds=ttl))
    db = get_db()
    changed = db.update(
        "hitl_run_leases",
        {"expires_at": expires_at},
        "task_id=? AND owner_id=? AND fence_token=?",
        (task_id, owner_id, int(fence_token)),
    )
    return changed == 1


def release_hitl_lease(task_id: str, fence_token: int, *, owner_id: str) -> bool:
    """Delete the lease only when owner and fence token still match."""
    if not task_id or not owner_id:
        return False
    db = get_db()
    with db.connect() as conn:
        cur = conn.execute(
            "DELETE FROM hitl_run_leases WHERE task_id=? AND owner_id=? AND fence_token=?",
            (task_id, owner_id, int(fence_token)),
        )
        return cur.rowcount == 1


def get_hitl_lease(task_id: str) -> Optional[Dict[str, Any]]:
    """Return active lease metadata, or ``None`` when missing or expired.

    Fields are ``task_id``, ``owner_id``, ``fence_token``, ``acquired_at``,
    and ``expires_at``. No secrets are stored on the row.
    """
    if not task_id:
        return None
    row = get_db().fetchone(
        "SELECT task_id, owner_id, fence_token, acquired_at, expires_at "
        "FROM hitl_run_leases WHERE task_id=?",
        (task_id,),
    )
    if not row:
        return None
    expires = _parse_iso(str(row.get("expires_at") or ""))
    if expires is None or expires <= datetime.now(timezone.utc):
        return None
    return _public_lease(row)


def hitl_lease_is_active(task_id: str, *, now: datetime | None = None) -> bool:
    """True when a lease row exists and ``expires_at`` is still in the future."""
    if not task_id:
        return False
    row = get_db().fetchone(
        "SELECT expires_at FROM hitl_run_leases WHERE task_id=?",
        (task_id,),
    )
    if not row:
        return False
    expires = _parse_iso(str(row.get("expires_at") or ""))
    moment = _as_utc(now)
    return expires is not None and expires > moment


def is_lease_valid(
    task_id: str,
    fence_token: int,
    *,
    owner_id: str,
    now: datetime | None = None,
) -> bool:
    """True when this owner still holds an unexpired matching fence token."""
    if not task_id or not owner_id:
        return False
    row = get_db().fetchone(
        "SELECT owner_id, fence_token, expires_at FROM hitl_run_leases WHERE task_id=?",
        (task_id,),
    )
    if not row:
        return False
    if str(row.get("owner_id") or "") != owner_id:
        return False
    if int(row.get("fence_token") or 0) != int(fence_token):
        return False
    expires = _parse_iso(str(row.get("expires_at") or ""))
    moment = _as_utc(now)
    return expires is not None and expires > moment


def require_hitl_lease(lease: HitlLease, *, now: datetime | None = None) -> None:
    """Raise :class:`HitlLeaseLost` unless ``lease`` is still the active holder.

    Renews first so a live worker that is about to write stays inside the TTL.
    A failed renew means another worker took over after expiry.
    """
    renewed = renew_hitl_lease(
        lease.task_id,
        lease.fence_token,
        owner_id=lease.owner_id,
        ttl_s=lease.ttl_s,
        now=now,
    )
    if not renewed or not is_lease_valid(
        lease.task_id,
        lease.fence_token,
        owner_id=lease.owner_id,
        now=now,
    ):
        raise HitlLeaseLost(
            lease.task_id,
            owner_id=lease.owner_id,
            fence_token=lease.fence_token,
        )


def _heartbeat_interval_s(ttl_s: float) -> float:
    return max(min(ttl_s / 3.0, 10.0), 0.2)


@contextmanager
def hold_hitl_lease(
    task_id: str,
    *,
    owner_id: str | None = None,
    ttl_s: float | None = None,
    now: datetime | None = None,
) -> Iterator[HitlLease]:
    """Acquire, yield, and always release the matching lease."""
    lease = acquire_hitl_lease(task_id, owner_id=owner_id, ttl_s=ttl_s, now=now)
    try:
        yield lease
    finally:
        release_hitl_lease(lease.task_id, lease.fence_token, owner_id=lease.owner_id)


@asynccontextmanager
async def hold_hitl_lease_async(
    task_id: str,
    *,
    owner_id: str | None = None,
    ttl_s: float | None = None,
    now: datetime | None = None,
    heartbeat: bool = True,
) -> AsyncIterator[HitlLease]:
    """Acquire, heartbeat while the continue runs, then release.

    The heartbeat is cancelled in ``finally`` before release so a finished
    request does not keep extending a lease it is about to drop.
    """
    lease = acquire_hitl_lease(task_id, owner_id=owner_id, ttl_s=ttl_s, now=now)
    stop = asyncio.Event()
    beat_task: Optional[asyncio.Task[None]] = None

    async def _beat() -> None:
        interval = _heartbeat_interval_s(lease.ttl_s)
        while not stop.is_set():
            try:
                await asyncio.wait_for(stop.wait(), timeout=interval)
                return
            except asyncio.TimeoutError:
                ok = renew_hitl_lease(
                    lease.task_id,
                    lease.fence_token,
                    owner_id=lease.owner_id,
                    ttl_s=lease.ttl_s,
                )
                if not ok:
                    logger.warning(
                        "hitl_lease_heartbeat_lost task_id=%s owner_id=%s fence_token=%s",
                        lease.task_id,
                        lease.owner_id,
                        lease.fence_token,
                    )
                    return

    try:
        if heartbeat:
            beat_task = asyncio.create_task(_beat())
        yield lease
    finally:
        stop.set()
        if beat_task is not None:
            beat_task.cancel()
            try:
                await beat_task
            except asyncio.CancelledError:
                pass
        release_hitl_lease(lease.task_id, lease.fence_token, owner_id=lease.owner_id)
