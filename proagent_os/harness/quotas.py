"""Opt-in per-tenant daily/monthly token, cost, and task quotas.

A tenant with no ``tenant_quotas`` row, or a row whose limit columns are
all ``NULL``, is unlimited. ``check_tenant_quota`` returns immediately in
that case and does not aggregate ``tenant_usage_ledger``.

Usage rows are per finished execution. The orchestrator binds a fresh
``RunBudget`` on ``run_task`` and on HITL resume, so each ledger insert
is the delta for that execution and prior tokens are not counted twice.
Daily/monthly task counts use ``COUNT(DISTINCT task_id)``.

Timestamps use the same UTC ISO-8601 form as :func:`proagent_os.db.utcnow`
so ``created_at >= <utc_day_start>`` string comparisons stay exact.
"""

from __future__ import annotations

import logging
import math
import sqlite3
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, Optional, Union

from proagent_os.db import get_db, utcnow

logger = logging.getLogger("proagent.quotas")

QUOTA_LIMIT_FIELDS = (
    "daily_max_tokens",
    "monthly_max_tokens",
    "daily_max_cost_usd",
    "monthly_max_cost_usd",
    "daily_max_tasks",
    "monthly_max_tasks",
)

NowValue = Union[datetime, str, None]


class TenantQuotaExceeded(Exception):
    """Raised when a tenant has reached a configured daily or monthly limit."""

    def __init__(
        self,
        *,
        window: str,
        metric: str,
        limit: Union[int, float],
        used: Union[int, float],
        retry_after_s: int,
    ) -> None:
        self.window = window
        self.metric = metric
        self.limit = limit
        self.used = used
        self.retry_after_s = max(1, int(retry_after_s))
        super().__init__(
            f"{window} {metric} quota exceeded (used={used}, limit={limit})"
        )

    def as_detail(self) -> Dict[str, Any]:
        return {
            "error": "tenant_quota_exceeded",
            "window": self.window,
            "metric": self.metric,
            "limit": self.limit,
            "used": self.used,
            "retry_after_s": self.retry_after_s,
            "message": (
                f"{self.window} {self.metric} quota exceeded "
                f"(used={self.used}, limit={self.limit})"
            ),
        }


def _parse_now(now: NowValue) -> datetime:
    if now is None:
        return datetime.now(timezone.utc)
    if isinstance(now, datetime):
        if now.tzinfo is None:
            return now.replace(tzinfo=timezone.utc)
        return now.astimezone(timezone.utc)
    text = str(now).strip()
    if not text:
        return datetime.now(timezone.utc)
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    parsed = datetime.fromisoformat(text)
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _iso_utc(value: datetime) -> str:
    """Match :func:`proagent_os.db.utcnow` so ledger comparisons stay exact."""
    return value.astimezone(timezone.utc).isoformat()


def _utc_day_start(now: datetime) -> datetime:
    return now.astimezone(timezone.utc).replace(
        hour=0, minute=0, second=0, microsecond=0
    )


def _utc_month_start(now: datetime) -> datetime:
    current = now.astimezone(timezone.utc)
    return current.replace(day=1, hour=0, minute=0, second=0, microsecond=0)


def _next_utc_day(now: datetime) -> datetime:
    return _utc_day_start(now) + timedelta(days=1)


def _next_utc_month(now: datetime) -> datetime:
    start = _utc_month_start(now)
    if start.month == 12:
        return start.replace(year=start.year + 1, month=1)
    return start.replace(month=start.month + 1)


def _retry_after_s(now: datetime, boundary: datetime) -> int:
    delta = (boundary - now.astimezone(timezone.utc)).total_seconds()
    return max(1, int(math.ceil(delta)))


def _nullable_int(value: Any) -> Optional[int]:
    if value is None or value == "":
        return None
    return int(value)


def _nullable_float(value: Any) -> Optional[float]:
    if value is None or value == "":
        return None
    return float(value)


def _public_quota(row: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "tenant_id": str(row.get("tenant_id") or ""),
        "daily_max_tokens": _nullable_int(row.get("daily_max_tokens")),
        "monthly_max_tokens": _nullable_int(row.get("monthly_max_tokens")),
        "daily_max_cost_usd": _nullable_float(row.get("daily_max_cost_usd")),
        "monthly_max_cost_usd": _nullable_float(row.get("monthly_max_cost_usd")),
        "daily_max_tasks": _nullable_int(row.get("daily_max_tasks")),
        "monthly_max_tasks": _nullable_int(row.get("monthly_max_tasks")),
        "updated_at": str(row.get("updated_at") or ""),
    }


def _quota_is_unlimited(quota: Optional[Dict[str, Any]]) -> bool:
    if quota is None:
        return True
    return all(quota.get(field) is None for field in QUOTA_LIMIT_FIELDS)


def _validate_int_limit(name: str, value: Any) -> Optional[int]:
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a positive integer or null")
    try:
        parsed = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a positive integer or null") from exc
    if parsed <= 0:
        raise ValueError(f"{name} must be > 0 when set")
    return parsed


def _validate_cost_limit(name: str, value: Any) -> Optional[float]:
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a positive finite number or null")
    try:
        parsed = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a positive finite number or null") from exc
    if not math.isfinite(parsed) or parsed <= 0:
        raise ValueError(f"{name} must be > 0 when set")
    return parsed


def _require_tenant(tenant_id: str) -> None:
    if not isinstance(tenant_id, str) or not tenant_id.strip():
        raise ValueError("tenant_id is required")
    found = get_db().fetchone("SELECT id FROM tenants WHERE id=?", (tenant_id,))
    if found is None:
        raise KeyError(tenant_id)


def get_tenant_quota(tenant_id: str) -> Optional[Dict[str, Any]]:
    """Return the stored quota row, or ``None`` when the tenant has none."""
    if not isinstance(tenant_id, str) or not tenant_id:
        return None
    row = get_db().fetchone(
        """
        SELECT tenant_id, daily_max_tokens, monthly_max_tokens,
               daily_max_cost_usd, monthly_max_cost_usd,
               daily_max_tasks, monthly_max_tasks, updated_at
        FROM tenant_quotas WHERE tenant_id=?
        """,
        (tenant_id,),
    )
    if row is None:
        return None
    return _public_quota(row)


def upsert_tenant_quota(
    tenant_id: str,
    *,
    daily_max_tokens: Optional[int] = None,
    monthly_max_tokens: Optional[int] = None,
    daily_max_cost_usd: Optional[float] = None,
    monthly_max_cost_usd: Optional[float] = None,
    daily_max_tasks: Optional[int] = None,
    monthly_max_tasks: Optional[int] = None,
) -> Dict[str, Any]:
    """Insert or replace one tenant quota.

    Every non-null limit must be ``> 0``. Negative, zero, and non-finite
    values raise ``ValueError``. ``None`` stores SQL NULL (unlimited).
    """
    _require_tenant(tenant_id)
    stored = {
        "daily_max_tokens": _validate_int_limit("daily_max_tokens", daily_max_tokens),
        "monthly_max_tokens": _validate_int_limit(
            "monthly_max_tokens", monthly_max_tokens
        ),
        "daily_max_cost_usd": _validate_cost_limit(
            "daily_max_cost_usd", daily_max_cost_usd
        ),
        "monthly_max_cost_usd": _validate_cost_limit(
            "monthly_max_cost_usd", monthly_max_cost_usd
        ),
        "daily_max_tasks": _validate_int_limit("daily_max_tasks", daily_max_tasks),
        "monthly_max_tasks": _validate_int_limit(
            "monthly_max_tasks", monthly_max_tasks
        ),
    }
    now = utcnow()
    try:
        with get_db().connect() as conn:
            conn.execute(
                """
                INSERT INTO tenant_quotas (
                    tenant_id, daily_max_tokens, monthly_max_tokens,
                    daily_max_cost_usd, monthly_max_cost_usd,
                    daily_max_tasks, monthly_max_tasks, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(tenant_id) DO UPDATE SET
                    daily_max_tokens=excluded.daily_max_tokens,
                    monthly_max_tokens=excluded.monthly_max_tokens,
                    daily_max_cost_usd=excluded.daily_max_cost_usd,
                    monthly_max_cost_usd=excluded.monthly_max_cost_usd,
                    daily_max_tasks=excluded.daily_max_tasks,
                    monthly_max_tasks=excluded.monthly_max_tasks,
                    updated_at=excluded.updated_at
                """,
                (
                    tenant_id,
                    stored["daily_max_tokens"],
                    stored["monthly_max_tokens"],
                    stored["daily_max_cost_usd"],
                    stored["monthly_max_cost_usd"],
                    stored["daily_max_tasks"],
                    stored["monthly_max_tasks"],
                    now,
                ),
            )
    except sqlite3.IntegrityError as exc:
        raise KeyError(tenant_id) from exc
    quota = get_tenant_quota(tenant_id)
    if quota is None:
        raise RuntimeError("tenant quota upsert did not persist")
    return quota


def delete_tenant_quota(tenant_id: str) -> bool:
    """Remove the tenant quota row. Returns True when a row was deleted."""
    if not isinstance(tenant_id, str) or not tenant_id:
        return False
    _require_tenant(tenant_id)
    with get_db().connect() as conn:
        cursor = conn.execute(
            "DELETE FROM tenant_quotas WHERE tenant_id=?",
            (tenant_id,),
        )
        return int(cursor.rowcount or 0) > 0


def record_task_usage(
    tenant_id: str,
    task_id: str,
    *,
    prompt_tokens: int = 0,
    completion_tokens: int = 0,
    total_tokens: int = 0,
    cost_usd: float = 0.0,
    status: str = "",
    cached_input_tokens: int = 0,
    cache_write_tokens: int = 0,
) -> Dict[str, Any]:
    """Insert one execution-delta usage row for a finished task run."""
    if not tenant_id:
        raise ValueError("tenant_id is required")
    if not task_id:
        raise ValueError("task_id is required")
    prompt = max(0, int(prompt_tokens or 0))
    completion = max(0, int(completion_tokens or 0))
    total = max(0, int(total_tokens or 0))
    cached = max(0, int(cached_input_tokens or 0))
    write = max(0, int(cache_write_tokens or 0))
    if total == 0:
        total = prompt + completion
    try:
        cost = max(0.0, float(cost_usd or 0.0))
    except (TypeError, ValueError):
        cost = 0.0
    if not math.isfinite(cost):
        cost = 0.0
    created_at = utcnow()
    with get_db().connect() as conn:
        cursor = conn.execute(
            """
            INSERT INTO tenant_usage_ledger (
                tenant_id, task_id, prompt_tokens, completion_tokens,
                total_tokens, cost_usd, status, created_at,
                cached_input_tokens, cache_write_tokens
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                tenant_id,
                task_id,
                prompt,
                completion,
                total,
                cost,
                str(status or ""),
                created_at,
                cached,
                write,
            ),
        )
        row_id = int(cursor.lastrowid or 0)
    return {
        "id": row_id,
        "tenant_id": tenant_id,
        "task_id": task_id,
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "total_tokens": total,
        "cached_input_tokens": cached,
        "cache_write_tokens": write,
        "cost_usd": cost,
        "status": str(status or ""),
        "created_at": created_at,
    }


def _empty_window() -> Dict[str, Any]:
    return {
        "tasks": 0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "total_tokens": 0,
        "cached_input_tokens": 0,
        "cache_write_tokens": 0,
        "cache_hit_rate": 0.0,
        "cost_usd": 0.0,
    }


def _aggregate_usage(tenant_id: str, since_iso: str) -> Dict[str, Any]:
    from proagent_os.metering import cache_hit_rate

    row = get_db().fetchone(
        """
        SELECT COUNT(DISTINCT task_id) AS tasks,
               COALESCE(SUM(prompt_tokens), 0) AS prompt_tokens,
               COALESCE(SUM(completion_tokens), 0) AS completion_tokens,
               COALESCE(SUM(total_tokens), 0) AS total_tokens,
               COALESCE(SUM(cached_input_tokens), 0) AS cached_input_tokens,
               COALESCE(SUM(cache_write_tokens), 0) AS cache_write_tokens,
               COALESCE(SUM(cost_usd), 0.0) AS cost_usd
        FROM tenant_usage_ledger
        WHERE tenant_id=? AND created_at >= ?
        """,
        (tenant_id, since_iso),
    )
    if row is None:
        return _empty_window()
    prompt = int(row.get("prompt_tokens") or 0)
    cached = int(row.get("cached_input_tokens") or 0)
    return {
        "tasks": int(row.get("tasks") or 0),
        "prompt_tokens": prompt,
        "completion_tokens": int(row.get("completion_tokens") or 0),
        "total_tokens": int(row.get("total_tokens") or 0),
        "cached_input_tokens": cached,
        "cache_write_tokens": int(row.get("cache_write_tokens") or 0),
        "cache_hit_rate": cache_hit_rate(cached, prompt),
        "cost_usd": float(row.get("cost_usd") or 0.0),
    }


def _remaining_int(limit: Optional[int], used: int) -> Optional[int]:
    if limit is None:
        return None
    return max(0, int(limit) - int(used))


def _remaining_float(limit: Optional[float], used: float) -> Optional[float]:
    if limit is None:
        return None
    return max(0.0, float(limit) - float(used))


def get_tenant_usage_summary(
    tenant_id: str, *, now: NowValue = None
) -> Dict[str, Any]:
    """Return UTC day/month usage, the active quota, and remaining headroom."""
    current = _parse_now(now)
    day_start = _utc_day_start(current)
    month_start = _utc_month_start(current)
    daily = _aggregate_usage(tenant_id, _iso_utc(day_start))
    monthly = _aggregate_usage(tenant_id, _iso_utc(month_start))
    quota = get_tenant_quota(tenant_id)
    remaining = {
        "daily_max_tokens": _remaining_int(
            None if quota is None else quota.get("daily_max_tokens"),
            daily["total_tokens"],
        ),
        "monthly_max_tokens": _remaining_int(
            None if quota is None else quota.get("monthly_max_tokens"),
            monthly["total_tokens"],
        ),
        "daily_max_cost_usd": _remaining_float(
            None if quota is None else quota.get("daily_max_cost_usd"),
            daily["cost_usd"],
        ),
        "monthly_max_cost_usd": _remaining_float(
            None if quota is None else quota.get("monthly_max_cost_usd"),
            monthly["cost_usd"],
        ),
        "daily_max_tasks": _remaining_int(
            None if quota is None else quota.get("daily_max_tasks"),
            daily["tasks"],
        ),
        "monthly_max_tasks": _remaining_int(
            None if quota is None else quota.get("monthly_max_tasks"),
            monthly["tasks"],
        ),
    }
    return {
        "tenant_id": tenant_id,
        "day_utc": day_start.strftime("%Y-%m-%d"),
        "month_utc": month_start.strftime("%Y-%m"),
        "daily": daily,
        "monthly": monthly,
        "quota": quota,
        "remaining": remaining,
    }


def check_tenant_quota(tenant_id: str, *, now: NowValue = None) -> None:
    """Raise :class:`TenantQuotaExceeded` when a configured limit is reached.

    Tenants without a quota row, or with every limit ``NULL``, return
    immediately and do not read the usage ledger.
    """
    quota = get_tenant_quota(tenant_id)
    if _quota_is_unlimited(quota):
        return
    assert quota is not None
    current = _parse_now(now)
    summary = get_tenant_usage_summary(tenant_id, now=current)
    daily = summary["daily"]
    monthly = summary["monthly"]
    checks = (
        ("daily", "tasks", quota.get("daily_max_tasks"), daily["tasks"], _next_utc_day(current)),
        (
            "monthly",
            "tasks",
            quota.get("monthly_max_tasks"),
            monthly["tasks"],
            _next_utc_month(current),
        ),
        (
            "daily",
            "tokens",
            quota.get("daily_max_tokens"),
            daily["total_tokens"],
            _next_utc_day(current),
        ),
        (
            "monthly",
            "tokens",
            quota.get("monthly_max_tokens"),
            monthly["total_tokens"],
            _next_utc_month(current),
        ),
        (
            "daily",
            "cost_usd",
            quota.get("daily_max_cost_usd"),
            daily["cost_usd"],
            _next_utc_day(current),
        ),
        (
            "monthly",
            "cost_usd",
            quota.get("monthly_max_cost_usd"),
            monthly["cost_usd"],
            _next_utc_month(current),
        ),
    )
    for window, metric, limit, used, boundary in checks:
        if limit is None:
            continue
        if used >= limit:
            raise TenantQuotaExceeded(
                window=window,
                metric=metric,
                limit=limit,
                used=used,
                retry_after_s=_retry_after_s(current, boundary),
            )


def quota_public_payload(tenant_id: str) -> Dict[str, Any]:
    """API payload for GET/PUT/DELETE quota routes."""
    quota = get_tenant_quota(tenant_id)
    if quota is None:
        return {
            "configured": False,
            "tenant_id": tenant_id,
            "daily_max_tokens": None,
            "monthly_max_tokens": None,
            "daily_max_cost_usd": None,
            "monthly_max_cost_usd": None,
            "daily_max_tasks": None,
            "monthly_max_tasks": None,
            "updated_at": None,
        }
    payload = dict(quota)
    payload["configured"] = True
    return payload


def record_run_usage_safe(
    tenant_id: str,
    task_id: str,
    *,
    status: str,
    prompt_tokens: int = 0,
    completion_tokens: int = 0,
    total_tokens: int = 0,
    cost_usd: float = 0.0,
    cached_input_tokens: int = 0,
    cache_write_tokens: int = 0,
) -> None:
    """Best-effort ledger write. Never raises into the task runner."""
    if not tenant_id or not task_id:
        return
    try:
        record_task_usage(
            tenant_id,
            task_id,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            cost_usd=cost_usd,
            status=status,
            cached_input_tokens=cached_input_tokens,
            cache_write_tokens=cache_write_tokens,
        )
    except Exception:
        logger.exception(
            "tenant usage metering failed tenant_id=%s task_id=%s status=%s",
            tenant_id,
            task_id,
            status,
        )
