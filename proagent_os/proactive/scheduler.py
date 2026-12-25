from __future__ import annotations

import asyncio
import logging
import re
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, Iterable, List, Optional, Set, Union
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from apscheduler.schedulers.asyncio import AsyncIOScheduler

from proagent_os.db import dumps, get_db, loads, new_id, utcnow
from proagent_os.harness.audit import (
    EVENT_SCHEDULE_SKIPPED_OVERLAP,
    EVENT_SCHEDULE_TRIGGERED,
    record_audit_event,
)
from proagent_os.harness.cancellation import TERMINAL_STATUSES
from proagent_os.harness.quotas import TenantQuotaExceeded, check_tenant_quota
from proagent_os.proactive.monitors import MonitorService

logger = logging.getLogger("proagent.scheduler")

MIN_INTERVAL_SECONDS = 60
OVERLAP_SKIP = "skip"
OVERLAP_ALLOW = "allow"
STATUS_SKIPPED_OVERLAP = "skipped_overlap"
STATUS_CLAIMED = "claimed"
STATUS_RUNNING = "running"
STATUS_QUOTA_EXCEEDED = "quota_exceeded"
STATUS_LAUNCH_FAILED = "launch_failed"

# Non-terminal task statuses used by the orchestrator, background runner,
# and HITL pause path. Overlap skip treats any of these as still active.
ACTIVE_TASK_STATUSES = frozenset(
    {
        "pending",
        "running",
        "queued",
        "in_progress",
        "waiting_approval",
        "awaiting_human",
    }
)

_CRON_FIELD_RE = re.compile(r"^(\*|\d+)(?:-(\d+))?(?:/(\d+))?$")
_MAX_CRON_SEARCH_STEPS = 366 * 8 * 24 * 60
_CRON_HORIZON = timedelta(days=366 * 8)

NowValue = Union[datetime, str, None]


class ScheduleValidationError(ValueError):
    """Invalid schedule, cron expression, timezone, or overlap policy."""


class ScheduleNotFound(KeyError):
    """Schedule id is missing or belongs to another tenant."""


@dataclass(frozen=True)
class CronFields:
    minutes: frozenset[int]
    hours: frozenset[int]
    days_of_month: frozenset[int]
    months: frozenset[int]
    days_of_week: frozenset[int]
    dom_star: bool
    dow_star: bool


class ProactiveScheduler:
    def __init__(self, poll_seconds: int = 30) -> None:
        self.poll_seconds = poll_seconds
        self.scheduler = AsyncIOScheduler()
        self.monitors = MonitorService()
        self._started = False

    def start(self) -> None:
        if self._started:
            return
        self.scheduler.add_job(self._tick, "interval", seconds=self.poll_seconds, id="monitor_tick", replace_existing=True)
        self.scheduler.start()
        self._started = True
        logger.info("Proactive scheduler started (poll=%ss)", self.poll_seconds)

    def shutdown(self) -> None:
        if self._started:
            self.scheduler.shutdown(wait=False)
            self._started = False

    async def _tick(self) -> None:
        due = self.monitors.due_monitors()
        for mon in due:
            try:
                # Respect per-monitor interval via last_run_at check
                last = mon.get("last_run_at")
                interval = int(mon.get("interval_seconds") or 60)
                if last:
                    try:
                        last_dt = datetime.fromisoformat(last)
                        if last_dt.tzinfo is None:
                            last_dt = last_dt.replace(tzinfo=timezone.utc)
                        age = (datetime.now(timezone.utc) - last_dt).total_seconds()
                        if age < interval:
                            continue
                    except Exception:  # noqa: BLE001
                        pass
                await self.monitors.run_once(mon["tenant_id"], mon["id"])
                logger.info("Ran monitor %s for tenant %s", mon["id"], mon["tenant_id"])
            except Exception:  # noqa: BLE001
                logger.exception("Monitor run failed: %s", mon.get("id"))


async def run_worker_forever(poll_seconds: int = 30) -> None:
    logging.basicConfig(level=logging.INFO)
    sched = ProactiveScheduler(poll_seconds=poll_seconds)
    sched.start()
    try:
        while True:
            await asyncio.sleep(3600)
    finally:
        sched.shutdown()


def _as_utc(value: NowValue) -> datetime:
    if value is None:
        return datetime.now(timezone.utc)
    if isinstance(value, datetime):
        if value.tzinfo is None:
            return value.replace(tzinfo=timezone.utc)
        return value.astimezone(timezone.utc)
    text = str(value).strip()
    if not text:
        return datetime.now(timezone.utc)
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    parsed = datetime.fromisoformat(text)
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _iso_utc(value: datetime) -> str:
    return value.astimezone(timezone.utc).isoformat()


def validate_timezone(tz_name: str) -> str:
    name = str(tz_name or "").strip() or "UTC"
    try:
        ZoneInfo(name)
    except (ZoneInfoNotFoundError, ValueError, KeyError) as exc:
        raise ScheduleValidationError(f"invalid timezone: {tz_name}") from exc
    return name


def _parse_int(token: str, *, field: str) -> int:
    try:
        return int(token)
    except ValueError as exc:
        raise ScheduleValidationError(f"invalid cron {field}: {token}") from exc


def _expand_cron_part(
    part: str,
    *,
    field: str,
    minimum: int,
    maximum: int,
    sunday_alias: bool = False,
) -> Set[int]:
    text = part.strip()
    if not text:
        raise ScheduleValidationError(f"invalid cron {field}: empty field")
    match = _CRON_FIELD_RE.match(text)
    if match is None:
        raise ScheduleValidationError(f"invalid cron {field}: {part}")
    start_raw, end_raw, step_raw = match.group(1), match.group(2), match.group(3)
    step = 1
    if step_raw is not None:
        step = _parse_int(step_raw, field=field)
        if step <= 0:
            raise ScheduleValidationError(f"invalid cron {field} step: {step}")
    if start_raw == "*":
        if end_raw is not None:
            raise ScheduleValidationError(f"invalid cron {field}: {part}")
        start, end = minimum, maximum
    else:
        start = _parse_int(start_raw, field=field)
        end = _parse_int(end_raw, field=field) if end_raw is not None else start
        if end_raw is None and step_raw is not None:
            # ``n/step`` is not in the supported grammar; require */n or a-b/n.
            raise ScheduleValidationError(f"invalid cron {field}: {part}")
        if sunday_alias:
            if start == 7:
                start = 0
            if end == 7:
                end = 0 if start == 0 else 7
    lo, hi = (start, end) if start <= end else (end, start)
    if sunday_alias and start_raw != "*" and end_raw is not None:
        raw_start = _parse_int(start_raw, field=field)
        raw_end = _parse_int(end_raw, field=field)
        if raw_start == 7 or raw_end == 7 or start == 0 and end == 0:
            values = set()
            range_lo, range_hi = (raw_start, raw_end) if raw_start <= raw_end else (raw_end, raw_start)
            for value in range(range_lo, range_hi + 1, step):
                if value == 7:
                    values.add(0)
                elif 0 <= value <= 6:
                    values.add(value)
                else:
                    raise ScheduleValidationError(f"cron {field} out of range: {value}")
            return values
    if lo < minimum or (hi > maximum and not (sunday_alias and hi == 7)):
        raise ScheduleValidationError(f"cron {field} out of range: {part}")
    values = set(range(lo, hi + 1, step))
    if sunday_alias and 7 in values:
        values.discard(7)
        values.add(0)
    return values


def _parse_cron_field(
    raw: str,
    *,
    field: str,
    minimum: int,
    maximum: int,
    sunday_alias: bool = False,
) -> tuple[frozenset[int], bool]:
    text = str(raw or "").strip()
    if not text:
        raise ScheduleValidationError(f"invalid cron {field}: empty")
    star = text == "*"
    values: Set[int] = set()
    for part in text.split(","):
        values.update(
            _expand_cron_part(
                part,
                field=field,
                minimum=minimum,
                maximum=maximum,
                sunday_alias=sunday_alias,
            )
        )
    if not values:
        raise ScheduleValidationError(f"invalid cron {field}: {raw}")
    return frozenset(values), star


def parse_cron_expr(expr: str) -> CronFields:
    text = str(expr or "").strip()
    parts = text.split()
    if len(parts) != 5:
        raise ScheduleValidationError("cron_expr must have 5 fields: minute hour day_of_month month day_of_week")
    minutes, _ = _parse_cron_field(parts[0], field="minute", minimum=0, maximum=59)
    hours, _ = _parse_cron_field(parts[1], field="hour", minimum=0, maximum=23)
    days_of_month, dom_star = _parse_cron_field(parts[2], field="day_of_month", minimum=1, maximum=31)
    months, _ = _parse_cron_field(parts[3], field="month", minimum=1, maximum=12)
    days_of_week, dow_star = _parse_cron_field(
        parts[4], field="day_of_week", minimum=0, maximum=7, sunday_alias=True
    )
    # ``7`` is Sunday; store as 0.
    days_of_week = frozenset(0 if day == 7 else day for day in days_of_week)
    return CronFields(
        minutes=minutes,
        hours=hours,
        days_of_month=days_of_month,
        months=months,
        days_of_week=days_of_week,
        dom_star=dom_star,
        dow_star=dow_star,
    )


def validate_cron_expr(expr: str) -> str:
    parse_cron_expr(expr)
    return str(expr).strip()


def _cron_day_matches(fields: CronFields, local: datetime) -> bool:
    cron_dow = (local.weekday() + 1) % 7  # Monday=0 -> cron Monday=1; Sunday=0
    dom_ok = local.day in fields.days_of_month
    dow_ok = cron_dow in fields.days_of_week
    if fields.dom_star and fields.dow_star:
        return True
    if fields.dom_star:
        return dow_ok
    if fields.dow_star:
        return dom_ok
    # Vixie cron: restricted DOM and DOW match if either matches.
    return dom_ok or dow_ok


def _localize(naive: datetime, tz: ZoneInfo) -> Optional[datetime]:
    aware = naive.replace(tzinfo=tz)
    roundtrip = aware.astimezone(timezone.utc).astimezone(tz).replace(tzinfo=None)
    if roundtrip != naive:
        return None
    return aware


def _cron_horizon_exceeded(candidate: datetime, start_local: datetime) -> bool:
    return candidate > start_local + _CRON_HORIZON or candidate.year > start_local.year + 8


def _advance_cron_candidate(candidate: datetime, start_local: datetime) -> datetime:
    if _cron_horizon_exceeded(candidate, start_local):
        raise ScheduleValidationError("cron_expr has no matching run in the next 8 years")
    return candidate


def _make_cron_candidate(
    start_local: datetime,
    year: int,
    month: int,
    day: int,
    hour: int = 0,
    minute: int = 0,
) -> datetime:
    if year > start_local.year + 8:
        raise ScheduleValidationError("cron_expr has no matching run in the next 8 years")
    try:
        candidate = datetime(year, month, day, hour, minute)
    except ValueError as exc:
        raise ScheduleValidationError("cron_expr has no matching run in the next 8 years") from exc
    return _advance_cron_candidate(candidate, start_local)


def _next_cron_run(fields: CronFields, tz: ZoneInfo, after_utc: datetime) -> datetime:
    local_after = after_utc.astimezone(tz)
    start_local = local_after.replace(second=0, microsecond=0, tzinfo=None)
    candidate = start_local + timedelta(minutes=1)
    for _ in range(_MAX_CRON_SEARCH_STEPS):
        _advance_cron_candidate(candidate, start_local)
        if candidate.month not in fields.months:
            later = [m for m in sorted(fields.months) if m > candidate.month]
            if later:
                month = later[0]
                year = candidate.year
            else:
                month = min(fields.months)
                year = candidate.year + 1
            candidate = _make_cron_candidate(start_local, year, month, 1)
            continue
        probe = candidate.replace(tzinfo=tz)
        if not _cron_day_matches(fields, probe):
            nxt = datetime(candidate.year, candidate.month, candidate.day, 0, 0) + timedelta(days=1)
            candidate = _advance_cron_candidate(nxt, start_local)
            continue
        if candidate.hour not in fields.hours:
            later_hours = [h for h in sorted(fields.hours) if h > candidate.hour]
            if later_hours:
                candidate = _advance_cron_candidate(
                    candidate.replace(hour=later_hours[0], minute=0),
                    start_local,
                )
            else:
                nxt = datetime(candidate.year, candidate.month, candidate.day, 0, 0) + timedelta(days=1)
                candidate = _advance_cron_candidate(nxt, start_local)
            continue
        if candidate.minute not in fields.minutes:
            later_minutes = [m for m in sorted(fields.minutes) if m > candidate.minute]
            if later_minutes:
                candidate = _advance_cron_candidate(
                    candidate.replace(minute=later_minutes[0]),
                    start_local,
                )
            else:
                candidate = _advance_cron_candidate(
                    candidate.replace(minute=0) + timedelta(hours=1),
                    start_local,
                )
            continue
        aware = _localize(candidate, tz)
        if aware is None:
            candidate = _advance_cron_candidate(candidate + timedelta(minutes=1), start_local)
            continue
        utc_value = aware.astimezone(timezone.utc)
        if utc_value > after_utc:
            return utc_value
        candidate = _advance_cron_candidate(candidate + timedelta(minutes=1), start_local)
    raise ScheduleValidationError("cron_expr has no matching run in the next 8 years")


def compute_next_run(
    *,
    cron_expr: Optional[str] = None,
    interval_seconds: Optional[int] = None,
    tz_name: str = "UTC",
    after: NowValue = None,
) -> datetime:
    """Return the next UTC run time strictly after ``after``."""
    after_utc = _as_utc(after)
    tz_name = validate_timezone(tz_name)
    cron = (cron_expr or "").strip() or None
    interval = interval_seconds
    if cron and interval is not None:
        raise ScheduleValidationError("cron_expr and interval_seconds are mutually exclusive")
    if not cron and interval is None:
        raise ScheduleValidationError("cron_expr or interval_seconds is required")
    if interval is not None:
        try:
            seconds = int(interval)
        except (TypeError, ValueError) as exc:
            raise ScheduleValidationError("interval_seconds must be an integer") from exc
        if seconds < MIN_INTERVAL_SECONDS:
            raise ScheduleValidationError(f"interval_seconds must be >= {MIN_INTERVAL_SECONDS}")
        return after_utc + timedelta(seconds=seconds)
    fields = parse_cron_expr(cron or "")
    return _next_cron_run(fields, ZoneInfo(tz_name), after_utc)


def _normalize_overlap(policy: Optional[str]) -> str:
    value = str(policy or OVERLAP_SKIP).strip().lower()
    if value not in {OVERLAP_SKIP, OVERLAP_ALLOW}:
        raise ScheduleValidationError("overlap_policy must be 'skip' or 'allow'")
    return value


def _normalize_context(context: Any) -> Dict[str, Any]:
    if context is None:
        return {}
    if isinstance(context, str):
        parsed = loads(context, {})
        if not isinstance(parsed, dict):
            raise ScheduleValidationError("context must be a JSON object")
        return parsed
    if not isinstance(context, dict):
        raise ScheduleValidationError("context must be a JSON object")
    return dict(context)


def _require_text(value: Any, field: str) -> str:
    text = str(value or "").strip()
    if not text:
        raise ScheduleValidationError(f"{field} is required")
    return text


def _validate_timing(
    *,
    cron_expr: Optional[str],
    interval_seconds: Optional[int],
    timezone_name: str,
) -> tuple[Optional[str], Optional[int], str]:
    cron = (cron_expr or "").strip() or None
    interval = interval_seconds
    if cron and interval is not None:
        raise ScheduleValidationError("cron_expr and interval_seconds are mutually exclusive")
    if not cron and interval is None:
        raise ScheduleValidationError("cron_expr or interval_seconds is required")
    tz_name = validate_timezone(timezone_name)
    if cron:
        cron = validate_cron_expr(cron)
        interval = None
    else:
        try:
            interval = int(interval)  # type: ignore[arg-type]
        except (TypeError, ValueError) as exc:
            raise ScheduleValidationError("interval_seconds must be an integer") from exc
        if interval < MIN_INTERVAL_SECONDS:
            raise ScheduleValidationError(f"interval_seconds must be >= {MIN_INTERVAL_SECONDS}")
        cron = None
    return cron, interval, tz_name


def _public_schedule(row: Dict[str, Any]) -> Dict[str, Any]:
    context = loads(str(row.get("context_json") or "{}"), {})
    if not isinstance(context, dict):
        context = {}
    enabled = bool(int(row.get("enabled") or 0))
    interval = row.get("interval_seconds")
    max_runs = row.get("max_runs")
    return {
        "id": str(row.get("id") or ""),
        "tenant_id": str(row.get("tenant_id") or ""),
        "name": str(row.get("name") or ""),
        "goal": str(row.get("goal") or ""),
        "context": context,
        "session_id": row.get("session_id") or None,
        "cron_expr": row.get("cron_expr") or None,
        "interval_seconds": int(interval) if interval is not None else None,
        "timezone": str(row.get("timezone") or "UTC"),
        "enabled": enabled,
        "overlap_policy": str(row.get("overlap_policy") or OVERLAP_SKIP),
        "max_runs": int(max_runs) if max_runs is not None else None,
        "run_count": int(row.get("run_count") or 0),
        "next_run_at": row.get("next_run_at") or None,
        "last_run_at": row.get("last_run_at") or None,
        "last_task_id": row.get("last_task_id") or None,
        "last_status": row.get("last_status") or None,
        "created_at": str(row.get("created_at") or ""),
        "updated_at": str(row.get("updated_at") or ""),
    }


def _fetch_schedule(tenant_id: str, schedule_id: str) -> Optional[Dict[str, Any]]:
    return get_db().fetchone(
        "SELECT * FROM task_schedules WHERE id=? AND tenant_id=?",
        (schedule_id, tenant_id),
    )


def create_schedule(
    tenant_id: str,
    *,
    name: str,
    goal: str,
    context: Any = None,
    session_id: Optional[str] = None,
    cron_expr: Optional[str] = None,
    interval_seconds: Optional[int] = None,
    timezone_name: str = "UTC",
    overlap_policy: str = OVERLAP_SKIP,
    max_runs: Optional[int] = None,
    enabled: bool = True,
    now: NowValue = None,
) -> Dict[str, Any]:
    tenant_id = _require_text(tenant_id, "tenant_id")
    name = _require_text(name, "name")
    goal = _require_text(goal, "goal")
    cron, interval, tz_name = _validate_timing(
        cron_expr=cron_expr,
        interval_seconds=interval_seconds,
        timezone_name=timezone_name,
    )
    policy = _normalize_overlap(overlap_policy)
    ctx = _normalize_context(context)
    if max_runs is not None:
        try:
            max_runs = int(max_runs)
        except (TypeError, ValueError) as exc:
            raise ScheduleValidationError("max_runs must be an integer") from exc
        if max_runs < 1:
            raise ScheduleValidationError("max_runs must be >= 1")
    now_utc = _as_utc(now)
    now_iso = _iso_utc(now_utc)
    is_enabled = 1 if enabled else 0
    next_run = None
    if is_enabled:
        next_run = _iso_utc(
            compute_next_run(
                cron_expr=cron,
                interval_seconds=interval,
                tz_name=tz_name,
                after=now_utc,
            )
        )
    schedule_id = new_id("sch")
    stored_session = str(session_id).strip() if session_id else None
    get_db().insert(
        "task_schedules",
        {
            "id": schedule_id,
            "tenant_id": tenant_id,
            "name": name,
            "goal": goal,
            "context_json": dumps(ctx),
            "session_id": stored_session,
            "cron_expr": cron,
            "interval_seconds": interval,
            "timezone": tz_name,
            "enabled": is_enabled,
            "overlap_policy": policy,
            "max_runs": max_runs,
            "run_count": 0,
            "next_run_at": next_run,
            "last_run_at": None,
            "last_task_id": None,
            "last_status": None,
            "created_at": now_iso,
            "updated_at": now_iso,
        },
    )
    row = _fetch_schedule(tenant_id, schedule_id)
    assert row is not None
    return _public_schedule(row)


def list_schedules(
    tenant_id: str,
    *,
    enabled: Optional[bool] = None,
) -> List[Dict[str, Any]]:
    tenant_id = _require_text(tenant_id, "tenant_id")
    if enabled is None:
        rows = get_db().fetchall(
            "SELECT * FROM task_schedules WHERE tenant_id=? ORDER BY created_at DESC",
            (tenant_id,),
        )
    else:
        rows = get_db().fetchall(
            "SELECT * FROM task_schedules WHERE tenant_id=? AND enabled=? ORDER BY created_at DESC",
            (tenant_id, 1 if enabled else 0),
        )
    return [_public_schedule(row) for row in rows]


def get_schedule(tenant_id: str, schedule_id: str) -> Dict[str, Any]:
    row = _fetch_schedule(str(tenant_id), str(schedule_id))
    if row is None:
        raise ScheduleNotFound(schedule_id)
    return _public_schedule(row)


def update_schedule(
    tenant_id: str,
    schedule_id: str,
    *,
    name: Optional[str] = None,
    goal: Optional[str] = None,
    context: Any = None,
    session_id: Any = None,
    cron_expr: Any = None,
    interval_seconds: Any = None,
    timezone_name: Optional[str] = None,
    overlap_policy: Optional[str] = None,
    max_runs: Any = None,
    enabled: Optional[bool] = None,
    clear_session_id: bool = False,
    clear_max_runs: bool = False,
    now: NowValue = None,
    fields_set: Optional[Iterable[str]] = None,
) -> Dict[str, Any]:
    row = _fetch_schedule(str(tenant_id), str(schedule_id))
    if row is None:
        raise ScheduleNotFound(schedule_id)
    provided = set(fields_set) if fields_set is not None else None

    def _has(field: str, value: Any) -> bool:
        if provided is not None:
            return field in provided
        return value is not None

    new_name = _require_text(name, "name") if _has("name", name) else str(row["name"])
    new_goal = _require_text(goal, "goal") if _has("goal", goal) else str(row["goal"])
    new_context = _normalize_context(context) if _has("context", context) else _normalize_context(row.get("context_json"))
    if clear_session_id or (provided is not None and "session_id" in provided and not session_id):
        new_session = None
    elif _has("session_id", session_id):
        new_session = str(session_id).strip() or None
    else:
        new_session = row.get("session_id") or None

    cron = row.get("cron_expr")
    interval = row.get("interval_seconds")
    switching_to_cron = _has("cron_expr", cron_expr) and cron_expr
    switching_to_interval = _has("interval_seconds", interval_seconds) and interval_seconds is not None
    if switching_to_cron and switching_to_interval:
        raise ScheduleValidationError("cron_expr and interval_seconds are mutually exclusive")
    if switching_to_cron:
        cron = cron_expr
        interval = None
    elif switching_to_interval:
        interval = interval_seconds
        cron = None
    elif _has("cron_expr", cron_expr) and not cron_expr and not switching_to_interval:
        raise ScheduleValidationError("cron_expr or interval_seconds is required")
    tz_name = timezone_name if _has("timezone", timezone_name) or _has("timezone_name", timezone_name) else str(row.get("timezone") or "UTC")
    cron, interval, tz_name = _validate_timing(
        cron_expr=cron,
        interval_seconds=interval,
        timezone_name=tz_name,
    )
    policy = _normalize_overlap(overlap_policy) if _has("overlap_policy", overlap_policy) else str(row.get("overlap_policy") or OVERLAP_SKIP)
    if clear_max_runs:
        new_max = None
    elif _has("max_runs", max_runs):
        if max_runs is None:
            new_max = None
        else:
            try:
                new_max = int(max_runs)
            except (TypeError, ValueError) as exc:
                raise ScheduleValidationError("max_runs must be an integer") from exc
            if new_max < 1:
                raise ScheduleValidationError("max_runs must be >= 1")
    else:
        new_max = row.get("max_runs")
        new_max = int(new_max) if new_max is not None else None

    is_enabled = bool(int(row.get("enabled") or 0))
    if _has("enabled", enabled) and enabled is not None:
        is_enabled = bool(enabled)
    now_utc = _as_utc(now)
    now_iso = _iso_utc(now_utc)
    next_run = row.get("next_run_at")
    timing_changed = switching_to_cron or switching_to_interval or _has("timezone", timezone_name) or _has("timezone_name", timezone_name)
    if not is_enabled:
        next_run = None
    elif timing_changed or not next_run or (_has("enabled", enabled) and enabled):
        next_run = _iso_utc(
            compute_next_run(
                cron_expr=cron,
                interval_seconds=interval,
                tz_name=tz_name,
                after=now_utc,
            )
        )
    get_db().update(
        "task_schedules",
        {
            "name": new_name,
            "goal": new_goal,
            "context_json": dumps(new_context),
            "session_id": new_session,
            "cron_expr": cron,
            "interval_seconds": interval,
            "timezone": tz_name,
            "enabled": 1 if is_enabled else 0,
            "overlap_policy": policy,
            "max_runs": new_max,
            "next_run_at": next_run,
            "updated_at": now_iso,
        },
        "id=? AND tenant_id=?",
        (schedule_id, tenant_id),
    )
    return get_schedule(tenant_id, schedule_id)


def delete_schedule(tenant_id: str, schedule_id: str) -> bool:
    row = _fetch_schedule(str(tenant_id), str(schedule_id))
    if row is None:
        return False
    with get_db().connect() as conn:
        conn.execute(
            "DELETE FROM task_schedules WHERE id=? AND tenant_id=?",
            (schedule_id, tenant_id),
        )
    return True


def pause_schedule(tenant_id: str, schedule_id: str, *, now: NowValue = None) -> Dict[str, Any]:
    row = _fetch_schedule(str(tenant_id), str(schedule_id))
    if row is None:
        raise ScheduleNotFound(schedule_id)
    now_iso = _iso_utc(_as_utc(now))
    get_db().update(
        "task_schedules",
        {"enabled": 0, "next_run_at": None, "updated_at": now_iso},
        "id=? AND tenant_id=?",
        (schedule_id, tenant_id),
    )
    return get_schedule(tenant_id, schedule_id)


def resume_schedule(tenant_id: str, schedule_id: str, *, now: NowValue = None) -> Dict[str, Any]:
    row = _fetch_schedule(str(tenant_id), str(schedule_id))
    if row is None:
        raise ScheduleNotFound(schedule_id)
    now_utc = _as_utc(now)
    next_run = _iso_utc(
        compute_next_run(
            cron_expr=row.get("cron_expr"),
            interval_seconds=row.get("interval_seconds"),
            tz_name=str(row.get("timezone") or "UTC"),
            after=now_utc,
        )
    )
    get_db().update(
        "task_schedules",
        {
            "enabled": 1,
            "next_run_at": next_run,
            "updated_at": _iso_utc(now_utc),
        },
        "id=? AND tenant_id=?",
        (schedule_id, tenant_id),
    )
    return get_schedule(tenant_id, schedule_id)


def _task_is_active(tenant_id: str, task_id: Optional[str]) -> bool:
    if not task_id:
        return False
    row = get_db().fetchone(
        "SELECT status FROM tasks WHERE id=? AND tenant_id=?",
        (task_id, tenant_id),
    )
    if row is None:
        return False
    status = str(row.get("status") or "")
    if status in TERMINAL_STATUSES:
        return False
    return status in ACTIVE_TASK_STATUSES or status not in TERMINAL_STATUSES


def _compose_task_input(schedule: Dict[str, Any]) -> str:
    context = dict(schedule.get("context") or {})
    context["_schedule_id"] = schedule["id"]
    context["_schedule_name"] = schedule["name"]
    goal = str(schedule.get("goal") or "")
    return f"{goal}\n\nSchedule context:\n{dumps(context)}"


def _claim_due_slot(
    *,
    tenant_id: str,
    schedule_id: str,
    expected_next: str,
    new_next: Optional[str],
    now_iso: str,
) -> bool:
    """Advance the due slot without clobbering an active ``running`` marker."""
    with get_db().connect() as conn:
        cur = conn.execute(
            """
            UPDATE task_schedules
            SET next_run_at=?, updated_at=?
            WHERE id=? AND tenant_id=? AND enabled=1 AND next_run_at=?
            """,
            (new_next, now_iso, schedule_id, tenant_id, expected_next),
        )
        return cur.rowcount == 1


def _schedule_run_is_active(tenant_id: str, row: Dict[str, Any]) -> bool:
    last_status = str(row.get("last_status") or "")
    if last_status == STATUS_RUNNING:
        return True
    return _task_is_active(tenant_id, row.get("last_task_id"))


def _apply_run_result(
    *,
    tenant_id: str,
    schedule_id: str,
    now_iso: str,
    task_id: Optional[str],
    status: str,
    increment: bool,
    claimed_next_run_at: Optional[str] = None,
    cadence_next_run_at: Optional[str] = None,
    write_cadence: bool = False,
    preserve_running: bool = False,
) -> Dict[str, Any]:
    row = _fetch_schedule(tenant_id, schedule_id)
    if row is None:
        raise ScheduleNotFound(schedule_id)
    run_count = int(row.get("run_count") or 0) + (1 if increment else 0)
    max_runs = row.get("max_runs")
    current_status = str(row.get("last_status") or "")
    payload: Dict[str, Any] = {
        "run_count": run_count,
        "updated_at": now_iso,
    }
    if preserve_running and current_status == STATUS_RUNNING:
        payload["last_status"] = STATUS_RUNNING
    else:
        payload["last_status"] = status
    if increment or status == STATUS_SKIPPED_OVERLAP:
        payload["last_run_at"] = now_iso if increment else row.get("last_run_at")
    if increment:
        payload["last_run_at"] = now_iso
    if task_id:
        payload["last_task_id"] = task_id
    if max_runs is not None and run_count >= int(max_runs):
        payload["enabled"] = 0
        payload["next_run_at"] = None
    elif write_cadence:
        current_next = row.get("next_run_at")
        if claimed_next_run_at is None or current_next == claimed_next_run_at:
            payload["next_run_at"] = cadence_next_run_at
    get_db().update(
        "task_schedules",
        payload,
        "id=? AND tenant_id=?",
        (schedule_id, tenant_id),
    )
    return get_schedule(tenant_id, schedule_id)


def _precreate_schedule_task(schedule: Dict[str, Any], *, now_iso: str) -> tuple[str, str]:
    from proagent_os.services import get_services

    tenant_id = str(schedule["tenant_id"])
    input_text = _compose_task_input(schedule)
    conversation_id = get_services().orchestrator.memory.create_conversation(
        tenant_id, title=input_text[:80]
    )
    task_id = new_id("task")
    session_id = schedule.get("session_id") or ""
    get_db().insert(
        "tasks",
        {
            "id": task_id,
            "tenant_id": tenant_id,
            "conversation_id": conversation_id,
            "session_id": session_id,
            "status": "queued",
            "input": input_text,
            "plan_json": "[]",
            "result": "",
            "trace_json": "[]",
            "output_schema_json": "",
            "output_schema_name": "",
            "structured_output_json": "",
            "structured_output_valid": None,
            "structured_output_error": "",
            "created_at": now_iso,
            "updated_at": now_iso,
        },
    )
    get_db().update(
        "task_schedules",
        {
            "last_task_id": task_id,
            "last_status": STATUS_RUNNING,
            "updated_at": now_iso,
        },
        "id=? AND tenant_id=?",
        (schedule["id"], tenant_id),
    )
    return task_id, conversation_id


async def _launch_schedule_task(
    schedule: Dict[str, Any],
    *,
    task_id: str,
    conversation_id: str,
) -> Dict[str, Any]:
    from proagent_os.services import get_services

    input_text = _compose_task_input(schedule)
    session_id = schedule.get("session_id") or None
    return await get_services().orchestrator.run_task(
        str(schedule["tenant_id"]),
        input_text,
        conversation_id=conversation_id,
        session_id=session_id,
        precreated_task_id=task_id,
    )


async def trigger_schedule(
    tenant_id: str,
    schedule_id: str,
    *,
    now: NowValue = None,
    force: bool = False,
    scheduled: bool = False,
) -> Dict[str, Any]:
    """Fire one schedule. ``scheduled=True`` claims the due slot first."""
    tenant_id = str(tenant_id)
    schedule_id = str(schedule_id)
    row = _fetch_schedule(tenant_id, schedule_id)
    if row is None:
        raise ScheduleNotFound(schedule_id)
    now_utc = _as_utc(now)
    now_iso = _iso_utc(now_utc)
    public = _public_schedule(row)
    expected_next = row.get("next_run_at")

    if scheduled:
        if not int(row.get("enabled") or 0):
            return {"schedule": public, "fired": False, "reason": "disabled"}
        if not expected_next or _as_utc(expected_next) > now_utc:
            return {"schedule": public, "fired": False, "reason": "not_due"}
        next_after = None
        if int(row.get("enabled") or 0):
            next_after = _iso_utc(
                compute_next_run(
                    cron_expr=row.get("cron_expr"),
                    interval_seconds=row.get("interval_seconds"),
                    tz_name=str(row.get("timezone") or "UTC"),
                    after=now_utc,
                )
            )
        claimed = _claim_due_slot(
            tenant_id=tenant_id,
            schedule_id=schedule_id,
            expected_next=str(expected_next),
            new_next=next_after,
            now_iso=now_iso,
        )
        if not claimed:
            current = get_schedule(tenant_id, schedule_id)
            return {"schedule": current, "fired": False, "reason": "already_claimed"}
        row = _fetch_schedule(tenant_id, schedule_id) or row
        public = _public_schedule(row)

    claimed_next = row.get("next_run_at") if scheduled else None
    overlap_policy = str(row.get("overlap_policy") or OVERLAP_SKIP)
    last_task_id = row.get("last_task_id")
    overlapping = _schedule_run_is_active(tenant_id, row)
    if overlapping and overlap_policy == OVERLAP_SKIP and not force:
        cadence_next = row.get("next_run_at")
        write_cadence = False
        if not scheduled and int(row.get("enabled") or 0):
            cadence_next = _iso_utc(
                compute_next_run(
                    cron_expr=row.get("cron_expr"),
                    interval_seconds=row.get("interval_seconds"),
                    tz_name=str(row.get("timezone") or "UTC"),
                    after=now_utc,
                )
            )
            write_cadence = True
        updated = _apply_run_result(
            tenant_id=tenant_id,
            schedule_id=schedule_id,
            now_iso=now_iso,
            task_id=None,
            status=STATUS_SKIPPED_OVERLAP,
            increment=False,
            claimed_next_run_at=str(row.get("next_run_at") or "") or None,
            cadence_next_run_at=cadence_next,
            write_cadence=write_cadence,
            preserve_running=True,
        )
        try:
            record_audit_event(
                tenant_id,
                EVENT_SCHEDULE_SKIPPED_OVERLAP,
                details={"schedule_id": schedule_id, "last_task_id": last_task_id or ""},
            )
        except Exception:
            logger.exception("audit schedule.skipped_overlap failed schedule_id=%s", schedule_id)
        return {
            "schedule": updated,
            "fired": False,
            "reason": STATUS_SKIPPED_OVERLAP,
            "task_id": last_task_id,
        }

    public = get_schedule(tenant_id, schedule_id)
    try:
        check_tenant_quota(tenant_id)
        task_id, conversation_id = _precreate_schedule_task(public, now_iso=now_iso)
        public = get_schedule(tenant_id, schedule_id)
        result = await _launch_schedule_task(
            public,
            task_id=task_id,
            conversation_id=conversation_id,
        )
    except TenantQuotaExceeded as exc:
        cadence_next = public.get("next_run_at")
        write_cadence = False
        if not scheduled and public.get("enabled"):
            cadence_next = _iso_utc(
                compute_next_run(
                    cron_expr=public.get("cron_expr"),
                    interval_seconds=public.get("interval_seconds"),
                    tz_name=str(public.get("timezone") or "UTC"),
                    after=now_utc,
                )
            )
            write_cadence = True
        updated = _apply_run_result(
            tenant_id=tenant_id,
            schedule_id=schedule_id,
            now_iso=now_iso,
            task_id=None,
            status=STATUS_QUOTA_EXCEEDED,
            increment=False,
            claimed_next_run_at=claimed_next,
            cadence_next_run_at=cadence_next,
            write_cadence=write_cadence,
        )
        return {
            "schedule": updated,
            "fired": False,
            "reason": STATUS_QUOTA_EXCEEDED,
            "detail": exc.as_detail() if hasattr(exc, "as_detail") else str(exc),
        }
    except Exception:
        logger.exception("schedule launch failed schedule_id=%s", schedule_id)
        updated = _apply_run_result(
            tenant_id=tenant_id,
            schedule_id=schedule_id,
            now_iso=now_iso,
            task_id=None,
            status=STATUS_LAUNCH_FAILED,
            increment=False,
            claimed_next_run_at=claimed_next,
        )
        return {"schedule": updated, "fired": False, "reason": STATUS_LAUNCH_FAILED}

    task_id = str(result.get("task_id") or result.get("id") or task_id)
    task_status = str(result.get("status") or "completed")
    updated = _apply_run_result(
        tenant_id=tenant_id,
        schedule_id=schedule_id,
        now_iso=now_iso,
        task_id=task_id or None,
        status=task_status,
        increment=True,
        claimed_next_run_at=claimed_next,
    )
    try:
        record_audit_event(
            tenant_id,
            EVENT_SCHEDULE_TRIGGERED,
            task_id=task_id,
            details={
                "schedule_id": schedule_id,
                "schedule_name": public.get("name") or "",
                "forced": bool(force),
                "scheduled": bool(scheduled),
            },
        )
    except Exception:
        logger.exception("audit schedule.triggered failed schedule_id=%s", schedule_id)
    return {
        "schedule": updated,
        "fired": True,
        "task_id": task_id,
        "task": result,
    }


async def tick_due_schedules(*, now: NowValue = None, limit: int = 50) -> List[Dict[str, Any]]:
    now_utc = _as_utc(now)
    now_iso = _iso_utc(now_utc)
    cap = max(1, int(limit or 50))
    rows = get_db().fetchall(
        """
        SELECT id, tenant_id FROM task_schedules
        WHERE enabled=1 AND next_run_at IS NOT NULL AND next_run_at<=?
        ORDER BY next_run_at ASC
        LIMIT ?
        """,
        (now_iso, cap),
    )
    results: List[Dict[str, Any]] = []
    for row in rows:
        try:
            results.append(
                await trigger_schedule(
                    str(row["tenant_id"]),
                    str(row["id"]),
                    now=now_utc,
                    force=False,
                    scheduled=True,
                )
            )
        except Exception:
            logger.exception("tick failed schedule_id=%s", row.get("id"))
    return results


class TaskScheduleLoop:
    """Opt-in asyncio poller for due ``task_schedules`` rows."""

    def __init__(self, poll_seconds: float = 15.0) -> None:
        self.poll_seconds = max(0.1, float(poll_seconds))
        self._task: Optional[asyncio.Task[Any]] = None
        self._stopped = asyncio.Event()

    @property
    def running(self) -> bool:
        return self._task is not None and not self._task.done()

    def start(self) -> None:
        if self.running:
            return
        self._stopped = asyncio.Event()
        self._task = asyncio.create_task(self._run(), name="proagent-task-schedules")
        logger.info("task schedule loop started poll=%ss", self.poll_seconds)

    async def stop(self) -> None:
        self._stopped.set()
        task = self._task
        self._task = None
        if task is None:
            return
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass
        logger.info("task schedule loop stopped")

    async def _run(self) -> None:
        try:
            while not self._stopped.is_set():
                try:
                    await tick_due_schedules()
                except Exception:
                    logger.exception("task schedule tick failed")
                try:
                    await asyncio.wait_for(self._stopped.wait(), timeout=self.poll_seconds)
                except asyncio.TimeoutError:
                    continue
        except asyncio.CancelledError:
            raise


_LOOP: Optional[TaskScheduleLoop] = None


def get_task_schedule_loop() -> Optional[TaskScheduleLoop]:
    return _LOOP


def start_task_schedule_loop(poll_seconds: float = 15.0) -> TaskScheduleLoop:
    global _LOOP
    if _LOOP is None:
        _LOOP = TaskScheduleLoop(poll_seconds=poll_seconds)
    _LOOP.start()
    return _LOOP


async def stop_task_schedule_loop() -> None:
    global _LOOP
    loop = _LOOP
    _LOOP = None
    if loop is not None:
        await loop.stop()
