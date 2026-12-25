"""Per-tenant recurring cron / interval task schedules."""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone

import pytest
from fastapi.testclient import TestClient

from proagent_os.db import get_db, utcnow
from proagent_os.main import create_app
from proagent_os.migrations import apply_migrations
from proagent_os.proactive.scheduler import (
    ScheduleValidationError,
    compute_next_run,
    create_schedule,
    get_schedule,
    tick_due_schedules,
    trigger_schedule,
    update_schedule,
    validate_cron_expr,
)
from proagent_os.services import get_services

ADMIN = {"Authorization": "Bearer test-admin-key"}


def _client() -> TestClient:
    return TestClient(create_app())


def _headers(api_key: str) -> dict:
    return {"Authorization": f"Bearer {api_key}"}


def _create_tenant(client: TestClient, name: str) -> dict:
    resp = client.post(
        "/api/v1/tenants",
        headers=ADMIN,
        json={"name": name, "tone": "concise"},
    )
    assert resp.status_code == 200, resp.text
    return resp.json()


def _insert_tenant(tenant_id: str, api_key: str) -> None:
    get_db().insert(
        "tenants",
        {
            "id": tenant_id,
            "name": tenant_id,
            "api_key": api_key,
            "goals": "",
            "constraints": "",
            "tone": "professional",
            "created_at": utcnow(),
            "key_status": "active",
        },
    )


def _insert_task(tenant_id: str, task_id: str, status: str) -> None:
    now = utcnow()
    get_db().insert(
        "tasks",
        {
            "id": task_id,
            "tenant_id": tenant_id,
            "conversation_id": None,
            "status": status,
            "input": "overlap fixture",
            "plan_json": "[]",
            "result": "",
            "trace_json": "[]",
            "created_at": now,
            "updated_at": now,
        },
    )


def test_migration_0024_schema() -> None:
    db = get_db()
    names = {row["name"] for row in db.fetchall("SELECT name FROM sqlite_master")}
    assert "task_schedules" in names
    cols = {row["name"] for row in db.fetchall("PRAGMA table_info(task_schedules)")}
    assert cols == {
        "id",
        "tenant_id",
        "name",
        "goal",
        "context_json",
        "session_id",
        "cron_expr",
        "interval_seconds",
        "timezone",
        "enabled",
        "overlap_policy",
        "max_runs",
        "run_count",
        "next_run_at",
        "last_run_at",
        "last_task_id",
        "last_status",
        "created_at",
        "updated_at",
    }
    indexes = {row["name"] for row in db.fetchall("PRAGMA index_list(task_schedules)")}
    assert "idx_task_schedules_tenant_enabled_next" in indexes
    versions = [
        row["version"]
        for row in db.fetchall("SELECT version FROM schema_migrations ORDER BY version")
    ]
    assert versions[-1] == 30
    assert (
        db.fetchone("SELECT name FROM schema_migrations WHERE version=24")["name"]
        == "0024_task_schedules"
    )
    with db.connect() as conn:
        again = apply_migrations(conn)
    assert again == []


def test_cron_parser_steps_ranges_lists_and_sunday() -> None:
    validate_cron_expr("*/15 * * * *")
    validate_cron_expr("0 9 * * 1-5")
    validate_cron_expr("0,30 8-10 * * *")
    validate_cron_expr("0 0 1-10/2 * *")
    validate_cron_expr("0 0 * * 0")
    validate_cron_expr("0 0 * * 7")
    after = datetime(2026, 1, 4, 0, 0, tzinfo=timezone.utc)  # Sunday
    nxt = compute_next_run(cron_expr="0 0 * * 0", tz_name="UTC", after=after)
    assert nxt == datetime(2026, 1, 11, 0, 0, tzinfo=timezone.utc)
    nxt7 = compute_next_run(cron_expr="0 0 * * 7", tz_name="UTC", after=after)
    assert nxt7 == nxt
    stepped = compute_next_run(
        cron_expr="*/15 * * * *",
        tz_name="UTC",
        after=datetime(2026, 3, 1, 10, 7, tzinfo=timezone.utc),
    )
    assert stepped == datetime(2026, 3, 1, 10, 15, tzinfo=timezone.utc)
    listed = compute_next_run(
        cron_expr="0,30 9 * * *",
        tz_name="UTC",
        after=datetime(2026, 3, 1, 9, 0, tzinfo=timezone.utc),
    )
    assert listed == datetime(2026, 3, 1, 9, 30, tzinfo=timezone.utc)
    ranged = compute_next_run(
        cron_expr="0 9 * * 1-5",
        tz_name="UTC",
        after=datetime(2026, 3, 6, 10, 0, tzinfo=timezone.utc),  # Friday
    )
    assert ranged == datetime(2026, 3, 9, 9, 0, tzinfo=timezone.utc)  # Monday


def test_cron_timezone_asia_shanghai() -> None:
    after = datetime(2026, 6, 1, 0, 30, tzinfo=timezone.utc)
    nxt = compute_next_run(cron_expr="0 9 * * *", tz_name="Asia/Shanghai", after=after)
    # 09:00 Asia/Shanghai is 01:00 UTC.
    assert nxt == datetime(2026, 6, 1, 1, 0, tzinfo=timezone.utc)


def test_invalid_cron_timezone_and_exclusive_timing() -> None:
    with pytest.raises(ScheduleValidationError):
        validate_cron_expr("not a cron")
    with pytest.raises(ScheduleValidationError):
        validate_cron_expr("0 0 * *")
    with pytest.raises(ScheduleValidationError):
        compute_next_run(cron_expr="0 0 * * *", tz_name="Not/AZone")
    with pytest.raises(ScheduleValidationError):
        compute_next_run(cron_expr="0 0 * * *", interval_seconds=60)
    with pytest.raises(ScheduleValidationError):
        compute_next_run(interval_seconds=30)
    nxt = compute_next_run(
        interval_seconds=60,
        after=datetime(2026, 1, 1, 0, 0, tzinfo=timezone.utc),
    )
    assert nxt == datetime(2026, 1, 1, 0, 1, tzinfo=timezone.utc)


def test_api_crud_and_validation() -> None:
    with _client() as client:
        tenant = _create_tenant(client, "Sched Co")
        headers = _headers(tenant["api_key"])
        created = client.post(
            "/api/v1/schedules",
            headers=headers,
            json={
                "name": "hourly-digest",
                "goal": "Summarize overnight tickets",
                "context": {"team": "support"},
                "interval_seconds": 3600,
                "timezone": "UTC",
            },
        )
        assert created.status_code == 200, created.text
        body = created.json()
        assert body["name"] == "hourly-digest"
        assert body["enabled"] is True
        assert body["overlap_policy"] == "skip"
        assert body["next_run_at"]
        schedule_id = body["id"]

        listed = client.get("/api/v1/schedules", headers=headers)
        assert listed.status_code == 200
        assert any(item["id"] == schedule_id for item in listed.json()["items"])

        fetched = client.get(f"/api/v1/schedules/{schedule_id}", headers=headers)
        assert fetched.status_code == 200
        assert fetched.json()["goal"] == "Summarize overnight tickets"

        patched = client.patch(
            f"/api/v1/schedules/{schedule_id}",
            headers=headers,
            json={"name": "hourly-digest-v2", "cron_expr": "0 * * * *", "interval_seconds": None},
        )
        # Switching to cron: send cron_expr; interval cleared by engine when cron is set.
        if patched.status_code != 200:
            patched = client.patch(
                f"/api/v1/schedules/{schedule_id}",
                headers=headers,
                json={"name": "hourly-digest-v2", "cron_expr": "0 * * * *"},
            )
        assert patched.status_code == 200, patched.text
        assert patched.json()["name"] == "hourly-digest-v2"
        assert patched.json()["cron_expr"] == "0 * * * *"
        assert patched.json()["interval_seconds"] is None

        both = client.post(
            "/api/v1/schedules",
            headers=headers,
            json={
                "name": "bad",
                "goal": "nope",
                "cron_expr": "0 * * * *",
                "interval_seconds": 60,
            },
        )
        assert both.status_code == 422

        bad_tz = client.post(
            "/api/v1/schedules",
            headers=headers,
            json={
                "name": "bad-tz",
                "goal": "nope",
                "interval_seconds": 60,
                "timezone": "Mars/Colony",
            },
        )
        assert bad_tz.status_code == 422

        deleted = client.delete(f"/api/v1/schedules/{schedule_id}", headers=headers)
        assert deleted.status_code == 200
        missing = client.get(f"/api/v1/schedules/{schedule_id}", headers=headers)
        assert missing.status_code == 404


def test_tenant_isolation() -> None:
    with _client() as client:
        a = _create_tenant(client, "Tenant A")
        b = _create_tenant(client, "Tenant B")
        created = client.post(
            "/api/v1/schedules",
            headers=_headers(a["api_key"]),
            json={"name": "a-only", "goal": "secret goal", "interval_seconds": 120},
        )
        assert created.status_code == 200, created.text
        schedule_id = created.json()["id"]
        b_headers = _headers(b["api_key"])
        assert client.get(f"/api/v1/schedules/{schedule_id}", headers=b_headers).status_code == 404
        assert (
            client.patch(
                f"/api/v1/schedules/{schedule_id}",
                headers=b_headers,
                json={"name": "stolen"},
            ).status_code
            == 404
        )
        assert client.delete(f"/api/v1/schedules/{schedule_id}", headers=b_headers).status_code == 404
        assert (
            client.post(f"/api/v1/schedules/{schedule_id}/trigger", headers=b_headers).status_code
            == 404
        )
        listed = client.get("/api/v1/schedules", headers=b_headers)
        assert listed.json()["items"] == []


def test_rbac_and_scoped_read_key_cannot_mutate() -> None:
    with _client() as client:
        tenant = _create_tenant(client, "RBAC Sched")
        primary = tenant["api_key"]
        created = client.post(
            "/api/v1/schedules",
            headers=_headers(primary),
            json={"name": "rbac", "goal": "run later", "interval_seconds": 120},
        )
        schedule_id = created.json()["id"]
        reader = client.post(
            "/api/v1/tenants/me/keys",
            headers=_headers(primary),
            json={"name": "reader", "scopes": ["task.read"]},
        )
        assert reader.status_code == 200, reader.text
        reader_headers = _headers(reader.json()["api_key"])
        listed = client.get("/api/v1/schedules", headers=reader_headers)
        assert listed.status_code == 200, listed.text
        mutations = (
            ("post", "/api/v1/schedules", {"name": "x", "goal": "y", "interval_seconds": 60}),
            ("patch", f"/api/v1/schedules/{schedule_id}", {"name": "nope"}),
            ("delete", f"/api/v1/schedules/{schedule_id}", None),
            ("post", f"/api/v1/schedules/{schedule_id}/pause", None),
            ("post", f"/api/v1/schedules/{schedule_id}/resume", None),
            ("post", f"/api/v1/schedules/{schedule_id}/trigger", None),
        )
        for method, path, body in mutations:
            kwargs = {"headers": reader_headers}
            if body is not None:
                kwargs["json"] = body
            denied = getattr(client, method)(path, **kwargs)
            assert denied.status_code == 403, f"{method.upper()} {path}: {denied.text}"

        client.put(
            f"/api/v1/tenants/{tenant['id']}/role",
            headers=ADMIN,
            json={"role": "tenant_readonly"},
        )
        readonly = client.post(
            "/api/v1/schedules",
            headers=_headers(primary),
            json={"name": "blocked", "goal": "no", "interval_seconds": 60},
        )
        assert readonly.status_code == 403


@pytest.mark.asyncio
async def test_tick_fires_and_advances_next_run() -> None:
    _insert_tenant("ten_tick", "pk_tick_secret_value")
    now = datetime(2026, 4, 1, 12, 0, tzinfo=timezone.utc)
    created = create_schedule(
        "ten_tick",
        name="tick-me",
        goal="Say hello from the schedule",
        interval_seconds=60,
        now=now,
    )
    due_at = datetime.fromisoformat(created["next_run_at"])
    results = await tick_due_schedules(now=due_at, limit=10)
    assert results and results[0]["fired"] is True
    updated = get_schedule("ten_tick", created["id"])
    assert updated["run_count"] == 1
    assert updated["last_task_id"]
    assert updated["last_status"] in {"completed", "awaiting_human"}
    assert updated["next_run_at"] > created["next_run_at"]
    task = get_db().fetchone("SELECT input, status FROM tasks WHERE id=?", (updated["last_task_id"],))
    assert task is not None
    assert "_schedule_id" in task["input"]
    assert created["id"] in task["input"]
    assert "tick-me" in task["input"]


@pytest.mark.asyncio
async def test_overlap_skip_and_allow() -> None:
    _insert_tenant("ten_ov", "pk_overlap_secret_value")
    now = datetime(2026, 4, 2, 8, 0, tzinfo=timezone.utc)
    skip = create_schedule(
        "ten_ov",
        name="skip-overlap",
        goal="Should skip",
        interval_seconds=60,
        overlap_policy="skip",
        now=now,
    )
    _insert_task("ten_ov", "task_active_skip", "running")
    get_db().update(
        "task_schedules",
        {"last_task_id": "task_active_skip", "next_run_at": now.isoformat()},
        "id=?",
        (skip["id"],),
    )
    skipped = await tick_due_schedules(now=now)
    assert skipped[0]["fired"] is False
    assert skipped[0]["reason"] == "skipped_overlap"
    after_skip = get_schedule("ten_ov", skip["id"])
    assert after_skip["last_status"] == "skipped_overlap"
    assert after_skip["run_count"] == 0
    assert after_skip["next_run_at"] > now.isoformat()

    allow = create_schedule(
        "ten_ov",
        name="allow-overlap",
        goal="Should still run",
        interval_seconds=60,
        overlap_policy="allow",
        now=now,
    )
    _insert_task("ten_ov", "task_active_allow", "awaiting_human")
    get_db().update(
        "task_schedules",
        {"last_task_id": "task_active_allow", "next_run_at": now.isoformat()},
        "id=?",
        (allow["id"],),
    )
    allowed = await tick_due_schedules(now=now)
    fired = [item for item in allowed if item.get("schedule", {}).get("id") == allow["id"]]
    assert fired and fired[0]["fired"] is True
    after_allow = get_schedule("ten_ov", allow["id"])
    assert after_allow["run_count"] == 1
    assert after_allow["last_task_id"] != "task_active_allow"


@pytest.mark.asyncio
async def test_max_runs_auto_disable() -> None:
    _insert_tenant("ten_max", "pk_max_secret_value")
    now = datetime(2026, 4, 3, 9, 0, tzinfo=timezone.utc)
    created = create_schedule(
        "ten_max",
        name="once",
        goal="Run once",
        interval_seconds=60,
        max_runs=1,
        now=now,
    )
    due = datetime.fromisoformat(created["next_run_at"])
    await tick_due_schedules(now=due)
    updated = get_schedule("ten_max", created["id"])
    assert updated["run_count"] == 1
    assert updated["enabled"] is False
    assert updated["next_run_at"] is None


@pytest.mark.asyncio
async def test_concurrent_ticks_are_idempotent() -> None:
    _insert_tenant("ten_race", "pk_race_secret_value")
    now = datetime(2026, 4, 4, 10, 0, tzinfo=timezone.utc)
    created = create_schedule(
        "ten_race",
        name="race",
        goal="Only once",
        interval_seconds=60,
        now=now,
    )
    due = datetime.fromisoformat(created["next_run_at"])
    first, second = await asyncio.gather(
        tick_due_schedules(now=due),
        tick_due_schedules(now=due),
    )
    fired = [item for item in (first + second) if item.get("fired")]
    assert len(fired) == 1
    updated = get_schedule("ten_race", created["id"])
    assert updated["run_count"] == 1
    tasks = get_db().fetchall("SELECT id FROM tasks WHERE tenant_id=?", ("ten_race",))
    assert len(tasks) == 1


def test_pause_resume_and_manual_trigger() -> None:
    with _client() as client:
        tenant = _create_tenant(client, "Pause Co")
        headers = _headers(tenant["api_key"])
        created = client.post(
            "/api/v1/schedules",
            headers=headers,
            json={"name": "pausable", "goal": "Manual fire", "interval_seconds": 3600},
        )
        schedule_id = created.json()["id"]
        paused = client.post(f"/api/v1/schedules/{schedule_id}/pause", headers=headers)
        assert paused.status_code == 200, paused.text
        assert paused.json()["enabled"] is False
        assert paused.json()["next_run_at"] is None
        resumed = client.post(f"/api/v1/schedules/{schedule_id}/resume", headers=headers)
        assert resumed.status_code == 200, resumed.text
        assert resumed.json()["enabled"] is True
        assert resumed.json()["next_run_at"]
        triggered = client.post(
            f"/api/v1/schedules/{schedule_id}/trigger",
            headers=headers,
            json={"force": False},
        )
        assert triggered.status_code == 200, triggered.text
        body = triggered.json()
        assert body["fired"] is True
        assert body["task_id"]
        assert body["schedule"]["run_count"] == 1
        listed = client.get("/api/v1/schedules?enabled=true", headers=headers)
        assert listed.status_code == 200
        assert any(item["id"] == schedule_id for item in listed.json()["items"])


def _install_blocking_run(monkeypatch):
    started = asyncio.Event()
    release = asyncio.Event()
    real = get_services().orchestrator.run_task

    async def blocked(*args, **kwargs):
        started.set()
        await release.wait()
        return await real(*args, **kwargs)

    monkeypatch.setattr(get_services().orchestrator, "run_task", blocked)
    return started, release


@pytest.mark.asyncio
async def test_overlap_skip_during_active_run_and_manual_trigger(monkeypatch) -> None:
    _insert_tenant("ten_live", "pk_live_secret_value")
    now = datetime(2026, 5, 1, 12, 0, tzinfo=timezone.utc)
    created = create_schedule(
        "ten_live",
        name="live-overlap",
        goal="Hold the first run",
        interval_seconds=60,
        overlap_policy="skip",
        now=now,
    )
    due = datetime.fromisoformat(created["next_run_at"])
    started, release = _install_blocking_run(monkeypatch)
    first = asyncio.create_task(tick_due_schedules(now=due))
    await asyncio.wait_for(started.wait(), timeout=5)
    active = get_schedule("ten_live", created["id"])
    assert active["last_status"] == "running"
    assert active["last_task_id"]
    second_due = datetime.fromisoformat(active["next_run_at"])
    skipped = await tick_due_schedules(now=second_due)
    assert skipped and skipped[0]["fired"] is False
    assert skipped[0]["reason"] == "skipped_overlap"
    still = get_schedule("ten_live", created["id"])
    assert still["last_status"] == "running"
    assert still["run_count"] == 0
    release.set()
    first_result = await first
    assert first_result and first_result[0]["fired"] is True
    finished = get_schedule("ten_live", created["id"])
    assert finished["run_count"] == 1
    tasks = get_db().fetchall("SELECT id FROM tasks WHERE tenant_id=?", ("ten_live",))
    assert len(tasks) == 1

    manual = create_schedule(
        "ten_live",
        name="manual-span",
        goal="Manual run spanning a deadline",
        interval_seconds=60,
        overlap_policy="skip",
        now=now,
    )
    started2, release2 = _install_blocking_run(monkeypatch)
    manual_task = asyncio.create_task(
        trigger_schedule("ten_live", manual["id"], now=now, force=False, scheduled=False)
    )
    await asyncio.wait_for(started2.wait(), timeout=5)
    get_db().update(
        "task_schedules",
        {"next_run_at": now.isoformat()},
        "id=?",
        (manual["id"],),
    )
    spanned = await tick_due_schedules(now=now)
    spanned_row = [item for item in spanned if item.get("schedule", {}).get("id") == manual["id"]]
    assert spanned_row and spanned_row[0]["fired"] is False
    assert spanned_row[0]["reason"] == "skipped_overlap"
    release2.set()
    manual_result = await manual_task
    assert manual_result["fired"] is True
    after_manual = get_schedule("ten_live", manual["id"])
    assert after_manual["run_count"] == 1
    manual_tasks = get_db().fetchall(
        "SELECT id FROM tasks WHERE tenant_id=? AND input LIKE ?",
        ("ten_live", "%Manual run spanning a deadline%"),
    )
    assert len(manual_tasks) == 1


@pytest.mark.asyncio
async def test_patch_cadence_during_execution_is_preserved(monkeypatch) -> None:
    _insert_tenant("ten_patch", "pk_patch_secret_value")
    now = datetime(2026, 5, 2, 8, 0, tzinfo=timezone.utc)
    created = create_schedule(
        "ten_patch",
        name="cadence",
        goal="Patch while running",
        interval_seconds=60,
        now=now,
    )
    due = datetime.fromisoformat(created["next_run_at"])
    started, release = _install_blocking_run(monkeypatch)
    running = asyncio.create_task(tick_due_schedules(now=due))
    await asyncio.wait_for(started.wait(), timeout=5)
    claimed = get_schedule("ten_patch", created["id"])
    claimed_next = claimed["next_run_at"]
    patched = update_schedule(
        "ten_patch",
        created["id"],
        interval_seconds=3600,
        fields_set={"interval_seconds"},
        now=due,
    )
    assert patched["interval_seconds"] == 3600
    assert patched["next_run_at"] != claimed_next
    patched_next = patched["next_run_at"]
    release.set()
    await running
    finished = get_schedule("ten_patch", created["id"])
    assert finished["run_count"] == 1
    assert finished["interval_seconds"] == 3600
    assert finished["next_run_at"] == patched_next
    assert finished["next_run_at"] != claimed_next


def test_impossible_cron_returns_validation_error() -> None:
    with pytest.raises(ScheduleValidationError, match="no matching run"):
        compute_next_run(cron_expr="0 0 31 2 *", tz_name="UTC")
    with _client() as client:
        tenant = _create_tenant(client, "Impossible Cron")
        resp = client.post(
            "/api/v1/schedules",
            headers=_headers(tenant["api_key"]),
            json={
                "name": "feb-31",
                "goal": "Never fires",
                "cron_expr": "0 0 31 2 *",
                "timezone": "UTC",
            },
        )
        assert resp.status_code == 422, resp.text
