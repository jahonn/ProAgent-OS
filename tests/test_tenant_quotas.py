"""Opt-in per-tenant daily/monthly token, cost, and task quotas."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any, Dict

import pytest
from fastapi.testclient import TestClient

from proagent_os.db import get_db, utcnow
from proagent_os.harness.audit import (
    EVENT_QUOTA_DELETED,
    EVENT_QUOTA_EXCEEDED,
    EVENT_QUOTA_UPDATED,
    list_tenant_audit_events,
)
from proagent_os.harness.quotas import (
    TenantQuotaExceeded,
    check_tenant_quota,
    get_tenant_quota,
    get_tenant_usage_summary,
    record_task_usage,
    upsert_tenant_quota,
)
from proagent_os.main import create_app
from proagent_os.migrations import apply_migrations
from proagent_os.rbac import Role

ADMIN = {"Authorization": "Bearer test-admin-key"}
TASK_INPUT = "Summarize conversion risks from the private KB"


def _client() -> TestClient:
    return TestClient(create_app())


def _headers(api_key: str, idempotency_key: str | None = None) -> dict:
    headers = {"Authorization": f"Bearer {api_key}"}
    if idempotency_key is not None:
        headers["Idempotency-Key"] = idempotency_key
    return headers


def _create(client: TestClient, name: str) -> dict:
    resp = client.post(
        "/api/v1/tenants",
        headers=ADMIN,
        json={"name": name, "tone": "concise"},
    )
    assert resp.status_code == 200, resp.text
    return resp.json()


def _set_role(client: TestClient, tenant_id: str, role: str) -> None:
    updated = client.put(
        f"/api/v1/tenants/{tenant_id}/role",
        headers=ADMIN,
        json={"role": role},
    )
    assert updated.status_code == 200, updated.text


def _run_task(client: TestClient, api_key: str, **payload: Any) -> Any:
    body = {"input": TASK_INPUT}
    body.update(payload)
    return client.post("/api/v1/tasks", headers=_headers(api_key), json=body)


def _insert_ledger(
    tenant_id: str,
    task_id: str,
    *,
    created_at: str,
    prompt_tokens: int = 10,
    completion_tokens: int = 5,
    total_tokens: int = 15,
    cost_usd: float = 0.01,
    status: str = "completed",
) -> None:
    get_db().insert(
        "tenant_usage_ledger",
        {
            "tenant_id": tenant_id,
            "task_id": task_id,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": total_tokens,
            "cost_usd": cost_usd,
            "status": status,
            "created_at": created_at,
        },
    )


def _iso(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).isoformat()


def test_migration_0019_schema_and_idempotency() -> None:
    db = get_db()
    names = {row["name"] for row in db.fetchall("SELECT name FROM sqlite_master")}
    assert "tenant_quotas" in names
    assert "tenant_usage_ledger" in names
    quota_cols = {row["name"] for row in db.fetchall("PRAGMA table_info(tenant_quotas)")}
    assert quota_cols == {
        "tenant_id",
        "daily_max_tokens",
        "monthly_max_tokens",
        "daily_max_cost_usd",
        "monthly_max_cost_usd",
        "daily_max_tasks",
        "monthly_max_tasks",
        "updated_at",
    }
    ledger_cols = {
        row["name"] for row in db.fetchall("PRAGMA table_info(tenant_usage_ledger)")
    }
    assert ledger_cols == {
        "id",
        "tenant_id",
        "task_id",
        "prompt_tokens",
        "completion_tokens",
        "total_tokens",
        "cost_usd",
        "status",
        "created_at",
        "cached_input_tokens",
        "cache_write_tokens",
    }
    indexes = {
        row["name"] for row in db.fetchall("PRAGMA index_list(tenant_usage_ledger)")
    }
    assert "idx_tenant_usage_ledger_tenant_created" in indexes
    assert "idx_tenant_usage_ledger_task" in indexes
    versions = [
        row["version"]
        for row in db.fetchall("SELECT version FROM schema_migrations ORDER BY version")
    ]
    assert versions[-1] == 29
    assert (
        db.fetchone("SELECT name FROM schema_migrations WHERE version=19")["name"]
        == "0019_tenant_quotas"
    )
    with db.connect() as conn:
        again = apply_migrations(conn)
    assert again == []


def test_zero_quota_default_meters_usage() -> None:
    with _client() as client:
        tenant = _create(client, "Quota Default Co")
        headers = _headers(tenant["api_key"])
        created = _run_task(client, tenant["api_key"])
        assert created.status_code == 200, created.text
        assert created.json()["status"] in {"completed", "awaiting_human"}

        quota = client.get("/api/v1/tenants/me/quota", headers=headers)
        assert quota.status_code == 200, quota.text
        body = quota.json()
        assert body["configured"] is False
        assert body["daily_max_tokens"] is None
        assert get_tenant_quota(tenant["id"]) is None

        usage = client.get("/api/v1/tenants/me/usage", headers=headers)
        assert usage.status_code == 200, usage.text
        summary = usage.json()
        assert summary["tenant_id"] == tenant["id"]
        assert summary["daily"]["tasks"] >= 1
        assert summary["monthly"]["tasks"] >= 1
        assert summary["daily"]["total_tokens"] > 0
        assert summary["daily"]["cost_usd"] >= 0.0
        assert summary["quota"] is None
        assert summary["remaining"]["daily_max_tasks"] is None


def test_quota_crud_validation_and_rbac() -> None:
    with _client() as client:
        tenant = _create(client, "Quota CRUD Co")
        headers = _headers(tenant["api_key"])

        empty = client.get("/api/v1/tenants/me/quota", headers=headers)
        assert empty.status_code == 200, empty.text
        assert empty.json()["configured"] is False

        saved = client.put(
            "/api/v1/tenants/me/quota",
            headers=headers,
            json={
                "daily_max_tokens": 1000,
                "monthly_max_tokens": 20000,
                "daily_max_cost_usd": 1.5,
                "monthly_max_cost_usd": 20.0,
                "daily_max_tasks": 5,
                "monthly_max_tasks": 50,
            },
        )
        assert saved.status_code == 200, saved.text
        stored = saved.json()
        assert stored["configured"] is True
        assert stored["daily_max_tokens"] == 1000
        assert stored["daily_max_cost_usd"] == 1.5
        assert stored["monthly_max_tasks"] == 50

        fetched = client.get("/api/v1/tenants/me/quota", headers=headers)
        assert fetched.status_code == 200, fetched.text
        assert fetched.json()["daily_max_tasks"] == 5

        for bad in (
            {"daily_max_tokens": 0},
            {"monthly_max_tokens": -1},
            {"daily_max_cost_usd": 0},
            {"monthly_max_cost_usd": -0.1},
            {"daily_max_tasks": 0},
            {"monthly_max_tasks": -3},
        ):
            rejected = client.put(
                "/api/v1/tenants/me/quota", headers=headers, json=bad
            )
            assert rejected.status_code == 422, rejected.text

        with pytest.raises(ValueError):
            upsert_tenant_quota(tenant["id"], daily_max_tokens=0)
        with pytest.raises(ValueError):
            upsert_tenant_quota(tenant["id"], daily_max_cost_usd=float("inf"))

        for role in (
            Role.TENANT_READONLY.value,
            Role.TENANT_RUNNER.value,
            Role.TENANT_APPROVER.value,
        ):
            _set_role(client, tenant["id"], role)
            denied_put = client.put(
                "/api/v1/tenants/me/quota",
                headers=headers,
                json={"daily_max_tasks": 2},
            )
            assert denied_put.status_code == 403, denied_put.text
            denied_delete = client.delete("/api/v1/tenants/me/quota", headers=headers)
            assert denied_delete.status_code == 403, denied_delete.text
            readable = client.get("/api/v1/tenants/me/quota", headers=headers)
            assert readable.status_code == 200, readable.text
            usage = client.get("/api/v1/tenants/me/usage", headers=headers)
            assert usage.status_code == 200, usage.text

        _set_role(client, tenant["id"], Role.TENANT_OPERATOR.value)
        deleted = client.delete("/api/v1/tenants/me/quota", headers=headers)
        assert deleted.status_code == 200, deleted.text
        assert deleted.json()["configured"] is False
        assert get_tenant_quota(tenant["id"]) is None


@pytest.mark.parametrize(
    "limit_field,metric,window,ledger",
    [
        ("daily_max_tasks", "tasks", "daily", {"tasks": 1}),
        ("monthly_max_tasks", "tasks", "monthly", {"tasks": 1}),
        ("daily_max_tokens", "tokens", "daily", {"total_tokens": 10}),
        ("monthly_max_tokens", "tokens", "monthly", {"total_tokens": 10}),
        ("daily_max_cost_usd", "cost_usd", "daily", {"cost_usd": 0.01}),
        ("monthly_max_cost_usd", "cost_usd", "monthly", {"cost_usd": 0.01}),
    ],
)
def test_quota_enforced_on_create_and_stream(
    limit_field: str,
    metric: str,
    window: str,
    ledger: Dict[str, Any],
) -> None:
    with _client() as client:
        tenant = _create(client, f"Quota {limit_field}")
        headers = _headers(tenant["api_key"])
        put = client.put(
            "/api/v1/tenants/me/quota",
            headers=headers,
            json={limit_field: 1 if metric == "tasks" else ledger.get("total_tokens") or ledger.get("cost_usd")},
        )
        assert put.status_code == 200, put.text

        if metric == "tasks":
            first = _run_task(client, tenant["api_key"])
            assert first.status_code == 200, first.text
        else:
            _insert_ledger(
                tenant["id"],
                "task_seed",
                created_at=utcnow(),
                total_tokens=int(ledger.get("total_tokens") or 0),
                cost_usd=float(ledger.get("cost_usd") or 0.0),
                prompt_tokens=int(ledger.get("total_tokens") or 0),
                completion_tokens=0,
            )

        sync = _run_task(client, tenant["api_key"])
        assert sync.status_code == 429, sync.text
        assert sync.headers.get("Retry-After")
        assert int(sync.headers["Retry-After"]) >= 1
        detail = sync.json()["detail"]
        assert detail["window"] == window
        assert detail["metric"] == metric

        background = _run_task(client, tenant["api_key"], background=True)
        assert background.status_code == 429, background.text
        assert background.headers.get("Retry-After")

        streamed = client.post(
            "/api/v1/tasks/stream",
            headers=headers,
            json={"input": TASK_INPUT},
        )
        assert streamed.status_code == 429, streamed.text
        assert streamed.headers.get("Retry-After")
        stream_detail = streamed.json()["detail"]
        assert stream_detail["window"] == window
        assert stream_detail["metric"] == metric


def test_idempotency_key_released_on_quota_429() -> None:
    with _client() as client:
        tenant = _create(client, "Quota Idem Co")
        headers = _headers(tenant["api_key"], "quota-retry-1")
        put = client.put(
            "/api/v1/tenants/me/quota",
            headers=_headers(tenant["api_key"]),
            json={"daily_max_tasks": 1},
        )
        assert put.status_code == 200, put.text
        first = _run_task(client, tenant["api_key"])
        assert first.status_code == 200, first.text

        blocked = client.post(
            "/api/v1/tasks",
            headers=headers,
            json={"input": TASK_INPUT},
        )
        assert blocked.status_code == 429, blocked.text
        rows = get_db().fetchall(
            "SELECT * FROM task_idempotency_keys WHERE tenant_id=?",
            (tenant["id"],),
        )
        assert rows == []

        raised = client.put(
            "/api/v1/tenants/me/quota",
            headers=_headers(tenant["api_key"]),
            json={"daily_max_tasks": 10},
        )
        assert raised.status_code == 200, raised.text
        retried = client.post(
            "/api/v1/tasks",
            headers=headers,
            json={"input": TASK_INPUT},
        )
        assert retried.status_code == 200, retried.text
        assert retried.headers.get("X-Idempotency-Replayed") == "false"

        deleted = client.delete(
            "/api/v1/tenants/me/quota",
            headers=_headers(tenant["api_key"]),
        )
        assert deleted.status_code == 200, deleted.text
        again = client.post(
            "/api/v1/tasks",
            headers=_headers(tenant["api_key"], "quota-retry-2"),
            json={"input": TASK_INPUT},
        )
        assert again.status_code == 200, again.text


def test_cross_tenant_isolation() -> None:
    with _client() as client:
        tenant_a = _create(client, "Quota Tenant A")
        tenant_b = _create(client, "Quota Tenant B")
        put = client.put(
            "/api/v1/tenants/me/quota",
            headers=_headers(tenant_a["api_key"]),
            json={"daily_max_tasks": 1},
        )
        assert put.status_code == 200, put.text
        first = _run_task(client, tenant_a["api_key"])
        assert first.status_code == 200, first.text
        blocked = _run_task(client, tenant_a["api_key"])
        assert blocked.status_code == 429, blocked.text

        other = _run_task(client, tenant_b["api_key"])
        assert other.status_code == 200, other.text
        usage_b = client.get(
            "/api/v1/tenants/me/usage", headers=_headers(tenant_b["api_key"])
        )
        assert usage_b.status_code == 200, usage_b.text
        summary_b = usage_b.json()
        assert summary_b["tenant_id"] == tenant_b["id"]
        assert summary_b["daily"]["tasks"] == 1
        usage_a = client.get(
            "/api/v1/tenants/me/usage", headers=_headers(tenant_a["api_key"])
        )
        assert usage_a.json()["daily"]["tasks"] == 1
        assert usage_a.json()["tenant_id"] == tenant_a["id"]


def test_audit_log_records_quota_events() -> None:
    with _client() as client:
        tenant = _create(client, "Quota Audit Co")
        headers = _headers(tenant["api_key"])
        put = client.put(
            "/api/v1/tenants/me/quota",
            headers=headers,
            json={"daily_max_tasks": 1},
        )
        assert put.status_code == 200, put.text
        first = _run_task(client, tenant["api_key"])
        assert first.status_code == 200, first.text
        blocked = _run_task(client, tenant["api_key"])
        assert blocked.status_code == 429, blocked.text
        deleted = client.delete("/api/v1/tenants/me/quota", headers=headers)
        assert deleted.status_code == 200, deleted.text

        events = list_tenant_audit_events(tenant["id"], limit=50)
        kinds = [event["event_type"] for event in events]
        assert EVENT_QUOTA_UPDATED in kinds
        assert EVENT_QUOTA_EXCEEDED in kinds
        assert EVENT_QUOTA_DELETED in kinds
        exceeded = next(
            event for event in events if event["event_type"] == EVENT_QUOTA_EXCEEDED
        )
        assert exceeded["details"]["window"] == "daily"
        assert exceeded["details"]["metric"] == "tasks"
        assert "limit" in exceeded["details"]
        assert "used" in exceeded["details"]


def test_time_window_rollover_with_backdated_rows() -> None:
    with _client() as client:
        tenant = _create(client, "Quota Window Co")
        now = datetime.now(timezone.utc)
        yesterday = now - timedelta(days=1)
        last_month = (now.replace(day=1) - timedelta(days=1)).replace(
            hour=12, minute=0, second=0, microsecond=0
        )
        _insert_ledger(
            tenant["id"],
            "task_yesterday",
            created_at=_iso(yesterday),
            total_tokens=50,
            prompt_tokens=40,
            completion_tokens=10,
            cost_usd=0.5,
        )
        _insert_ledger(
            tenant["id"],
            "task_last_month",
            created_at=_iso(last_month),
            total_tokens=80,
            prompt_tokens=60,
            completion_tokens=20,
            cost_usd=0.8,
        )

        summary = get_tenant_usage_summary(tenant["id"], now=now)
        assert summary["daily"]["tasks"] == 0
        assert summary["daily"]["total_tokens"] == 0
        if yesterday.month == now.month and yesterday.year == now.year:
            assert summary["monthly"]["tasks"] == 1
            assert summary["monthly"]["total_tokens"] == 50
        else:
            assert summary["monthly"]["tasks"] == 0
            assert summary["monthly"]["total_tokens"] == 0

        upsert_tenant_quota(tenant["id"], daily_max_tasks=1, daily_max_tokens=10)
        check_tenant_quota(tenant["id"], now=now)

        upsert_tenant_quota(tenant["id"], monthly_max_tasks=1)
        if yesterday.month == now.month and yesterday.year == now.year:
            with pytest.raises(TenantQuotaExceeded) as caught:
                check_tenant_quota(tenant["id"], now=now)
            assert caught.value.window == "monthly"
            assert caught.value.metric == "tasks"
            assert caught.value.retry_after_s >= 1
        else:
            check_tenant_quota(tenant["id"], now=now)

        last_month_only = get_tenant_usage_summary(tenant["id"], now=now)
        assert last_month_only["monthly"]["total_tokens"] != 80
        assert last_month_only["daily"]["total_tokens"] == 0


def test_resume_records_execution_delta_not_prior_tokens() -> None:
    from proagent_os.llm.mock import MOCK_HITL_DEMO_MARKER

    with _client() as client:
        tenant = _create(client, "Quota Resume Co")
        headers = _headers(tenant["api_key"])
        paused = client.post(
            "/api/v1/tasks",
            headers=headers,
            json={
                "input": "Pause this run for human approval before continuing. "
                + MOCK_HITL_DEMO_MARKER
            },
        )
        assert paused.status_code == 200, paused.text
        body = paused.json()
        if body.get("status") != "awaiting_human":
            pytest.skip("mock HITL pause did not trigger")
        after_pause = get_tenant_usage_summary(tenant["id"])
        pause_tokens = after_pause["daily"]["total_tokens"]
        assert after_pause["daily"]["tasks"] == 1
        resumed = client.post(
            f"/api/v1/tasks/{body['task_id']}/resume",
            headers=headers,
            json={},
        )
        assert resumed.status_code == 200, resumed.text
        after_resume = get_tenant_usage_summary(tenant["id"])
        assert after_resume["daily"]["tasks"] == 1
        assert after_resume["daily"]["total_tokens"] >= pause_tokens
        rows = get_db().fetchall(
            "SELECT total_tokens FROM tenant_usage_ledger WHERE tenant_id=? AND task_id=?",
            (tenant["id"], body["task_id"]),
        )
        assert len(rows) >= 2
        assert sum(int(row["total_tokens"]) for row in rows) == after_resume["daily"][
            "total_tokens"
        ]
        record_task_usage(
            tenant["id"],
            "task_manual",
            prompt_tokens=1,
            completion_tokens=1,
            total_tokens=2,
            cost_usd=0.0,
            status="completed",
        )
