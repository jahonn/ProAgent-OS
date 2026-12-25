"""Opt-in restart recovery for interrupted background tasks."""

from __future__ import annotations

import json
import time
from typing import Any, Dict, Optional

import pytest
from fastapi.testclient import TestClient

from proagent_os.config import Settings, get_settings
from proagent_os.db import dumps, get_db, new_id, utcnow
from proagent_os.main import create_app
from proagent_os.services import reset_services

ADMIN = {"Authorization": "Bearer test-admin-key"}


def _headers(api_key: str) -> dict:
    return {"Authorization": f"Bearer {api_key}"}


def _create_tenant(client: TestClient, name: str = "Recovery Co") -> dict:
    resp = client.post("/api/v1/tenants", headers=ADMIN, json={"name": name, "tone": "concise"})
    assert resp.status_code == 200, resp.text
    return resp.json()


def _enable_recovery(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PROAGENT_BG_RECOVERY_ENABLED", "true")
    get_settings.cache_clear()
    reset_services()


def _wait_for_status(
    client: TestClient,
    headers: dict,
    task_id: str,
    wanted: set[str],
    *,
    timeout_s: float = 8.0,
) -> dict:
    deadline = time.monotonic() + timeout_s
    last: dict = {}
    while time.monotonic() < deadline:
        resp = client.get(f"/api/v1/tasks/{task_id}", headers=headers)
        assert resp.status_code == 200, resp.text
        last = resp.json()
        if str(last.get("status") or "") in wanted:
            return last
        time.sleep(0.05)
    raise AssertionError(f"task {task_id} stayed at {last.get('status')!r}, wanted {wanted}")


def _insert_conversation(tenant_id: str, title: str = "recover") -> str:
    conversation_id = new_id("conv")
    get_db().insert(
        "conversations",
        {
            "id": conversation_id,
            "tenant_id": tenant_id,
            "title": title,
            "created_at": utcnow(),
        },
    )
    return conversation_id


def _insert_task(
    tenant_id: str,
    *,
    status: str,
    conversation_id: str,
    input_text: str = "Summarize conversion risks from the private KB",
    plan: Any = None,
    trace: Any = None,
    result: str = "",
    checkpoint: Optional[Dict[str, Any]] = None,
) -> str:
    task_id = new_id("task")
    now = utcnow()
    get_db().insert(
        "tasks",
        {
            "id": task_id,
            "tenant_id": tenant_id,
            "conversation_id": conversation_id,
            "session_id": "",
            "status": status,
            "input": input_text,
            "plan_json": dumps(plan if plan is not None else []),
            "result": result,
            "trace_json": dumps(trace if trace is not None else []),
            "hitl_checkpoint_json": dumps(checkpoint or {}),
            "created_at": now,
            "updated_at": now,
        },
    )
    return task_id


def _insert_job(
    tenant_id: str,
    task_id: str,
    conversation_id: str,
    *,
    status: str = "queued",
    input_text: str = "Summarize conversion risks from the private KB",
    owner_id: str = "",
    lease_expires_at: str = "",
) -> None:
    now = utcnow()
    get_db().insert(
        "background_jobs",
        {
            "task_id": task_id,
            "tenant_id": tenant_id,
            "conversation_id": conversation_id,
            "input_text": input_text,
            "session_id": "",
            "output_schema_json": "",
            "output_schema_name": "",
            "bypass_cache": 0,
            "status": status,
            "owner_id": owner_id,
            "fence_token": 1 if owner_id else 0,
            "lease_expires_at": lease_expires_at,
            "recovery_action": "",
            "recovery_reason": "",
            "created_at": now,
            "updated_at": now,
        },
    )


def _job(task_id: str) -> dict:
    row = get_db().fetchone("SELECT * FROM background_jobs WHERE task_id=?", (task_id,))
    assert row is not None
    return row


def _task(task_id: str) -> dict:
    row = get_db().fetchone("SELECT * FROM tasks WHERE id=?", (task_id,))
    assert row is not None
    return row


def _audit_types(task_id: str) -> list[str]:
    rows = get_db().fetchall(
        "SELECT event_type FROM task_audit_events WHERE task_id=? ORDER BY created_at",
        (task_id,),
    )
    return [str(row["event_type"]) for row in rows]


def test_recovery_flag_defaults_off() -> None:
    assert get_settings().bg_recovery_enabled is False
    assert Settings.model_fields["bg_recovery_enabled"].default is False
    assert get_settings().bg_recovery_lease_ttl_s == 60.0


def test_migration_0033_background_jobs_table() -> None:
    db = get_db()
    names = {row["name"] for row in db.fetchall("SELECT name FROM sqlite_master")}
    assert "background_jobs" in names
    cols = {row["name"] for row in db.fetchall("PRAGMA table_info(background_jobs)")}
    assert cols == {
        "task_id",
        "tenant_id",
        "conversation_id",
        "input_text",
        "session_id",
        "output_schema_json",
        "output_schema_name",
        "bypass_cache",
        "status",
        "owner_id",
        "fence_token",
        "lease_expires_at",
        "recovery_action",
        "recovery_reason",
        "created_at",
        "updated_at",
    }
    versions = [
        row["version"]
        for row in db.fetchall("SELECT version FROM schema_migrations ORDER BY version")
    ]
    assert versions[-1] == 33
    assert (
        db.fetchone("SELECT name FROM schema_migrations WHERE version=33")["name"]
        == "0033_background_jobs"
    )


def test_default_off_does_not_persist_jobs_or_recover_leftovers() -> None:
    with TestClient(create_app()) as client:
        tenant = _create_tenant(client, "Recovery Off Co")
        headers = _headers(tenant["api_key"])
        resp = client.post(
            "/api/v1/tasks",
            headers=headers,
            json={
                "input": "Summarize conversion risks from the private KB",
                "background": True,
            },
        )
        assert resp.status_code == 202, resp.text
        task_id = resp.json()["task_id"]
        _wait_for_status(client, headers, task_id, {"completed", "failed", "awaiting_human"})
        jobs = get_db().fetchall("SELECT task_id FROM background_jobs")
        assert jobs == []

        conversation_id = _insert_conversation(tenant["id"])
        leftover = _insert_task(tenant["id"], status="queued", conversation_id=conversation_id)
        _insert_job(tenant["id"], leftover, conversation_id, status="queued")

    with TestClient(create_app()) as client:
        row = _task(leftover)
        assert row["status"] == "queued"
        fetched = client.get(f"/api/v1/tasks/{leftover}", headers=headers)
        assert fetched.status_code == 200, fetched.text
        assert fetched.json()["status"] == "queued"


def test_recovery_requeues_interrupted_queued_job(monkeypatch: pytest.MonkeyPatch) -> None:
    with TestClient(create_app()) as client:
        tenant = _create_tenant(client, "Queued Recover Co")
        headers = _headers(tenant["api_key"])
        conversation_id = _insert_conversation(tenant["id"])
        task_id = _insert_task(tenant["id"], status="queued", conversation_id=conversation_id)
        _insert_job(tenant["id"], task_id, conversation_id, status="queued")

    _enable_recovery(monkeypatch)
    with TestClient(create_app()) as client:
        body = _wait_for_status(client, headers, task_id, {"completed", "failed", "awaiting_human"})
        assert body["status"] == "completed"
        assert "task.background_requeued" in _audit_types(task_id)
        assert _job(task_id)["recovery_action"] in {"", "requeue"}
        assert _job(task_id)["status"] == "done"


def test_recovery_requeues_running_task_with_no_progress(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with TestClient(create_app()) as client:
        tenant = _create_tenant(client, "No Progress Co")
        headers = _headers(tenant["api_key"])
        conversation_id = _insert_conversation(tenant["id"])
        task_id = _insert_task(tenant["id"], status="running", conversation_id=conversation_id)
        _insert_job(tenant["id"], task_id, conversation_id, status="running")

    _enable_recovery(monkeypatch)
    with TestClient(create_app()) as client:
        body = _wait_for_status(client, headers, task_id, {"completed", "failed"})
        assert body["status"] == "completed"
        assert "task.background_requeued" in _audit_types(task_id)


def test_recovery_fails_closed_when_plan_already_persisted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with TestClient(create_app()) as client:
        tenant = _create_tenant(client, "Plan Progress Co")
        headers = _headers(tenant["api_key"])
        conversation_id = _insert_conversation(tenant["id"])
        task_id = _insert_task(
            tenant["id"],
            status="running",
            conversation_id=conversation_id,
            plan={"steps": [{"agent": "researcher", "goal": "already planned"}], "summary": "x"},
        )
        _insert_job(tenant["id"], task_id, conversation_id, status="running")

    _enable_recovery(monkeypatch)
    with TestClient(create_app()) as client:
        fetched = client.get(f"/api/v1/tasks/{task_id}", headers=headers)
        assert fetched.status_code == 200, fetched.text
        body = fetched.json()
        assert body["status"] == "failed"
        assert "duplicate side effects" in str(body.get("result") or "")
        assert "task.background_failed_closed" in _audit_types(task_id)
        assert _job(task_id)["status"] == "failed_closed"


def test_recovery_leaves_awaiting_human_unchanged(monkeypatch: pytest.MonkeyPatch) -> None:
    with TestClient(create_app()) as client:
        tenant = _create_tenant(client, "HITL Pause Co")
        headers = _headers(tenant["api_key"])
        conversation_id = _insert_conversation(tenant["id"])
        task_id = _insert_task(
            tenant["id"],
            status="awaiting_human",
            conversation_id=conversation_id,
            result="paused",
        )
        _insert_job(tenant["id"], task_id, conversation_id, status="running")

    _enable_recovery(monkeypatch)
    with TestClient(create_app()) as client:
        fetched = client.get(f"/api/v1/tasks/{task_id}", headers=headers)
        assert fetched.status_code == 200, fetched.text
        assert fetched.json()["status"] == "awaiting_human"
        assert _task(task_id)["status"] == "awaiting_human"
        assert "task.background_recovery_skipped" in _audit_types(task_id)


def test_recovery_fails_closed_on_started_hitl_receipt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with TestClient(create_app()) as client:
        tenant = _create_tenant(client, "Started Receipt Co")
        headers = _headers(tenant["api_key"])
        conversation_id = _insert_conversation(tenant["id"])
        task_id = _insert_task(tenant["id"], status="running", conversation_id=conversation_id)
        _insert_job(tenant["id"], task_id, conversation_id, status="running")
        now = utcnow()
        get_db().insert(
            "hitl_execute_receipts",
            {
                "id": new_id("rcpt"),
                "tenant_id": tenant["id"],
                "task_id": task_id,
                "tool_call_id": "call_1",
                "tool_name": "clock",
                "args_hash": "abc",
                "fingerprint": "fp-started-" + task_id,
                "status": "started",
                "observation_json": "{}",
                "error": "",
                "created_at": now,
                "updated_at": now,
            },
        )

    _enable_recovery(monkeypatch)
    with TestClient(create_app()) as client:
        fetched = client.get(f"/api/v1/tasks/{task_id}", headers=headers)
        assert fetched.status_code == 200, fetched.text
        body = fetched.json()
        assert body["status"] == "failed"
        assert "interrupted_hitl_execute_started" in str(body.get("result") or "")
        receipts = get_db().fetchall(
            "SELECT status FROM hitl_execute_receipts WHERE task_id=?",
            (task_id,),
        )
        assert [row["status"] for row in receipts] == ["started"]


def test_recovery_leaves_finished_receipt_for_hitl_resume(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with TestClient(create_app()) as client:
        tenant = _create_tenant(client, "Finished Receipt Co")
        headers = _headers(tenant["api_key"])
        conversation_id = _insert_conversation(tenant["id"])
        checkpoint = {
            "v": 1,
            "conversation_id": conversation_id,
            "input_text": "Summarize conversion risks from the private KB",
            "plan": {"steps": [{"agent": "researcher", "goal": "resume"}], "summary": "x"},
        }
        task_id = _insert_task(
            tenant["id"],
            status="running",
            conversation_id=conversation_id,
            plan=checkpoint["plan"],
            checkpoint=checkpoint,
        )
        _insert_job(tenant["id"], task_id, conversation_id, status="running")
        now = utcnow()
        get_db().insert(
            "hitl_execute_receipts",
            {
                "id": new_id("rcpt"),
                "tenant_id": tenant["id"],
                "task_id": task_id,
                "tool_call_id": "call_1",
                "tool_name": "clock",
                "args_hash": "abc",
                "fingerprint": "fp-ok-" + task_id,
                "status": "succeeded",
                "observation_json": dumps({"ok": True}),
                "error": "",
                "created_at": now,
                "updated_at": now,
            },
        )

    _enable_recovery(monkeypatch)
    with TestClient(create_app()) as client:
        fetched = client.get(f"/api/v1/tasks/{task_id}", headers=headers)
        assert fetched.status_code == 200, fetched.text
        assert fetched.json()["status"] == "running"
        assert _job(task_id)["status"] == "skipped_hitl"
        receipts = get_db().fetchall(
            "SELECT status FROM hitl_execute_receipts WHERE task_id=?",
            (task_id,),
        )
        assert [row["status"] for row in receipts] == ["succeeded"]


def test_recovery_honors_durable_cancel(monkeypatch: pytest.MonkeyPatch) -> None:
    with TestClient(create_app()) as client:
        tenant = _create_tenant(client, "Cancel Recover Co")
        headers = _headers(tenant["api_key"])
        conversation_id = _insert_conversation(tenant["id"])
        task_id = _insert_task(tenant["id"], status="queued", conversation_id=conversation_id)
        _insert_job(tenant["id"], task_id, conversation_id, status="queued")
        get_db().insert(
            "task_cancellations",
            {
                "tenant_id": tenant["id"],
                "task_id": task_id,
                "requested_at": utcnow(),
                "canceled_at": "",
                "reason": "operator cancel",
                "requested_by": "tester",
            },
        )

    _enable_recovery(monkeypatch)
    with TestClient(create_app()) as client:
        fetched = client.get(f"/api/v1/tasks/{task_id}", headers=headers)
        assert fetched.status_code == 200, fetched.text
        assert fetched.json()["status"] == "canceled"


def test_enabled_submit_persists_job_and_completes(monkeypatch: pytest.MonkeyPatch) -> None:
    _enable_recovery(monkeypatch)
    with TestClient(create_app()) as client:
        tenant = _create_tenant(client, "Enabled Submit Co")
        headers = _headers(tenant["api_key"])
        resp = client.post(
            "/api/v1/tasks",
            headers=headers,
            json={
                "input": "Summarize conversion risks from the private KB",
                "background": True,
            },
        )
        assert resp.status_code == 202, resp.text
        task_id = resp.json()["task_id"]
        body = _wait_for_status(client, headers, task_id, {"completed", "failed", "awaiting_human"})
        assert body["status"] == "completed"
        job = _job(task_id)
        assert job["status"] == "done"
        assert job["input_text"] == "Summarize conversion risks from the private KB"


def test_refused_lease_claim_does_not_run_or_release(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _enable_recovery(monkeypatch)
    monkeypatch.setattr(
        "proagent_os.harness.background_recovery.claim_background_job",
        lambda *args, **kwargs: 0,
    )
    with TestClient(create_app()) as client:
        tenant = _create_tenant(client, "Claim Refused Co")
        headers = _headers(tenant["api_key"])
        resp = client.post(
            "/api/v1/tasks",
            headers=headers,
            json={
                "input": "Summarize conversion risks from the private KB",
                "background": True,
            },
        )
        assert resp.status_code == 202, resp.text
        task_id = resp.json()["task_id"]
        time.sleep(0.4)
        fetched = client.get(f"/api/v1/tasks/{task_id}", headers=headers)
        assert fetched.status_code == 200, fetched.text
        assert fetched.json()["status"] == "queued"
        job = _job(task_id)
        assert job["status"] == "queued"
        assert str(job.get("owner_id") or "") == ""
        assert _task(task_id)["status"] == "queued"


def test_recovery_retries_after_remote_lease_expires(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from datetime import datetime, timedelta, timezone

    with TestClient(create_app()) as client:
        tenant = _create_tenant(client, "Remote Lease Co")
        headers = _headers(tenant["api_key"])
        conversation_id = _insert_conversation(tenant["id"])
        task_id = _insert_task(tenant["id"], status="queued", conversation_id=conversation_id)
        expires = (datetime.now(timezone.utc) + timedelta(seconds=1.5)).isoformat()
        _insert_job(
            tenant["id"],
            task_id,
            conversation_id,
            status="queued",
            owner_id="other-host:4242:crashed",
            lease_expires_at=expires,
        )

    monkeypatch.setenv("PROAGENT_BG_RECOVERY_LEASE_TTL_S", "1")
    _enable_recovery(monkeypatch)
    with TestClient(create_app()) as client:
        first = client.get(f"/api/v1/tasks/{task_id}", headers=headers)
        assert first.status_code == 200, first.text
        assert first.json()["status"] == "queued"
        body = _wait_for_status(
            client, headers, task_id, {"completed", "failed"}, timeout_s=8.0
        )
        assert body["status"] == "completed"
        assert "task.background_requeued" in _audit_types(task_id)


def test_recovery_inserts_user_turn_when_conversation_repeats_text(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    prompt = "Summarize conversion risks from the private KB"
    with TestClient(create_app()) as client:
        tenant = _create_tenant(client, "Repeat Prompt Co")
        headers = _headers(tenant["api_key"])
        conversation_id = _insert_conversation(tenant["id"])
        get_db().insert(
            "messages",
            {
                "id": new_id("msg"),
                "conversation_id": conversation_id,
                "role": "user",
                "content": prompt,
                "meta_json": dumps({}),
                "created_at": utcnow(),
            },
        )
        task_id = _insert_task(
            tenant["id"],
            status="queued",
            conversation_id=conversation_id,
            input_text=prompt,
        )
        _insert_job(
            tenant["id"],
            task_id,
            conversation_id,
            status="queued",
            input_text=prompt,
        )

    _enable_recovery(monkeypatch)
    with TestClient(create_app()) as client:
        body = _wait_for_status(client, headers, task_id, {"completed", "failed"})
        assert body["status"] == "completed"
        rows = get_db().fetchall(
            "SELECT role, content, meta_json FROM messages WHERE conversation_id=? "
            "ORDER BY created_at ASC",
            (conversation_id,),
        )
        user_rows = [row for row in rows if row["role"] == "user" and row["content"] == prompt]
        assert len(user_rows) == 2
        stamped = []
        for row in user_rows:
            meta = json.loads(row["meta_json"] or "{}")
            if str(meta.get("task_id") or "") == task_id:
                stamped.append(row)
        assert len(stamped) == 1


def test_live_lease_is_not_stolen(monkeypatch: pytest.MonkeyPatch) -> None:
    with TestClient(create_app()) as client:
        tenant = _create_tenant(client, "Live Lease Co")
        headers = _headers(tenant["api_key"])
        conversation_id = _insert_conversation(tenant["id"])
        task_id = _insert_task(tenant["id"], status="queued", conversation_id=conversation_id)
        # Current pytest process is alive, so recovery must skip this owner.
        import os
        import socket
        from datetime import datetime, timedelta, timezone

        owner = f"{socket.gethostname()}:{os.getpid()}:livelease"
        expires = (datetime.now(timezone.utc) + timedelta(seconds=120)).isoformat()
        _insert_job(
            tenant["id"],
            task_id,
            conversation_id,
            status="queued",
            owner_id=owner,
            lease_expires_at=expires,
        )

    _enable_recovery(monkeypatch)
    with TestClient(create_app()) as client:
        time.sleep(0.2)
        fetched = client.get(f"/api/v1/tasks/{task_id}", headers=headers)
        assert fetched.status_code == 200, fetched.text
        assert fetched.json()["status"] == "queued"
        assert _job(task_id)["status"] == "queued"
