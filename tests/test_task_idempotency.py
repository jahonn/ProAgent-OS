"""Stripe-style Idempotency-Key deduplication for POST /api/v1/tasks."""

from __future__ import annotations

import sqlite3
import threading
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List

import pytest
from fastapi.testclient import TestClient

from proagent_os.config import Settings, get_settings
from proagent_os.db import get_db, utcnow
from proagent_os.harness.idempotency import (
    CONFLICT_IN_PROGRESS_DETAIL,
    CONFLICT_PAYLOAD_DETAIL,
    STATUS_COMPLETED,
    STATUS_IN_PROGRESS,
    hash_create_request,
    resolve_idempotency_ttl_s,
    validate_idempotency_key,
)
from proagent_os.llm.mock import MOCK_HITL_DEMO_MARKER
from proagent_os.main import create_app
from proagent_os.migrations import apply_migrations
from proagent_os.services import get_services

ADMIN = {"Authorization": "Bearer test-admin-key"}
HITL_PROMPT = "Pause this run for human approval before continuing. " + MOCK_HITL_DEMO_MARKER
PERSON_SCHEMA = {
    "type": "object",
    "properties": {
        "name": {"type": "string"},
        "age": {"type": "integer"},
    },
    "required": ["name", "age"],
    "additionalProperties": False,
}


def _client(*, raise_server_exceptions: bool = True) -> TestClient:
    return TestClient(create_app(), raise_server_exceptions=raise_server_exceptions)


def _create_tenant(client: TestClient, name: str = "Idem Co") -> dict:
    resp = client.post("/api/v1/tenants", headers=ADMIN, json={"name": name, "tone": "concise"})
    assert resp.status_code == 200, resp.text
    return resp.json()


def _headers(api_key: str, idempotency_key: str | None = None) -> dict:
    headers = {"Authorization": f"Bearer {api_key}"}
    if idempotency_key is not None:
        headers["Idempotency-Key"] = idempotency_key
    return headers


def _task_count(tenant_id: str) -> int:
    row = get_db().fetchone(
        "SELECT COUNT(*) AS n FROM tasks WHERE tenant_id=?",
        (tenant_id,),
    )
    return int(row["n"] if row else 0)


def _idem_rows(tenant_id: str | None = None) -> List[Dict[str, Any]]:
    if tenant_id is None:
        return get_db().fetchall("SELECT * FROM task_idempotency_keys")
    return get_db().fetchall(
        "SELECT * FROM task_idempotency_keys WHERE tenant_id=?",
        (tenant_id,),
    )


def _spy_run_task(monkeypatch: pytest.MonkeyPatch) -> Dict[str, int]:
    calls = {"n": 0}
    original = get_services().orchestrator.run_task

    async def wrapped(*args: Any, **kwargs: Any) -> Any:
        calls["n"] += 1
        return await original(*args, **kwargs)

    monkeypatch.setattr(get_services().orchestrator, "run_task", wrapped)
    return calls


def test_migration_0017_schema_and_idempotency() -> None:
    db = get_db()
    cols = {row["name"]: row for row in db.fetchall("PRAGMA table_info(task_idempotency_keys)")}
    assert set(cols) == {
        "tenant_id",
        "idempotency_key",
        "request_hash",
        "status",
        "task_id",
        "http_status",
        "response_json",
        "created_at",
        "updated_at",
        "expires_at",
    }
    assert cols["tenant_id"]["pk"] == 1
    assert cols["idempotency_key"]["pk"] == 2
    assert cols["request_hash"]["notnull"] == 1
    assert cols["status"]["notnull"] == 1
    assert cols["task_id"]["dflt_value"] in {"''", ""}
    assert cols["http_status"]["dflt_value"] in {"200", "200"}
    indexes = {
        row["name"]
        for row in db.fetchall("PRAGMA index_list(task_idempotency_keys)")
    }
    assert "idx_task_idempotency_keys_expires_at" in indexes
    versions = [
        row["version"]
        for row in db.fetchall("SELECT version FROM schema_migrations ORDER BY version")
    ]
    assert versions[-1] == 30
    assert (
        db.fetchone("SELECT name FROM schema_migrations WHERE version=17")["name"]
        == "0017_task_idempotency"
    )
    with db.connect() as conn:
        again = apply_migrations(conn)
    assert again == []


def test_idempotency_ttl_clamp_and_invalid_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    assert resolve_idempotency_ttl_s() == 86400
    monkeypatch.setenv("PROAGENT_IDEMPOTENCY_TTL_S", "30")
    get_settings.cache_clear()
    assert get_settings().idempotency_ttl_s == 60
    monkeypatch.setenv("PROAGENT_IDEMPOTENCY_TTL_S", "9999999")
    get_settings.cache_clear()
    assert get_settings().idempotency_ttl_s == 604800
    monkeypatch.setenv("PROAGENT_IDEMPOTENCY_TTL_S", "not-a-number")
    get_settings.cache_clear()
    assert get_settings().idempotency_ttl_s == 86400
    monkeypatch.setenv("PROAGENT_IDEMPOTENCY_TTL_S", "")
    get_settings.cache_clear()
    assert get_settings().idempotency_ttl_s == 86400
    assert Settings.model_fields["idempotency_ttl_s"].default == 86400


def test_validate_idempotency_key_strips_and_rejects() -> None:
    assert validate_idempotency_key("  abc-123  ") == "abc-123"
    with pytest.raises(ValueError):
        validate_idempotency_key("   ")
    with pytest.raises(ValueError):
        validate_idempotency_key("x" * 256)
    with pytest.raises(ValueError):
        validate_idempotency_key("bad\nkey")
    with pytest.raises(ValueError):
        validate_idempotency_key("snowman-☃")


def test_fresh_request_runs_once_and_replay_skips_orchestrator(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = _client()
    tenant = _create_tenant(client)
    calls = _spy_run_task(monkeypatch)
    headers = _headers(tenant["api_key"], "retry-key-1")
    body = {"input": "Summarize conversion risks from the private KB"}

    first = client.post("/api/v1/tasks", headers=headers, json=body)
    assert first.status_code == 200, first.text
    assert first.headers.get("X-Idempotency-Replayed") == "false"
    assert first.headers.get("Idempotency-Key") == "retry-key-1"
    payload = first.json()
    assert payload["task_id"]
    assert payload["status"] == "completed"
    assert calls["n"] == 1

    second = client.post("/api/v1/tasks", headers=headers, json=body)
    assert second.status_code == 200, second.text
    assert second.headers.get("X-Idempotency-Replayed") == "true"
    assert second.headers.get("Idempotency-Key") == "retry-key-1"
    assert second.json() == payload
    assert second.json()["task_id"] == payload["task_id"]
    assert calls["n"] == 1
    assert _task_count(tenant["id"]) == 1
    rows = _idem_rows(tenant["id"])
    assert len(rows) == 1
    assert rows[0]["status"] == STATUS_COMPLETED
    assert rows[0]["task_id"] == payload["task_id"]
    assert rows[0]["http_status"] == 200


def test_same_key_different_payload_returns_409(monkeypatch: pytest.MonkeyPatch) -> None:
    client = _client()
    tenant = _create_tenant(client)
    calls = _spy_run_task(monkeypatch)
    headers = _headers(tenant["api_key"], "conflict-key")

    first = client.post(
        "/api/v1/tasks",
        headers=headers,
        json={"input": "first payload"},
    )
    assert first.status_code == 200, first.text
    assert calls["n"] == 1

    changed_input = client.post(
        "/api/v1/tasks",
        headers=headers,
        json={"input": "second payload"},
    )
    assert changed_input.status_code == 409, changed_input.text
    assert changed_input.json()["detail"] == CONFLICT_PAYLOAD_DETAIL

    changed_schema = client.post(
        "/api/v1/tasks",
        headers=headers,
        json={"input": "first payload", "output_schema": PERSON_SCHEMA},
    )
    assert changed_schema.status_code == 409, changed_schema.text
    assert changed_schema.json()["detail"] == CONFLICT_PAYLOAD_DETAIL
    assert calls["n"] == 1
    assert _task_count(tenant["id"]) == 1


def test_in_progress_same_key_returns_409() -> None:
    client = _client()
    tenant = _create_tenant(client)
    key = "in-flight-key"
    body = {"input": "hold this run"}
    request_hash = hash_create_request(
        input_text=body["input"],
        conversation_id=None,
        session_id=None,
        output_schema=None,
        output_schema_name=None,
    )
    now = utcnow()
    expires = (datetime.now(timezone.utc) + timedelta(hours=1)).isoformat()
    get_db().insert(
        "task_idempotency_keys",
        {
            "tenant_id": tenant["id"],
            "idempotency_key": key,
            "request_hash": request_hash,
            "status": STATUS_IN_PROGRESS,
            "task_id": "",
            "http_status": 200,
            "response_json": "",
            "created_at": now,
            "updated_at": now,
            "expires_at": expires,
        },
    )
    resp = client.post(
        "/api/v1/tasks",
        headers=_headers(tenant["api_key"], key),
        json=body,
    )
    assert resp.status_code == 409, resp.text
    assert resp.json()["detail"] == CONFLICT_IN_PROGRESS_DETAIL
    assert _task_count(tenant["id"]) == 0


def test_concurrent_in_flight_same_key_returns_409(monkeypatch: pytest.MonkeyPatch) -> None:
    client = _client()
    tenant = _create_tenant(client)
    started = threading.Event()
    release = threading.Event()
    original = get_services().orchestrator.run_task

    async def blocked(*args: Any, **kwargs: Any) -> Any:
        started.set()
        if not release.wait(timeout=10):
            raise TimeoutError("concurrent test did not release the first run")
        return await original(*args, **kwargs)

    monkeypatch.setattr(get_services().orchestrator, "run_task", blocked)
    headers = _headers(tenant["api_key"], "concurrent-key")
    body = {"input": "concurrent create"}
    first_holder: Dict[str, Any] = {}

    def _run_first() -> None:
        first_holder["resp"] = client.post("/api/v1/tasks", headers=headers, json=body)

    worker = threading.Thread(target=_run_first)
    worker.start()
    assert started.wait(timeout=10)
    second = client.post("/api/v1/tasks", headers=headers, json=body)
    release.set()
    worker.join(timeout=15)
    assert not worker.is_alive()
    first = first_holder["resp"]
    assert first.status_code == 200, first.text
    assert first.headers.get("X-Idempotency-Replayed") == "false"
    assert second.status_code == 409, second.text
    assert second.json()["detail"] == CONFLICT_IN_PROGRESS_DETAIL
    assert _task_count(tenant["id"]) == 1


def test_failed_first_attempt_releases_lock(monkeypatch: pytest.MonkeyPatch) -> None:
    client = _client(raise_server_exceptions=False)
    tenant = _create_tenant(client)
    original = get_services().orchestrator.run_task
    calls = {"n": 0}

    async def boom(*args: Any, **kwargs: Any) -> Any:
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("simulated orchestrator crash")
        return await original(*args, **kwargs)

    monkeypatch.setattr(get_services().orchestrator, "run_task", boom)
    headers = _headers(tenant["api_key"], "retry-after-crash")
    body = {"input": "retry after failure"}

    failed = client.post("/api/v1/tasks", headers=headers, json=body)
    assert failed.status_code == 500
    assert _idem_rows(tenant["id"]) == []

    retry = client.post("/api/v1/tasks", headers=headers, json=body)
    assert retry.status_code == 200, retry.text
    assert retry.headers.get("X-Idempotency-Replayed") == "false"
    assert retry.json()["task_id"]
    assert calls["n"] == 2
    assert _task_count(tenant["id"]) == 1


def test_expired_key_executes_fresh_task() -> None:
    client = _client()
    tenant = _create_tenant(client)
    headers = _headers(tenant["api_key"], "expired-key")
    body = {"input": "expire then rerun"}

    first = client.post("/api/v1/tasks", headers=headers, json=body)
    assert first.status_code == 200, first.text
    first_id = first.json()["task_id"]

    past = (datetime.now(timezone.utc) - timedelta(seconds=5)).isoformat()
    get_db().execute(
        "UPDATE task_idempotency_keys SET expires_at=? WHERE tenant_id=? AND idempotency_key=?",
        (past, tenant["id"], "expired-key"),
    )

    second = client.post("/api/v1/tasks", headers=headers, json=body)
    assert second.status_code == 200, second.text
    assert second.headers.get("X-Idempotency-Replayed") == "false"
    assert second.json()["task_id"] != first_id
    assert _task_count(tenant["id"]) == 2
    rows = _idem_rows(tenant["id"])
    assert len(rows) == 1
    assert rows[0]["task_id"] == second.json()["task_id"]
    assert rows[0]["status"] == STATUS_COMPLETED


def test_cross_tenant_same_key_runs_independently() -> None:
    client = _client()
    tenant_a = _create_tenant(client, "Tenant A")
    tenant_b = _create_tenant(client, "Tenant B")
    key = "shared-client-key"
    body = {"input": "tenant isolation"}

    first = client.post(
        "/api/v1/tasks",
        headers=_headers(tenant_a["api_key"], key),
        json=body,
    )
    second = client.post(
        "/api/v1/tasks",
        headers=_headers(tenant_b["api_key"], key),
        json=body,
    )
    assert first.status_code == 200, first.text
    assert second.status_code == 200, second.text
    assert first.headers.get("X-Idempotency-Replayed") == "false"
    assert second.headers.get("X-Idempotency-Replayed") == "false"
    assert first.json()["task_id"] != second.json()["task_id"]
    assert _task_count(tenant_a["id"]) == 1
    assert _task_count(tenant_b["id"]) == 1
    assert len(_idem_rows(tenant_a["id"])) == 1
    assert len(_idem_rows(tenant_b["id"])) == 1


@pytest.mark.parametrize(
    "bad_key",
    ["", "   ", "x" * 256, "line\nbreak", "tab\tkey"],
)
def test_invalid_key_returns_422(bad_key: str) -> None:
    client = _client()
    tenant = _create_tenant(client)
    resp = client.post(
        "/api/v1/tasks",
        headers=_headers(tenant["api_key"], bad_key),
        json={"input": "invalid key"},
    )
    assert resp.status_code == 422, resp.text
    assert _task_count(tenant["id"]) == 0
    assert _idem_rows(tenant["id"]) == []


def test_omitted_header_keeps_non_deduplicated_behavior(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = _client()
    tenant = _create_tenant(client)
    headers = _headers(tenant["api_key"])
    body = {"input": "no idempotency header"}
    seen_sql: List[str] = []
    real_connect = sqlite3.connect

    def tracing_connect(*args: Any, **kwargs: Any):
        conn = real_connect(*args, **kwargs)

        def _trace(sql: str) -> None:
            if sql and "task_idempotency_keys" in sql:
                seen_sql.append(sql)

        conn.set_trace_callback(_trace)
        return conn

    monkeypatch.setattr("proagent_os.db.sqlite3.connect", tracing_connect)

    first = client.post("/api/v1/tasks", headers=headers, json=body)
    second = client.post("/api/v1/tasks", headers=headers, json=body)
    assert first.status_code == 200, first.text
    assert second.status_code == 200, second.text
    assert "X-Idempotency-Replayed" not in first.headers
    assert "Idempotency-Key" not in first.headers
    assert first.json()["task_id"] != second.json()["task_id"]
    assert _task_count(tenant["id"]) == 2
    assert seen_sql == []
    assert _idem_rows() == []


def test_hitl_pause_replays_same_task() -> None:
    client = _client()
    tenant = _create_tenant(client)
    headers = _headers(tenant["api_key"], "hitl-key")
    body = {"input": HITL_PROMPT}

    first = client.post("/api/v1/tasks", headers=headers, json=body)
    assert first.status_code == 200, first.text
    payload = first.json()
    assert payload["status"] == "awaiting_human"
    assert first.headers.get("X-Idempotency-Replayed") == "false"

    second = client.post("/api/v1/tasks", headers=headers, json=body)
    assert second.status_code == 200, second.text
    assert second.headers.get("X-Idempotency-Replayed") == "true"
    assert second.json() == payload
    assert second.json()["task_id"] == payload["task_id"]
    assert _task_count(tenant["id"]) == 1


def test_unauthorized_or_invalid_request_does_not_write_idempotency_row() -> None:
    client = _client()
    tenant = _create_tenant(client)
    missing_auth = client.post(
        "/api/v1/tasks",
        headers={"Idempotency-Key": "unauth-key"},
        json={"input": "no bearer"},
    )
    assert missing_auth.status_code == 401
    invalid_schema = client.post(
        "/api/v1/tasks",
        headers=_headers(tenant["api_key"], "bad-schema-key"),
        json={"input": "bad schema", "output_schema_name": "only_name"},
    )
    assert invalid_schema.status_code == 422
    assert _idem_rows() == []
    assert _task_count(tenant["id"]) == 0


def test_stripped_key_is_accepted() -> None:
    client = _client()
    tenant = _create_tenant(client)
    first = client.post(
        "/api/v1/tasks",
        headers=_headers(tenant["api_key"], "  padded-key  "),
        json={"input": "strip the key"},
    )
    assert first.status_code == 200, first.text
    assert first.headers.get("Idempotency-Key") == "padded-key"
    second = client.post(
        "/api/v1/tasks",
        headers=_headers(tenant["api_key"], "padded-key"),
        json={"input": "strip the key"},
    )
    assert second.status_code == 200, second.text
    assert second.headers.get("X-Idempotency-Replayed") == "true"
    assert second.json()["task_id"] == first.json()["task_id"]
