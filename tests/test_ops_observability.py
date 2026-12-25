"""Prometheus /metrics, Kubernetes probes, and opt-in SQLite admin ops."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from proagent_os.config import get_settings
from proagent_os.db import get_db
from proagent_os.llm.mock import MOCK_HITL_DEMO_MARKER
from proagent_os.main import create_app
from proagent_os.observability.probes import set_draining
from proagent_os.observability.prometheus import reset_metrics
from proagent_os.ratelimit import reset_rate_limiter

ADMIN = {"Authorization": "Bearer test-admin-key"}
HITL_PROMPT = "Pause this run for human approval. " + MOCK_HITL_DEMO_MARKER


def _enable(monkeypatch: pytest.MonkeyPatch, **env: str) -> None:
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    get_settings.cache_clear()
    reset_rate_limiter()
    reset_metrics()
    set_draining(False)


def _client() -> TestClient:
    return TestClient(create_app())


def _create_tenant(client: TestClient, name: str = "Ops Co") -> dict:
    resp = client.post(
        "/api/v1/tenants",
        headers=ADMIN,
        json={"name": name, "tone": "concise"},
    )
    assert resp.status_code == 200, resp.text
    return resp.json()


def _auth(api_key: str) -> dict:
    return {"Authorization": f"Bearer {api_key}"}


def _metric_value(body: str, name: str, labels: str = "") -> float:
    needle = f"{name}{labels} "
    for line in body.splitlines():
        if line.startswith(needle):
            return float(line.split()[-1])
        if not labels and line.startswith(name + " ") and not line.startswith(name + "_"):
            return float(line.split()[-1])
    return 0.0


def test_metrics_default_off_returns_404() -> None:
    client = _client()
    resp = client.get("/metrics")
    assert resp.status_code == 404


def test_metrics_enabled_exposition_format(monkeypatch: pytest.MonkeyPatch) -> None:
    _enable(monkeypatch, PROAGENT_PROMETHEUS_METRICS_ENABLED="true")
    client = _client()
    health = client.get("/health")
    assert health.status_code == 200
    resp = client.get("/metrics")
    assert resp.status_code == 200, resp.text
    assert "text/plain" in resp.headers.get("content-type", "")
    assert "version=0.0.4" in resp.headers.get("content-type", "")
    body = resp.text
    for name, kind in (
        ("proagent_http_requests_total", "counter"),
        ("proagent_http_request_duration_seconds", "histogram"),
        ("proagent_tasks_total", "counter"),
        ("proagent_llm_tokens_total", "counter"),
        ("proagent_llm_cost_usd_total", "counter"),
        ("proagent_tool_calls_total", "counter"),
        ("proagent_hitl_decisions_total", "counter"),
        ("proagent_cache_events_total", "counter"),
        ("proagent_db_migrations_applied", "gauge"),
        ("proagent_process_uptime_seconds", "gauge"),
    ):
        assert f"# HELP {name} " in body
        assert f"# TYPE {name} {kind}" in body
    assert 'proagent_http_request_duration_seconds_bucket{le="0.005"}' in body
    assert 'proagent_http_request_duration_seconds_bucket{le="+Inf"}' in body
    assert "proagent_http_request_duration_seconds_sum " in body
    assert "proagent_http_request_duration_seconds_count " in body
    assert _metric_value(body, "proagent_db_migrations_applied") >= 1
    assert _metric_value(body, "proagent_process_uptime_seconds") >= 0
    assert 'route="/health"' in body
    assert "status_class=\"2xx\"" in body


def test_metrics_optional_bearer_token(monkeypatch: pytest.MonkeyPatch) -> None:
    _enable(
        monkeypatch,
        PROAGENT_PROMETHEUS_METRICS_ENABLED="true",
        PROAGENT_PROMETHEUS_METRICS_TOKEN="metrics-secret-token",
    )
    client = _client()
    missing = client.get("/metrics")
    assert missing.status_code == 401
    wrong = client.get("/metrics", headers={"Authorization": "Bearer wrong-token"})
    assert wrong.status_code == 401
    ok = client.get(
        "/metrics",
        headers={"Authorization": "Bearer metrics-secret-token"},
    )
    assert ok.status_code == 200, ok.text
    assert "# TYPE proagent_http_requests_total counter" in ok.text


def test_metrics_unmatched_routes_do_not_explode_cardinality(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _enable(monkeypatch, PROAGENT_PROMETHEUS_METRICS_ENABLED="true")
    client = _client()
    for path in ("/scan-aaa", "/scan-bbb", "/scan-ccc/../x", "/wp-admin"):
        resp = client.get(path)
        assert resp.status_code == 404
    body = client.get("/metrics").text
    unmatched = [
        line
        for line in body.splitlines()
        if line.startswith("proagent_http_requests_total{") and 'route="unmatched"' in line
    ]
    assert unmatched
    assert 'route="/scan-aaa"' not in body
    assert 'route="/scan-bbb"' not in body
    assert 'route="/wp-admin"' not in body
    templates = {
        line.split('route="', 1)[1].split('"', 1)[0]
        for line in body.splitlines()
        if line.startswith("proagent_http_requests_total{")
    }
    assert "unmatched" in templates
    assert all(
        item == "unmatched" or item.startswith("/")
        for item in templates
    )
    assert not any(item.startswith("/scan-") or item == "/wp-admin" for item in templates)


def test_metrics_escape_label_values() -> None:
    from proagent_os.observability.prometheus import escape_label_value

    assert escape_label_value('a\\b"c\nd') == 'a\\\\b\\"c\\nd'


def test_task_llm_tool_cache_hitl_counters(monkeypatch: pytest.MonkeyPatch) -> None:
    _enable(
        monkeypatch,
        PROAGENT_PROMETHEUS_METRICS_ENABLED="true",
        PROAGENT_RESPONSE_CACHE_ENABLED="true",
    )
    client = _client()
    tenant = _create_tenant(client, "Metrics Run")
    headers = _auth(tenant["api_key"])
    policy = client.put(
        "/api/v1/cache/policy",
        headers=headers,
        json={"enabled": True, "semantic_enabled": False},
    )
    assert policy.status_code == 200, policy.text

    first = client.post(
        "/api/v1/tasks",
        headers=headers,
        json={"input": "Summarize conversion risks from the private KB"},
    )
    assert first.status_code == 200, first.text
    assert first.json()["status"] == "completed"

    second = client.post(
        "/api/v1/tasks",
        headers=headers,
        json={"input": "Summarize conversion risks from the private KB"},
    )
    assert second.status_code == 200, second.text

    paused = client.post(
        "/api/v1/tasks",
        headers=headers,
        json={"input": HITL_PROMPT},
    )
    assert paused.status_code == 200, paused.text
    assert paused.json()["status"] == "awaiting_human"
    task_id = paused.json()["task_id"]
    resumed = client.post(
        f"/api/v1/tasks/{task_id}/resume",
        headers=headers,
        json={"note": "ok"},
    )
    assert resumed.status_code == 200, resumed.text

    rejected_pause = client.post(
        "/api/v1/tasks",
        headers=headers,
        json={"input": HITL_PROMPT},
    )
    assert rejected_pause.status_code == 200, rejected_pause.text
    reject = client.post(
        f"/api/v1/tasks/{rejected_pause.json()['task_id']}/reject",
        headers=headers,
        json={"note": "no"},
    )
    assert reject.status_code == 200, reject.text

    body = client.get("/metrics").text
    assert 'proagent_tasks_total{status="completed"}' in body
    assert 'proagent_tasks_total{status="awaiting_human"}' in body
    assert _metric_value(body, "proagent_llm_tokens_total", '{type="input"}') > 0
    assert _metric_value(body, "proagent_llm_tokens_total", '{type="output"}') > 0
    assert _metric_value(body, "proagent_llm_cost_usd_total") >= 0
    assert 'proagent_tool_calls_total{outcome="ok"}' in body
    assert 'proagent_tool_calls_total{outcome="awaiting_approval"}' in body
    assert 'proagent_hitl_decisions_total{decision="approved"}' in body
    assert 'proagent_hitl_decisions_total{decision="rejected"}' in body
    assert 'proagent_cache_events_total{result="miss"}' in body
    assert 'proagent_cache_events_total{result="hit"}' in body
    assert 'route="/api/v1/tasks"' in body
    assert 'route="/api/v1/tasks/{task_id}/resume"' in body


def test_healthz_readyz_and_legacy_health() -> None:
    client = _client()
    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"

    live = client.get("/healthz")
    assert live.status_code == 200, live.text
    live_body = live.json()
    assert live_body["status"] == "ok"
    assert live_body["draining"] is False
    assert live_body["uptime_seconds"] >= 0

    ready = client.get("/readyz")
    assert ready.status_code == 200, ready.text
    ready_body = ready.json()
    assert ready_body["status"] == "ready"
    assert ready_body["checks"]["draining"]["ok"] is True
    assert ready_body["checks"]["database"]["ok"] is True
    assert ready_body["checks"]["migrations"]["ok"] is True


def test_healthz_readyz_draining_returns_503() -> None:
    client = _client()
    set_draining(True)
    try:
        live = client.get("/healthz")
        assert live.status_code == 503
        assert live.json()["draining"] is True
        ready = client.get("/readyz")
        assert ready.status_code == 503
        assert ready.json()["status"] == "not_ready"
        assert ready.json()["checks"]["draining"]["ok"] is False
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["status"] == "ok"
    finally:
        set_draining(False)


def test_readyz_database_error_returns_503(monkeypatch: pytest.MonkeyPatch) -> None:
    client = _client()

    def _boom() -> tuple[bool, str]:
        return False, "OperationalError"

    monkeypatch.setattr("proagent_os.observability.probes._database_ok", _boom)
    ready = client.get("/readyz")
    assert ready.status_code == 503
    body = ready.json()
    assert body["status"] == "not_ready"
    assert body["checks"]["database"]["ok"] is False
    health = client.get("/health")
    assert health.status_code == 200


def test_admin_ops_default_off_returns_404() -> None:
    client = _client()
    assert client.post("/api/v1/admin/ops/db/backup", headers=ADMIN).status_code == 404
    assert client.post("/api/v1/admin/ops/db/checkpoint", headers=ADMIN).status_code == 404
    assert client.get("/api/v1/admin/ops/db/backups", headers=ADMIN).status_code == 404
    assert client.post("/api/v1/admin/ops/db/backup").status_code == 404


def test_admin_ops_rbac_and_scoped_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    _enable(monkeypatch, PROAGENT_ADMIN_OPS_ENABLED="true")
    client = _client()
    tenant = _create_tenant(client, "Ops RBAC")
    tenant_headers = _auth(tenant["api_key"])

    denied = client.post("/api/v1/admin/ops/db/backup", headers=tenant_headers)
    assert denied.status_code == 403

    missing = client.post("/api/v1/admin/ops/db/backup")
    assert missing.status_code == 401

    scoped = client.post(
        "/api/v1/tenants/me/keys",
        headers=tenant_headers,
        json={"name": "ops-writer", "scopes": ["ops.write"]},
    )
    # Tenant roles do not carry ops.write, so a scoped key still cannot mint it
    # unless the role has the permission. Admin remains the ops principal.
    assert scoped.status_code in {200, 400, 403}

    reader = client.post(
        "/api/v1/tenants/me/keys",
        headers=tenant_headers,
        json={"name": "task-reader", "scopes": ["task.read"]},
    )
    assert reader.status_code == 200, reader.text
    scoped_denied = client.post(
        "/api/v1/admin/ops/db/backup",
        headers=_auth(reader.json()["api_key"]),
    )
    assert scoped_denied.status_code == 403

    allowed = client.post("/api/v1/admin/ops/db/backup", headers=ADMIN, json={})
    assert allowed.status_code == 200, allowed.text


def test_backup_filename_path_traversal_rejected(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    backup_dir = tmp_path / "backups"
    _enable(
        monkeypatch,
        PROAGENT_ADMIN_OPS_ENABLED="true",
        PROAGENT_BACKUP_DIR=str(backup_dir),
    )
    client = _client()
    for name in ("../escape.db", "..\\escape.db", "foo/bar.db", "a" * 121, "bad name.db"):
        resp = client.post(
            "/api/v1/admin/ops/db/backup",
            headers=ADMIN,
            json={"filename": name},
        )
        assert resp.status_code in {400, 422}, (name, resp.status_code, resp.text)
    leftovers = list(backup_dir.glob("*")) if backup_dir.exists() else []
    assert leftovers == []


def test_hot_backup_integrity_list_and_checkpoint(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    backup_dir = tmp_path / "ops-backups"
    _enable(
        monkeypatch,
        PROAGENT_ADMIN_OPS_ENABLED="true",
        PROAGENT_BACKUP_DIR=str(backup_dir),
    )
    client = _client()
    tenant = _create_tenant(client, "Backup Co")
    created = client.post(
        "/api/v1/admin/ops/db/backup",
        headers=ADMIN,
        json={"filename": "nightly.db"},
    )
    assert created.status_code == 200, created.text
    payload = created.json()
    assert payload["filename"] == "nightly.db"
    assert payload["size_bytes"] > 0
    assert payload["duration_ms"] >= 0
    assert payload["created_at"]
    backup_path = Path(payload["path"])
    assert backup_path.is_file()
    assert backup_path.resolve().parent == backup_dir.resolve()

    conn = sqlite3.connect(str(backup_path))
    try:
        row = conn.execute("PRAGMA integrity_check").fetchone()
        assert row is not None and row[0] == "ok"
        names = {
            item[0]
            for item in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")
        }
        assert "tenants" in names
        found = conn.execute(
            "SELECT id FROM tenants WHERE id=?", (tenant["id"],)
        ).fetchone()
        assert found is not None
    finally:
        conn.close()

    listed = client.get("/api/v1/admin/ops/db/backups", headers=ADMIN)
    assert listed.status_code == 200, listed.text
    files = listed.json()["backups"]
    assert any(item["filename"] == "nightly.db" for item in files)
    match = next(item for item in files if item["filename"] == "nightly.db")
    assert match["size_bytes"] == payload["size_bytes"]
    assert match["modified_at"]

    defaulted = client.post("/api/v1/admin/ops/db/backup", headers=ADMIN)
    assert defaulted.status_code == 200, defaulted.text
    assert defaulted.json()["filename"].startswith("proagent-backup-")
    assert defaulted.json()["filename"].endswith(".db")

    checkpoint = client.post(
        "/api/v1/admin/ops/db/checkpoint",
        headers=ADMIN,
        json={"mode": "PASSIVE"},
    )
    assert checkpoint.status_code == 200, checkpoint.text
    ckpt = checkpoint.json()
    assert ckpt["mode"] == "PASSIVE"
    assert "busy" in ckpt
    assert "log_frames" in ckpt
    assert "checkpointed_frames" in ckpt

    bad_mode = client.post(
        "/api/v1/admin/ops/db/checkpoint",
        headers=ADMIN,
        json={"mode": "DROP"},
    )
    assert bad_mode.status_code == 400


def test_backup_rejects_live_database_destination(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_path = Path(get_db().path)
    _enable(
        monkeypatch,
        PROAGENT_ADMIN_OPS_ENABLED="true",
        PROAGENT_BACKUP_DIR=str(db_path.parent),
    )
    client = _client()
    before = db_path.read_bytes()
    resp = client.post(
        "/api/v1/admin/ops/db/backup",
        headers=ADMIN,
        json={"filename": db_path.name},
    )
    assert resp.status_code == 400, resp.text
    assert db_path.read_bytes() == before
    listed = client.get("/api/v1/admin/ops/db/backups", headers=ADMIN)
    assert listed.status_code == 200, listed.text
    names = {item["filename"] for item in listed.json()["backups"]}
    assert db_path.name not in names


def test_concurrent_backups_same_filename(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from concurrent.futures import ThreadPoolExecutor

    backup_dir = tmp_path / "concurrent-backups"
    _enable(
        monkeypatch,
        PROAGENT_ADMIN_OPS_ENABLED="true",
        PROAGENT_BACKUP_DIR=str(backup_dir),
    )
    client = _client()

    def _once() -> int:
        resp = client.post(
            "/api/v1/admin/ops/db/backup",
            headers=ADMIN,
            json={"filename": "shared.db"},
        )
        return resp.status_code

    with ThreadPoolExecutor(max_workers=4) as pool:
        codes = list(pool.map(lambda _: _once(), range(4)))
    assert codes == [200, 200, 200, 200]
    backup_path = backup_dir / "shared.db"
    assert backup_path.is_file()
    leftovers = [path.name for path in backup_dir.iterdir() if path.name.endswith(".tmp")]
    assert leftovers == []
    conn = sqlite3.connect(str(backup_path))
    try:
        row = conn.execute("PRAGMA integrity_check").fetchone()
        assert row is not None and row[0] == "ok"
    finally:
        conn.close()


def test_backup_rejects_memory_database(monkeypatch: pytest.MonkeyPatch) -> None:
    _enable(monkeypatch, PROAGENT_ADMIN_OPS_ENABLED="true")
    client = _client()
    db = get_db()
    original = db.path
    db.path = Path(":memory:")
    monkeypatch.setattr(get_settings(), "db_path", ":memory:")
    try:
        resp = client.post("/api/v1/admin/ops/db/backup", headers=ADMIN, json={})
        assert resp.status_code == 400, resp.text
    finally:
        db.path = original
