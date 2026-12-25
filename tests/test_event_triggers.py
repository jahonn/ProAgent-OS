"""Opt-in per-tenant inbound webhook event triggers."""

from __future__ import annotations

import hashlib
import hmac
import json
import time
from typing import Any, Dict, Optional

import pytest
from fastapi.testclient import TestClient

from proagent_os.config import get_settings
from proagent_os.db import get_db
from proagent_os.harness.dlp import invalidate_policy_cache, upsert_policy
from proagent_os.main import create_app
from proagent_os.migrations import apply_migrations
from proagent_os.proactive.event_triggers import render_dot_template, sign_payload
from proagent_os.rbac import Role

ADMIN = {"Authorization": "Bearer test-admin-key"}


def _client() -> TestClient:
    return TestClient(create_app())


def _headers(api_key: str) -> dict:
    return {"Authorization": f"Bearer {api_key}"}


def _create(client: TestClient, name: str) -> dict:
    resp = client.post(
        "/api/v1/tenants",
        headers=ADMIN,
        json={"name": name, "tone": "concise"},
    )
    assert resp.status_code == 200, resp.text
    return resp.json()


def _enable(monkeypatch: pytest.MonkeyPatch, **extra: str) -> None:
    monkeypatch.setenv("PROAGENT_EVENT_TRIGGERS_ENABLED", "true")
    for key, value in extra.items():
        monkeypatch.setenv(key, value)
    get_settings.cache_clear()


def _trigger_body(**overrides: Any) -> Dict[str, Any]:
    body = {
        "name": "github-issues",
        "description": "Triage opened issues",
        "prompt_template": "Triage issue {{issue.title}} by {{sender.login}}",
        "event_filters": {"action": "opened", "issue.state": ["open", "reopened"]},
        "session_id_template": "gh-{{repository.name}}-{{issue.number}}",
        "execution_mode": "background",
        "cooldown_seconds": 0,
    }
    body.update(overrides)
    return body


def _sign(secret: str, body: bytes, *, prefix: bool = True) -> str:
    digest = sign_payload(secret, body)
    return f"sha256={digest}" if prefix else digest


def _hook(
    client: TestClient,
    trigger_id: str,
    payload: Any,
    secret: str,
    *,
    signature: Optional[str] = None,
    extra_headers: Optional[Dict[str, str]] = None,
    prefix: bool = True,
    raw_body: Optional[bytes] = None,
) -> Any:
    body = raw_body if raw_body is not None else json.dumps(payload).encode("utf-8")
    headers = {
        "Content-Type": "application/json",
        "X-ProAgent-Signature-256": signature
        if signature is not None
        else _sign(secret, body, prefix=prefix),
    }
    if extra_headers:
        headers.update(extra_headers)
    return client.post(f"/api/v1/hooks/{trigger_id}", content=body, headers=headers)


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
        if last.get("status") in wanted:
            return last
        time.sleep(0.05)
    raise AssertionError(f"task {task_id} stayed {last.get('status')}")


def test_migration_0032_schema_and_idempotency() -> None:
    db = get_db()
    names = {row["name"] for row in db.fetchall("SELECT name FROM sqlite_master")}
    assert "tenant_event_triggers" in names
    assert "event_trigger_deliveries" in names
    cols = {row["name"] for row in db.fetchall("PRAGMA table_info(tenant_event_triggers)")}
    assert cols == {
        "id",
        "tenant_id",
        "name",
        "description",
        "enabled",
        "signing_secret",
        "signature_header",
        "delivery_id_header",
        "event_filters_json",
        "prompt_template",
        "session_id_template",
        "execution_mode",
        "cooldown_seconds",
        "last_triggered_at",
        "created_at",
        "updated_at",
    }
    delivery_cols = {
        row["name"] for row in db.fetchall("PRAGMA table_info(event_trigger_deliveries)")
    }
    assert delivery_cols == {
        "id",
        "trigger_id",
        "tenant_id",
        "delivery_key",
        "status",
        "task_id",
        "http_status",
        "error_message",
        "payload_sha256",
        "created_at",
    }
    versions = [
        row["version"]
        for row in db.fetchall("SELECT version FROM schema_migrations ORDER BY version")
    ]
    assert versions[-1] == 32
    assert (
        db.fetchone("SELECT name FROM schema_migrations WHERE version=32")["name"]
        == "0032_event_triggers"
    )
    with db.connect() as conn:
        again = apply_migrations(conn)
    assert again == []


def test_default_off_returns_404_on_management_and_ingest() -> None:
    with _client() as client:
        tenant = _create(client, "Triggers Off Co")
        headers = _headers(tenant["api_key"])
        listed = client.get("/api/v1/triggers", headers=headers)
        assert listed.status_code == 404
        created = client.post("/api/v1/triggers", headers=headers, json=_trigger_body())
        assert created.status_code == 404
        ingest = client.post("/api/v1/hooks/trg_missing", content=b"{}")
        assert ingest.status_code == 404


def test_crud_secret_once_tenant_isolation_and_rbac(monkeypatch: pytest.MonkeyPatch) -> None:
    _enable(monkeypatch)
    with _client() as client:
        tenant = _create(client, "Triggers CRUD Co")
        other = _create(client, "Triggers Other Co")
        headers = _headers(tenant["api_key"])
        other_headers = _headers(other["api_key"])

        assert client.get("/api/v1/triggers", headers=ADMIN).status_code == 400

        created = client.post("/api/v1/triggers", headers=headers, json=_trigger_body())
        assert created.status_code == 200, created.text
        body = created.json()
        secret = body["signing_secret"]
        assert secret.startswith("trigsec_")
        assert body["hook_url"] == f"/api/v1/hooks/{body['id']}"
        trigger_id = body["id"]

        listed = client.get("/api/v1/triggers", headers=headers)
        assert listed.status_code == 200
        assert listed.json()["triggers"][0]["id"] == trigger_id
        assert "signing_secret" not in listed.json()["triggers"][0]

        fetched = client.get(f"/api/v1/triggers/{trigger_id}", headers=headers)
        assert fetched.status_code == 200
        assert "signing_secret" not in fetched.json()
        assert fetched.json()["name"] == "github-issues"

        patched = client.patch(
            f"/api/v1/triggers/{trigger_id}",
            headers=headers,
            json={"description": "Updated", "execution_mode": "sync"},
        )
        assert patched.status_code == 200, patched.text
        assert patched.json()["description"] == "Updated"
        assert patched.json()["execution_mode"] == "sync"
        assert "signing_secret" not in patched.json()

        isolated = client.get("/api/v1/triggers", headers=other_headers)
        assert isolated.status_code == 200
        assert isolated.json()["triggers"] == []
        cross = client.get(f"/api/v1/triggers/{trigger_id}", headers=other_headers)
        assert cross.status_code == 404

        rotated = client.post(
            f"/api/v1/triggers/{trigger_id}/rotate-secret",
            headers=headers,
        )
        assert rotated.status_code == 200, rotated.text
        new_secret = rotated.json()["signing_secret"]
        assert new_secret.startswith("trigsec_")
        assert new_secret != secret
        after = client.get(f"/api/v1/triggers/{trigger_id}", headers=headers)
        assert "signing_secret" not in after.json()

        reader = client.post(
            "/api/v1/tenants/me/keys",
            headers=headers,
            json={"name": "trigger-reader", "scopes": ["triggers.read"]},
        )
        assert reader.status_code == 200, reader.text
        reader_headers = _headers(reader.json()["api_key"])
        assert client.get("/api/v1/triggers", headers=reader_headers).status_code == 200
        denied = client.post(
            "/api/v1/triggers",
            headers=reader_headers,
            json=_trigger_body(name="other-hook"),
        )
        assert denied.status_code == 403

        no_scope = client.post(
            "/api/v1/tenants/me/keys",
            headers=headers,
            json={"name": "task-only", "scopes": ["task.read"]},
        )
        no_headers = _headers(no_scope.json()["api_key"])
        assert client.get("/api/v1/triggers", headers=no_headers).status_code == 403

        role = client.put(
            f"/api/v1/tenants/{tenant['id']}/role",
            headers=ADMIN,
            json={"role": Role.TENANT_READONLY.value},
        )
        assert role.status_code == 200, role.text
        readonly_headers = _headers(tenant["api_key"])
        assert client.get("/api/v1/triggers", headers=readonly_headers).status_code == 200
        blocked = client.patch(
            f"/api/v1/triggers/{trigger_id}",
            headers=readonly_headers,
            json={"enabled": False},
        )
        assert blocked.status_code == 403

        client.put(
            f"/api/v1/tenants/{tenant['id']}/role",
            headers=ADMIN,
            json={"role": Role.TENANT_OPERATOR.value},
        )
        deleted = client.delete(f"/api/v1/triggers/{trigger_id}", headers=headers)
        assert deleted.status_code == 200
        missing = client.get(f"/api/v1/triggers/{trigger_id}", headers=headers)
        assert missing.status_code == 404


def test_hmac_verification_rotation_and_timestamp(monkeypatch: pytest.MonkeyPatch) -> None:
    _enable(monkeypatch)
    with _client() as client:
        tenant = _create(client, "Triggers HMAC Co")
        headers = _headers(tenant["api_key"])
        created = client.post(
            "/api/v1/triggers",
            headers=headers,
            json=_trigger_body(execution_mode="sync", event_filters={}),
        )
        assert created.status_code == 200, created.text
        trigger_id = created.json()["id"]
        secret = created.json()["signing_secret"]
        payload = {"action": "opened", "issue": {"title": "Bug", "state": "open", "number": 7}}
        raw = json.dumps(payload).encode("utf-8")

        ok = _hook(client, trigger_id, payload, secret, prefix=True)
        assert ok.status_code == 200, ok.text
        assert ok.json()["status"] == "dispatched"
        assert ok.json()["task_id"]

        raw_hex = _hook(client, trigger_id, payload, secret, prefix=False)
        assert raw_hex.status_code == 200, raw_hex.text

        missing = client.post(
            f"/api/v1/hooks/{trigger_id}",
            content=raw,
            headers={"Content-Type": "application/json"},
        )
        assert missing.status_code == 401

        bad = _hook(client, trigger_id, payload, secret, signature="sha256=" + ("ab" * 32))
        assert bad.status_code == 401

        expired = _hook(
            client,
            trigger_id,
            payload,
            secret,
            extra_headers={"X-ProAgent-Timestamp": str(int(time.time()) - 10_000)},
        )
        assert expired.status_code == 401

        fresh = _hook(
            client,
            trigger_id,
            payload,
            secret,
            extra_headers={"X-ProAgent-Timestamp": str(int(time.time()))},
        )
        assert fresh.status_code == 200, fresh.text

        rotated = client.post(
            f"/api/v1/triggers/{trigger_id}/rotate-secret",
            headers=headers,
        )
        new_secret = rotated.json()["signing_secret"]
        stale = _hook(client, trigger_id, payload, secret)
        assert stale.status_code == 401
        accepted = _hook(client, trigger_id, payload, new_secret)
        assert accepted.status_code == 200, accepted.text

        hub = client.post(
            f"/api/v1/hooks/{trigger_id}",
            content=raw,
            headers={
                "Content-Type": "application/json",
                "X-Hub-Signature-256": _sign(new_secret, raw),
            },
        )
        # Default signature header is X-ProAgent-Signature-256; Hub header is
        # accepted as a compatibility fallback after rotation as well.
        assert hub.status_code == 200, hub.text


def test_oversized_body_returns_413(monkeypatch: pytest.MonkeyPatch) -> None:
    _enable(monkeypatch, PROAGENT_EVENT_TRIGGERS_MAX_BODY_BYTES="256")
    with _client() as client:
        tenant = _create(client, "Triggers Size Co")
        headers = _headers(tenant["api_key"])
        created = client.post(
            "/api/v1/triggers",
            headers=headers,
            json=_trigger_body(event_filters={}, execution_mode="sync"),
        )
        secret = created.json()["signing_secret"]
        trigger_id = created.json()["id"]
        huge = b'{"blob":"' + (b"a" * 400) + b'"}'
        resp = client.post(
            f"/api/v1/hooks/{trigger_id}",
            content=huge,
            headers={
                "Content-Type": "application/json",
                "X-ProAgent-Signature-256": _sign(secret, huge),
            },
        )
        assert resp.status_code == 413


def test_filters_dedup_cooldown_and_delivery_history(monkeypatch: pytest.MonkeyPatch) -> None:
    _enable(monkeypatch)
    with _client() as client:
        tenant = _create(client, "Triggers Flow Co")
        headers = _headers(tenant["api_key"])
        created = client.post(
            "/api/v1/triggers",
            headers=headers,
            json=_trigger_body(execution_mode="sync", cooldown_seconds=60),
        )
        assert created.status_code == 200, created.text
        trigger_id = created.json()["id"]
        secret = created.json()["signing_secret"]

        unmatched = _hook(
            client,
            trigger_id,
            {"action": "closed", "issue": {"title": "Nope", "state": "closed", "number": 1}},
            secret,
            extra_headers={"X-Delivery-Id": "deliv-filter-1"},
        )
        assert unmatched.status_code == 200, unmatched.text
        assert unmatched.json()["status"] == "filtered"
        tasks_after_filter = get_db().fetchone(
            "SELECT COUNT(*) AS n FROM tasks WHERE tenant_id=?",
            (tenant["id"],),
        )
        assert int(tasks_after_filter["n"]) == 0

        matched_payload = {
            "action": "opened",
            "issue": {"title": "Login fails", "state": "open", "number": 42},
            "sender": {"login": "octocat"},
            "repository": {"name": "app"},
        }
        first = _hook(
            client,
            trigger_id,
            matched_payload,
            secret,
            extra_headers={"X-Delivery-Id": "deliv-1"},
        )
        assert first.status_code == 200, first.text
        assert first.json()["status"] == "dispatched"
        task_id = first.json()["task_id"]
        assert first.json()["answer"]
        task = client.get(f"/api/v1/tasks/{task_id}", headers=headers)
        assert task.status_code == 200
        assert "Login fails" in (task.json().get("input") or "")
        assert "untrusted data" in (task.json().get("input") or "")
        assert task.json().get("session_id") == "gh-app-42"

        replay = _hook(
            client,
            trigger_id,
            matched_payload,
            secret,
            extra_headers={"X-Delivery-Id": "deliv-1"},
        )
        assert replay.status_code == 200, replay.text
        assert replay.json()["status"] == "deduplicated"
        task_count = get_db().fetchone(
            "SELECT COUNT(*) AS n FROM tasks WHERE tenant_id=?",
            (tenant["id"],),
        )
        assert int(task_count["n"]) == 1

        cooled = _hook(
            client,
            trigger_id,
            matched_payload,
            secret,
            extra_headers={"X-Delivery-Id": "deliv-2"},
        )
        assert cooled.status_code == 429, cooled.text
        assert cooled.json()["status"] == "rate_limited"

        still_cooled = _hook(
            client,
            trigger_id,
            matched_payload,
            secret,
            extra_headers={"X-Delivery-Id": "deliv-2"},
        )
        assert still_cooled.status_code == 429, still_cooled.text
        assert still_cooled.json()["status"] == "rate_limited"

        history_limited = client.get(
            f"/api/v1/triggers/{trigger_id}/deliveries",
            headers=headers,
        )
        assert history_limited.status_code == 200, history_limited.text
        limited_statuses = {row["status"] for row in history_limited.json()["deliveries"]}
        assert "rate_limited" in limited_statuses

        cleared = client.patch(
            f"/api/v1/triggers/{trigger_id}",
            headers=headers,
            json={"cooldown_seconds": 0},
        )
        assert cleared.status_code == 200, cleared.text
        retried = _hook(
            client,
            trigger_id,
            matched_payload,
            secret,
            extra_headers={"X-Delivery-Id": "deliv-2"},
        )
        assert retried.status_code == 200, retried.text
        assert retried.json()["status"] == "dispatched"
        assert retried.json()["task_id"]
        task_count = get_db().fetchone(
            "SELECT COUNT(*) AS n FROM tasks WHERE tenant_id=?",
            (tenant["id"],),
        )
        assert int(task_count["n"]) == 2

        history = client.get(
            f"/api/v1/triggers/{trigger_id}/deliveries",
            headers=headers,
        )
        assert history.status_code == 200, history.text
        statuses = {row["status"] for row in history.json()["deliveries"]}
        assert "filtered" in statuses
        assert "dispatched" in statuses
        for row in history.json()["deliveries"]:
            assert "signing_secret" not in row
            assert row["payload_sha256"]


def test_safe_templates_and_dlp_scrubbing(monkeypatch: pytest.MonkeyPatch) -> None:
    _enable(monkeypatch)
    payload = {
        "issue": {"title": "Contact alice.triggers@example.com"},
        "sender": {"login": "octocat"},
        "nested": {"value": "ok"},
    }
    rendered = render_dot_template(
        "Hello {{sender.login}} {{issue.__class__}} {{nested.value}} {issue.title}",
        payload,
    )
    assert "octocat" in rendered
    assert "[missing]" in rendered
    assert "ok" in rendered
    assert "{issue.title}" in rendered
    assert "<class" not in rendered
    assert "__class__" not in rendered or "[missing]" in rendered

    sneaky = render_dot_template("{{issue.title.__class__}}", payload)
    assert sneaky == "[missing]"

    with _client() as client:
        tenant = _create(client, "Triggers DLP Co")
        headers = _headers(tenant["api_key"])
        upsert_policy(tenant["id"], enabled=True, mode="redact")
        invalidate_policy_cache()
        created = client.post(
            "/api/v1/triggers",
            headers=headers,
            json=_trigger_body(
                event_filters={},
                execution_mode="sync",
                prompt_template="Triage {{issue.title}}",
                session_id_template="",
            ),
        )
        trigger_id = created.json()["id"]
        secret = created.json()["signing_secret"]
        resp = _hook(client, trigger_id, payload, secret)
        assert resp.status_code == 200, resp.text
        task_id = resp.json()["task_id"]
        task = client.get(f"/api/v1/tasks/{task_id}", headers=headers)
        stored = task.json().get("input") or ""
        assert "alice.triggers@example.com" not in stored
        assert "untrusted data" in stored


def test_background_dispatch_returns_202(monkeypatch: pytest.MonkeyPatch) -> None:
    _enable(monkeypatch)
    with _client() as client:
        tenant = _create(client, "Triggers BG Co")
        headers = _headers(tenant["api_key"])
        created = client.post(
            "/api/v1/triggers",
            headers=headers,
            json=_trigger_body(event_filters={}, execution_mode="background"),
        )
        trigger_id = created.json()["id"]
        secret = created.json()["signing_secret"]
        resp = _hook(
            client,
            trigger_id,
            {
                "action": "opened",
                "issue": {"title": "Async", "state": "open", "number": 9},
                "sender": {"login": "hubot"},
                "repository": {"name": "svc"},
            },
            secret,
            extra_headers={"X-Delivery-Id": "bg-1"},
        )
        assert resp.status_code == 202, resp.text
        body = resp.json()
        assert body["status"] == "dispatched"
        assert body["task_id"]
        assert body["delivery_id"]
        finished = _wait_for_status(
            client,
            headers,
            body["task_id"],
            {"completed", "failed", "awaiting_human"},
        )
        assert finished["status"] in {"completed", "failed", "awaiting_human"}
        history = client.get(
            f"/api/v1/triggers/{trigger_id}/deliveries",
            headers=headers,
        )
        assert history.json()["deliveries"][0]["task_id"] == body["task_id"]
        assert history.json()["deliveries"][0]["status"] == "dispatched"


def test_disabled_trigger_ingest_is_404(monkeypatch: pytest.MonkeyPatch) -> None:
    _enable(monkeypatch)
    with _client() as client:
        tenant = _create(client, "Triggers Disabled Co")
        headers = _headers(tenant["api_key"])
        created = client.post(
            "/api/v1/triggers",
            headers=headers,
            json=_trigger_body(enabled=False, event_filters={}),
        )
        trigger_id = created.json()["id"]
        secret = created.json()["signing_secret"]
        resp = _hook(client, trigger_id, {"ok": True}, secret)
        assert resp.status_code == 404


def test_custom_signature_header(monkeypatch: pytest.MonkeyPatch) -> None:
    _enable(monkeypatch)
    with _client() as client:
        tenant = _create(client, "Triggers Header Co")
        headers = _headers(tenant["api_key"])
        created = client.post(
            "/api/v1/triggers",
            headers=headers,
            json=_trigger_body(
                event_filters={},
                execution_mode="sync",
                signature_header="X-Hub-Signature-256",
            ),
        )
        trigger_id = created.json()["id"]
        secret = created.json()["signing_secret"]
        payload = {"hello": "world"}
        raw = json.dumps(payload).encode("utf-8")
        resp = client.post(
            f"/api/v1/hooks/{trigger_id}",
            content=raw,
            headers={
                "Content-Type": "application/json",
                "X-Hub-Signature-256": "sha256="
                + hmac.new(secret.encode("utf-8"), raw, hashlib.sha256).hexdigest(),
            },
        )
        assert resp.status_code == 200, resp.text
        assert resp.json()["status"] == "dispatched"
