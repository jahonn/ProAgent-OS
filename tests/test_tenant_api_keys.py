"""Named scoped tenant API keys, least-privilege scopes, and grace-period rotation."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

import pytest

from proagent_os.db import get_db
from proagent_os.tenant_api_keys import MAX_GRACE_PERIOD_S, hash_api_key

ADMIN = {"Authorization": "Bearer test-admin-key"}


def _client():
    from fastapi.testclient import TestClient

    from proagent_os.main import create_app

    return TestClient(create_app())


def _create(client, name: str = "Acme") -> dict:
    resp = client.post("/api/v1/tenants", headers=ADMIN, json={"name": name, "tone": "concise"})
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["api_key"].startswith("pk_")
    return body


def _auth(secret: str) -> dict:
    return {"Authorization": f"Bearer {secret}"}


def _create_key(client, tenant_key: str, *, name: str, scopes: list[str], **extra) -> dict:
    payload = {"name": name, "scopes": scopes, **extra}
    resp = client.post("/api/v1/tenants/me/keys", headers=_auth(tenant_key), json=payload)
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["api_key"].startswith("sk_")
    assert "key_hash" not in body
    return body


def _audit_events(tenant_id: str, event_type: str | None = None) -> list[dict]:
    if event_type:
        rows = get_db().fetchall(
            "SELECT * FROM task_audit_events WHERE tenant_id=? AND event_type=? ORDER BY created_at",
            (tenant_id, event_type),
        )
    else:
        rows = get_db().fetchall(
            "SELECT * FROM task_audit_events WHERE tenant_id=? ORDER BY created_at",
            (tenant_id,),
        )
    return rows


def test_create_list_revoke_hides_secret_and_stores_hash_only():
    with _client() as client:
        tenant = _create(client, "Keys Co")
        primary = tenant["api_key"]
        created = _create_key(
            client,
            primary,
            name="reader",
            scopes=["task.read"],
        )
        raw = created["api_key"]
        assert created["name"] == "reader"
        assert created["scopes"] == ["task.read"]
        assert created["status"] == "active"
        assert created["key_prefix"] == raw[:12]
        assert raw not in created["key_prefix"] or created["key_prefix"] != raw

        listed = client.get("/api/v1/tenants/me/keys", headers=_auth(primary))
        assert listed.status_code == 200, listed.text
        keys = listed.json()["keys"]
        assert len(keys) == 1
        item = keys[0]
        assert item["id"] == created["id"]
        assert item["key_prefix"] == raw[:12]
        assert item["status"] == "active"
        assert "api_key" not in item
        assert "key_hash" not in item
        assert raw not in listed.text
        assert hash_api_key(raw) not in listed.text

        stored = get_db().fetchone("SELECT * FROM tenant_api_keys WHERE id=?", (created["id"],))
        assert stored is not None
        assert stored["key_hash"] == hash_api_key(raw)
        assert raw not in json.dumps(stored)
        assert stored["key_hash"] != raw

        me = client.get("/api/v1/tenants/me", headers=_auth(raw))
        assert me.status_code == 200, me.text
        assert me.json()["id"] == tenant["id"]
        assert me.json().get("api_key") in ("", None)
        assert primary not in me.text

        header_me = client.get("/api/v1/tenants/me", headers={"X-API-Key": raw})
        assert header_me.status_code == 200

        revoked = client.delete(f"/api/v1/tenants/me/keys/{created['id']}", headers=_auth(primary))
        assert revoked.status_code == 200, revoked.text
        assert revoked.json()["status"] == "revoked"
        assert revoked.json()["revoked_at"]
        assert raw not in revoked.text

        dead = client.get("/api/v1/tasks", headers=_auth(raw))
        assert dead.status_code == 401
        assert dead.json()["detail"] == "Invalid API key"

        listed_after = client.get("/api/v1/tenants/me/keys", headers=_auth(primary))
        assert listed_after.json()["keys"][0]["status"] == "revoked"


def test_admin_key_rejected_on_me_keys():
    with _client() as client:
        _create(client, "Admin Reject")
        created = client.post(
            "/api/v1/tenants/me/keys",
            headers=ADMIN,
            json={"name": "x", "scopes": ["task.read"]},
        )
        assert created.status_code == 400, created.text
        assert created.json()["detail"] == "Use a tenant API key"
        listed = client.get("/api/v1/tenants/me/keys", headers=ADMIN)
        assert listed.status_code == 400, listed.text
        assert listed.json()["detail"] == "Use a tenant API key"


def test_unknown_and_empty_scopes_are_422():
    with _client() as client:
        tenant = _create(client, "Scope Validate")
        headers = _auth(tenant["api_key"])
        empty = client.post(
            "/api/v1/tenants/me/keys",
            headers=headers,
            json={"name": "empty", "scopes": []},
        )
        assert empty.status_code == 422
        unknown = client.post(
            "/api/v1/tenants/me/keys",
            headers=headers,
            json={"name": "bad", "scopes": ["task.read", "not.a.permission"]},
        )
        assert unknown.status_code == 422


def test_least_privilege_scopes_allow_reads_and_deny_writes():
    with _client() as client:
        tenant = _create(client, "Least Privilege")
        primary = tenant["api_key"]
        ingest = client.post(
            "/api/v1/kb/ingest/text",
            headers=_auth(primary),
            json={"source": "manual", "title": "Note", "content": "conversion playbook"},
        )
        assert ingest.status_code == 200, ingest.text
        memory = client.post(
            "/api/v1/memories",
            headers=_auth(primary),
            json={"content": "remember the playbook", "scope": "tenant"},
        )
        assert memory.status_code == 200, memory.text

        reader = _create_key(client, primary, name="reader", scopes=["task.read"])
        raw = reader["api_key"]
        headers = _auth(raw)

        tasks = client.get("/api/v1/tasks", headers=headers)
        assert tasks.status_code == 200, tasks.text
        memories = client.get("/api/v1/memories", headers=headers)
        assert memories.status_code == 200, memories.text
        docs = client.get("/api/v1/kb/documents", headers=headers)
        assert docs.status_code == 200, docs.text
        search = client.post(
            "/api/v1/kb/search",
            headers=headers,
            json={"query": "conversion", "top_k": 3},
        )
        assert search.status_code == 200, search.text

        denied_write = client.post(
            "/api/v1/tasks",
            headers=headers,
            json={"input": "should not run"},
        )
        assert denied_write.status_code == 403
        denied_decide = client.post(
            "/api/v1/tasks/tsk_missing/resume",
            headers=headers,
            json={},
        )
        assert denied_decide.status_code == 403
        denied_memory = client.post(
            "/api/v1/memories",
            headers=headers,
            json={"content": "nope", "scope": "tenant"},
        )
        assert denied_memory.status_code == 403
        denied_kb = client.post(
            "/api/v1/kb/ingest/text",
            headers=headers,
            json={"source": "manual", "title": "Nope", "content": "blocked"},
        )
        assert denied_kb.status_code == 403
        denied_keys = client.get("/api/v1/tenants/me/keys", headers=headers)
        assert denied_keys.status_code == 403
        denied_primary_rotate = client.post("/api/v1/tenants/me/api-key/rotate", headers=headers)
        assert denied_primary_rotate.status_code == 403


def test_privilege_escalation_is_rejected():
    with _client() as client:
        tenant = _create(client, "No Escalate")
        manager = _create_key(
            client,
            tenant["api_key"],
            name="manager",
            scopes=["apikey.manage", "task.read"],
        )
        headers = _auth(manager["api_key"])
        escalate = client.post(
            "/api/v1/tenants/me/keys",
            headers=headers,
            json={"name": "writer", "scopes": ["task.write"]},
        )
        assert escalate.status_code == 403, escalate.text

        allowed = client.post(
            "/api/v1/tenants/me/keys",
            headers=headers,
            json={"name": "reader-2", "scopes": ["task.read"]},
        )
        assert allowed.status_code == 200, allowed.text
        child = allowed.json()
        rotate_up = client.post(
            f"/api/v1/tenants/me/keys/{child['id']}/rotate",
            headers=headers,
            json={"scopes": ["task.write"]},
        )
        assert rotate_up.status_code == 403, rotate_up.text


def test_ttl_expiry_returns_401():
    with _client() as client:
        tenant = _create(client, "TTL Co")
        created = _create_key(
            client,
            tenant["api_key"],
            name="short",
            scopes=["task.read"],
            ttl_s=3600,
        )
        raw = created["api_key"]
        assert client.get("/api/v1/tasks", headers=_auth(raw)).status_code == 200
        past = (datetime.now(timezone.utc) - timedelta(seconds=5)).isoformat()
        get_db().execute(
            "UPDATE tenant_api_keys SET expires_at=? WHERE id=?",
            (past, created["id"]),
        )
        expired = client.get("/api/v1/tasks", headers=_auth(raw))
        assert expired.status_code == 401
        listed = client.get("/api/v1/tenants/me/keys", headers=_auth(tenant["api_key"]))
        assert listed.json()["keys"][0]["status"] == "expired"


def test_zero_downtime_rotation_grace_window_and_immediate_cutover():
    with _client() as client:
        tenant = _create(client, "Rotate Co")
        primary = tenant["api_key"]
        created = _create_key(client, primary, name="rotating", scopes=["task.read"])
        old = created["api_key"]

        rotated = client.post(
            f"/api/v1/tenants/me/keys/{created['id']}/rotate",
            headers=_auth(primary),
            json={"grace_period_s": 120},
        )
        assert rotated.status_code == 200, rotated.text
        body = rotated.json()
        new = body["api_key"]
        assert new != old
        assert new.startswith("sk_")
        assert body["previous"]["id"] == created["id"]
        assert body["previous"]["status"] == "active"
        assert body["previous"]["expires_at"]
        assert body["grace_period_s"] == 120
        assert old not in rotated.text

        assert client.get("/api/v1/tasks", headers=_auth(old)).status_code == 200
        assert client.get("/api/v1/tasks", headers=_auth(new)).status_code == 200

        past = (datetime.now(timezone.utc) - timedelta(seconds=1)).isoformat()
        get_db().execute(
            "UPDATE tenant_api_keys SET expires_at=? WHERE id=?",
            (past, created["id"]),
        )
        assert client.get("/api/v1/tasks", headers=_auth(old)).status_code == 401
        assert client.get("/api/v1/tasks", headers=_auth(new)).status_code == 200

        immediate_src = _create_key(client, primary, name="cutover", scopes=["task.read"])
        immediate = client.post(
            f"/api/v1/tenants/me/keys/{immediate_src['id']}/rotate",
            headers=_auth(primary),
            json={"grace_period_s": 0},
        )
        assert immediate.status_code == 200, immediate.text
        assert immediate.json()["previous"]["status"] == "revoked"
        assert client.get("/api/v1/tasks", headers=_auth(immediate_src["api_key"])).status_code == 401
        assert client.get("/api/v1/tasks", headers=_auth(immediate.json()["api_key"])).status_code == 200

        huge = client.post(
            f"/api/v1/tenants/me/keys/{body['id']}/rotate",
            headers=_auth(primary),
            json={"grace_period_s": MAX_GRACE_PERIOD_S + 50},
        )
        assert huge.status_code == 200, huge.text
        assert huge.json()["grace_period_s"] == MAX_GRACE_PERIOD_S


def test_cross_tenant_key_ids_return_404():
    with _client() as client:
        first = _create(client, "Tenant A")
        second = _create(client, "Tenant B")
        created = _create_key(client, first["api_key"], name="a-key", scopes=["task.read"])
        missing = client.post(
            "/api/v1/tenants/me/keys/tak_missing/rotate",
            headers=_auth(second["api_key"]),
            json={"grace_period_s": 0},
        )
        assert missing.status_code == 404
        stolen_rotate = client.post(
            f"/api/v1/tenants/me/keys/{created['id']}/rotate",
            headers=_auth(second["api_key"]),
            json={},
        )
        assert stolen_rotate.status_code == 404
        stolen_revoke = client.delete(
            f"/api/v1/tenants/me/keys/{created['id']}",
            headers=_auth(second["api_key"]),
        )
        assert stolen_revoke.status_code == 404
        still = client.get("/api/v1/tasks", headers=_auth(created["api_key"]))
        assert still.status_code == 200


def test_last_used_at_updates_on_auth():
    with _client() as client:
        tenant = _create(client, "Used Co")
        created = _create_key(client, tenant["api_key"], name="used", scopes=["task.read"])
        before = get_db().fetchone(
            "SELECT last_used_at FROM tenant_api_keys WHERE id=?",
            (created["id"],),
        )
        assert before["last_used_at"] in (None, "")
        assert client.get("/api/v1/tasks", headers=_auth(created["api_key"])).status_code == 200
        after = get_db().fetchone(
            "SELECT last_used_at FROM tenant_api_keys WHERE id=?",
            (created["id"],),
        )
        assert after["last_used_at"]
        listed = client.get("/api/v1/tenants/me/keys", headers=_auth(tenant["api_key"]))
        assert listed.json()["keys"][0]["last_used_at"] == after["last_used_at"]


def test_audit_events_omit_raw_secrets_and_hashes():
    with _client() as client:
        tenant = _create(client, "Audit Co")
        created = _create_key(client, tenant["api_key"], name="audited", scopes=["task.read"])
        raw = created["api_key"]
        digest = hash_api_key(raw)
        rotated = client.post(
            f"/api/v1/tenants/me/keys/{created['id']}/rotate",
            headers=_auth(tenant["api_key"]),
            json={"grace_period_s": 30},
        )
        assert rotated.status_code == 200, rotated.text
        new = rotated.json()["api_key"]
        revoked = client.delete(
            f"/api/v1/tenants/me/keys/{rotated.json()['id']}",
            headers=_auth(tenant["api_key"]),
        )
        assert revoked.status_code == 200, revoked.text

        events = _audit_events(tenant["id"])
        types = [row["event_type"] for row in events]
        assert "api_key.created" in types
        assert "api_key.rotated" in types
        assert "api_key.revoked" in types
        blob = json.dumps(events)
        assert raw not in blob
        assert new not in blob
        assert digest not in blob
        assert hash_api_key(new) not in blob
        created_event = next(row for row in events if row["event_type"] == "api_key.created")
        details = json.loads(created_event["details_json"])
        assert details["key_id"] == created["id"]
        assert details["key_prefix"] == created["key_prefix"]
        assert details["name"] == "audited"
        assert details["scopes"] == ["task.read"]
        assert "api_key" not in details
        assert "key_hash" not in details
        rotated_event = next(row for row in events if row["event_type"] == "api_key.rotated")
        rotated_details = json.loads(rotated_event["details_json"])
        assert rotated_details["grace_period_s"] == 30


def test_primary_tenant_key_still_works_unchanged():
    with _client() as client:
        tenant = _create(client, "Compat Co")
        headers = _auth(tenant["api_key"])
        me = client.get("/api/v1/tenants/me", headers=headers)
        assert me.status_code == 200
        assert me.json()["api_key"] == tenant["api_key"]
        created = client.post("/api/v1/tasks", headers=headers, json={"input": "compat path"})
        assert created.status_code == 200, created.text


def test_task_read_scoped_key_cannot_mutate_remaining_tenant_routes():
    with _client() as client:
        tenant = _create(client, "Scoped Mutate Co")
        primary = tenant["api_key"]
        primary_headers = _auth(primary)
        reader = _create_key(client, primary, name="reader", scopes=["task.read"])
        reader_headers = _auth(reader["api_key"])

        created_monitor = client.post(
            "/api/v1/monitors",
            headers=primary_headers,
            json={
                "name": "Conv watch",
                "kind": "metric_stub",
                "config": {"metric": "conversion_rate", "current": 0.02, "target": 0.03},
                "interval_seconds": 30,
            },
        )
        assert created_monitor.status_code == 200, created_monitor.text
        monitor_id = created_monitor.json()["id"]

        mutating = (
            ("patch", "/api/v1/tenants/me", {"tone": "direct"}),
            (
                "post",
                "/api/v1/monitors",
                {
                    "name": "Blocked watch",
                    "kind": "metric_stub",
                    "config": {"metric": "conversion_rate"},
                },
            ),
            ("post", f"/api/v1/monitors/{monitor_id}/enable?enabled=false", None),
            ("post", f"/api/v1/monitors/{monitor_id}/run", None),
            (
                "post",
                "/api/v1/metrics/outcomes",
                {"action_id": "act_1", "metric_name": "lift", "value": 0.1},
            ),
            ("post", "/api/v1/skills/analyst/invoke", {"arguments": {"evidence": "kb"}}),
            (
                "post",
                "/api/v1/schedules",
                {"name": "blocked", "goal": "no", "interval_seconds": 60},
            ),
        )
        for method, path, body in mutating:
            denied = getattr(client, method)(path, headers=reader_headers, json=body)
            assert denied.status_code == 403, f"{method.upper()} {path}: {denied.text}"

        branded = client.patch(
            "/api/v1/tenants/me",
            headers=primary_headers,
            json={"tone": "direct"},
        )
        assert branded.status_code == 200, branded.text
        assert branded.json()["tone"] == "direct"

        enabled = client.post(
            f"/api/v1/monitors/{monitor_id}/enable",
            headers=primary_headers,
            params={"enabled": False},
        )
        assert enabled.status_code == 200, enabled.text
        ran = client.post(f"/api/v1/monitors/{monitor_id}/run", headers=primary_headers)
        assert ran.status_code == 200, ran.text
        outcome = client.post(
            "/api/v1/metrics/outcomes",
            headers=primary_headers,
            json={"action_id": "act_1", "metric_name": "lift", "value": 0.1},
        )
        assert outcome.status_code == 200, outcome.text
        invoked = client.post(
            "/api/v1/skills/analyst/invoke",
            headers=primary_headers,
            json={"arguments": {"evidence": "kb"}},
        )
        assert invoked.status_code == 200, invoked.text


def test_rotate_expired_key_is_rejected_and_secret_stays_unusable():
    from proagent_os.tenant_api_keys import TenantApiKeyError, rotate_tenant_key_row

    with _client() as client:
        tenant = _create(client, "Expired Rotate Co")
        primary = tenant["api_key"]
        created = _create_key(
            client,
            primary,
            name="short-lived",
            scopes=["task.read"],
            ttl_s=3600,
        )
        raw = created["api_key"]
        past = (datetime.now(timezone.utc) - timedelta(seconds=5)).isoformat()
        get_db().execute(
            "UPDATE tenant_api_keys SET expires_at=? WHERE id=?",
            (past, created["id"]),
        )
        assert client.get("/api/v1/tasks", headers=_auth(raw)).status_code == 401

        with pytest.raises(TenantApiKeyError, match="expired"):
            rotate_tenant_key_row(
                tenant["id"],
                created["id"],
                grace_period_s=120,
            )

        rotated = client.post(
            f"/api/v1/tenants/me/keys/{created['id']}/rotate",
            headers=_auth(primary),
            json={"grace_period_s": 120},
        )
        assert rotated.status_code in (400, 422), rotated.text
        listed = client.get("/api/v1/tenants/me/keys", headers=_auth(primary))
        assert listed.status_code == 200, listed.text
        keys = listed.json()["keys"]
        assert len(keys) == 1
        assert keys[0]["id"] == created["id"]
        assert keys[0]["status"] == "expired"
        stored = get_db().fetchone(
            "SELECT expires_at, revoked_at FROM tenant_api_keys WHERE id=?",
            (created["id"],),
        )
        assert stored["expires_at"] == past
        assert stored["revoked_at"] in (None, "")
        assert client.get("/api/v1/tasks", headers=_auth(raw)).status_code == 401


def test_rotate_preserves_earlier_expiry_when_grace_exceeds_remaining_ttl():
    with _client() as client:
        tenant = _create(client, "Grace TTL Co")
        primary = tenant["api_key"]
        created = _create_key(
            client,
            primary,
            name="ttl-bound",
            scopes=["task.read"],
            ttl_s=90,
        )
        original_expires = created["expires_at"]
        assert original_expires
        rotated = client.post(
            f"/api/v1/tenants/me/keys/{created['id']}/rotate",
            headers=_auth(primary),
            json={"grace_period_s": 3600},
        )
        assert rotated.status_code == 200, rotated.text
        previous = rotated.json()["previous"]
        assert previous["id"] == created["id"]
        assert previous["expires_at"] == original_expires
        stored = get_db().fetchone(
            "SELECT expires_at FROM tenant_api_keys WHERE id=?",
            (created["id"],),
        )
        assert stored["expires_at"] == original_expires
        assert client.get("/api/v1/tasks", headers=_auth(created["api_key"])).status_code == 200
        assert client.get("/api/v1/tasks", headers=_auth(rotated.json()["api_key"])).status_code == 200
