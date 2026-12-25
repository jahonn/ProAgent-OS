"""Per-tenant signed outbound task and HITL lifecycle webhooks."""

from __future__ import annotations

import json
import time
from typing import Any, Dict, List, Mapping, Optional

import pytest
from fastapi.testclient import TestClient

from proagent_os.config import get_settings
from proagent_os.db import get_db, utcnow
from proagent_os.harness.webhooks import (
    HEADER_DELIVERY,
    HEADER_EVENT,
    HEADER_SIGNATURE,
    HEADER_TIMESTAMP,
    WebhookSendResult,
    flush_webhook_deliveries,
    set_webhook_sender,
    sign_webhook_payload,
    verify_webhook_signature,
)
from proagent_os.llm.base import LLMMessage, LLMResponse
from proagent_os.llm.mock import MOCK_HITL_DEMO_MARKER
from proagent_os.main import create_app
from proagent_os.migrations import apply_migrations
from proagent_os.rbac import Role
from proagent_os.services import get_services

ADMIN = {"Authorization": "Bearer test-admin-key"}
PUBLIC_URL = "https://8.8.8.8/hooks"
HITL_PROMPT = "Pause this run for human approval before continuing. " + MOCK_HITL_DEMO_MARKER
SECRET_IN_RESULT = "sk-webhookleak123456"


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


def _set_role(client: TestClient, tenant_id: str, role: str) -> None:
    updated = client.put(
        f"/api/v1/tenants/{tenant_id}/role",
        headers=ADMIN,
        json={"role": role},
    )
    assert updated.status_code == 200, updated.text


class RecordingSender:
    def __init__(self, statuses: Optional[List[Any]] = None) -> None:
        self.statuses = list(statuses or [200])
        self.calls: List[Dict[str, Any]] = []

    def __call__(
        self,
        url: str,
        body: bytes,
        headers: Mapping[str, str],
        timeout_s: float,
    ) -> WebhookSendResult:
        self.calls.append(
            {
                "url": url,
                "body": body,
                "headers": dict(headers),
                "timeout_s": timeout_s,
            }
        )
        item = self.statuses.pop(0) if self.statuses else 200
        if isinstance(item, Exception):
            raise item
        if isinstance(item, tuple):
            return WebhookSendResult(status_code=item[0], error=str(item[1]))
        return WebhookSendResult(status_code=int(item), error="")


def _install_sender(sender: RecordingSender) -> RecordingSender:
    set_webhook_sender(sender)
    return sender


def _register(
    client: TestClient,
    tenant: dict,
    *,
    events: Optional[List[str]] = None,
    url: str = PUBLIC_URL,
    secret: Optional[str] = None,
) -> dict:
    payload: Dict[str, Any] = {"url": url}
    if events is not None:
        payload["events"] = events
    if secret is not None:
        payload["secret"] = secret
    resp = client.post(
        f"/api/v1/tenants/{tenant['id']}/webhooks",
        headers=_headers(tenant["api_key"]),
        json=payload,
    )
    assert resp.status_code == 200, resp.text
    return resp.json()


def _flush() -> None:
    flush_webhook_deliveries(timeout_s=8.0)


def _deliveries(client: TestClient, tenant: dict, webhook_id: str) -> list:
    _flush()
    resp = client.get(
        f"/api/v1/tenants/{tenant['id']}/webhooks/{webhook_id}/deliveries",
        headers=_headers(tenant["api_key"]),
    )
    assert resp.status_code == 200, resp.text
    return resp.json()["deliveries"]


def test_migration_0016_schema_and_idempotency() -> None:
    db = get_db()
    names = {row["name"] for row in db.fetchall("SELECT name FROM sqlite_master")}
    assert "tenant_webhooks" in names
    assert "webhook_deliveries" in names
    webhook_cols = {row["name"] for row in db.fetchall("PRAGMA table_info(tenant_webhooks)")}
    assert webhook_cols == {
        "id",
        "tenant_id",
        "url",
        "events_json",
        "secret",
        "enabled",
        "created_at",
        "updated_at",
    }
    delivery_cols = {
        row["name"] for row in db.fetchall("PRAGMA table_info(webhook_deliveries)")
    }
    assert delivery_cols == {
        "id",
        "webhook_id",
        "tenant_id",
        "task_id",
        "event_type",
        "status",
        "attempts",
        "http_status",
        "error",
        "created_at",
        "delivered_at",
    }
    versions = [
        row["version"]
        for row in db.fetchall("SELECT version FROM schema_migrations ORDER BY version")
    ]
    assert versions[-1] == 19
    assert (
        db.fetchone("SELECT name FROM schema_migrations WHERE version=16")["name"]
        == "0016_tenant_webhooks"
    )
    with db.connect() as conn:
        again = apply_migrations(conn)
    assert again == []


def test_hmac_sign_and_verify_webhook_signature() -> None:
    secret = "whsec_test_secret_value_123"
    body = '{"id":"whd_1","type":"task.completed"}'
    ts = int(time.time())
    header = sign_webhook_payload(secret, ts, body)
    assert header.startswith(f"t={ts},v1=")
    assert verify_webhook_signature(secret, ts, body, header) is True
    assert verify_webhook_signature(secret, ts, body + "x", header) is False
    assert verify_webhook_signature("whsec_other_secret_value", ts, body, header) is False
    expired = sign_webhook_payload(secret, ts - 1000, body)
    assert verify_webhook_signature(secret, ts - 1000, body, expired, tolerance_s=300) is False
    assert verify_webhook_signature(secret, ts, body, "not-a-signature") is False


def test_crud_api_rbac_tenant_isolation_and_secret_once() -> None:
    sender = _install_sender(RecordingSender())
    with _client() as client:
        owner = _create(client, "Webhook Owner Co")
        stranger = _create(client, "Webhook Stranger Co")
        owner_headers = _headers(owner["api_key"])
        stranger_headers = _headers(stranger["api_key"])
        path = f"/api/v1/tenants/{owner['id']}/webhooks"

        empty = client.get(path, headers=owner_headers)
        assert empty.status_code == 200, empty.text
        assert empty.json() == {"tenant_id": owner["id"], "webhooks": []}

        created = client.post(
            path,
            headers=owner_headers,
            json={"url": PUBLIC_URL, "events": ["task.completed", "hitl.paused"]},
        )
        assert created.status_code == 200, created.text
        body = created.json()
        assert body["url"] == PUBLIC_URL
        assert body["events"] == ["task.completed", "hitl.paused"]
        assert body["enabled"] is True
        assert body["secret"].startswith("whsec_")
        secret = body["secret"]
        webhook_id = body["id"]

        listed = client.get(path, headers=owner_headers)
        assert listed.status_code == 200
        hooks = listed.json()["webhooks"]
        assert len(hooks) == 1
        assert "secret" not in hooks[0]
        assert secret not in listed.text

        detail = client.get(f"{path}/{webhook_id}", headers=owner_headers)
        assert detail.status_code == 200, detail.text
        assert "secret" not in detail.json()
        assert secret not in detail.text

        stored = get_db().fetchone(
            "SELECT secret FROM tenant_webhooks WHERE id=?", (webhook_id,)
        )
        assert stored["secret"] == secret

        missing = client.get("/api/v1/tenants/ten_missing/webhooks", headers=ADMIN)
        assert missing.status_code == 404
        cross_get = client.get(path, headers=stranger_headers)
        assert cross_get.status_code == 404
        cross_post = client.post(
            path, headers=stranger_headers, json={"url": PUBLIC_URL}
        )
        assert cross_post.status_code == 404
        cross_delete = client.delete(f"{path}/{webhook_id}", headers=stranger_headers)
        assert cross_delete.status_code == 404

        _set_role(client, owner["id"], Role.TENANT_READONLY.value)
        readable = client.get(path, headers=owner_headers)
        assert readable.status_code == 200, readable.text
        denied_post = client.post(path, headers=owner_headers, json={"url": PUBLIC_URL})
        assert denied_post.status_code == 403, denied_post.text
        denied_delete = client.delete(f"{path}/{webhook_id}", headers=owner_headers)
        assert denied_delete.status_code == 403, denied_delete.text

        _set_role(client, owner["id"], Role.TENANT_OPERATOR.value)
        deleted = client.delete(f"{path}/{webhook_id}", headers=owner_headers)
        assert deleted.status_code == 200, deleted.text
        assert deleted.json()["deleted"] is True
        gone = client.delete(f"{path}/{webhook_id}", headers=owner_headers)
        assert gone.status_code == 404
        assert sender.calls == []


def test_invalid_url_and_events_are_422() -> None:
    with _client() as client:
        tenant = _create(client, "Webhook 422 Co")
        headers = _headers(tenant["api_key"])
        path = f"/api/v1/tenants/{tenant['id']}/webhooks"
        for url in (
            "http://127.0.0.1:9/hooks",
            "http://169.254.169.254/latest/meta-data",
            "http://10.0.0.1/hooks",
            "ftp://example.com/hooks",
            "file:///tmp/hook",
            "not-a-url",
        ):
            blocked = client.post(path, headers=headers, json={"url": url})
            assert blocked.status_code == 422, blocked.text
        unknown = client.post(
            path,
            headers=headers,
            json={"url": PUBLIC_URL, "events": ["task.started"]},
        )
        assert unknown.status_code == 422, unknown.text
        empty_events = client.post(
            path,
            headers=headers,
            json={"url": PUBLIC_URL, "events": []},
        )
        assert empty_events.status_code == 422, empty_events.text


def test_ssrf_rejected_at_delivery_when_url_rebinding_or_private() -> None:
    sender = _install_sender(RecordingSender())
    with _client() as client:
        tenant = _create(client, "Webhook SSRF Delivery Co")
        webhook_id = "wh_ssrfdelivery"
        now = utcnow()
        get_db().insert(
            "tenant_webhooks",
            {
                "id": webhook_id,
                "tenant_id": tenant["id"],
                "url": "http://127.0.0.1:9/hooks",
                "events_json": json.dumps(["task.completed"]),
                "secret": "whsec_ssrf_delivery_secret",
                "enabled": 1,
                "created_at": now,
                "updated_at": now,
            },
        )
        ran = client.post(
            "/api/v1/tasks",
            headers=_headers(tenant["api_key"]),
            json={"input": "Summarize conversion risks from the private KB"},
        )
        assert ran.status_code == 200, ran.text
        assert ran.json()["status"] == "completed"
        rows = _deliveries(client, tenant, webhook_id)
        assert rows
        assert rows[0]["status"] == "skipped_ssrf"
        assert sender.calls == []


def test_end_to_end_completed_failed_hitl_filter_retry_and_isolation() -> None:
    sender = _install_sender(RecordingSender([200]))
    with _client() as client:
        tenant = _create(client, "Webhook Flow Co")
        headers = _headers(tenant["api_key"])
        hook = _register(
            client,
            tenant,
            events=["*"],
            secret="whsec_flow_secret_value_1",
        )
        webhook_id = hook["id"]
        secret = hook["secret"]

        completed = client.post(
            "/api/v1/tasks",
            headers=headers,
            json={"input": f"Summarize conversion risks. token={SECRET_IN_RESULT}"},
        )
        assert completed.status_code == 200, completed.text
        assert completed.json()["status"] == "completed"
        rows = _deliveries(client, tenant, webhook_id)
        completed_rows = [row for row in rows if row["event_type"] == "task.completed"]
        assert completed_rows
        assert completed_rows[0]["status"] == "delivered"
        assert sender.calls
        call = sender.calls[-1]
        raw = call["body"].decode("utf-8")
        payload = json.loads(raw)
        assert payload["type"] == "task.completed"
        assert SECRET_IN_RESULT not in raw
        assert secret not in raw
        ts = int(call["headers"][HEADER_TIMESTAMP])
        assert call["headers"][HEADER_EVENT] == "task.completed"
        assert call["headers"][HEADER_DELIVERY] == payload["id"]
        assert verify_webhook_signature(
            secret, ts, raw, call["headers"][HEADER_SIGNATURE]
        )

        paused = client.post(
            "/api/v1/tasks",
            headers=headers,
            json={"input": HITL_PROMPT},
        )
        assert paused.status_code == 200, paused.text
        assert paused.json()["status"] == "awaiting_human"
        task_id = paused.json()["task_id"]
        paused_rows = [
            row
            for row in _deliveries(client, tenant, webhook_id)
            if row["event_type"] == "hitl.paused" and row["task_id"] == task_id
        ]
        assert paused_rows
        assert paused_rows[0]["status"] == "delivered"

        resumed = client.post(
            f"/api/v1/tasks/{task_id}/resume",
            headers=headers,
            json={"note": "ok"},
        )
        assert resumed.status_code == 200, resumed.text
        assert resumed.json()["status"] == "completed"
        resumed_events = {
            row["event_type"]
            for row in _deliveries(client, tenant, webhook_id)
            if row["task_id"] == task_id
        }
        assert "hitl.resumed" in resumed_events
        assert "task.completed" in resumed_events

        paused_again = client.post(
            "/api/v1/tasks",
            headers=headers,
            json={"input": HITL_PROMPT},
        )
        assert paused_again.status_code == 200, paused_again.text
        reject_id = paused_again.json()["task_id"]
        rejected = client.post(
            f"/api/v1/tasks/{reject_id}/reject",
            headers=headers,
            json={"note": "no"},
        )
        assert rejected.status_code == 200, rejected.text
        reject_rows = [
            row
            for row in _deliveries(client, tenant, webhook_id)
            if row["event_type"] == "hitl.rejected" and row["task_id"] == reject_id
        ]
        assert reject_rows
        assert reject_rows[0]["status"] == "delivered"

        class _BoomLLM:
            async def chat(self, messages: List[LLMMessage], **kwargs: Any) -> LLMResponse:
                del messages, kwargs
                raise RuntimeError(f"planner exploded {SECRET_IN_RESULT}")

        svc = get_services()
        original = svc.orchestrator.llm
        svc.orchestrator.llm = _BoomLLM()
        try:
            with pytest.raises(RuntimeError, match="planner exploded"):
                client.post(
                    "/api/v1/tasks",
                    headers=headers,
                    json={"input": "this will fail"},
                )
        finally:
            svc.orchestrator.llm = original
        failed_rows = [
            row
            for row in _deliveries(client, tenant, webhook_id)
            if row["event_type"] == "task.failed"
        ]
        assert failed_rows
        assert failed_rows[0]["status"] == "delivered"
        fail_call = [
            item
            for item in sender.calls
            if item["headers"].get(HEADER_EVENT) == "task.failed"
        ][-1]
        assert SECRET_IN_RESULT not in fail_call["body"].decode("utf-8")


def test_event_filtering_retry_and_non_retry() -> None:
    sender = _install_sender(RecordingSender([500, 200, 400]))
    with _client() as client:
        tenant = _create(client, "Webhook Retry Co")
        headers = _headers(tenant["api_key"])
        hook = _register(client, tenant, events=["task.completed"])
        webhook_id = hook["id"]

        paused = client.post(
            "/api/v1/tasks",
            headers=headers,
            json={"input": HITL_PROMPT},
        )
        assert paused.status_code == 200, paused.text
        assert paused.json()["status"] == "awaiting_human"
        _flush()
        assert sender.calls == []
        assert _deliveries(client, tenant, webhook_id) == []

        first = client.post(
            "/api/v1/tasks",
            headers=headers,
            json={"input": "Summarize conversion risks from the private KB"},
        )
        assert first.status_code == 200, first.text
        rows = _deliveries(client, tenant, webhook_id)
        assert rows[0]["status"] == "delivered"
        assert rows[0]["attempts"] == 2
        assert rows[0]["http_status"] == 200

        second = client.post(
            "/api/v1/tasks",
            headers=headers,
            json={"input": "Summarize conversion risks from the private KB"},
        )
        assert second.status_code == 200, second.text
        rows = _deliveries(client, tenant, webhook_id)
        failed = [row for row in rows if row["http_status"] == 400]
        assert failed
        assert failed[0]["status"] == "failed"
        assert failed[0]["attempts"] == 1


def test_webhook_exception_does_not_fail_task_and_no_webhook_is_noop() -> None:
    boom = _install_sender(
        RecordingSender([RuntimeError("receiver down")] * 5)
    )
    with _client() as client:
        tenant = _create(client, "Webhook Isolation Co")
        headers = _headers(tenant["api_key"])

        idle = client.post(
            "/api/v1/tasks",
            headers=headers,
            json={"input": "Summarize conversion risks from the private KB"},
        )
        assert idle.status_code == 200, idle.text
        assert idle.json()["status"] == "completed"
        _flush()
        assert boom.calls == []

        hook = _register(client, tenant, events=["task.completed"])
        ran = client.post(
            "/api/v1/tasks",
            headers=headers,
            json={"input": "Summarize conversion risks from the private KB"},
        )
        assert ran.status_code == 200, ran.text
        assert ran.json()["status"] == "completed"
        rows = _deliveries(client, tenant, hook["id"])
        assert rows
        assert rows[0]["status"] == "failed"
        assert rows[0]["attempts"] >= 1
        assert "whsec_" not in (rows[0]["error"] or "")


def test_disabled_process_gate_skips_delivery(monkeypatch: pytest.MonkeyPatch) -> None:
    sender = _install_sender(RecordingSender())
    monkeypatch.setenv("PROAGENT_WEBHOOKS_ENABLED", "false")
    get_settings.cache_clear()
    with _client() as client:
        tenant = _create(client, "Webhook Disabled Co")
        hook = _register(client, tenant, events=["task.completed"])
        ran = client.post(
            "/api/v1/tasks",
            headers=_headers(tenant["api_key"]),
            json={"input": "Summarize conversion risks from the private KB"},
        )
        assert ran.status_code == 200, ran.text
        _flush()
        assert sender.calls == []
        listed = client.get(
            f"/api/v1/tenants/{tenant['id']}/webhooks/{hook['id']}/deliveries",
            headers=_headers(tenant["api_key"]),
        )
        assert listed.status_code == 200
        assert listed.json()["deliveries"] == []
