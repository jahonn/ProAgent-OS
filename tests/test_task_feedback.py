"""Per-tenant task feedback, prompt-quality analytics, and DLP-safe export."""

from __future__ import annotations

import json
from typing import Any, Dict, List

import pytest
from fastapi.testclient import TestClient

from proagent_os.config import get_settings
from proagent_os.db import get_db, new_id, utcnow
from proagent_os.harness.dlp import upsert_policy
from proagent_os.harness.feedback import (
    FeedbackError,
    FeedbackNotFound,
    export_feedback_dataset,
    record_feedback,
    snapshot_prompt_versions,
    summarize_feedback,
)
from proagent_os.harness.prompts import create_prompt_version, set_prompt_canary
from proagent_os.main import create_app
from proagent_os.migrations import apply_migrations
from proagent_os.observability import get_finished_spans, reset_observability
from proagent_os.rbac import Permission, has_permission
from proagent_os.services import get_services, reset_services

ADMIN = {"Authorization": "Bearer test-admin-key"}
EMAIL = "alice.feedback@example.com"
API_KEY = "sk-abcdefghijklmnopqrstuvwxyz1234"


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


def _insert_tenant(name: str = "Feedback Co") -> str:
    tid = new_id("ten")
    get_db().insert(
        "tenants",
        {
            "id": tid,
            "name": name,
            "api_key": f"pk_{tid}",
            "goals": "",
            "constraints": "",
            "tone": "professional",
            "created_at": utcnow(),
            "key_status": "active",
        },
    )
    return tid


def _insert_task(
    tenant_id: str,
    *,
    input_text: str = "Summarize conversion",
    result: str = "Conversion is stable.",
    status: str = "completed",
) -> str:
    task_id = new_id("task")
    now = utcnow()
    get_db().insert(
        "tasks",
        {
            "id": task_id,
            "tenant_id": tenant_id,
            "conversation_id": None,
            "status": status,
            "input": input_text,
            "plan_json": "[]",
            "result": result,
            "trace_json": "[]",
            "created_at": now,
            "updated_at": now,
            "pause_reason": "",
            "pending_action_json": "{}",
            "hitl_decision": "",
            "hitl_decided_at": "",
            "hitl_checkpoint_json": "{}",
        },
    )
    return task_id


def _jsonl(resp) -> List[Dict[str, Any]]:
    lines = [line for line in resp.text.splitlines() if line.strip()]
    return [json.loads(line) for line in lines]


def test_migration_0028_schema_and_idempotency() -> None:
    db = get_db()
    names = {row["name"] for row in db.fetchall("SELECT name FROM sqlite_master")}
    assert "task_feedback" in names
    cols = {row["name"] for row in db.fetchall("PRAGMA table_info(task_feedback)")}
    assert cols == {
        "id",
        "tenant_id",
        "task_id",
        "rating",
        "thumbs",
        "label",
        "comment",
        "expected_output",
        "source",
        "actor",
        "metadata_json",
        "prompt_versions_json",
        "created_at",
        "updated_at",
    }
    indexes = {row["name"] for row in db.fetchall("PRAGMA index_list(task_feedback)")}
    assert "idx_task_feedback_tenant_task_created" in indexes
    assert "idx_task_feedback_tenant_created" in indexes
    assert "idx_task_feedback_tenant_label" in indexes
    versions = [
        row["version"]
        for row in db.fetchall("SELECT version FROM schema_migrations ORDER BY version")
    ]
    assert versions[-1] == 31
    assert (
        db.fetchone("SELECT name FROM schema_migrations WHERE version=28")["name"]
        == "0028_task_feedback"
    )
    with db.connect() as conn:
        again = apply_migrations(conn)
        from proagent_os.migrations import _migration_0028_task_feedback

        _migration_0028_task_feedback(conn)
    assert again == []
    cols_after = {row["name"] for row in db.fetchall("PRAGMA table_info(task_feedback)")}
    assert cols_after == cols


def test_record_list_delete_and_validation() -> None:
    tenant_id = _insert_tenant()
    other_id = _insert_tenant("Other Feedback Co")
    task_id = _insert_task(tenant_id)
    other_task = _insert_task(other_id)

    stored = record_feedback(
        tenant_id,
        task_id,
        rating=5,
        thumbs=1,
        label="accurate",
        comment="Looks right",
        expected_output="Conversion is stable.",
        actor="tester",
    )
    assert stored["rating"] == 5
    assert stored["thumbs"] == 1
    assert stored["label"] == "accurate"
    assert stored["prompt_versions"] == []

    listed = summarize_feedback(tenant_id)
    assert listed["total_count"] == 1
    assert listed["avg_rating"] == 5.0
    assert listed["thumbs_up_rate"] == 1.0

    with pytest.raises(FeedbackError, match="rating"):
        record_feedback(tenant_id, task_id, rating=9)
    with pytest.raises(FeedbackError, match="thumbs"):
        record_feedback(tenant_id, task_id, thumbs=0)
    with pytest.raises(FeedbackError, match="at least one"):
        record_feedback(tenant_id, task_id)
    with pytest.raises(FeedbackNotFound):
        record_feedback(tenant_id, "task_missing", rating=4)
    with pytest.raises(FeedbackNotFound):
        record_feedback(tenant_id, other_task, rating=4)
    with pytest.raises(FeedbackNotFound):
        record_feedback(other_id, task_id, rating=4)

    events = get_db().fetchall(
        "SELECT details_json FROM task_audit_events WHERE tenant_id=? AND event_type=?",
        (tenant_id, "task.feedback.recorded"),
    )
    assert events
    details = json.loads(events[0]["details_json"])
    assert details["feedback_id"] == stored["id"]
    assert details["rating"] == 5
    assert "comment" not in details
    assert "expected_output" not in details
    assert "Looks right" not in events[0]["details_json"]


def test_api_crud_validation_and_cross_tenant() -> None:
    with _client() as client:
        tenant = _create(client, "API Feedback Co")
        other = _create(client, "API Other Feedback Co")
        headers = _headers(tenant["api_key"])
        other_headers = _headers(other["api_key"])
        task_id = _insert_task(tenant["id"])
        other_task = _insert_task(other["id"])

        created = client.post(
            f"/api/v1/tasks/{task_id}/feedback",
            headers=headers,
            json={"rating": 4, "thumbs": 1, "label": "helpful", "comment": "solid"},
        )
        assert created.status_code == 201, created.text
        body = created.json()
        assert body["task_id"] == task_id
        feedback_id = body["id"]

        listed = client.get(f"/api/v1/tasks/{task_id}/feedback", headers=headers)
        assert listed.status_code == 200
        assert listed.json()["items"][0]["id"] == feedback_id

        tenant_list = client.get(
            "/api/v1/feedback",
            headers=headers,
            params={"label": "helpful", "min_rating": 4},
        )
        assert tenant_list.status_code == 200
        assert len(tenant_list.json()["items"]) == 1

        bad_rating = client.post(
            f"/api/v1/tasks/{task_id}/feedback",
            headers=headers,
            json={"rating": 0},
        )
        assert bad_rating.status_code == 422
        bad_thumbs = client.post(
            f"/api/v1/tasks/{task_id}/feedback",
            headers=headers,
            json={"thumbs": 0},
        )
        assert bad_thumbs.status_code == 422
        empty = client.post(
            f"/api/v1/tasks/{task_id}/feedback",
            headers=headers,
            json={},
        )
        assert empty.status_code == 422

        missing = client.post(
            "/api/v1/tasks/task_missing/feedback",
            headers=headers,
            json={"rating": 3},
        )
        assert missing.status_code == 404
        cross_task = client.post(
            f"/api/v1/tasks/{other_task}/feedback",
            headers=headers,
            json={"rating": 3},
        )
        assert cross_task.status_code == 404
        cross_list = client.get(
            f"/api/v1/tasks/{task_id}/feedback", headers=other_headers
        )
        assert cross_list.status_code == 404

        deleted = client.delete(f"/api/v1/feedback/{feedback_id}", headers=headers)
        assert deleted.status_code == 200
        gone = client.delete(f"/api/v1/feedback/{feedback_id}", headers=headers)
        assert gone.status_code == 404
        other_delete = client.delete(
            f"/api/v1/feedback/{feedback_id}", headers=other_headers
        )
        assert other_delete.status_code == 404

        admin = client.get("/api/v1/feedback", headers=ADMIN)
        assert admin.status_code == 400


@pytest.mark.asyncio
async def test_prompt_versions_snapshot_and_canary_summary() -> None:
    tenant_id = _insert_tenant("Canary Feedback Co")
    create_prompt_version(
        tenant_id,
        "planner",
        "You are the Planner agent. ACTIVE_PLANNER_V1 Create a short plan as JSON.",
        activate=True,
    )
    create_prompt_version(
        tenant_id,
        "planner",
        "You are the Planner agent. CANARY_PLANNER_V2 Create a short plan as JSON.",
    )
    services = get_services()
    active_run = await services.orchestrator.run_task(
        tenant_id, "Summarize conversion and recommend next steps."
    )
    assert active_run["status"] == "completed"
    active_fb = record_feedback(
        tenant_id,
        active_run["task_id"],
        rating=5,
        thumbs=1,
        label="accurate",
    )
    active_versions = active_fb["prompt_versions"]
    assert any(
        item["name"] == "planner" and item["version"] == 1 and item["channel"] == "active"
        for item in active_versions
    )
    snap = snapshot_prompt_versions(tenant_id, active_run["task_id"])
    assert snap == active_versions

    set_prompt_canary(tenant_id, "planner", 2, 100)
    canary_run = await services.orchestrator.run_task(
        tenant_id, "Summarize conversion and recommend next steps."
    )
    assert canary_run["status"] == "completed"
    canary_fb = record_feedback(
        tenant_id,
        canary_run["task_id"],
        rating=2,
        thumbs=-1,
        label="hallucination",
    )
    assert any(
        item["name"] == "planner" and item["version"] == 2 and item["channel"] == "canary"
        for item in canary_fb["prompt_versions"]
    )

    summary = summarize_feedback(tenant_id)
    assert summary["total_count"] == 2
    assert summary["rated_count"] == 2
    assert summary["avg_rating"] == 3.5
    assert summary["thumbs_up_count"] == 1
    assert summary["thumbs_down_count"] == 1
    assert summary["by_label"]["accurate"] == 1
    assert summary["by_source"]["human"] == 2
    by_prompt = {
        (item["name"], item["version"], item["channel"]): item
        for item in summary["by_prompt"]
    }
    active = by_prompt[("planner", 1, "active")]
    canary = by_prompt[("planner", 2, "canary")]
    assert active["count"] >= 1
    assert active["avg_rating"] == 5.0
    assert active["thumbs_up_count"] == 1
    assert canary["count"] >= 1
    assert canary["avg_rating"] == 2.0
    assert canary["thumbs_down_count"] == 1

    with _client() as client:
        tenant_row = get_db().fetchone(
            "SELECT api_key FROM tenants WHERE id=?", (tenant_id,)
        )
        headers = _headers(tenant_row["api_key"])
        api_summary = client.get("/api/v1/feedback/summary", headers=headers)
        assert api_summary.status_code == 200, api_summary.text
        payload = api_summary.json()
        channels = {(row["version"], row["channel"]) for row in payload["by_prompt"] if row["name"] == "planner"}
        assert (1, "active") in channels
        assert (2, "canary") in channels


def test_export_formats_and_filters() -> None:
    tenant_id = _insert_tenant("Export Co")
    high = _insert_task(
        tenant_id, input_text="Write a refund reply", result="Refund issued."
    )
    low = _insert_task(
        tenant_id, input_text="Write a shipping reply", result="Shipped tomorrow."
    )
    record_feedback(
        tenant_id,
        high,
        rating=5,
        thumbs=1,
        label="accurate",
        comment="good",
        expected_output="Your refund is on the way.",
    )
    record_feedback(
        tenant_id,
        low,
        rating=2,
        thumbs=-1,
        label="hallucination",
        comment="wrong date",
    )

    eval_rows = export_feedback_dataset(tenant_id, format="eval_jsonl", min_rating=4)
    assert len(eval_rows) == 1
    assert eval_rows[0]["task_id"] == high
    assert eval_rows[0]["goal"] == "Write a refund reply"
    assert eval_rows[0]["input"] == "Write a refund reply"
    assert eval_rows[0]["actual_output"] == "Refund issued."
    assert eval_rows[0]["expected_output"] == "Your refund is on the way."
    assert eval_rows[0]["feedback_id"]
    assert "prompt_versions" in eval_rows[0]

    sft_rows = export_feedback_dataset(tenant_id, format="openai_sft")
    assert len(sft_rows) == 2
    chosen = next(row for row in sft_rows if row["metadata"]["task_id"] == high)
    assert chosen["messages"][0] == {"role": "user", "content": "Write a refund reply"}
    assert chosen["messages"][1]["content"] == "Your refund is on the way."
    fallback = next(row for row in sft_rows if row["metadata"]["task_id"] == low)
    assert fallback["messages"][1]["content"] == "Shipped tomorrow."

    dpo_rows = export_feedback_dataset(tenant_id, format="dpo")
    assert len(dpo_rows) == 1
    assert dpo_rows[0]["prompt"] == "Write a refund reply"
    assert dpo_rows[0]["chosen"] == "Your refund is on the way."
    assert dpo_rows[0]["rejected"] == "Refund issued."

    # Rating-only rows created first must not consume the DPO export window.
    crowded = _insert_tenant("DPO Limit Co")
    older = _insert_task(crowded, input_text="Old rating only", result="No golden.")
    newer = _insert_task(
        crowded, input_text="Write a refund reply", result="Refund issued."
    )
    record_feedback(crowded, older, rating=3, label="helpful")
    record_feedback(
        crowded,
        newer,
        rating=5,
        expected_output="Your refund is on the way.",
    )
    limited = export_feedback_dataset(crowded, format="dpo", limit=1)
    assert len(limited) == 1
    assert limited[0]["prompt"] == "Write a refund reply"
    assert limited[0]["chosen"] == "Your refund is on the way."
    assert limited[0]["rejected"] == "Refund issued."

    only_golden = export_feedback_dataset(
        tenant_id, format="eval_jsonl", only_with_expected_output=True
    )
    assert len(only_golden) == 1
    thumbs_down = export_feedback_dataset(tenant_id, format="eval_jsonl", thumbs=-1)
    assert len(thumbs_down) == 1
    assert thumbs_down[0]["task_id"] == low

    with pytest.raises(FeedbackError, match="format"):
        export_feedback_dataset(tenant_id, format="csv")

    with _client() as client:
        tenant_row = get_db().fetchone(
            "SELECT api_key FROM tenants WHERE id=?", (tenant_id,)
        )
        headers = _headers(tenant_row["api_key"])
        exported = client.get(
            "/api/v1/feedback/export",
            headers=headers,
            params={"format": "eval_jsonl", "label": "accurate"},
        )
        assert exported.status_code == 200, exported.text
        assert exported.headers["content-type"].startswith("application/x-ndjson")
        rows = _jsonl(exported)
        assert len(rows) == 1
        assert rows[0]["label"] == "accurate"

        sft = client.get(
            "/api/v1/feedback/export",
            headers=headers,
            params={"format": "openai_sft"},
        )
        assert sft.status_code == 200
        assert len(_jsonl(sft)) == 2

        dpo = client.get(
            "/api/v1/feedback/export",
            headers=headers,
            params={"format": "dpo"},
        )
        assert dpo.status_code == 200
        assert len(_jsonl(dpo)) == 1


def test_dlp_export_redacts_pii_when_enabled() -> None:
    tenant_id = _insert_tenant("DLP Export Co")
    task_id = _insert_task(
        tenant_id,
        input_text=f"Email {EMAIL} about the outage",
        result=f"Contacted {EMAIL} with key {API_KEY}",
    )
    record_feedback(
        tenant_id,
        task_id,
        rating=3,
        comment=f"User wrote from {EMAIL}",
        expected_output=f"Reply to {EMAIL} without {API_KEY}",
        label="policy_violation",
    )

    raw = export_feedback_dataset(tenant_id, format="eval_jsonl", apply_dlp=True)
    blob = json.dumps(raw)
    assert EMAIL in blob
    assert API_KEY in blob

    upsert_policy(tenant_id, enabled=True, mode="warn")
    redacted = export_feedback_dataset(tenant_id, format="eval_jsonl", apply_dlp=True)
    redacted_blob = json.dumps(redacted)
    assert EMAIL not in redacted_blob
    assert API_KEY not in redacted_blob
    assert "[REDACTED:EMAIL]" in redacted_blob
    assert "[REDACTED:API_KEY]" in redacted_blob

    skipped = export_feedback_dataset(tenant_id, format="eval_jsonl", apply_dlp=False)
    skipped_blob = json.dumps(skipped)
    assert EMAIL in skipped_blob

    sft = export_feedback_dataset(tenant_id, format="openai_sft")
    sft_blob = json.dumps(sft)
    assert EMAIL not in sft_blob
    dpo = export_feedback_dataset(tenant_id, format="dpo")
    dpo_blob = json.dumps(dpo)
    assert EMAIL not in dpo_blob
    assert API_KEY not in dpo_blob

    with _client() as client:
        tenant_row = get_db().fetchone(
            "SELECT api_key FROM tenants WHERE id=?", (tenant_id,)
        )
        headers = _headers(tenant_row["api_key"])
        exported = client.get("/api/v1/feedback/export", headers=headers)
        assert exported.status_code == 200
        assert EMAIL not in exported.text
        assert API_KEY not in exported.text


def test_api_rbac_scoped_keys_and_tenant_isolation() -> None:
    with _client() as client:
        tenant = _create(client, "Feedback RBAC Co")
        other = _create(client, "Feedback Other RBAC Co")
        headers = _headers(tenant["api_key"])
        other_headers = _headers(other["api_key"])
        task_id = _insert_task(tenant["id"])
        created = client.post(
            f"/api/v1/tasks/{task_id}/feedback",
            headers=headers,
            json={"rating": 4, "label": "helpful"},
        )
        assert created.status_code == 201, created.text
        feedback_id = created.json()["id"]

        isolated = client.get("/api/v1/feedback", headers=other_headers)
        assert isolated.status_code == 200
        assert isolated.json()["items"] == []
        other_summary = client.get("/api/v1/feedback/summary", headers=other_headers)
        assert other_summary.status_code == 200
        assert other_summary.json()["total_count"] == 0

        reader = client.post(
            "/api/v1/tenants/me/keys",
            headers=headers,
            json={"name": "feedback-reader", "scopes": ["feedback.read"]},
        )
        assert reader.status_code == 200, reader.text
        reader_headers = _headers(reader.json()["api_key"])
        assert client.get("/api/v1/feedback", headers=reader_headers).status_code == 200
        assert (
            client.get("/api/v1/feedback/summary", headers=reader_headers).status_code
            == 200
        )
        denied = client.post(
            f"/api/v1/tasks/{task_id}/feedback",
            headers=reader_headers,
            json={"rating": 5},
        )
        assert denied.status_code == 403
        denied_delete = client.delete(
            f"/api/v1/feedback/{feedback_id}", headers=reader_headers
        )
        assert denied_delete.status_code == 403

        writer = client.post(
            "/api/v1/tenants/me/keys",
            headers=headers,
            json={"name": "feedback-writer", "scopes": ["feedback.read", "feedback.write"]},
        )
        assert writer.status_code == 200, writer.text
        writer_headers = _headers(writer.json()["api_key"])
        written = client.post(
            f"/api/v1/tasks/{task_id}/feedback",
            headers=writer_headers,
            json={"thumbs": -1, "comment": "needs work"},
        )
        assert written.status_code == 201, written.text

        no_scope = client.post(
            "/api/v1/tenants/me/keys",
            headers=headers,
            json={"name": "task-only", "scopes": ["task.read"]},
        )
        assert no_scope.status_code == 200, no_scope.text
        no_headers = _headers(no_scope.json()["api_key"])
        assert client.get("/api/v1/feedback", headers=no_headers).status_code == 403
        assert (
            client.get("/api/v1/feedback/export", headers=no_headers).status_code == 403
        )
        assert (
            client.post(
                f"/api/v1/tasks/{task_id}/feedback",
                headers=no_headers,
                json={"rating": 1},
            ).status_code
            == 403
        )

        readonly = _create(client, "Feedback Readonly Co")
        role = client.put(
            f"/api/v1/tenants/{readonly['id']}/role",
            headers=ADMIN,
            json={"role": "tenant_readonly"},
        )
        assert role.status_code == 200
        readonly_headers = _headers(readonly["api_key"])
        readonly_task = _insert_task(readonly["id"])
        assert client.get("/api/v1/feedback", headers=readonly_headers).status_code == 200
        blocked = client.post(
            f"/api/v1/tasks/{readonly_task}/feedback",
            headers=readonly_headers,
            json={"rating": 5},
        )
        assert blocked.status_code == 403

        assert has_permission("tenant_operator", Permission.FEEDBACK_WRITE)
        assert has_permission("tenant_readonly", Permission.FEEDBACK_READ)
        assert not has_permission("tenant_readonly", Permission.FEEDBACK_WRITE)
        assert has_permission("admin", Permission.FEEDBACK_READ)
        assert not has_permission("admin", Permission.FEEDBACK_WRITE)


def test_feedback_span_attributes(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PROAGENT_OTEL_EXPORTER", "memory")
    get_settings.cache_clear()
    reset_observability()
    reset_services()
    with _client() as client:
        tenant = _create(client, "Trace Feedback Co")
        headers = _headers(tenant["api_key"])
        task_id = _insert_task(tenant["id"])
        created = client.post(
            f"/api/v1/tasks/{task_id}/feedback",
            headers=headers,
            json={"rating": 4, "thumbs": 1, "label": "accurate", "source": "human"},
        )
        assert created.status_code == 201, created.text
        found = False
        for span in get_finished_spans():
            attrs = span.attributes
            if attrs.get("proagent.feedback.rating") == 4:
                assert attrs.get("proagent.feedback.thumbs") == 1
                assert attrs.get("proagent.feedback.label") == "accurate"
                assert attrs.get("proagent.feedback.source") == "human"
                found = True
                break
        assert found
