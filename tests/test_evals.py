"""Automated eval suites, graders, prompt pinning, and regression gates."""

from __future__ import annotations

import json
from typing import Any, Dict, List

import pytest
from fastapi.testclient import TestClient

from proagent_os.db import get_db, new_id, utcnow
from proagent_os.harness.dlp import upsert_policy
from proagent_os.harness.evals import (
    EvalError,
    _graders_for_case,
    compare_runs,
    create_case,
    create_suite,
    evaluate_regression_gate,
    grade_output,
    import_cases_from_feedback,
    run_suite,
)
from proagent_os.harness.quotas import upsert_tenant_quota
from proagent_os.harness.feedback import record_feedback
from proagent_os.harness.prompts import (
    create_prompt_version,
    promote_prompt_version,
    set_prompt_canary,
)
from proagent_os.main import create_app
from proagent_os.migrations import apply_migrations
from proagent_os.rbac import Permission, has_permission

ADMIN = {"Authorization": "Bearer test-admin-key"}
EMAIL = "alice.evals@example.com"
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


def _insert_tenant(name: str = "Eval Co") -> str:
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
) -> str:
    task_id = new_id("task")
    now = utcnow()
    get_db().insert(
        "tasks",
        {
            "id": task_id,
            "tenant_id": tenant_id,
            "conversation_id": None,
            "status": "completed",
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


def test_migration_0029_schema_and_idempotency() -> None:
    db = get_db()
    names = {row["name"] for row in db.fetchall("SELECT name FROM sqlite_master")}
    for table in ("eval_suites", "eval_cases", "eval_runs", "eval_case_results"):
        assert table in names
    suite_cols = {row["name"] for row in db.fetchall("PRAGMA table_info(eval_suites)")}
    assert suite_cols == {
        "id",
        "tenant_id",
        "name",
        "description",
        "prompt_key",
        "graders_json",
        "thresholds_json",
        "created_at",
        "updated_at",
    }
    case_cols = {row["name"] for row in db.fetchall("PRAGMA table_info(eval_cases)")}
    assert case_cols == {
        "id",
        "suite_id",
        "tenant_id",
        "goal",
        "expected_output",
        "expected_tools_json",
        "assertions_json",
        "metadata_json",
        "source_task_id",
        "created_at",
    }
    run_cols = {row["name"] for row in db.fetchall("PRAGMA table_info(eval_runs)")}
    assert run_cols == {
        "id",
        "suite_id",
        "tenant_id",
        "status",
        "prompt_key",
        "prompt_version",
        "baseline_run_id",
        "total_cases",
        "passed_cases",
        "failed_cases",
        "pass_rate",
        "avg_score",
        "avg_latency_ms",
        "total_tokens",
        "total_cost_usd",
        "regression_gate_passed",
        "regression_summary_json",
        "created_at",
        "completed_at",
    }
    result_cols = {
        row["name"] for row in db.fetchall("PRAGMA table_info(eval_case_results)")
    }
    assert result_cols == {
        "id",
        "run_id",
        "case_id",
        "tenant_id",
        "task_id",
        "passed",
        "score",
        "grader_results_json",
        "output_preview",
        "latency_ms",
        "tokens",
        "cost_usd",
        "error",
        "created_at",
    }
    versions = [
        row["version"]
        for row in db.fetchall("SELECT version FROM schema_migrations ORDER BY version")
    ]
    assert versions[-1] == 33
    assert (
        db.fetchone("SELECT name FROM schema_migrations WHERE version=29")["name"]
        == "0029_eval_suites"
    )
    with db.connect() as conn:
        again = apply_migrations(conn)
        from proagent_os.migrations import _migration_0029_eval_suites

        _migration_0029_eval_suites(conn)
    assert again == []


def test_suite_and_case_crud() -> None:
    tenant_id = _insert_tenant()
    other_id = _insert_tenant("Other Eval Co")
    suite = create_suite(
        tenant_id,
        "prompt regression",
        description="gate",
        prompt_key="planner",
        graders=[{"type": "contains", "value": "MockLLM"}],
        thresholds={"min_pass_rate": 0.5},
        actor="tester",
    )
    assert suite["name"] == "prompt regression"
    assert suite["prompt_key"] == "planner"
    case = create_case(
        tenant_id,
        suite["id"],
        "Summarize conversion",
        expected_output="MockLLM",
        expected_tools=["kb_search"],
        assertions=[{"type": "tool_called", "tool": "clock"}],
    )
    assert case["goal"] == "Summarize conversion"
    with pytest.raises(EvalError, match="name"):
        create_suite(tenant_id, "")
    with pytest.raises(Exception):
        create_case(other_id, suite["id"], "cross tenant")

    with _client() as client:
        tenant = _create(client, "API Eval Co")
        other = _create(client, "API Other Eval Co")
        headers = _headers(tenant["api_key"])
        other_headers = _headers(other["api_key"])
        created = client.post(
            "/api/v1/evals/suites",
            headers=headers,
            json={
                "name": "api suite",
                "prompt_key": "planner",
                "graders": [{"type": "contains", "value": "MockLLM"}],
            },
        )
        assert created.status_code == 201, created.text
        suite_id = created.json()["id"]
        listed = client.get("/api/v1/evals/suites", headers=headers)
        assert listed.status_code == 200
        assert listed.json()["items"][0]["id"] == suite_id
        fetched = client.get(f"/api/v1/evals/suites/{suite_id}", headers=headers)
        assert fetched.status_code == 200
        added = client.post(
            f"/api/v1/evals/suites/{suite_id}/cases",
            headers=headers,
            json={"goal": "Summarize conversion", "expected_tools": ["kb_search"]},
        )
        assert added.status_code == 201, added.text
        case_id = added.json()["id"]
        cases = client.get(f"/api/v1/evals/suites/{suite_id}/cases", headers=headers)
        assert cases.status_code == 200
        assert cases.json()["items"][0]["id"] == case_id
        cross = client.get(f"/api/v1/evals/suites/{suite_id}", headers=other_headers)
        assert cross.status_code == 404
        deleted_case = client.delete(
            f"/api/v1/evals/suites/{suite_id}/cases/{case_id}",
            headers=headers,
        )
        assert deleted_case.status_code == 200
        deleted_suite = client.delete(
            f"/api/v1/evals/suites/{suite_id}", headers=headers
        )
        assert deleted_suite.status_code == 200
        missing = client.get(f"/api/v1/evals/suites/{suite_id}", headers=headers)
        assert missing.status_code == 404


def test_api_rbac_scoped_keys_and_tenant_isolation() -> None:
    with _client() as client:
        tenant = _create(client, "Eval RBAC Co")
        other = _create(client, "Eval Other RBAC Co")
        headers = _headers(tenant["api_key"])
        other_headers = _headers(other["api_key"])
        created = client.post(
            "/api/v1/evals/suites",
            headers=headers,
            json={"name": "rbac suite"},
        )
        assert created.status_code == 201, created.text
        suite_id = created.json()["id"]

        isolated = client.get("/api/v1/evals/suites", headers=other_headers)
        assert isolated.status_code == 200
        assert isolated.json()["items"] == []

        reader = client.post(
            "/api/v1/tenants/me/keys",
            headers=headers,
            json={"name": "eval-reader", "scopes": ["eval.read"]},
        )
        assert reader.status_code == 200, reader.text
        reader_headers = _headers(reader.json()["api_key"])
        assert client.get("/api/v1/evals/suites", headers=reader_headers).status_code == 200
        denied = client.post(
            "/api/v1/evals/suites",
            headers=reader_headers,
            json={"name": "nope"},
        )
        assert denied.status_code == 403

        writer = client.post(
            "/api/v1/tenants/me/keys",
            headers=headers,
            json={"name": "eval-writer", "scopes": ["eval.read", "eval.write"]},
        )
        assert writer.status_code == 200, writer.text
        writer_headers = _headers(writer.json()["api_key"])
        written = client.post(
            f"/api/v1/evals/suites/{suite_id}/cases",
            headers=writer_headers,
            json={"goal": "Summarize conversion"},
        )
        assert written.status_code == 201, written.text

        no_scope = client.post(
            "/api/v1/tenants/me/keys",
            headers=headers,
            json={"name": "task-only", "scopes": ["task.read"]},
        )
        assert no_scope.status_code == 200, no_scope.text
        no_headers = _headers(no_scope.json()["api_key"])
        assert client.get("/api/v1/evals/suites", headers=no_headers).status_code == 403

        readonly = _create(client, "Eval Readonly Co")
        role = client.put(
            f"/api/v1/tenants/{readonly['id']}/role",
            headers=ADMIN,
            json={"role": "tenant_readonly"},
        )
        assert role.status_code == 200
        readonly_headers = _headers(readonly["api_key"])
        assert client.get("/api/v1/evals/suites", headers=readonly_headers).status_code == 200
        blocked = client.post(
            "/api/v1/evals/suites",
            headers=readonly_headers,
            json={"name": "blocked"},
        )
        assert blocked.status_code == 403

        assert has_permission("tenant_operator", Permission.EVAL_WRITE)
        assert has_permission("tenant_readonly", Permission.EVAL_READ)
        assert not has_permission("tenant_readonly", Permission.EVAL_WRITE)
        assert has_permission("admin", Permission.EVAL_READ)
        assert not has_permission("admin", Permission.EVAL_WRITE)


@pytest.mark.asyncio
async def test_deterministic_graders() -> None:
    output = "Hello Conversion Report"
    tools = ["kb_search", "clock"]
    results = await grade_output(
        output,
        [
            {"type": "contains", "value": "conversion"},
            {"type": "contains", "value": "Conversion", "case_sensitive": True},
            {"type": "not_contains", "value": "secret"},
            {"type": "regex", "pattern": r"hello\s+conversion"},
            {"type": "exact_match", "value": "hello conversion report"},
            {
                "type": "json_schema",
                "schema": {
                    "type": "object",
                    "properties": {"ok": {"type": "boolean"}},
                    "required": ["ok"],
                },
            },
            {"type": "tool_called", "tool": "kb_search"},
            {"type": "tool_not_called", "tool": "http_fetch"},
            {"type": "max_latency_ms", "value": 50},
            {"type": "max_cost_usd", "value": 0.01},
        ],
        tools=tools,
        latency_ms=12,
        cost_usd=0.0,
    )
    by_type = {item["type"]: item for item in results}
    assert by_type["contains"]["passed"] is True
    assert results[1]["passed"] is True
    assert by_type["not_contains"]["passed"] is True
    assert by_type["regex"]["passed"] is True
    assert by_type["exact_match"]["passed"] is True
    assert by_type["json_schema"]["passed"] is False
    assert by_type["tool_called"]["passed"] is True
    assert by_type["tool_not_called"]["passed"] is True
    assert by_type["max_latency_ms"]["passed"] is True
    assert by_type["max_cost_usd"]["passed"] is True

    json_ok = await grade_output(
        '{"ok": true}',
        [
            {
                "type": "json_schema",
                "schema": {
                    "type": "object",
                    "properties": {"ok": {"type": "boolean"}},
                    "required": ["ok"],
                },
            }
        ],
    )
    assert json_ok[0]["passed"] is True

    failed = await grade_output(
        "Hello",
        [
            {"type": "contains", "value": "missing"},
            {"type": "not_contains", "value": "Hello"},
            {"type": "regex", "pattern": r"^zzz$"},
            {"type": "exact_match", "value": "other"},
            {"type": "tool_called", "tool": "http_fetch"},
            {"type": "tool_not_called", "tool": "kb_search"},
            {"type": "max_latency_ms", "value": 1},
            {"type": "max_cost_usd", "value": 0.0},
        ],
        tools=["kb_search"],
        latency_ms=9,
        cost_usd=0.5,
    )
    assert all(item["passed"] is False for item in failed)

    with pytest.raises(EvalError, match="regex"):
        await grade_output("x", [{"type": "regex", "pattern": "(a+)+"}])
    with pytest.raises(EvalError, match="regex"):
        await grade_output("x", [{"type": "regex", "pattern": "(a|aa)+$"}])


@pytest.mark.asyncio
async def test_llm_judge_mock_mode() -> None:
    passed = await grade_output(
        "A complete answer",
        [{"type": "llm_judge", "rubric": "Answer the question clearly."}],
        goal="Summarize conversion",
    )
    assert passed[0]["passed"] is True
    assert 0.0 <= passed[0]["score"] <= 1.0
    assert passed[0]["reason"]

    failed = await grade_output(
        "",
        [{"type": "llm_judge", "rubric": "must fail when empty"}],
        goal="Summarize conversion",
    )
    assert failed[0]["passed"] is False
    assert failed[0]["score"] == 0.0


def test_import_from_feedback_scrubs_pii() -> None:
    tenant_id = _insert_tenant("Import Eval Co")
    suite = create_suite(tenant_id, "imported")
    task_id = _insert_task(
        tenant_id,
        input_text=f"Email {EMAIL} about the outage",
        result=f"Contacted {EMAIL} with key {API_KEY}",
    )
    record_feedback(
        tenant_id,
        task_id,
        rating=5,
        thumbs=1,
        expected_output=f"Reply to {EMAIL} without {API_KEY}",
        label="accurate",
    )
    upsert_policy(tenant_id, enabled=True, mode="warn")
    imported = import_cases_from_feedback(tenant_id, suite["id"])
    assert imported["imported"] == 1
    case = imported["items"][0]
    blob = json.dumps(case)
    assert EMAIL not in blob
    assert API_KEY not in blob
    assert "[REDACTED:EMAIL]" in blob
    stored = get_db().fetchone("SELECT goal, expected_output FROM eval_cases WHERE id=?", (case["id"],))
    stored_blob = json.dumps(stored)
    assert EMAIL not in stored_blob
    assert API_KEY not in stored_blob

    with _client() as client:
        tenant_row = get_db().fetchone("SELECT api_key FROM tenants WHERE id=?", (tenant_id,))
        headers = _headers(tenant_row["api_key"])
        listed = client.get(
            f"/api/v1/evals/suites/{suite['id']}/cases", headers=headers
        )
        assert listed.status_code == 200
        assert EMAIL not in listed.text


@pytest.mark.asyncio
async def test_prompt_version_pinning_does_not_mutate_canary() -> None:
    tenant_id = _insert_tenant("Pin Eval Co")
    v1 = create_prompt_version(
        tenant_id, "planner", "You are the Planner agent. Version one plan."
    )
    v2 = create_prompt_version(
        tenant_id, "planner", "You are the Planner agent. Version two plan."
    )
    promote_prompt_version(tenant_id, "planner", v2["version"])
    set_prompt_canary(tenant_id, "planner", v1["version"], 100)
    before = get_db().fetchone(
        "SELECT active_version, canary_version, canary_percent FROM prompt_deployments "
        "WHERE tenant_id=? AND name=?",
        (tenant_id, "planner"),
    )
    suite = create_suite(
        tenant_id,
        "pin suite",
        prompt_key="planner",
        graders=[{"type": "contains", "value": "MockLLM"}],
    )
    create_case(tenant_id, suite["id"], "Summarize conversion")
    run = await run_suite(tenant_id, suite["id"], prompt_version=v2["version"])
    assert run["status"] == "completed"
    assert run["prompt_version"] == v2["version"]
    task_id = run["results"][0]["task_id"]
    events = get_db().fetchall(
        "SELECT details_json FROM task_audit_events WHERE tenant_id=? AND task_id=? AND event_type=?",
        (tenant_id, task_id, "prompt.resolved"),
    )
    pinned = []
    for row in events:
        details = json.loads(row["details_json"])
        if details.get("name") == "planner":
            pinned.append(details)
    assert pinned
    assert pinned[0]["version"] == v2["version"]
    assert pinned[0]["channel"] == "pinned"
    after = get_db().fetchone(
        "SELECT active_version, canary_version, canary_percent FROM prompt_deployments "
        "WHERE tenant_id=? AND name=?",
        (tenant_id, "planner"),
    )
    assert after == before
    assert int(after["canary_percent"]) == 100
    assert int(after["canary_version"]) == v1["version"]


@pytest.mark.asyncio
async def test_run_compare_and_regression_gate() -> None:
    tenant_id = _insert_tenant("Gate Eval Co")
    suite = create_suite(
        tenant_id,
        "gate suite",
        graders=[
            {"type": "contains", "value": "MockLLM"},
            {"type": "tool_called", "tool": "kb_search"},
        ],
        thresholds={
            "min_pass_rate": 1.0,
            "max_pass_rate_drop": 0.0,
            "max_score_drop": 0.0,
            "max_cost_increase_ratio": 10.0,
        },
    )
    create_case(tenant_id, suite["id"], "Summarize conversion")
    baseline = await run_suite(tenant_id, suite["id"])
    assert baseline["status"] == "completed"
    assert baseline["pass_rate"] == 1.0
    assert baseline["regression_gate_passed"] is True
    assert baseline["results"][0]["passed"] is True

    current = await run_suite(
        tenant_id, suite["id"], baseline_run_id=baseline["id"]
    )
    assert current["regression_gate_passed"] is True
    comparison = compare_runs(tenant_id, current["id"], baseline["id"])
    assert comparison["pass_rate_delta"] == 0.0
    assert comparison["avg_score_delta"] == 0.0
    assert comparison["regressed_case_ids"] == []
    assert "improved_case_ids" in comparison
    assert "reasons" in comparison

    failing = create_suite(
        tenant_id,
        "failing suite",
        graders=[{"type": "contains", "value": "this-string-is-absent"}],
        thresholds={"min_pass_rate": 1.0},
    )
    create_case(tenant_id, failing["id"], "Summarize conversion")
    failed_run = await run_suite(tenant_id, failing["id"])
    assert failed_run["pass_rate"] == 0.0
    assert failed_run["regression_gate_passed"] is False
    assert failed_run["regression_summary"]["reasons"]

    passed, summary = evaluate_regression_gate(
        {"pass_rate": 0.5, "avg_score": 0.5},
        thresholds={"min_pass_rate": 0.9, "max_pass_rate_drop": 0.1},
        comparison={
            "pass_rate_delta": -0.5,
            "avg_score_delta": -0.4,
            "regressed_case_ids": ["ecs_1"],
            "improved_case_ids": [],
            "cost_increase_ratio": 2.0,
            "baseline_run_id": "ern_base",
            "reasons": [],
        },
    )
    assert passed is False
    assert summary["regressed_case_ids"] == ["ecs_1"]
    assert summary["pass_rate_delta"] == -0.5

    with _client() as client:
        tenant_row = get_db().fetchone(
            "SELECT api_key FROM tenants WHERE id=?", (tenant_id,)
        )
        headers = _headers(tenant_row["api_key"])
        listed = client.get(
            f"/api/v1/evals/suites/{suite['id']}/runs", headers=headers
        )
        assert listed.status_code == 200
        assert len(listed.json()["items"]) >= 2
        fetched = client.get(
            f"/api/v1/evals/runs/{current['id']}", headers=headers
        )
        assert fetched.status_code == 200
        assert fetched.json()["results"]
        compared = client.get(
            f"/api/v1/evals/runs/{current['id']}/compare/{baseline['id']}",
            headers=headers,
        )
        assert compared.status_code == 200
        body = compared.json()
        assert "pass_rate_delta" in body
        assert "regressed_case_ids" in body


def test_default_graders_are_provider_independent() -> None:
    graders = _graders_for_case({"graders": []}, {"expected_output": None, "expected_tools": []})
    assert graders == []
    covered = _graders_for_case(
        {"graders": [{"type": "tool_called", "tool": "kb_search"}]},
        {"expected_tools": ["kb_search", "http_fetch"]},
    )
    tools = [item.get("tool") for item in covered if item.get("type") == "tool_called"]
    assert tools == ["kb_search", "http_fetch"]


@pytest.mark.asyncio
async def test_regex_rejects_or_bounds_catastrophic_patterns() -> None:
    with pytest.raises(EvalError, match="regex"):
        await grade_output("a" * 41 + "b", [{"type": "regex", "pattern": "(a|aa)+$"}])


def test_cost_gate_fails_when_spend_rises_from_zero() -> None:
    passed, summary = evaluate_regression_gate(
        {"pass_rate": 1.0, "avg_score": 1.0},
        thresholds={"max_cost_increase_ratio": 1.25},
        comparison={
            "pass_rate_delta": 0.0,
            "avg_score_delta": 0.0,
            "regressed_case_ids": [],
            "improved_case_ids": [],
            "cost_increase_ratio": None,
            "cost_increased_from_zero": True,
            "baseline_run_id": "ern_base",
            "reasons": [],
        },
    )
    assert passed is False
    assert any("zero baseline" in reason for reason in summary["reasons"])

    zero_ok, _ = evaluate_regression_gate(
        {"pass_rate": 1.0, "avg_score": 1.0},
        thresholds={"max_cost_increase_ratio": 1.25},
        comparison={
            "pass_rate_delta": 0.0,
            "avg_score_delta": 0.0,
            "regressed_case_ids": [],
            "improved_case_ids": [],
            "cost_increase_ratio": 1.0,
            "cost_increased_from_zero": False,
            "baseline_run_id": "ern_base",
            "reasons": [],
        },
    )
    assert zero_ok is True


@pytest.mark.asyncio
async def test_eval_run_respects_tenant_quota() -> None:
    tenant_id = _insert_tenant("Quota Eval Co")
    suite = create_suite(
        tenant_id,
        "quota suite",
        graders=[{"type": "contains", "value": "MockLLM"}],
    )
    create_case(tenant_id, suite["id"], "Summarize conversion")
    upsert_tenant_quota(tenant_id, daily_max_tasks=1)
    first = await run_suite(tenant_id, suite["id"])
    assert first["status"] == "completed"
    with pytest.raises(Exception) as excinfo:
        await run_suite(tenant_id, suite["id"])
    from proagent_os.harness.quotas import TenantQuotaExceeded

    assert isinstance(excinfo.value, TenantQuotaExceeded)

    with _client() as client:
        tenant_row = get_db().fetchone(
            "SELECT api_key FROM tenants WHERE id=?", (tenant_id,)
        )
        headers = _headers(tenant_row["api_key"])
        blocked = client.post(
            f"/api/v1/evals/suites/{suite['id']}/runs",
            headers=headers,
            json={},
        )
        assert blocked.status_code == 429
        assert blocked.json()["error"] == "tenant_quota_exceeded"
