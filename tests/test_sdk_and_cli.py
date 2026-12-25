"""Typed SDK clients and the ``proagent`` CLI against the real FastAPI app."""

from __future__ import annotations

import io
import json
import socket
import threading
import time
from contextlib import redirect_stderr, redirect_stdout
from typing import Any, Dict, Iterator, List

import httpx
import pytest
from fastapi.testclient import TestClient

from proagent_os.client import (
    AsyncProAgentClient,
    ProAgentAuthError,
    ProAgentClient,
    ProAgentNotFoundError,
    ProAgentRateLimitError,
    ProAgentValidationError,
    SSEEvent,
    parse_sse_text,
)
from proagent_os.cli import _regression_failed_run, main as cli_main
from proagent_os.config import get_settings
from proagent_os.main import create_app
from proagent_os.rbac import Role, set_tenant_role
from proagent_os.ratelimit import reset_rate_limiter
from proagent_os.services import reset_services

ADMIN = {"Authorization": "Bearer test-admin-key"}
SECRET_KEY = "pk_sdk_secret_do_not_leak_9f3a"


def _app_client() -> TestClient:
    return TestClient(create_app())


def _create_tenant(name: str = "SDK Co") -> Dict[str, Any]:
    client = _app_client()
    resp = client.post(
        "/api/v1/tenants",
        headers=ADMIN,
        json={"name": name, "tone": "concise"},
    )
    assert resp.status_code == 200, resp.text
    return resp.json()


def _sync_sdk(api_key: str, http: TestClient | None = None) -> ProAgentClient:
    transport_client = http or _app_client()
    return ProAgentClient(
        base_url="http://testserver",
        api_key=api_key,
        client=transport_client,
    )


def _async_sdk(api_key: str) -> AsyncProAgentClient:
    app = create_app()
    transport = httpx.ASGITransport(app=app)
    return AsyncProAgentClient(
        base_url="http://testserver",
        api_key=api_key,
        transport=transport,
    )


def _task_id(payload: Dict[str, Any]) -> str:
    return str(payload.get("task_id") or payload.get("id") or "")


# ---------------------------------------------------------------------------
# SSE parser
# ---------------------------------------------------------------------------


def test_regression_gate_honors_successful_threshold_without_baseline() -> None:
    passing = {
        "regression_gate_passed": True,
        "passed": False,
        "pass_rate": 0.9,
        "failed_cases": 1,
        "regression_summary": {"thresholds": {"min_pass_rate": 0.8}},
    }
    assert _regression_failed_run(passing, baseline_supplied=False) is False
    assert _regression_failed_run(passing, baseline_supplied=True) is False

    failing = dict(passing)
    failing["regression_gate_passed"] = False
    failing["pass_rate"] = 0.7
    assert _regression_failed_run(failing, baseline_supplied=False) is True

    unknown_gate = {
        "pass_rate": 0.7,
        "failed_cases": 1,
        "regression_summary": {"thresholds": {"min_pass_rate": 0.8}},
    }
    assert _regression_failed_run(unknown_gate, baseline_supplied=False) is True


def test_sse_parser_decodes_json_and_falls_back_to_string() -> None:
    text = (
        "id: 1\n"
        "event: task.started\n"
        'data: {"task_id":"t1"}\n'
        "\n"
        ": keepalive\n"
        "\n"
        "event: note\n"
        "data: not-json\n"
        "\n"
    )
    events = parse_sse_text(text)
    assert len(events) == 2
    assert events[0] == SSEEvent(
        event="task.started",
        data={"task_id": "t1"},
        raw_data='{"task_id":"t1"}',
        id="1",
    )
    assert events[1].event == "note"
    assert events[1].data == "not-json"
    assert events[1].raw_data == "not-json"


# ---------------------------------------------------------------------------
# Auth, secrets, error hierarchy
# ---------------------------------------------------------------------------


def test_sync_repr_and_errors_do_not_leak_api_key() -> None:
    tenant = _create_tenant("Secret Co")
    key = tenant["api_key"]
    with _sync_sdk(key) as client:
        rendered = repr(client) + str(client)
        assert key not in rendered
        assert "api_key" not in rendered
        try:
            client.tasks.get("missing-task-id")
        except ProAgentNotFoundError as exc:
            blob = repr(exc) + str(exc) + str(exc.detail)
            assert key not in blob
        else:
            raise AssertionError("expected 404")


@pytest.mark.asyncio
async def test_async_repr_does_not_leak_api_key() -> None:
    tenant = _create_tenant("Async Secret Co")
    key = tenant["api_key"]
    async with _async_sdk(key) as client:
        assert key not in repr(client)
        assert key not in str(client)


def test_sync_auth_and_error_hierarchy(monkeypatch: pytest.MonkeyPatch) -> None:
    tenant = _create_tenant("Auth Co")
    key = tenant["api_key"]

    with _sync_sdk("wrong-key-value") as bad:
        with pytest.raises(ProAgentAuthError) as caught:
            bad.tasks.list()
        assert caught.value.status_code == 401
        assert "wrong-key-value" not in str(caught.value)

    set_tenant_role(tenant["id"], Role.TENANT_READONLY.value)
    with _sync_sdk(key) as client:
        with pytest.raises(ProAgentAuthError) as forbidden:
            client.tasks.create("should be forbidden")
        assert forbidden.value.status_code == 403

        with pytest.raises(ProAgentNotFoundError) as missing:
            client.tasks.get("does-not-exist")
        assert missing.value.status_code == 404

        with pytest.raises(ProAgentValidationError) as invalid:
            client.request("POST", "/api/v1/tasks", json={"input": 123})
        assert invalid.value.status_code == 422

    monkeypatch.setenv("PROAGENT_RATE_LIMIT_ENABLED", "true")
    monkeypatch.setenv("PROAGENT_RATE_LIMIT_REQUESTS", "1")
    monkeypatch.setenv("PROAGENT_RATE_LIMIT_WINDOW_SECONDS", "60")
    get_settings.cache_clear()
    reset_rate_limiter()
    # Pin the fixed window so a minute-boundary rollover cannot turn the
    # second tenant request into HTTP 200.
    monkeypatch.setattr("proagent_os.ratelimit.time.time", lambda: 1_700_000_000.0)
    operator = _create_tenant("Rate Co")
    with _sync_sdk(operator["api_key"]) as client:
        client.usage.get()
        with pytest.raises(ProAgentRateLimitError) as limited:
            client.usage.get()
        assert limited.value.status_code == 429
        assert limited.value.retry_after is not None
        assert limited.value.retry_after >= 1
        assert "Retry-After" in {k.title() for k in limited.value.headers} or any(
            k.lower() == "retry-after" for k in limited.value.headers
        )


@pytest.mark.asyncio
async def test_async_auth_errors() -> None:
    tenant = _create_tenant("Async Auth Co")
    async with _async_sdk("nope") as bad:
        with pytest.raises(ProAgentAuthError) as caught:
            await bad.tasks.list()
        assert caught.value.status_code == 401
    async with _async_sdk(tenant["api_key"]) as client:
        health = await client.health()
        assert health["status"] == "ok"
        with pytest.raises(ProAgentNotFoundError):
            await client.tasks.get("missing")


# ---------------------------------------------------------------------------
# Sync SDK resource coverage
# ---------------------------------------------------------------------------


def test_sync_sdk_tasks_evals_and_cache(monkeypatch: pytest.MonkeyPatch) -> None:
    tenant = _create_tenant("Sync Tasks Co")
    key = tenant["api_key"]
    with _sync_sdk(key) as client:
        health = client.health()
        assert health["status"] == "ok"

        created = client.tasks.create(
            "Summarize conversion",
            session_id="sess_sdk_1",
            idempotency_key="sdk-idem-1",
        )
        task_id = _task_id(created)
        assert task_id
        replayed = client.tasks.create(
            "Summarize conversion",
            session_id="sess_sdk_1",
            idempotency_key="sdk-idem-1",
        )
        assert _task_id(replayed) == task_id
        headers = {k.lower(): v for k, v in client.last_headers.items()}
        assert headers.get("x-idempotency-replayed") == "true"

        fetched = client.tasks.get(task_id)
        assert fetched["id"] == task_id or fetched.get("task_id") == task_id
        listed = client.tasks.list()
        assert any((item.get("id") or item.get("task_id")) == task_id for item in listed)

        bundle = client.tasks.replay(task_id)
        assert isinstance(bundle, dict)

        events = list(client.tasks.stream("Summarize conversion"))
        assert events
        assert all(isinstance(item, SSEEvent) for item in events)
        assert any(item.event in {"task.completed", "hitl.paused", "task.failed"} for item in events)

        suite = client.evals.create_suite(
            "sdk suite",
            graders=[{"type": "contains", "value": "MockLLM"}],
            thresholds={"min_pass_rate": 1.0},
        )
        suite_id = suite["id"]
        listed_suites = client.evals.list_suites()
        assert any(item["id"] == suite_id for item in listed_suites["items"])
        assert client.evals.get_suite(suite_id)["id"] == suite_id
        case = client.evals.create_case(
            suite_id,
            "Summarize conversion",
            expected_output="MockLLM",
        )
        cases = client.evals.list_cases(suite_id)
        assert any(item["id"] == case["id"] for item in cases["items"])
        run = client.evals.run_suite(suite_id)
        assert run["status"] == "completed"
        assert client.evals.get_run(run["id"])["id"] == run["id"]
        runs = client.evals.list_runs(suite_id)
        assert any(item["id"] == run["id"] for item in runs["items"])
        second = client.evals.run_suite(suite_id, baseline_run_id=run["id"])
        comparison = client.evals.compare_runs(second["id"], run["id"])
        assert comparison["baseline_run_id"] == run["id"]
        imported = client.evals.import_from_feedback(suite_id)
        assert isinstance(imported, dict)
        client.evals.delete_case(suite_id, case["id"])
        client.evals.delete_suite(suite_id)

        policy = client.cache.get_policy()
        assert "enabled" in policy
        updated = client.cache.update_policy(
            enabled=True,
            llm_cache_enabled=True,
            tool_cache_enabled=True,
        )
        assert updated["enabled"] is True
        client.tasks.create("Cache this conversion summary", bypass_cache=True)
        assert client.tasks.last_cache_status() in {None, "BYPASS", "MISS", "HIT", "SEMANTIC_HIT"}
        stats = client.cache.stats()
        assert isinstance(stats, dict)
        entries = client.cache.list_entries()
        assert "items" in entries or isinstance(entries, dict)
        if entries.get("items"):
            client.cache.delete_entry(entries["items"][0]["id"])
        client.cache.invalidate()


def test_sync_sdk_hitl_decide_and_cancel(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PROAGENT_TOOL_APPROVAL_REQUIRED", "clock")
    get_settings.cache_clear()
    reset_services()
    tenant = _create_tenant("HITL SDK Co")
    with _sync_sdk(tenant["api_key"]) as client:
        paused = client.tasks.create("What time is it")
        task_id = _task_id(paused)
        current = client.tasks.get(task_id)
        assert current["status"] == "awaiting_human"
        approved = client.tasks.decide(task_id, approve=True, reason="ok")
        assert approved["status"] in {"completed", "running", "awaiting_human"}

        paused2 = client.tasks.create("What time is it again")
        task_id2 = _task_id(paused2)
        rejected = client.tasks.decide(task_id2, reject=True, reason="no")
        assert rejected["status"] in {"cancelled", "canceled"}

        paused3 = client.tasks.create("Cancel this clock pause")
        task_id3 = _task_id(paused3)
        canceled = client.tasks.cancel(task_id3, reason="stop")
        assert canceled.get("canceled") is True or canceled.get("status") in {
            "canceled",
            "cancelled",
        }


def test_sync_sdk_prompts_kb_memories_feedback_schedules_dlp_usage_sessions(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tenant = _create_tenant("Resources Co")
    with _sync_sdk(tenant["api_key"]) as client:
        version = client.prompts.create_version(
            "planner",
            "Plan: {{goal}}",
            activate=True,
        )
        assert version["version"] >= 1
        listed = client.prompts.list()
        assert listed["items"]
        versions = client.prompts.list_versions("planner")
        assert versions["items"]
        got = client.prompts.get_version("planner", version["version"])
        assert got["version"] == version["version"]
        v2 = client.prompts.create_version("planner", "Plan carefully: {{goal}}")
        client.prompts.promote("planner", v2["version"])
        client.prompts.set_canary("planner", version["version"], 10)
        resolved = client.prompts.resolve("planner", seed="abc", variables={"goal": "x"})
        assert resolved
        client.prompts.rollback("planner", version["version"])
        client.prompts.delete("planner")

        ingested = client.kb.ingest_text(
            "Refunds are available within 30 days.",
            source="policy",
            title="Refunds",
        )
        assert ingested
        upload = tmp_path / "notes.md"
        upload.write_text("Harborline API 5xx runbook notes", encoding="utf-8")
        file_ingested = client.kb.ingest_file(upload)
        assert file_ingested
        bytes_ingested = client.kb.ingest_file(
            b"Byte ingest document about conversion",
            filename="bytes.txt",
        )
        assert bytes_ingested
        docs = client.kb.list_documents()
        assert docs
        hits = client.kb.search("refunds", mode="bm25", top_k=3)
        assert "hits" in hits

        memory = client.memories.create("Prefers concise answers", tags=["pref"])
        memory_id = memory["id"]
        assert client.memories.get(memory_id)["id"] == memory_id
        listed_mem = client.memories.list()
        assert any(item["id"] == memory_id for item in listed_mem["items"])
        searched = client.memories.search("concise")
        assert "hits" in searched
        client.memories.delete(memory_id)

        task = client.tasks.create("Summarize conversion")
        task_id = _task_id(task)
        feedback = client.feedback.create_for_task(
            task_id, rating=5, thumbs=1, label="good", comment="ok"
        )
        feedback_id = feedback["id"]
        assert client.feedback.list_for_task(task_id)["items"]
        assert client.feedback.list()["items"]
        summary = client.feedback.summary()
        assert isinstance(summary, dict)
        exported = client.feedback.export()
        assert isinstance(exported, list)
        client.feedback.delete(feedback_id)

        schedule = client.schedules.create(
            "hourly",
            "Summarize conversion",
            interval_seconds=3600,
        )
        schedule_id = schedule["id"]
        assert client.schedules.get(schedule_id)["id"] == schedule_id
        assert client.schedules.list()["items"]
        client.schedules.update(schedule_id, name="hourly-updated")
        client.schedules.pause(schedule_id)
        client.schedules.resume(schedule_id)
        triggered = client.schedules.trigger(schedule_id, force=True)
        assert triggered
        client.schedules.delete(schedule_id)

        policy = client.dlp.get_policy()
        assert "enabled" in policy
        updated = client.dlp.update_policy(enabled=True, mode="redact")
        assert updated["enabled"] is True
        scanned = client.dlp.test("Contact me at jane@example.com")
        assert isinstance(scanned, dict)
        reset = client.dlp.reset_policy()
        assert reset["enabled"] is False

        usage = client.usage.get()
        assert isinstance(usage, dict)

        grants = client.sessions.list_approval_grants("sess_sdk_grants")
        assert "grants" in grants
        revoked = client.sessions.revoke_approval_grants("sess_sdk_grants")
        assert "revoked" in revoked


# ---------------------------------------------------------------------------
# Async SDK coverage
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_async_sdk_core_resources(tmp_path) -> None:
    tenant = _create_tenant("Async Resources Co")
    async with _async_sdk(tenant["api_key"]) as client:
        health = await client.health()
        assert health["status"] == "ok"
        created = await client.tasks.create(
            "Summarize conversion",
            idempotency_key="async-idem-1",
        )
        task_id = _task_id(created)
        replayed = await client.tasks.create(
            "Summarize conversion",
            idempotency_key="async-idem-1",
        )
        assert _task_id(replayed) == task_id
        fetched = await client.tasks.get(task_id)
        assert (fetched.get("id") or fetched.get("task_id")) == task_id
        listed = await client.tasks.list()
        assert listed
        await client.tasks.replay(task_id)

        events: List[SSEEvent] = []
        async for event in client.tasks.stream("Summarize conversion"):
            events.append(event)
        assert events

        suite = await client.evals.create_suite(
            "async suite",
            graders=[{"type": "contains", "value": "MockLLM"}],
        )
        case = await client.evals.create_case(suite["id"], "Summarize conversion")
        run = await client.evals.run_suite(suite["id"])
        second = await client.evals.run_suite(suite["id"], baseline_run_id=run["id"])
        compared = await client.evals.compare_runs(second["id"], run["id"])
        assert compared["run_id"] == second["id"]
        await client.evals.list_suites()
        await client.evals.get_suite(suite["id"])
        await client.evals.list_cases(suite["id"])
        await client.evals.list_runs(suite["id"])
        await client.evals.get_run(run["id"])
        await client.evals.import_from_feedback(suite["id"])
        await client.evals.delete_case(suite["id"], case["id"])
        await client.evals.delete_suite(suite["id"])

        await client.prompts.create_version("planner", "Async plan {{goal}}", activate=True)
        await client.prompts.list()
        await client.prompts.list_versions("planner")
        versions = await client.prompts.list_versions("planner")
        ver = versions["items"][0]["version"]
        await client.prompts.get_version("planner", ver)
        await client.prompts.promote("planner", ver)
        await client.prompts.set_canary("planner", ver, 0)
        await client.prompts.resolve("planner")
        v2 = await client.prompts.create_version("planner", "Async plan v2 {{goal}}")
        await client.prompts.promote("planner", v2["version"])
        await client.prompts.rollback("planner")
        await client.prompts.delete("planner")

        await client.kb.ingest_text("Async KB body", source="sdk", title="Async")
        path = tmp_path / "async.md"
        path.write_text("async file body", encoding="utf-8")
        await client.kb.ingest_file(path)
        await client.kb.list_documents()
        await client.kb.search("async", mode="bm25")

        memory = await client.memories.create("async memory")
        await client.memories.list()
        await client.memories.get(memory["id"])
        await client.memories.search("async")
        await client.memories.delete(memory["id"])

        await client.cache.update_policy(enabled=True, llm_cache_enabled=True)
        await client.tasks.create("async cache goal", bypass_cache=True)
        await client.cache.get_policy()
        await client.cache.stats()
        entries = await client.cache.list_entries()
        if entries.get("items"):
            await client.cache.delete_entry(entries["items"][0]["id"])
        await client.cache.invalidate()

        fb = await client.feedback.create_for_task(task_id, rating=4, label="ok")
        await client.feedback.list_for_task(task_id)
        await client.feedback.list()
        await client.feedback.summary()
        await client.feedback.export()
        await client.feedback.delete(fb["id"])

        schedule = await client.schedules.create(
            "async-hourly", "Summarize conversion", interval_seconds=3600
        )
        await client.schedules.list()
        await client.schedules.get(schedule["id"])
        await client.schedules.update(schedule["id"], name="renamed")
        await client.schedules.pause(schedule["id"])
        await client.schedules.resume(schedule["id"])
        await client.schedules.trigger(schedule["id"], force=True)
        await client.schedules.delete(schedule["id"])

        await client.dlp.get_policy()
        await client.dlp.update_policy(enabled=True, mode="warn")
        await client.dlp.test("hello@example.com")
        await client.dlp.reset_policy()
        await client.usage.get()
        await client.sessions.list_approval_grants("async_sess")
        await client.sessions.revoke_approval_grants("async_sess")


@pytest.mark.asyncio
async def test_async_sdk_hitl_decide_cancel(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PROAGENT_TOOL_APPROVAL_REQUIRED", "clock")
    get_settings.cache_clear()
    reset_services()
    tenant = _create_tenant("Async HITL Co")
    async with _async_sdk(tenant["api_key"]) as client:
        paused = await client.tasks.create("What time is it")
        task_id = _task_id(paused)
        current = await client.tasks.get(task_id)
        assert current["status"] == "awaiting_human"
        decided = await client.tasks.decide(task_id, approve=True, note="go")
        assert decided["status"] in {"completed", "running", "awaiting_human"}

        paused2 = await client.tasks.create("Cancel async")
        task_id2 = _task_id(paused2)
        canceled = await client.tasks.cancel(task_id2, reason="stop")
        assert canceled.get("canceled") is True or canceled.get("status") in {
            "canceled",
            "cancelled",
        }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _free_port() -> int:
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = int(sock.getsockname()[1])
    sock.close()
    return port


@pytest.fixture
def live_api() -> Iterator[str]:
    import uvicorn

    port = _free_port()
    config = uvicorn.Config(
        create_app(),
        host="127.0.0.1",
        port=port,
        log_level="warning",
        lifespan="on",
    )
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.time() + 10
    url = f"http://127.0.0.1:{port}"
    while time.time() < deadline:
        try:
            response = httpx.get(f"{url}/health", timeout=0.5)
            if response.status_code == 200:
                break
        except httpx.HTTPError:
            time.sleep(0.05)
    else:
        server.should_exit = True
        raise RuntimeError("live API did not start")
    try:
        yield url
    finally:
        server.should_exit = True
        thread.join(timeout=5)


def _run_cli(argv: List[str]) -> tuple[int, str, str]:
    stdout = io.StringIO()
    stderr = io.StringIO()
    with redirect_stdout(stdout), redirect_stderr(stderr):
        code = cli_main(argv)
    return code, stdout.getvalue(), stderr.getvalue()


def test_cli_version_health_and_missing_key(live_api: str, monkeypatch: pytest.MonkeyPatch) -> None:
    code, out, err = _run_cli(["version"])
    assert code == 0
    assert out.strip()

    monkeypatch.delenv("PROAGENT_API_KEY", raising=False)
    code, out, err = _run_cli(["--base-url", live_api, "health"])
    assert code == 2
    assert "API key" in err
    assert SECRET_KEY not in err

    tenant = _create_tenant_http(live_api, "CLI Health Co")
    code, out, err = _run_cli(
        ["--base-url", live_api, "--api-key", tenant["api_key"], "--json", "health"]
    )
    assert code == 0, err
    payload = json.loads(out)
    assert payload["status"] == "ok"
    assert tenant["api_key"] not in out
    assert tenant["api_key"] not in err


def _create_tenant_http(base_url: str, name: str) -> Dict[str, Any]:
    response = httpx.post(
        f"{base_url}/api/v1/tenants",
        headers=ADMIN,
        json={"name": name, "tone": "concise"},
        timeout=10,
    )
    assert response.status_code == 200, response.text
    return response.json()


def test_cli_tasks_evals_prompts_kb_cache(
    live_api: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    tenant = _create_tenant_http(live_api, "CLI Tasks Co")
    key = tenant["api_key"]
    prefix = ["--base-url", live_api, "--api-key", key, "--json"]

    code, out, err = _run_cli(prefix + ["tasks", "run", "Summarize conversion"])
    assert code == 0, err
    created = json.loads(out)
    task_id = _task_id(created)
    assert task_id
    assert key not in out

    code, out, err = _run_cli(prefix + ["tasks", "get", task_id])
    assert code == 0, err
    code, out, err = _run_cli(prefix + ["tasks", "list"])
    assert code == 0, err

    code, out, err = _run_cli(prefix + ["tasks", "get", "missing-task"])
    assert code == 1
    assert key not in err

    monkeypatch.setenv("PROAGENT_TOOL_APPROVAL_REQUIRED", "clock")
    get_settings.cache_clear()
    reset_services()
    hitl_tenant = _create_tenant_http(live_api, "CLI HITL Co")
    hitl_prefix = ["--base-url", live_api, "--api-key", hitl_tenant["api_key"], "--json"]
    code, out, err = _run_cli(hitl_prefix + ["tasks", "run", "What time is it"])
    assert code == 0, err
    paused_id = _task_id(json.loads(out))
    code, out, err = _run_cli(
        hitl_prefix + ["tasks", "decide", paused_id, "--approve", "--reason", "ok"]
    )
    assert code == 0, err
    code, out, err = _run_cli(hitl_prefix + ["tasks", "run", "Cancel the clock"])
    assert code == 0, err
    cancel_id = _task_id(json.loads(out))
    code, out, err = _run_cli(hitl_prefix + ["tasks", "cancel", cancel_id])
    assert code == 0, err
    monkeypatch.setenv("PROAGENT_TOOL_APPROVAL_REQUIRED", "")
    get_settings.cache_clear()
    reset_services()

    code, out, err = _run_cli(prefix + ["evals", "suites", "create", "cli suite"])
    assert code == 0, err
    suite_id = json.loads(out)["id"]
    httpx.post(
        f"{live_api}/api/v1/evals/suites",
        headers={"Authorization": f"Bearer {key}"},
        json={
            "name": "cli passing",
            "graders": [{"type": "contains", "value": "MockLLM"}],
            "thresholds": {"min_pass_rate": 1.0},
        },
        timeout=10,
    )
    suites = httpx.get(
        f"{live_api}/api/v1/evals/suites",
        headers={"Authorization": f"Bearer {key}"},
        timeout=10,
    ).json()["items"]
    passing = next(item for item in suites if item["name"] == "cli passing")
    httpx.post(
        f"{live_api}/api/v1/evals/suites/{passing['id']}/cases",
        headers={"Authorization": f"Bearer {key}"},
        json={"goal": "Summarize conversion", "expected_output": "MockLLM"},
        timeout=10,
    )
    code, out, err = _run_cli(
        prefix + ["evals", "run", passing["id"], "--fail-on-regression"]
    )
    assert code == 0, err + out
    baseline_id = json.loads(out)["id"]

    failing = httpx.post(
        f"{live_api}/api/v1/evals/suites",
        headers={"Authorization": f"Bearer {key}"},
        json={
            "name": "cli failing",
            "graders": [{"type": "contains", "value": "this-string-is-absent"}],
            "thresholds": {"min_pass_rate": 1.0},
        },
        timeout=10,
    ).json()
    httpx.post(
        f"{live_api}/api/v1/evals/suites/{failing['id']}/cases",
        headers={"Authorization": f"Bearer {key}"},
        json={"goal": "Summarize conversion"},
        timeout=10,
    )
    code, out, err = _run_cli(
        prefix + ["evals", "run", failing["id"], "--fail-on-regression"]
    )
    assert code == 1

    current = httpx.post(
        f"{live_api}/api/v1/evals/suites/{passing['id']}/runs",
        headers={"Authorization": f"Bearer {key}"},
        json={"baseline_run_id": baseline_id},
        timeout=30,
    ).json()
    code, out, err = _run_cli(
        prefix
        + [
            "evals",
            "compare",
            current["id"],
            baseline_id,
            "--fail-on-regression",
        ]
    )
    assert code == 0, err + out

    # Force a compare regression: compare the failing run against the passing baseline
    # is invalid across suites, so run the passing suite after swapping graders is hard.
    # Compare a second passing run is already covered; now compare fail vs fail on a
    # second failing run of the failing suite against itself after a worse... skip.
    failed_run = json.loads(
        _run_cli(prefix + ["evals", "run", failing["id"]])[1]
    )
    # Comparing two failing runs of the same suite should not drop pass_rate.
    code, out, err = _run_cli(
        prefix
        + [
            "evals",
            "compare",
            failed_run["id"],
            failed_run["id"],
            "--fail-on-regression",
        ]
    )
    # Same run compared to itself has zero delta.
    assert code == 0, err + out

    code, out, err = _run_cli(
        prefix + ["prompts", "push", "planner", "--template", "Plan {{goal}}", "--activate"]
    )
    assert code == 0, err
    code, out, err = _run_cli(prefix + ["prompts", "list"])
    assert code == 0, err
    versions = json.loads(_run_cli(prefix + ["prompts", "versions", "planner"])[1])
    version = versions["items"][0]["version"]
    code, out, err = _run_cli(prefix + ["prompts", "promote", "planner", str(version)])
    assert code == 0, err
    code, out, err = _run_cli(prefix + ["prompts", "canary", "planner", str(version), "5"])
    assert code == 0, err
    code, out, err = _run_cli(
        prefix + ["prompts", "push", "planner", "--template", "Plan carefully {{goal}}"]
    )
    assert code == 0, err
    v2 = json.loads(out)["version"]
    code, out, err = _run_cli(prefix + ["prompts", "promote", "planner", str(v2)])
    assert code == 0, err
    code, out, err = _run_cli(prefix + ["prompts", "rollback", "planner"])
    assert code == 0, err

    code, out, err = _run_cli(
        prefix
        + [
            "kb",
            "ingest-text",
            "--source",
            "cli",
            "--title",
            "CLI Doc",
            "--content",
            "CLI knowledge base refund policy text",
        ]
    )
    assert code == 0, err
    code, out, err = _run_cli(prefix + ["kb", "list"])
    assert code == 0, err
    code, out, err = _run_cli(prefix + ["kb", "search", "refund", "--mode", "bm25", "--top-k", "3"])
    assert code == 0, err

    code, out, err = _run_cli(prefix + ["cache", "policy"])
    assert code == 0, err
    code, out, err = _run_cli(prefix + ["cache", "stats"])
    assert code == 0, err
    code, out, err = _run_cli(prefix + ["cache", "invalidate"])
    assert code == 0, err
    code, out, err = _run_cli(prefix + ["usage"])
    assert code == 0, err

    code, out, err = _run_cli(prefix + ["evals", "suites", "list"])
    assert code == 0, err
    code, out, err = _run_cli(prefix + ["evals", "suites", "get", passing["id"]])
    assert code == 0, err
    code, out, err = _run_cli(prefix + ["evals", "suites", "delete", suite_id])
    assert code == 0, err


def test_cli_compare_fail_on_regression(live_api: str) -> None:
    tenant = _create_tenant_http(live_api, "CLI Compare Co")
    key = tenant["api_key"]
    headers = {"Authorization": f"Bearer {key}"}
    suite = httpx.post(
        f"{live_api}/api/v1/evals/suites",
        headers=headers,
        json={
            "name": "compare suite",
            "graders": [{"type": "contains", "value": "MockLLM"}],
            "thresholds": {"min_pass_rate": 1.0, "max_pass_rate_drop": 0.0},
        },
        timeout=10,
    ).json()
    httpx.post(
        f"{live_api}/api/v1/evals/suites/{suite['id']}/cases",
        headers=headers,
        json={"goal": "Summarize conversion"},
        timeout=10,
    )
    baseline = httpx.post(
        f"{live_api}/api/v1/evals/suites/{suite['id']}/runs",
        headers=headers,
        json={},
        timeout=30,
    ).json()
    # Build a worse current run by creating a second suite? Compare requires same suite.
    # Insert a completed failing run row via a second suite is invalid.
    # Instead, run the same suite again (should pass) then compare a fabricated
    # regression by running after changing... we cannot change stored results easily.
    current = httpx.post(
        f"{live_api}/api/v1/evals/suites/{suite['id']}/runs",
        headers=headers,
        json={},
        timeout=30,
    ).json()
    prefix = ["--base-url", live_api, "--api-key", key, "--json"]
    code, out, err = _run_cli(
        prefix + ["evals", "compare", current["id"], baseline["id"], "--fail-on-regression"]
    )
    assert code == 0, err + out

    # Create a second case that fails, re-run, compare against the original baseline.
    httpx.post(
        f"{live_api}/api/v1/evals/suites/{suite['id']}/cases",
        headers=headers,
        json={
            "goal": "Summarize conversion",
            "assertions": [{"type": "contains", "value": "this-string-is-absent"}],
        },
        timeout=10,
    )
    worse = httpx.post(
        f"{live_api}/api/v1/evals/suites/{suite['id']}/runs",
        headers=headers,
        json={},
        timeout=30,
    ).json()
    code, out, err = _run_cli(
        prefix + ["evals", "compare", worse["id"], baseline["id"], "--fail-on-regression"]
    )
    assert code == 1
    assert key not in err


def test_cli_fail_on_regression_allows_pass_rate_above_threshold(live_api: str) -> None:
    tenant = _create_tenant_http(live_api, "CLI Threshold Co")
    key = tenant["api_key"]
    headers = {"Authorization": f"Bearer {key}"}
    suite = httpx.post(
        f"{live_api}/api/v1/evals/suites",
        headers=headers,
        json={
            "name": "partial pass suite",
            "graders": [{"type": "contains", "value": "MockLLM"}],
            "thresholds": {"min_pass_rate": 0.5},
        },
        timeout=10,
    ).json()
    httpx.post(
        f"{live_api}/api/v1/evals/suites/{suite['id']}/cases",
        headers=headers,
        json={"goal": "Summarize conversion"},
        timeout=10,
    )
    httpx.post(
        f"{live_api}/api/v1/evals/suites/{suite['id']}/cases",
        headers=headers,
        json={
            "goal": "Summarize conversion",
            "assertions": [{"type": "contains", "value": "this-string-is-absent"}],
        },
        timeout=10,
    )
    prefix = ["--base-url", live_api, "--api-key", key, "--json"]
    code, out, err = _run_cli(
        prefix + ["evals", "run", suite["id"], "--fail-on-regression"]
    )
    payload = json.loads(out)
    assert payload["pass_rate"] == 0.5
    assert payload["regression_gate_passed"] is True
    assert code == 0, err + out
