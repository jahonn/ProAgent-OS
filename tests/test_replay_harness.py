"""Structured run replay export and offline tool-stub evaluation."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import pytest
from fastapi.testclient import TestClient

from proagent_os.db import dumps, get_db, new_id, utcnow
from proagent_os.harness.replay import (
    SCHEMA_VERSION,
    build_replay_bundle,
    build_stub_registry,
    evaluate_replay,
    redact_secrets,
    replay_task_bundle,
)
from proagent_os.llm.base import LLMMessage, LLMResponse, ToolCall
from proagent_os.llm.mock import MOCK_HITL_DEMO_MARKER
from proagent_os.main import create_app
from proagent_os.professional.tools.base import Tool, ToolContext, ToolResult
from proagent_os.rbac import Role, set_tenant_role
from proagent_os.services import get_services

ADMIN = {"Authorization": "Bearer test-admin-key"}
HITL_PROMPT = "Pause this run for human approval before continuing. " + MOCK_HITL_DEMO_MARKER


def _client() -> TestClient:
    return TestClient(create_app())


def _create_tenant(client: TestClient, name: str) -> dict:
    resp = client.post(
        "/api/v1/tenants",
        headers=ADMIN,
        json={"name": name, "tone": "concise"},
    )
    assert resp.status_code == 200, resp.text
    return resp.json()


def _headers(api_key: str) -> dict:
    return {"Authorization": f"Bearer {api_key}"}


def _insert_tenant(api_key: str, name: str = "Replay Co") -> str:
    tid = new_id("ten")
    get_db().insert(
        "tenants",
        {
            "id": tid,
            "name": name,
            "api_key": api_key,
            "goals": "",
            "constraints": "",
            "tone": "professional",
            "created_at": utcnow(),
            "key_status": "active",
        },
    )
    return tid


class ExplodingTool(Tool):
    """Fails the test if a real handler runs during stub replay."""

    name = "kb_search"
    description = "Explodes if invoked"
    parameters = {
        "type": "object",
        "properties": {
            "query": {"type": "string"},
            "top_k": {"type": "integer"},
        },
        "additionalProperties": True,
    }

    def __init__(self) -> None:
        self.calls = 0

    async def run(self, arguments: Dict[str, Any], ctx: ToolContext) -> ToolResult:
        self.calls += 1
        assert False, "real tool handler must not run during stub replay"


class ScriptedSearchLLM:
    """One researcher kb_search call, then a short final answer."""

    async def chat(
        self,
        messages: List[LLMMessage],
        tools: Optional[List[Dict[str, Any]]] = None,
        tool_choice: Any = None,
    ) -> LLMResponse:
        del tool_choice
        if not tools:
            user = ""
            for message in messages:
                if message.role == "user" and message.content:
                    user = message.content
                    break
            if "Specialist results" in user:
                return LLMResponse(content="Replay fixture answer.", model="scripted")
            return LLMResponse(
                content=(
                    '{"steps":[{"agent":"researcher","goal":"lookup",'
                    '"tools":["kb_search"]}],"summary":"search"}'
                ),
                model="scripted",
            )
        prior_tool = [m for m in messages if m.role == "tool"]
        if not prior_tool:
            return LLMResponse(
                content=None,
                model="scripted",
                tool_calls=[
                    ToolCall(
                        id="tc_search",
                        name="kb_search",
                        arguments={"query": "conversion", "top_k": 3},
                        raw_arguments="",
                    )
                ],
            )
        return LLMResponse(content="Search complete.", model="scripted")


def test_redact_secrets_keys_and_inline_tokens():
    raw = {
        "Authorization": "Bearer super-secret-token",
        "api_key": "plain-key",
        "x-admin-key": "admin-secret",
        "password": "hunter2",
        "nested": {
            "cookie": "sid=abc",
            "note": "use Bearer abc.def.ghi and sk-abcdefghijk and ghp_abcdefghijk",
            "safe": "keep-me",
        },
        "list": [{"refresh_token": "rrr"}, "prefix sk-zzzzzzzzzz suffix"],
    }
    redacted = redact_secrets(raw)
    encoded = json.dumps(redacted)
    assert redacted["Authorization"] == "[redacted]"
    assert redacted["api_key"] == "[redacted]"
    assert redacted["x-admin-key"] == "[redacted]"
    assert redacted["password"] == "[redacted]"
    assert redacted["nested"]["cookie"] == "[redacted]"
    assert redacted["nested"]["safe"] == "keep-me"
    assert redacted["list"][0]["refresh_token"] == "[redacted]"
    assert "super-secret-token" not in encoded
    assert "plain-key" not in encoded
    assert "admin-secret" not in encoded
    assert "hunter2" not in encoded
    assert "sk-abcdefghijk" not in encoded
    assert "ghp_abcdefghijk" not in encoded
    assert "Bearer abc.def.ghi" not in encoded
    assert "[redacted]" in redacted["nested"]["note"]
    assert "sk-zzzzzzzzzz" not in encoded


def test_replay_export_redacts_persisted_secrets():
    tid = _insert_tenant("pk_replay_redact")
    task_id = new_id("task")
    now = utcnow()
    trace = [
        {
            "phase": "tool",
            "name": "http_fetch",
            "args_summary": dumps(
                {
                    "url": "https://example.test",
                    "Authorization": "Bearer leak-me-now",
                    "api_key": "sk-livekeyvalue",
                }
            ),
            "ok": True,
            "output_preview": dumps(
                {"output": {"x-admin-key": "adm-secret", "text": "Bearer tok_abcdef"}}
            ),
        }
    ]
    get_db().insert(
        "tasks",
        {
            "id": task_id,
            "tenant_id": tid,
            "status": "completed",
            "input": "fetch with password=ignored",
            "plan_json": "[]",
            "result": "done Bearer leaked-result sk-resultsecret99",
            "trace_json": dumps(trace),
            "created_at": now,
            "updated_at": now,
        },
    )
    bundle = build_replay_bundle(task_id, tenant_id=tid, redact=True)
    encoded = dumps(bundle)
    assert bundle["schema_version"] == SCHEMA_VERSION
    assert "leak-me-now" not in encoded
    assert "sk-livekeyvalue" not in encoded
    assert "adm-secret" not in encoded
    assert "Bearer tok_abcdef" not in encoded
    assert "Bearer leaked-result" not in encoded
    assert "sk-resultsecret99" not in encoded
    raw = build_replay_bundle(task_id, tenant_id=tid, redact=False)
    assert "sk-resultsecret99" in dumps(raw)


@pytest.mark.asyncio
async def test_replay_export_api_readonly_and_isolation():
    client = _client()
    owner = _create_tenant(client, "Replay Owner")
    stranger = _create_tenant(client, "Replay Stranger")
    headers = _headers(owner["api_key"])
    created = client.post(
        "/api/v1/tasks",
        headers=headers,
        json={"input": "Why is conversion low and what should we do?"},
    )
    assert created.status_code == 200, created.text
    task_id = created.json()["task_id"]

    exported = client.get(f"/api/v1/tasks/{task_id}/replay", headers=headers)
    assert exported.status_code == 200, exported.text
    body = exported.json()
    assert body["schema_version"] == "1.0"
    assert body["exported_at"]
    assert body["task"]["id"] == task_id
    assert body["task"]["goal"]
    assert body["task"]["status"] == "completed"
    assert "timeline" in body and isinstance(body["timeline"], list)
    assert "tool_stubs" in body and isinstance(body["tool_stubs"], list)
    assert body["summary"]["event_count"] == len(body["timeline"])
    assert body["summary"]["tool_call_count"] == len(body["tool_stubs"])
    assert isinstance(body["summary"]["tool_names"], list)
    assert "hitl_paused" in body["summary"]
    assert "had_compaction" in body["summary"]
    kinds = {item["kind"] for item in body["timeline"]}
    assert "plan" in kinds
    assert "tool_call" in kinds

    set_tenant_role(owner["id"], Role.TENANT_READONLY.value)
    readonly = client.get(f"/api/v1/tasks/{task_id}/replay", headers=headers)
    assert readonly.status_code == 200, readonly.text
    assert readonly.json()["task"]["id"] == task_id

    missing = client.get("/api/v1/tasks/task_does_not_exist/replay", headers=headers)
    assert missing.status_code == 404

    cross = client.get(
        f"/api/v1/tasks/{task_id}/replay",
        headers=_headers(stranger["api_key"]),
    )
    assert cross.status_code == 404

    admin = client.get(f"/api/v1/tasks/{task_id}/replay", headers=ADMIN)
    assert admin.status_code == 200
    assert admin.json()["task"]["id"] == task_id


@pytest.mark.asyncio
async def test_hitl_replay_export_captures_pause_resume_and_receipt():
    client = _client()
    tenant = _create_tenant(client, "Replay HITL")
    headers = _headers(tenant["api_key"])
    paused = client.post("/api/v1/tasks", headers=headers, json={"input": HITL_PROMPT})
    assert paused.status_code == 200, paused.text
    assert paused.json()["status"] == "awaiting_human"
    task_id = paused.json()["task_id"]

    paused_bundle = client.get(f"/api/v1/tasks/{task_id}/replay", headers=headers)
    assert paused_bundle.status_code == 200, paused_bundle.text
    paused_kinds = [item["kind"] for item in paused_bundle.json()["timeline"]]
    assert "hitl_pause" in paused_kinds
    assert paused_bundle.json()["summary"]["hitl_paused"] is True

    resumed = client.post(
        f"/api/v1/tasks/{task_id}/resume",
        headers=headers,
        json={"note": "approved for replay"},
    )
    assert resumed.status_code == 200, resumed.text
    assert resumed.json()["status"] == "completed"

    exported = client.get(f"/api/v1/tasks/{task_id}/replay", headers=headers)
    assert exported.status_code == 200, exported.text
    body = exported.json()
    kinds = [item["kind"] for item in body["timeline"]]
    assert "hitl_pause" in kinds
    assert "hitl_resume" in kinds
    assert "execute_receipt" in kinds
    assert body["summary"]["hitl_paused"] is True
    receipts = [item for item in body["timeline"] if item["kind"] == "execute_receipt"]
    assert receipts
    assert receipts[0]["tool"] == "request_run_approval"
    assert receipts[0]["status"] == "succeeded"
    stub_names = [stub["tool_name"] for stub in body["tool_stubs"]]
    assert "request_run_approval" in stub_names


@pytest.mark.asyncio
async def test_offline_stub_replay_never_calls_real_tool(monkeypatch):
    tid = _insert_tenant("pk_replay_stub")
    svc = get_services()
    exploding = ExplodingTool()
    svc.tools.register(exploding)
    monkeypatch.setattr(svc.orchestrator, "llm", ScriptedSearchLLM())

    recorded = await svc.orchestrator.run_task(tid, "Look up conversion")
    assert recorded["status"] == "completed"
    assert exploding.calls == 1

    bundle = build_replay_bundle(recorded["task_id"], tenant_id=tid, redact=True)
    assert bundle["tool_stubs"]
    assert bundle["tool_stubs"][0]["tool_name"] == "kb_search"

    exploding.calls = 0
    report = await replay_task_bundle(
        bundle,
        llm=ScriptedSearchLLM(),
        registry=svc.tools,
        strict_stubs=True,
        match_tool_sequence=True,
        expected_status="completed",
        output_contains=["Replay fixture answer"],
    )
    assert exploding.calls == 0
    assert report["passed"] is True, report
    assert report["actual_tools"] == ["kb_search"]
    assert report["stub_misses"] == []
    assert "Replay fixture answer" in report["actual_output"]


@pytest.mark.asyncio
async def test_strict_stub_miss_and_evaluate_replay_failures():
    tid = _insert_tenant("pk_replay_eval")
    svc = get_services()
    exploding = ExplodingTool()
    svc.tools.register(exploding)
    bundle = {
        "schema_version": "1.0",
        "task": {
            "id": "task_eval",
            "tenant_id": tid,
            "goal": "Look up conversion",
            "status": "completed",
        },
        "tool_stubs": [
            {
                "tool_name": "kb_search",
                "arguments": {"query": "conversion", "top_k": 3},
                "output": {"hits": []},
                "ok": True,
                "error": None,
            }
        ],
        "timeline": [],
        "summary": {"tool_names": ["kb_search"]},
    }

    stubbed = build_stub_registry(svc.tools, bundle["tool_stubs"], strict=True)
    miss = await stubbed.invoke(
        "clock",
        {},
        ToolContext(tenant_id=tid, task_id="task_eval"),
    )
    assert miss.ok is False
    assert "stub miss" in (miss.error or "")
    assert stubbed.stub_misses
    assert exploding.calls == 0

    actual_ok = {
        "status": "completed",
        "result": "Replay fixture answer.",
        "trace": [{"phase": "tool", "name": "kb_search", "ok": True}],
        "stub_misses": [],
    }
    passing = evaluate_replay(
        bundle,
        actual_ok,
        expected_status="completed",
        required_tools=["kb_search"],
        forbidden_tools=["http_fetch"],
        output_contains=["Replay fixture"],
        max_tool_calls=2,
        match_tool_sequence=True,
    )
    assert passing["passed"] is True
    assert passing["recorded_tools"] == ["kb_search"]
    assert passing["actual_tools"] == ["kb_search"]

    failing = evaluate_replay(
        bundle,
        {
            "status": "cancelled",
            "result": "nope",
            "trace": [
                {"phase": "tool", "name": "clock", "ok": True},
                {"phase": "tool", "name": "http_fetch", "ok": True},
            ],
            "stub_misses": [{"tool_name": "clock", "error": "stub miss"}],
        },
        expected_status="completed",
        required_tools=["kb_search"],
        forbidden_tools=["http_fetch"],
        output_contains=["Replay fixture"],
        max_tool_calls=1,
        match_tool_sequence=True,
    )
    assert failing["passed"] is False
    names = {item["name"]: item for item in failing["checks"]}
    assert names["expected_status"]["passed"] is False
    assert names["required_tools"]["passed"] is False
    assert names["forbidden_tools"]["passed"] is False
    assert names["output_contains"]["passed"] is False
    assert names["max_tool_calls"]["passed"] is False
    assert names["match_tool_sequence"]["passed"] is False
    assert names["stub_misses"]["passed"] is False
    assert failing["tool_sequence_diff"]
    assert "missing required tools" in names["required_tools"]["detail"]
    assert "forbidden tools ran" in names["forbidden_tools"]["detail"]


@pytest.mark.asyncio
async def test_cli_replay_smoke(tmp_path):
    tid = _insert_tenant("pk_replay_cli")
    svc = get_services()
    live = await svc.orchestrator.run_task(
        tid, "Why is conversion low and what should we do?"
    )
    assert live["status"] == "completed"
    bundle = build_replay_bundle(live["task_id"], tenant_id=tid, redact=True)
    path = tmp_path / "replay_bundle.json"
    path.write_text(json.dumps(bundle), encoding="utf-8")

    env = os.environ.copy()
    env["PROAGENT_LLM_PROVIDER"] = "mock"
    proc = subprocess.run(
        [sys.executable, "-m", "proagent_os.harness.replay", str(path)],
        cwd=str(Path.cwd()),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    report = json.loads(proc.stdout)
    assert report["passed"] is True
    assert report["actual_status"] == "completed"

    bad = dict(bundle)
    bad["task"] = dict(bundle["task"])
    bad["task"]["status"] = "cancelled"
    bad_path = tmp_path / "replay_bundle_fail.json"
    bad_path.write_text(json.dumps(bad), encoding="utf-8")
    failed = subprocess.run(
        [sys.executable, "-m", "proagent_os.harness.replay", str(bad_path)],
        cwd=str(Path.cwd()),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert failed.returncode == 1
