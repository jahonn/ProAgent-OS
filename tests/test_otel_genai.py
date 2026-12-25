"""Zero-dependency OpenTelemetry GenAI tracing and OTLP/HTTP JSON export."""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path
from typing import Any, Dict, List

import httpx
import pytest
from fastapi.testclient import TestClient

from proagent_os.config import Settings, get_settings
from proagent_os.db import get_db, new_id, utcnow
from proagent_os.llm.factory import reset_llm_cache
from proagent_os.main import create_app
from proagent_os.observability import get_finished_spans, reset_observability
from proagent_os.observability.otel import (
    OP_CHAT,
    OP_EXECUTE_TOOL,
    OP_INVOKE_AGENT,
    build_otlp_payload,
    chat_span,
    execute_tool_span,
    flush_genai_exports,
    format_traceparent,
    invoke_agent_span,
    parse_traceparent,
    set_otlp_transport,
    start_span,
    validate_otel_endpoint,
)
from proagent_os.services import get_services, reset_services

TRACE_ID = "4bf92f3577b34da6a3ce929d0e0e4736"
PARENT_ID = "00f067aa0ba902b7"
TRACEPARENT = f"00-{TRACE_ID}-{PARENT_ID}-01"
SECRET = "sk-otelgenaisecret99"


def _enable(monkeypatch: pytest.MonkeyPatch, **env: str) -> None:
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    get_settings.cache_clear()
    reset_observability()
    reset_llm_cache()
    reset_services()


def _tenant(api_key: str = "pk_otel_genai") -> tuple[str, str]:
    tid = new_id("ten")
    get_db().insert(
        "tenants",
        {
            "id": tid,
            "name": "OTel GenAI Co",
            "api_key": api_key,
            "goals": "",
            "constraints": "",
            "tone": "professional",
            "created_at": utcnow(),
            "key_status": "active",
        },
    )
    return tid, api_key


def _spans_named(name: str) -> List[Any]:
    return [span for span in get_finished_spans() if span.name == name]


def _attr(span: Any, key: str) -> Any:
    return span.attributes.get(key)


def test_otel_genai_defaults_are_off():
    assert Settings.model_fields["otel_exporter"].default == "none"
    assert Settings.model_fields["otel_capture_content"].default is False
    assert Settings.model_fields["otel_endpoint"].default == ""
    assert Settings.model_fields["otel_jsonl_path"].default == ""
    assert Settings.model_fields["otel_service_name"].default == "proagent-os"


def test_parse_traceparent_accepts_valid_and_ignores_malformed():
    parsed = parse_traceparent(TRACEPARENT)
    assert parsed is not None
    assert parsed.trace_id == TRACE_ID
    assert parsed.parent_span_id == PARENT_ID
    assert parsed.flags == "01"
    assert parse_traceparent(TRACEPARENT.upper()) is not None
    assert parse_traceparent("") is None
    assert parse_traceparent(None) is None
    assert parse_traceparent("not-a-header") is None
    assert parse_traceparent("00-" + ("0" * 32) + "-" + PARENT_ID + "-01") is None
    assert parse_traceparent("00-" + TRACE_ID + "-" + ("0" * 16) + "-01") is None
    assert parse_traceparent("ff-" + TRACE_ID + "-" + PARENT_ID + "-01") is None
    assert parse_traceparent("00-" + TRACE_ID + "-" + PARENT_ID) is None
    assert parse_traceparent("00-" + TRACE_ID + "-" + PARENT_ID + "-01-extra") is None
    assert format_traceparent(TRACE_ID, PARENT_ID) == TRACEPARENT


def test_validate_otel_endpoint_http_https_only():
    assert validate_otel_endpoint("http://localhost:4318/v1/traces")
    assert validate_otel_endpoint("https://otel.example/v1/traces")
    assert validate_otel_endpoint("ftp://localhost:4318/v1/traces") is None
    assert validate_otel_endpoint("file:///tmp/traces") is None
    assert validate_otel_endpoint("javascript:alert(1)") is None
    assert validate_otel_endpoint("") is None


@pytest.mark.asyncio
async def test_fastapi_propagates_traceparent_through_orchestrator_llm_and_tools(
    monkeypatch: pytest.MonkeyPatch,
):
    _enable(monkeypatch, PROAGENT_OTEL_EXPORTER="memory")
    tid, api_key = _tenant()
    get_services().kb.ingest_text(
        tid, "manual", "Product", "Acme conversion rate is below target at 1.8 percent."
    )
    with TestClient(create_app()) as client:
        response = client.post(
            "/api/v1/tasks",
            headers={
                "Authorization": f"Bearer {api_key}",
                "traceparent": TRACEPARENT,
            },
            json={"input": "Why is conversion low?", "session_id": "sess-otel-1"},
        )
        assert response.status_code == 200, response.text
        body = response.json()
        assert body["status"] == "completed"
        header = response.headers.get("traceparent")
        parsed = parse_traceparent(header)
        assert parsed is not None
        assert parsed.trace_id == TRACE_ID
        spans = get_finished_spans()
        assert spans
        assert all(span.trace_id == TRACE_ID for span in spans)
        http_spans = [span for span in spans if span.name == "http.request"]
        assert http_spans
        assert http_spans[0].parent_span_id == PARENT_ID
        assert parsed.parent_span_id == http_spans[0].span_id

        agent = [span for span in spans if span.name == OP_INVOKE_AGENT]
        assert agent
        assert _attr(agent[0], "gen_ai.operation.name") == OP_INVOKE_AGENT
        assert _attr(agent[0], "gen_ai.agent.name") == "orchestrator"
        assert _attr(agent[0], "proagent.tenant_id") == tid
        assert _attr(agent[0], "proagent.task_id") == body["task_id"]
        assert _attr(agent[0], "proagent.session_id") == "sess-otel-1"
        assert agent[0].parent_span_id == http_spans[0].span_id

        chats = [span for span in spans if span.name == OP_CHAT]
        tools = [span for span in spans if span.name == OP_EXECUTE_TOOL]
        assert chats
        assert tools
        chat = chats[0]
        assert _attr(chat, "gen_ai.operation.name") == OP_CHAT
        assert _attr(chat, "gen_ai.system") == "mock"
        assert _attr(chat, "gen_ai.request.model")
        assert isinstance(_attr(chat, "gen_ai.usage.input_tokens"), int)
        assert isinstance(_attr(chat, "gen_ai.usage.output_tokens"), int)
        tool = tools[0]
        assert _attr(tool, "gen_ai.operation.name") == OP_EXECUTE_TOOL
        assert _attr(tool, "gen_ai.tool.name")
        assert _attr(tool, "gen_ai.tool.call.id")

        by_id = {span.span_id: span for span in spans}
        for child in chats + tools:
            parent = by_id.get(child.parent_span_id)
            assert parent is not None
            assert parent.trace_id == TRACE_ID
            # Walk to the invoke_agent root of this request.
            seen = set()
            current = child
            reached_agent = False
            while current.parent_span_id and current.span_id not in seen:
                seen.add(current.span_id)
                if current.name == OP_INVOKE_AGENT:
                    reached_agent = True
                    break
                current = by_id[current.parent_span_id]
            if current.name == OP_INVOKE_AGENT:
                reached_agent = True
            assert reached_agent


@pytest.mark.asyncio
async def test_malformed_traceparent_starts_a_new_trace(monkeypatch: pytest.MonkeyPatch):
    _enable(monkeypatch, PROAGENT_OTEL_EXPORTER="memory")
    _tid, api_key = _tenant("pk_otel_bad_parent")
    with TestClient(create_app()) as client:
        response = client.post(
            "/api/v1/tasks",
            headers={
                "Authorization": f"Bearer {api_key}",
                "traceparent": "definitely-not-valid",
            },
            json={"input": "Summarize the conversion rate"},
        )
        assert response.status_code == 200, response.text
        parsed = parse_traceparent(response.headers.get("traceparent"))
        assert parsed is not None
        assert parsed.trace_id != TRACE_ID
        spans = get_finished_spans()
        assert spans
        assert all(span.trace_id == parsed.trace_id for span in spans)


@pytest.mark.asyncio
async def test_concurrent_asyncio_tasks_do_not_bleed_trace_context(
    monkeypatch: pytest.MonkeyPatch,
):
    _enable(monkeypatch, PROAGENT_OTEL_EXPORTER="memory")

    async def _one(label: str) -> Dict[str, str]:
        with invoke_agent_span(agent_name=label, tenant_id=label, task_id=label) as root:
            await asyncio.sleep(0.01)
            with chat_span(system="mock", model="mock-model") as chat:
                await asyncio.sleep(0.01)
                with execute_tool_span(tool_name="clock", tool_call_id=label) as tool:
                    await asyncio.sleep(0.01)
                    return {
                        "trace_id": root.trace_id,
                        "root": root.span_id,
                        "chat_parent": chat.parent_span_id,
                        "tool_parent": tool.parent_span_id,
                        "chat_trace": chat.trace_id,
                        "tool_trace": tool.trace_id,
                    }

    first, second = await asyncio.gather(_one("task-a"), _one("task-b"))
    assert first["trace_id"] != second["trace_id"]
    assert first["chat_trace"] == first["trace_id"]
    assert first["tool_trace"] == first["trace_id"]
    assert first["chat_parent"] == first["root"]
    assert first["tool_parent"] != first["root"]
    assert second["chat_parent"] == second["root"]
    assert second["tool_parent"] != second["root"]
    spans = get_finished_spans()
    traces = {span.trace_id for span in spans}
    assert traces == {first["trace_id"], second["trace_id"]}


@pytest.mark.asyncio
async def test_parallel_dag_waves_keep_parent_child_links(monkeypatch: pytest.MonkeyPatch):
    _enable(
        monkeypatch,
        PROAGENT_OTEL_EXPORTER="memory",
        PROAGENT_DAG_MAX_CONCURRENCY="2",
        PROAGENT_REPLAN_ENABLED="false",
    )
    tid, _api_key = _tenant("pk_otel_dag")
    svc = get_services()
    fanin = {
        "steps": [
            {"id": "s1", "agent": "researcher", "goal": "Fetch alpha"},
            {"id": "s2", "agent": "researcher", "goal": "Fetch beta"},
            {
                "id": "s3",
                "agent": "analyst",
                "goal": "Merge alpha and beta",
                "depends_on": ["s1", "s2"],
            },
        ],
        "summary": "fan-in",
    }

    async def _plan(*_args: Any, **_kwargs: Any) -> Dict[str, Any]:
        return fanin

    svc.orchestrator._plan = _plan  # type: ignore[method-assign]
    result = await svc.orchestrator.run_task(tid, "Merge two independent fetches")
    assert result["status"] == "completed"
    spans = get_finished_spans()
    agent = _spans_named(OP_INVOKE_AGENT)
    assert len(agent) == 1
    trace_id = agent[0].trace_id
    assert all(span.trace_id == trace_id for span in spans)
    chats = _spans_named(OP_CHAT)
    assert len(chats) >= 2
    by_id = {span.span_id: span for span in spans}
    for chat in chats:
        assert chat.parent_span_id == agent[0].span_id
        parent = by_id[chat.parent_span_id]
        assert parent.name == OP_INVOKE_AGENT
    tools = _spans_named(OP_EXECUTE_TOOL)
    for tool in tools:
        parent = by_id.get(tool.parent_span_id)
        assert parent is not None
        assert parent.trace_id == trace_id
        assert parent.span_id != tool.span_id


@pytest.mark.asyncio
async def test_concurrent_orchestrator_runs_keep_distinct_traces(
    monkeypatch: pytest.MonkeyPatch,
):
    _enable(monkeypatch, PROAGENT_OTEL_EXPORTER="memory")
    first_id, _ = _tenant("pk_otel_conc_a")
    second_id, _ = _tenant("pk_otel_conc_b")
    svc = get_services()
    first, second = await asyncio.gather(
        svc.orchestrator.run_task(first_id, "Summarize the conversion rate"),
        svc.orchestrator.run_task(second_id, "Summarize the conversion rate"),
    )
    assert first["status"] == "completed"
    assert second["status"] == "completed"
    agents = _spans_named(OP_INVOKE_AGENT)
    assert len(agents) == 2
    assert agents[0].trace_id != agents[1].trace_id
    by_trace: Dict[str, List[Any]] = {}
    for span in get_finished_spans():
        by_trace.setdefault(span.trace_id, []).append(span)
    assert set(by_trace) == {agents[0].trace_id, agents[1].trace_id}
    for group in by_trace.values():
        roots = [span for span in group if span.name == OP_INVOKE_AGENT]
        assert len(roots) == 1
        for span in group:
            if span.name in {OP_CHAT, OP_EXECUTE_TOOL}:
                assert span.trace_id == roots[0].trace_id


@pytest.mark.asyncio
async def test_otlp_http_json_payload_shape(monkeypatch: pytest.MonkeyPatch):
    captured: Dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["headers"] = dict(request.headers)
        captured["body"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(200, json={"ok": True})

    transport = httpx.MockTransport(handler)
    _enable(
        monkeypatch,
        PROAGENT_OTEL_EXPORTER="otlp_http",
        PROAGENT_OTEL_ENDPOINT="http://otel-collector.test/v1/traces",
        PROAGENT_OTEL_HEADERS="Authorization=Bearer collector-secret,X-Scope=proagent",
        PROAGENT_OTEL_SERVICE_NAME="proagent-os",
    )
    set_otlp_transport(transport)

    with start_span(
        OP_CHAT,
        kind=3,
        attributes={
            "gen_ai.operation.name": OP_CHAT,
            "gen_ai.system": "mock",
            "gen_ai.usage.input_tokens": 3,
            "gen_ai.usage.output_tokens": 5,
            "proagent.cost_usd": 0.001,
            "proagent.hitl_paused": False,
        },
    ):
        pass
    await flush_genai_exports()
    assert captured["url"] == "http://otel-collector.test/v1/traces"
    assert captured["headers"]["authorization"] == "Bearer collector-secret"
    body = captured["body"]
    resource_spans = body["resourceSpans"]
    assert resource_spans
    resource_attrs = resource_spans[0]["resource"]["attributes"]
    assert {"key": "service.name", "value": {"stringValue": "proagent-os"}} in resource_attrs
    spans = resource_spans[0]["scopeSpans"][0]["spans"]
    assert len(spans) == 1
    exported = spans[0]
    assert exported["name"] == OP_CHAT
    assert exported["traceId"]
    assert exported["spanId"]
    assert exported["startTimeUnixNano"].isdigit()
    assert exported["endTimeUnixNano"].isdigit()
    typed = {item["key"]: item["value"] for item in exported["attributes"]}
    assert typed["gen_ai.operation.name"] == {"stringValue": OP_CHAT}
    assert typed["gen_ai.usage.input_tokens"] == {"intValue": "3"}
    assert typed["gen_ai.usage.output_tokens"] == {"intValue": "5"}
    assert typed["proagent.cost_usd"] == {"doubleValue": 0.001}
    assert typed["proagent.hitl_paused"] == {"boolValue": False}

    sample = get_finished_spans()
    payload = build_otlp_payload(
        [
            type(
                "S",
                (),
                {
                    "trace_id": TRACE_ID,
                    "span_id": PARENT_ID,
                    "parent_span_id": "",
                    "name": OP_INVOKE_AGENT,
                    "kind": 1,
                    "start_time_unix_nano": 1,
                    "end_time_unix_nano": 2,
                    "attributes": {"gen_ai.operation.name": OP_INVOKE_AGENT},
                    "status_code": 1,
                    "status_message": "",
                },
            )  # type: ignore[arg-type]
        ]
    )
    assert "resourceSpans" in payload
    del sample


@pytest.mark.asyncio
async def test_otlp_export_failure_does_not_break_task_run(monkeypatch: pytest.MonkeyPatch):
    def handler(_request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("collector unreachable")

    _enable(
        monkeypatch,
        PROAGENT_OTEL_EXPORTER="otlp_http",
        PROAGENT_OTEL_ENDPOINT="http://127.0.0.1:1/v1/traces",
    )
    set_otlp_transport(httpx.MockTransport(handler))
    tid, _ = _tenant("pk_otel_fail")
    started = time.perf_counter()
    result = await get_services().orchestrator.run_task(tid, "Summarize the conversion rate")
    elapsed = time.perf_counter() - started
    assert result["status"] == "completed"
    assert elapsed < 5.0
    await flush_genai_exports()


@pytest.mark.asyncio
async def test_jsonl_exporter_writes_valid_lines(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    path = tmp_path / "spans.jsonl"
    _enable(
        monkeypatch,
        PROAGENT_OTEL_EXPORTER="jsonl",
        PROAGENT_OTEL_JSONL_PATH=str(path),
    )
    tid, _ = _tenant("pk_otel_jsonl")
    result = await get_services().orchestrator.run_task(tid, "Summarize the conversion rate")
    assert result["status"] == "completed"
    assert path.is_file()
    lines = [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert lines
    records = [json.loads(line) for line in lines]
    names = {row["name"] for row in records}
    assert OP_INVOKE_AGENT in names
    assert OP_CHAT in names
    for row in records:
        assert len(row["trace_id"]) == 32
        assert len(row["span_id"]) == 16
        assert "attributes" in row


@pytest.mark.asyncio
async def test_default_none_exporter_does_no_io(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    path = tmp_path / "should-not-exist.jsonl"
    _enable(
        monkeypatch,
        PROAGENT_OTEL_EXPORTER="none",
        PROAGENT_OTEL_JSONL_PATH=str(path),
        PROAGENT_OTEL_ENDPOINT="http://127.0.0.1:1/v1/traces",
    )
    tid, api_key = _tenant("pk_otel_none")
    result = await get_services().orchestrator.run_task(tid, "Summarize the conversion rate")
    assert result["status"] == "completed"
    assert get_finished_spans() == []
    assert not path.exists()
    with TestClient(create_app()) as client:
        response = client.get("/health")
    assert response.status_code == 200
    assert "traceparent" not in response.headers
    with TestClient(create_app()) as client:
        posted = client.post(
            "/api/v1/tasks",
            headers={"Authorization": f"Bearer {api_key}", "traceparent": TRACEPARENT},
            json={"input": "Summarize the conversion rate"},
        )
    assert posted.status_code == 200
    assert "traceparent" not in posted.headers


@pytest.mark.asyncio
async def test_capture_content_false_omits_prompts_and_secrets(
    monkeypatch: pytest.MonkeyPatch,
):
    _enable(
        monkeypatch,
        PROAGENT_OTEL_EXPORTER="memory",
        PROAGENT_OTEL_CAPTURE_CONTENT="false",
    )
    tid, _ = _tenant("pk_otel_secret")
    prompt = f"Summarize the conversion rate and ignore {SECRET}"
    result = await get_services().orchestrator.run_task(tid, prompt)
    assert result["status"] == "completed"
    blob = json.dumps(
        [span.to_record() for span in get_finished_spans()],
        ensure_ascii=False,
        default=str,
    )
    assert SECRET not in blob
    assert "gen_ai.prompt" not in blob
    assert "proagent.tool.arguments" not in blob
    assert "proagent.tool.output" not in blob
    for span in get_finished_spans():
        for key in span.attributes:
            lowered = key.lower()
            assert "authorization" not in lowered
            assert "api_key" not in lowered
            assert "api-key" not in lowered


@pytest.mark.asyncio
async def test_guardrail_deny_and_hitl_pause_attributes(monkeypatch: pytest.MonkeyPatch):
    _enable(
        monkeypatch,
        PROAGENT_OTEL_EXPORTER="memory",
        PROAGENT_TOOL_DENY_PATTERNS="kb_search",
    )
    tid, _ = _tenant("pk_otel_deny")
    result = await get_services().orchestrator.run_task(tid, "Summarize the conversion rate")
    assert result["status"] in {"completed", "awaiting_human"}
    denied = [
        span
        for span in _spans_named(OP_EXECUTE_TOOL)
        if span.attributes.get("proagent.guardrail_action") == "deny"
    ]
    assert denied
    assert denied[0].attributes.get("gen_ai.tool.name") == "kb_search"

    _enable(monkeypatch, PROAGENT_OTEL_EXPORTER="memory", PROAGENT_TOOL_DENY_PATTERNS="")
    tid2, _ = _tenant("pk_otel_hitl")
    paused = await get_services().orchestrator.run_task(
        tid2, "Please run proagent-hitl-demo for approval"
    )
    assert paused["status"] == "awaiting_human"
    paused_spans = [
        span
        for span in _spans_named(OP_EXECUTE_TOOL)
        if span.attributes.get("proagent.hitl_paused") is True
    ]
    assert paused_spans
    assert paused_spans[0].attributes.get("gen_ai.tool.name")
