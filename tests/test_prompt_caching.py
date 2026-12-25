"""Opt-in prompt caching hints, cached-token usage, and discounted cost."""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional
from unittest.mock import patch

import httpx
import pytest
from fastapi.testclient import TestClient

from proagent_os.config import get_settings
from proagent_os.db import dumps, get_db, new_id, utcnow
from proagent_os.harness.budget import RunBudget
from proagent_os.harness.quotas import get_tenant_usage_summary, record_task_usage
from proagent_os.harness.replay import build_replay_bundle
from proagent_os.llm.base import LLMMessage, LLMResponse
from proagent_os.llm.factory import ObservedLLMProvider, reset_llm_cache
from proagent_os.llm.openai_compat import OpenAICompatProvider
from proagent_os.llm.prompt_cache import (
    apply_prompt_cache_hints,
    build_prompt_cache_key,
    prompt_cache_status,
    stabilize_tools,
)
from proagent_os.main import create_app
from proagent_os.metering import (
    cache_hit_rate,
    estimate_llm_cost_usd,
    llm_usage_breakdown,
    parse_cache_token_counts,
    use_tenant,
)
from proagent_os.observability.otel import record_chat_usage
from proagent_os.services import get_services

ADMIN = {"Authorization": "Bearer test-admin-key"}


def _use(monkeypatch: pytest.MonkeyPatch, **env: str) -> None:
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    get_settings.cache_clear()
    reset_llm_cache()


def _tenant(name: str = "Cache Co") -> tuple[str, str]:
    tid = new_id("ten")
    api_key = f"pk_{new_id('key')}"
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
    return tid, api_key


def _openai_handler(captured: Dict[str, Any], usage: Dict[str, Any]):
    def handler(request: httpx.Request) -> httpx.Response:
        captured["json"] = json.loads(request.content.decode())
        body = {
            "id": "chatcmpl-cache",
            "model": "gpt-test",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": "ok"},
                    "finish_reason": "stop",
                }
            ],
            "usage": usage,
        }
        return httpx.Response(200, json=body)

    return handler


async def _chat_with_transport(
    usage: Dict[str, Any],
    *,
    messages: Optional[List[LLMMessage]] = None,
    tools: Optional[List[Dict[str, Any]]] = None,
) -> tuple[LLMResponse, Dict[str, Any]]:
    captured: Dict[str, Any] = {}
    transport = httpx.MockTransport(_openai_handler(captured, usage))
    provider = OpenAICompatProvider(
        base_url="https://example.test/v1",
        api_key="sk-test-not-real",
        model="gpt-test",
    )
    real_async_client = httpx.AsyncClient

    def client_factory(*args: Any, **kwargs: Any) -> httpx.AsyncClient:
        kwargs["transport"] = transport
        return real_async_client(*args, **kwargs)

    with patch("proagent_os.llm.openai_compat.httpx.AsyncClient", side_effect=client_factory):
        resp = await provider.chat(
            messages
            or [
                LLMMessage(role="system", content="You are the researcher specialist."),
                LLMMessage(role="user", content="Find conversion facts"),
            ],
            tools=tools,
        )
    return resp, captured["json"]


def test_parse_openai_and_anthropic_cache_usage_and_malformed_fields() -> None:
    openai_cached, openai_write = parse_cache_token_counts(
        {"prompt_tokens_details": {"cached_tokens": 80}}
    )
    assert openai_cached == 80
    assert openai_write == 0

    anthropic_cached, anthropic_write = parse_cache_token_counts(
        {"cache_read_input_tokens": 40, "cache_creation_input_tokens": 12}
    )
    assert anthropic_cached == 40
    assert anthropic_write == 12

    missing_cached, missing_write = parse_cache_token_counts({})
    assert missing_cached == 0
    assert missing_write == 0

    bad_cached, bad_write = parse_cache_token_counts(
        {
            "prompt_tokens_details": {"cached_tokens": "nope"},
            "cache_read_input_tokens": {"x": 1},
            "cache_creation_input_tokens": "bad",
        }
    )
    assert bad_cached == 0
    assert bad_write == 0

    nested_bad, _ = parse_cache_token_counts({"prompt_tokens_details": "oops"})
    assert nested_bad == 0


def test_usage_breakdown_normalizes_openai_and_anthropic_shapes() -> None:
    openai = LLMResponse(
        content="hi",
        usage={
            "prompt_tokens": 100,
            "completion_tokens": 10,
            "total_tokens": 110,
            "prompt_tokens_details": {"cached_tokens": 80},
        },
    )
    breakdown = llm_usage_breakdown(openai)
    assert breakdown["prompt_tokens"] == 100
    assert breakdown["cached_input_tokens"] == 80
    assert breakdown["cache_write_tokens"] == 0
    assert breakdown["cache_hit_rate"] == pytest.approx(0.8)

    anthropic = LLMResponse(
        content="hi",
        usage={
            "input_tokens": 20,
            "output_tokens": 5,
            "cache_read_input_tokens": 80,
            "cache_creation_input_tokens": 50,
        },
    )
    anthropic_breakdown = llm_usage_breakdown(anthropic)
    assert anthropic_breakdown["prompt_tokens"] == 150
    assert anthropic_breakdown["completion_tokens"] == 5
    assert anthropic_breakdown["cached_input_tokens"] == 80
    assert anthropic_breakdown["cache_write_tokens"] == 50
    assert anthropic_breakdown["cache_hit_rate"] == pytest.approx(80 / 150)

    empty = llm_usage_breakdown(LLMResponse(content="abcd", usage={}))
    assert empty["cached_input_tokens"] == 0
    assert empty["cache_write_tokens"] == 0
    assert empty["cache_hit_rate"] == 0.0
    assert cache_hit_rate(10, 0) == 0.0


def test_discounted_cost_math_and_zero_cache_backward_compatible(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _use(monkeypatch, PROAGENT_LLM_CACHE_READ_MULTIPLIER="0.5", PROAGENT_LLM_CACHE_WRITE_MULTIPLIER="1.0")
    baseline = estimate_llm_cost_usd(1_000_000, 1_000_000)
    assert baseline == pytest.approx(0.75)
    zero_cache = estimate_llm_cost_usd(
        1_000_000,
        1_000_000,
        usage={"prompt_tokens": 1_000_000, "completion_tokens": 1_000_000},
        cached_input_tokens=0,
        cache_write_tokens=0,
    )
    assert zero_cache == pytest.approx(baseline)

    discounted = estimate_llm_cost_usd(
        1000,
        0,
        cached_input_tokens=800,
        cache_write_tokens=0,
    )
    # 200 full-rate + 800 * 0.5
    expected = (200 * 0.15 + 800 * 0.15 * 0.5) / 1_000_000.0
    assert discounted == pytest.approx(expected)

    _use(
        monkeypatch,
        PROAGENT_LLM_CACHE_READ_MULTIPLIER="0.1",
        PROAGENT_LLM_CACHE_WRITE_MULTIPLIER="1.25",
    )
    anthropic = estimate_llm_cost_usd(
        150,
        0,
        cached_input_tokens=80,
        cache_write_tokens=50,
    )
    # uncached after removing writes: 150-80-50=20; writes at 1.25; reads at 0.1
    expected_anthropic = (20 * 0.15 + 80 * 0.15 * 0.1 + 50 * 0.15 * 1.25) / 1_000_000.0
    assert anthropic == pytest.approx(expected_anthropic)

    preferred = estimate_llm_cost_usd(10, 10, usage={"cost_usd": 0.012})
    assert preferred == 0.012


def test_budget_snapshot_includes_cache_fields() -> None:
    budget = RunBudget()
    resp = LLMResponse(
        content="ok",
        usage={
            "prompt_tokens": 100,
            "completion_tokens": 20,
            "total_tokens": 120,
            "prompt_tokens_details": {"cached_tokens": 40},
        },
        cached_input_tokens=40,
    )
    budget.record_response(resp)
    snap = budget.snapshot()
    assert snap["prompt_tokens"] == 100
    assert snap["cached_input_tokens"] == 40
    assert snap["cache_write_tokens"] == 0
    assert snap["cache_hit_rate"] == pytest.approx(0.4)
    assert snap["used_cost_usd"] < estimate_llm_cost_usd(100, 20)


@pytest.mark.asyncio
async def test_openai_compat_parses_cached_usage(monkeypatch: pytest.MonkeyPatch) -> None:
    _use(monkeypatch, PROAGENT_PROMPT_CACHE_MODE="off")
    resp, payload = await _chat_with_transport(
        {
            "prompt_tokens": 50,
            "completion_tokens": 4,
            "total_tokens": 54,
            "prompt_tokens_details": {"cached_tokens": 30},
        }
    )
    assert "prompt_cache_key" not in payload
    assert resp.cached_input_tokens == 30
    assert resp.cache_write_tokens == 0
    assert resp.usage["cached_input_tokens"] == 30


@pytest.mark.asyncio
async def test_request_payload_modes_off_openai_and_anthropic(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tools = [
        {
            "type": "function",
            "function": {
                "name": "clock",
                "description": "time",
                "parameters": {"properties": {}, "type": "object"},
            },
        },
        {
            "type": "function",
            "function": {
                "name": "kb_search",
                "description": "search",
                "parameters": {"type": "object", "properties": {"query": {"type": "string"}}},
            },
        },
    ]
    usage = {"prompt_tokens": 3, "completion_tokens": 1, "total_tokens": 4}

    _use(monkeypatch, PROAGENT_PROMPT_CACHE_MODE="off")
    _, off_payload = await _chat_with_transport(usage, tools=tools)
    assert "prompt_cache_key" not in off_payload
    assert off_payload["tools"] == tools
    assert off_payload["messages"][0]["content"] == "You are the researcher specialist."
    assert "cache_control" not in json.dumps(off_payload)

    _use(
        monkeypatch,
        PROAGENT_PROMPT_CACHE_MODE="openai_key",
        PROAGENT_PROMPT_CACHE_KEY_PREFIX="acme-",
    )
    tid, _ = _tenant()
    with use_tenant(tid):
        _, openai_payload = await _chat_with_transport(usage, tools=tools)
        _, openai_payload_again = await _chat_with_transport(usage, tools=list(reversed(tools)))
    assert openai_payload["prompt_cache_key"] == f"acme-{tid}:researcher"
    assert openai_payload["prompt_cache_key"] == openai_payload_again["prompt_cache_key"]
    assert [item["function"]["name"] for item in openai_payload["tools"]] == [
        "clock",
        "kb_search",
    ]
    assert openai_payload["tools"] == openai_payload_again["tools"]

    _use(monkeypatch, PROAGENT_PROMPT_CACHE_MODE="anthropic_ephemeral")
    _, anthropic_payload = await _chat_with_transport(usage, tools=tools)
    system = anthropic_payload["messages"][0]
    assert system["role"] == "system"
    assert isinstance(system["content"], list)
    assert system["content"][0]["cache_control"] == {"type": "ephemeral"}
    assert system["content"][0]["text"] == "You are the researcher specialist."
    assert anthropic_payload["tools"][-1]["cache_control"] == {"type": "ephemeral"}
    assert "prompt_cache_key" not in anthropic_payload


def test_deterministic_tool_schema_and_cache_key_stability(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _use(monkeypatch, PROAGENT_PROMPT_CACHE_MODE="openai_key")
    first = stabilize_tools(
        [
            {"type": "function", "function": {"name": "zeta", "parameters": {"b": 1, "a": 2}}},
            {"type": "function", "function": {"name": "alpha", "parameters": {"z": 1, "m": 2}}},
        ]
    )
    second = stabilize_tools(
        [
            {"function": {"parameters": {"m": 2, "z": 1}, "name": "alpha"}, "type": "function"},
            {"function": {"parameters": {"a": 2, "b": 1}, "name": "zeta"}, "type": "function"},
        ]
    )
    assert first == second
    assert [item["function"]["name"] for item in first] == ["alpha", "zeta"]
    messages = [LLMMessage(role="system", content="You are the planner.")]
    with use_tenant("ten_stable"):
        key_a = build_prompt_cache_key(messages, role="planner")
        key_b = build_prompt_cache_key(messages, role="planner")
    assert key_a == key_b == "ten_stable:planner"


def test_health_exposes_prompt_cache_only_when_enabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _use(monkeypatch, PROAGENT_PROMPT_CACHE_MODE="off", PROAGENT_LLM_PROVIDER="mock")
    with TestClient(create_app()) as client:
        off = client.get("/health")
        assert off.status_code == 200
        assert "prompt_cache" not in off.json()
        assert prompt_cache_status() is None

    _use(
        monkeypatch,
        PROAGENT_PROMPT_CACHE_MODE="openai_key",
        PROAGENT_PROMPT_CACHE_KEY_PREFIX="ops-",
        PROAGENT_LLM_CACHE_READ_MULTIPLIER="0.5",
        PROAGENT_LLM_PROVIDER="mock",
    )
    with TestClient(create_app()) as client:
        on = client.get("/health")
        assert on.status_code == 200
        body = on.json()
        cache = body["prompt_cache"]
        assert cache["enabled"] is True
        assert cache["mode"] == "openai_key"
        assert cache["key_prefix_configured"] is True
        assert cache["cache_read_multiplier"] == 0.5
        dumped = json.dumps(body)
        assert "sk-" not in dumped
        assert "PROAGENT_LLM_API_KEY" not in dumped
        assert "ops-" not in dumped


def test_tenant_usage_metering_includes_cache_fields() -> None:
    tid, api_key = _tenant("Meter Co")
    record_task_usage(
        tid,
        "tsk_cache_1",
        prompt_tokens=100,
        completion_tokens=20,
        total_tokens=120,
        cost_usd=0.01,
        status="completed",
        cached_input_tokens=40,
        cache_write_tokens=5,
    )
    summary = get_tenant_usage_summary(tid)
    assert summary["daily"]["cached_input_tokens"] == 40
    assert summary["daily"]["cache_write_tokens"] == 5
    assert summary["daily"]["cache_hit_rate"] == pytest.approx(0.4)
    assert summary["monthly"]["cached_input_tokens"] == 40

    with TestClient(create_app()) as client:
        resp = client.get(
            "/api/v1/tenants/me/usage",
            headers={"Authorization": f"Bearer {api_key}"},
        )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["daily"]["cached_input_tokens"] == 40
    assert body["daily"]["cache_write_tokens"] == 5
    assert body["daily"]["cache_hit_rate"] == pytest.approx(0.4)


@pytest.mark.asyncio
async def test_otel_span_records_cache_token_attributes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _use(monkeypatch, PROAGENT_OTEL_EXPORTER="memory")
    from proagent_os.observability import get_finished_spans, reset_observability
    from proagent_os.observability.otel import chat_span

    reset_observability()

    class _UsageLLM:
        async def chat(self, messages, **kwargs):  # type: ignore[no-untyped-def]
            del messages, kwargs
            return LLMResponse(
                content="ok",
                model="gpt-test",
                usage={
                    "prompt_tokens": 80,
                    "completion_tokens": 10,
                    "total_tokens": 90,
                    "cached_input_tokens": 50,
                    "cache_write_tokens": 6,
                },
                cached_input_tokens=50,
                cache_write_tokens=6,
            )

    observed = ObservedLLMProvider(_UsageLLM())  # type: ignore[arg-type]
    await observed.chat([LLMMessage(role="user", content="hello")])
    spans = [span for span in get_finished_spans() if span.name == "chat"]
    assert spans
    attrs = spans[0].attributes
    assert attrs["gen_ai.usage.cache_read.input_tokens"] == 50
    assert attrs["gen_ai.usage.cache_creation.input_tokens"] == 6

    class _Span:
        def __init__(self) -> None:
            self.attributes: Dict[str, Any] = {}

        def set_attribute(self, key: str, value: Any) -> None:
            self.attributes[key] = value

    span = _Span()
    record_chat_usage(
        span,
        LLMResponse(
            content="ok",
            usage={
                "prompt_tokens": 10,
                "completion_tokens": 2,
                "cache_read_input_tokens": 4,
                "cache_creation_input_tokens": 1,
            },
        ),
    )
    assert span.attributes["gen_ai.usage.cache_read.input_tokens"] == 4
    assert span.attributes["gen_ai.usage.cache_creation.input_tokens"] == 1
    del chat_span


@pytest.mark.asyncio
async def test_replay_export_includes_cache_usage(monkeypatch: pytest.MonkeyPatch) -> None:
    _use(monkeypatch, PROAGENT_LLM_PROVIDER="mock")
    tid, api_key = _tenant("Replay Cache")
    get_services().kb.ingest_text(
        tid, "manual", "Product", "Acme conversion rate is below target at 1.8 percent."
    )
    with TestClient(create_app()) as client:
        created = client.post(
            "/api/v1/tasks",
            headers={"Authorization": f"Bearer {api_key}"},
            json={"input": "Why is conversion low?"},
        )
        assert created.status_code == 200, created.text
        task_id = created.json()["task_id"]
        replay = client.get(
            f"/api/v1/tasks/{task_id}/replay",
            headers={"Authorization": f"Bearer {api_key}"},
        )
    assert replay.status_code == 200, replay.text
    bundle = replay.json()
    usage = bundle["summary"]["usage"]
    assert "cached_input_tokens" in usage
    assert "cache_write_tokens" in usage
    assert "cache_hit_rate" in usage
    assert bundle["summary"]["cached_input_tokens"] == usage["cached_input_tokens"]
    exported = build_replay_bundle(task_id, tenant_id=tid, redact=True)
    assert exported["summary"]["usage"]["cache_hit_rate"] == usage["cache_hit_rate"]


def _insert_budget_snapshot_task(
    tenant_id: str, task_id: str, budget: Dict[str, Any]
) -> None:
    now = utcnow()
    get_db().insert(
        "tasks",
        {
            "id": task_id,
            "tenant_id": tenant_id,
            "status": "completed",
            "input": "replay usage ledger",
            "plan_json": "[]",
            "result": "done",
            "trace_json": dumps(
                [
                    {
                        "phase": "budget",
                        "status": "budget_exceeded",
                        "reason": "max_tokens",
                        "boundary": "aggregate",
                        "budget": budget,
                    }
                ]
            ),
            "created_at": now,
            "updated_at": now,
        },
    )


def test_replay_usage_prefers_ledger_over_budget_exhaustion_snapshot() -> None:
    tid, _ = _tenant("Replay Ledger")
    snapshot = {
        "prompt_tokens": 80,
        "completion_tokens": 20,
        "used_tokens": 100,
        "cached_input_tokens": 40,
        "cache_write_tokens": 5,
        "used_cost_usd": 0.01,
        "cache_hit_rate": 0.5,
    }

    ledger_task = new_id("task")
    _insert_budget_snapshot_task(tid, ledger_task, snapshot)
    record_task_usage(
        tid,
        ledger_task,
        prompt_tokens=80,
        completion_tokens=20,
        total_tokens=100,
        cost_usd=0.01,
        status="budget_exceeded",
        cached_input_tokens=40,
        cache_write_tokens=5,
    )
    record_task_usage(
        tid,
        ledger_task,
        prompt_tokens=40,
        completion_tokens=10,
        total_tokens=50,
        cost_usd=0.004,
        status="completed",
        cached_input_tokens=20,
        cache_write_tokens=2,
    )
    usage = build_replay_bundle(ledger_task, tenant_id=tid, redact=True)["summary"]["usage"]
    assert usage["prompt_tokens"] == 120
    assert usage["completion_tokens"] == 30
    assert usage["total_tokens"] == 150
    assert usage["cached_input_tokens"] == 60
    assert usage["cache_write_tokens"] == 7
    assert usage["cost_usd"] == pytest.approx(0.014)
    assert usage["cache_hit_rate"] == pytest.approx(cache_hit_rate(60, 120))

    fallback_task = new_id("task")
    _insert_budget_snapshot_task(tid, fallback_task, snapshot)
    fallback = build_replay_bundle(fallback_task, tenant_id=tid, redact=True)["summary"][
        "usage"
    ]
    assert fallback["prompt_tokens"] == 80
    assert fallback["completion_tokens"] == 20
    assert fallback["total_tokens"] == 100
    assert fallback["cached_input_tokens"] == 40
    assert fallback["cache_write_tokens"] == 5
    assert fallback["cost_usd"] == pytest.approx(0.01)
    assert fallback["cache_hit_rate"] == pytest.approx(cache_hit_rate(40, 80))


@pytest.mark.asyncio
async def test_mock_run_still_completes_with_cache_mode_off(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _use(monkeypatch, PROAGENT_LLM_PROVIDER="mock", PROAGENT_PROMPT_CACHE_MODE="off")
    tid, _ = _tenant("Mock Cache")
    get_services().kb.ingest_text(
        tid, "manual", "Product", "Acme conversion rate is below target at 1.8 percent."
    )
    result = await get_services().orchestrator.run_task(tid, "Why is conversion low?")
    assert result["status"] == "completed"
    summary = get_tenant_usage_summary(tid)
    assert summary["daily"]["cached_input_tokens"] == 0
    assert summary["daily"]["cache_hit_rate"] == 0.0


def test_apply_prompt_cache_hints_off_is_noop() -> None:
    payload = {
        "model": "gpt-test",
        "messages": [{"role": "system", "content": "stable prefix"}],
        "tools": [{"type": "function", "function": {"name": "clock"}}],
    }
    original = json.loads(json.dumps(payload))
    apply_prompt_cache_hints(
        payload,
        [LLMMessage(role="system", content="stable prefix")],
        tools=payload["tools"],
    )
    assert payload == original
