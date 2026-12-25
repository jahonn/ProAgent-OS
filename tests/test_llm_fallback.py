"""Opt-in LLM fallback chain and per-target circuit breaker."""

from __future__ import annotations

import asyncio
import json
import logging
from typing import Any, Dict, List, Optional

import httpx
import pytest

from proagent_os.config import get_settings
from proagent_os.db import get_db, new_id, utcnow
from proagent_os.harness.cancellation import (
    TaskCanceledError,
    bind_cancel_scope,
    register_active_task,
    request_task_cancellation,
    unbind_cancel_scope,
    unregister_active_task,
)
from proagent_os.llm.base import LLMMessage, LLMProvider, LLMResponse
from proagent_os.llm.factory import build_llm_client, get_llm, reset_llm_cache
from proagent_os.llm.fallback import (
    CircuitBreaker,
    CircuitBreakerState,
    FallbackLLMClient,
    LLMTarget,
    parse_llm_fallback_targets,
)
from proagent_os.llm.mock import MockLLMProvider
from proagent_os.services import get_services, reset_services


SECRET_KEY = "sk-fallback-secret-do-not-leak"


class FakeClock:
    def __init__(self, start: float = 1000.0) -> None:
        self.now = float(start)

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += float(seconds)


class StatusError(Exception):
    def __init__(self, status_code: int, message: str = "") -> None:
        self.status_code = int(status_code)
        super().__init__(message or f"http {status_code}")


class ScriptedLLM(LLMProvider):
    def __init__(
        self,
        outcomes: List[Any],
        *,
        model: str = "scripted",
        usage: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.outcomes = list(outcomes)
        self.calls = 0
        self.model = model
        self.usage = usage or {"prompt_tokens": 3, "completion_tokens": 5, "total_tokens": 8}

    async def chat(self, messages, **kwargs):  # type: ignore[no-untyped-def]
        self.calls += 1
        if not self.outcomes:
            raise AssertionError("scripted LLM ran out of outcomes")
        item = self.outcomes.pop(0)
        if isinstance(item, BaseException):
            raise item
        if isinstance(item, LLMResponse):
            return item
        return LLMResponse(content=str(item), model=self.model, usage=dict(self.usage))


def _target(name: str, client: LLMProvider, clock: FakeClock, **kwargs: Any) -> LLMTarget:
    model = str(getattr(client, "model", "") or name)
    return LLMTarget(
        name=name,
        model=model,
        client=client,
        breaker=CircuitBreaker(
            name=name,
            model=model,
            failure_threshold=int(kwargs.get("failure_threshold", 3)),
            cooldown_s=float(kwargs.get("cooldown_s", 30.0)),
            clock=clock,
        ),
    )


def _chain(
    primary: LLMProvider,
    fallbacks: List[LLMProvider],
    clock: FakeClock,
    *,
    failure_threshold: int = 3,
    cooldown_s: float = 30.0,
) -> FallbackLLMClient:
    targets = [
        _target(f"fallback-{i + 1}", client, clock, failure_threshold=failure_threshold, cooldown_s=cooldown_s)
        for i, client in enumerate(fallbacks)
    ]
    return FallbackLLMClient(
        primary,
        targets,
        primary_name="primary",
        primary_model=str(getattr(primary, "model", "") or "primary"),
        failure_threshold=failure_threshold,
        cooldown_s=cooldown_s,
        clock=clock,
    )


def _http_status_error(status_code: int) -> httpx.HTTPStatusError:
    request = httpx.Request("POST", "https://llm.example.invalid/v1/chat/completions")
    response = httpx.Response(status_code, request=request)
    return httpx.HTTPStatusError(f"status {status_code}", request=request, response=response)


def _use_env(monkeypatch: pytest.MonkeyPatch, **env: str) -> None:
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    get_settings.cache_clear()
    reset_llm_cache()


def _tenant() -> str:
    tid = new_id("ten")
    get_db().insert(
        "tenants",
        {
            "id": tid,
            "name": "Fallback Co",
            "api_key": "pk_fallback",
            "goals": "Stay available",
            "constraints": "No secrets in logs",
            "tone": "professional",
            "created_at": utcnow(),
        },
    )
    return tid


@pytest.mark.asyncio
async def test_primary_only_default_returns_unwrapped_client(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _use_env(monkeypatch, PROAGENT_LLM_PROVIDER="mock", PROAGENT_LLM_FALLBACKS_JSON="")
    client = build_llm_client()
    assert isinstance(client, MockLLMProvider)
    assert not isinstance(client, FallbackLLMClient)
    wrapped = get_llm()
    assert isinstance(wrapped.inner, MockLLMProvider)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error",
    [
        StatusError(429),
        StatusError(503),
        _http_status_error(429),
        _http_status_error(503),
        TimeoutError("timed out"),
        asyncio.TimeoutError(),
        httpx.TimeoutException("timeout"),
        ConnectionError("refused"),
        httpx.ConnectError("connect failed"),
        OSError("network down"),
    ],
)
async def test_failover_primary_to_fallback_on_retryable_errors(error: BaseException) -> None:
    clock = FakeClock()
    primary = ScriptedLLM([error], model="primary-model")
    fallback = ScriptedLLM(["from-fallback"], model="fallback-model")
    client = _chain(primary, [fallback], clock)
    response = await client.chat([LLMMessage(role="user", content="hello")])
    assert response.content == "from-fallback"
    assert response.model == "fallback-model"
    assert response.usage["total_tokens"] == 8
    assert primary.calls == 1
    assert fallback.calls == 1


@pytest.mark.asyncio
async def test_failover_through_two_fallbacks() -> None:
    clock = FakeClock()
    primary = ScriptedLLM([StatusError(503)], model="p")
    first = ScriptedLLM([StatusError(429)], model="f1")
    second = ScriptedLLM(["winner"], model="f2")
    client = _chain(primary, [first, second], clock)
    response = await client.chat([LLMMessage(role="user", content="hello")])
    assert response.content == "winner"
    assert response.model == "f2"
    assert primary.calls == 1
    assert first.calls == 1
    assert second.calls == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error",
    [
        StatusError(400),
        StatusError(401),
        StatusError(403),
        StatusError(404),
        StatusError(422),
        _http_status_error(400),
        _http_status_error(401),
        _http_status_error(422),
    ],
)
async def test_non_retryable_http_errors_do_not_fallback(error: BaseException) -> None:
    clock = FakeClock()
    primary = ScriptedLLM([error, error, error], model="p")
    fallback = ScriptedLLM(["should-not-run"], model="f")
    client = _chain(primary, [fallback], clock, failure_threshold=1)
    with pytest.raises(type(error)):
        await client.chat([LLMMessage(role="user", content="hello")])
    assert primary.calls == 1
    assert fallback.calls == 0
    snap = client.snapshot()["targets"][0]
    assert snap["state"] == CircuitBreakerState.CLOSED.value
    assert snap["consecutive_failures"] == 0
    assert snap["total_failures"] == 0


@pytest.mark.asyncio
async def test_task_canceled_error_propagates_without_fallback() -> None:
    clock = FakeClock()
    primary = ScriptedLLM([TaskCanceledError("tsk_1", reason="stop")], model="p")
    fallback = ScriptedLLM(["should-not-run"], model="f")
    client = _chain(primary, [fallback], clock, failure_threshold=1)
    with pytest.raises(TaskCanceledError):
        await client.chat([LLMMessage(role="user", content="hello")])
    assert fallback.calls == 0
    assert client.snapshot()["targets"][0]["state"] == CircuitBreakerState.CLOSED.value


@pytest.mark.asyncio
async def test_cancelled_error_propagates_without_fallback() -> None:
    clock = FakeClock()
    primary = ScriptedLLM([asyncio.CancelledError()], model="p")
    fallback = ScriptedLLM(["should-not-run"], model="f")
    client = _chain(primary, [fallback], clock, failure_threshold=1)
    with pytest.raises(asyncio.CancelledError):
        await client.chat([LLMMessage(role="user", content="hello")])
    assert fallback.calls == 0


@pytest.mark.asyncio
async def test_cooperative_cancel_checked_before_fallback() -> None:
    clock = FakeClock()
    primary = ScriptedLLM([StatusError(503)], model="p")
    fallback = ScriptedLLM(["should-not-run"], model="f")
    client = _chain(primary, [fallback], clock)
    tenant_id = _tenant()
    task_id = new_id("tsk")
    get_db().insert(
        "tasks",
        {
            "id": task_id,
            "tenant_id": tenant_id,
            "status": "running",
            "input": "cancel me",
            "created_at": utcnow(),
            "updated_at": utcnow(),
        },
    )
    register_active_task(tenant_id, task_id)
    token = bind_cancel_scope(tenant_id, task_id)
    try:
        request_task_cancellation(tenant_id, task_id, reason="operator")
        with pytest.raises(TaskCanceledError):
            await client.chat([LLMMessage(role="user", content="hello")])
    finally:
        unbind_cancel_scope(token)
        unregister_active_task(tenant_id, task_id)
    assert primary.calls == 1
    assert fallback.calls == 0


@pytest.mark.asyncio
async def test_circuit_opens_after_threshold_and_skips_open_target() -> None:
    clock = FakeClock()
    primary = ScriptedLLM(
        [StatusError(503), StatusError(503), StatusError(503), StatusError(503)],
        model="p",
    )
    fallback = ScriptedLLM(["ok", "ok", "ok", "ok"], model="f")
    client = _chain(primary, [fallback], clock, failure_threshold=3, cooldown_s=30.0)
    for _ in range(3):
        response = await client.chat([LLMMessage(role="user", content="hello")])
        assert response.content == "ok"
    snap = client.snapshot()["targets"][0]
    assert snap["state"] == CircuitBreakerState.OPEN.value
    assert snap["consecutive_failures"] == 3
    response = await client.chat([LLMMessage(role="user", content="hello")])
    assert response.content == "ok"
    assert primary.calls == 3
    assert fallback.calls == 4


@pytest.mark.asyncio
async def test_cooldown_half_open_success_restores_primary() -> None:
    clock = FakeClock()
    primary = ScriptedLLM(
        [StatusError(503), StatusError(503), StatusError(503), "primary-back"],
        model="p",
    )
    fallback = ScriptedLLM(["fb", "fb", "fb", "fb"], model="f")
    client = _chain(primary, [fallback], clock, failure_threshold=3, cooldown_s=10.0)
    for _ in range(3):
        await client.chat([LLMMessage(role="user", content="hello")])
    assert client.snapshot()["targets"][0]["state"] == CircuitBreakerState.OPEN.value
    clock.advance(10.0)
    response = await client.chat([LLMMessage(role="user", content="hello")])
    assert response.content == "primary-back"
    snap = client.snapshot()["targets"][0]
    assert snap["state"] == CircuitBreakerState.CLOSED.value
    assert snap["consecutive_failures"] == 0
    assert primary.calls == 4


@pytest.mark.asyncio
async def test_half_open_probe_failure_reopens_immediately() -> None:
    clock = FakeClock()
    primary = ScriptedLLM(
        [StatusError(503), StatusError(503), StatusError(503), StatusError(503)],
        model="p",
    )
    fallback = ScriptedLLM(["fb", "fb", "fb", "fb", "fb"], model="f")
    client = _chain(primary, [fallback], clock, failure_threshold=3, cooldown_s=5.0)
    for _ in range(3):
        await client.chat([LLMMessage(role="user", content="hello")])
    clock.advance(5.0)
    response = await client.chat([LLMMessage(role="user", content="hello")])
    assert response.content == "fb"
    snap = client.snapshot()["targets"][0]
    assert snap["state"] == CircuitBreakerState.OPEN.value
    assert primary.calls == 4
    # Still open: next call skips primary without waiting another full cooldown.
    response = await client.chat([LLMMessage(role="user", content="hello")])
    assert response.content == "fb"
    assert primary.calls == 4


@pytest.mark.asyncio
async def test_all_circuits_open_probes_earliest_expiring_target() -> None:
    clock = FakeClock()
    primary = ScriptedLLM([StatusError(503), "primary-probe"], model="p")
    fallback = ScriptedLLM([StatusError(503)], model="f")
    client = _chain(primary, [fallback], clock, failure_threshold=1, cooldown_s=30.0)
    # Open primary first, then fallback, so fallback expires later.
    with pytest.raises(StatusError):
        # First call: primary fails, fallback fails, last error raised.
        await client.chat([LLMMessage(role="user", content="hello")])
    clock.advance(5.0)
    # Re-open both by forcing failures while closed... they are already open
    # after threshold 1. Advance less than cooldown so both stay open.
    assert client.snapshot()["targets"][0]["state"] == CircuitBreakerState.OPEN.value
    assert client.snapshot()["targets"][1]["state"] == CircuitBreakerState.OPEN.value
    response = await client.chat([LLMMessage(role="user", content="hello")])
    # Primary opened first, so its cooldown remaining is smaller.
    assert response.content == "primary-probe"
    assert primary.calls == 2
    assert fallback.calls == 1


@pytest.mark.asyncio
async def test_all_circuits_open_raises_last_error_when_probe_fails() -> None:
    clock = FakeClock()
    primary = ScriptedLLM([StatusError(503), StatusError(502)], model="p")
    fallback = ScriptedLLM([StatusError(429)], model="f")
    client = _chain(primary, [fallback], clock, failure_threshold=1, cooldown_s=30.0)
    with pytest.raises(StatusError) as first:
        await client.chat([LLMMessage(role="user", content="hello")])
    assert first.value.status_code == 429
    with pytest.raises(StatusError) as second:
        await client.chat([LLMMessage(role="user", content="hello")])
    assert second.value.status_code == 502
    assert primary.calls == 2


def test_fallback_json_parsing_and_api_key_env(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setenv("BACKUP_LLM_API_KEY", SECRET_KEY)
    raw = json.dumps(
        [
            {
                "name": "backup-openai",
                "provider": "openai_compat",
                "base_url": "https://backup.example.invalid/v1",
                "model": "gpt-4o-mini",
                "api_key_env": "BACKUP_LLM_API_KEY",
                "timeout_s": 30,
            },
            {"name": "local-mock", "provider": "mock", "model": "mock-backup"},
            "not-an-object",
            {"name": "bad-provider", "provider": "anthropic"},
        ]
    )
    with caplog.at_level(logging.WARNING):
        specs = parse_llm_fallback_targets(raw)
    assert [spec.name for spec in specs] == ["backup-openai", "local-mock"]
    assert specs[0].api_key == SECRET_KEY
    assert specs[0].timeout_s == 30
    joined = " ".join(record.getMessage() for record in caplog.records)
    assert SECRET_KEY not in joined
    assert SECRET_KEY not in repr(specs[0])


def test_malformed_fallback_json_degrades_to_primary(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    _use_env(monkeypatch, PROAGENT_LLM_FALLBACKS_JSON="{not-json")
    with caplog.at_level(logging.WARNING):
        settings = get_settings()
    assert settings.llm_fallbacks_json == ""
    client = build_llm_client()
    assert isinstance(client, MockLLMProvider)
    _use_env(monkeypatch, PROAGENT_LLM_FALLBACKS_JSON='{"provider":"mock"}')
    assert get_settings().llm_fallbacks_json == ""
    assert isinstance(build_llm_client(), MockLLMProvider)


def test_circuit_breaker_settings_clamp(monkeypatch: pytest.MonkeyPatch) -> None:
    _use_env(
        monkeypatch,
        PROAGENT_LLM_CB_FAILURE_THRESHOLD="0",
        PROAGENT_LLM_CB_COOLDOWN_S="0.2",
    )
    settings = get_settings()
    assert settings.llm_cb_failure_threshold == 1
    assert settings.llm_cb_cooldown_s == 1.0
    _use_env(
        monkeypatch,
        PROAGENT_LLM_CB_FAILURE_THRESHOLD="nope",
        PROAGENT_LLM_CB_COOLDOWN_S="",
    )
    settings = get_settings()
    assert settings.llm_cb_failure_threshold == 3
    assert settings.llm_cb_cooldown_s == 30.0
    _use_env(
        monkeypatch,
        PROAGENT_LLM_CB_FAILURE_THRESHOLD="500",
        PROAGENT_LLM_CB_COOLDOWN_S="99999",
    )
    settings = get_settings()
    assert settings.llm_cb_failure_threshold == 100
    assert settings.llm_cb_cooldown_s == 3600.0


def test_factory_wraps_only_when_valid_fallback_configured(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    payload = json.dumps([{"name": "local-mock", "provider": "mock"}])
    _use_env(
        monkeypatch,
        PROAGENT_LLM_PROVIDER="mock",
        PROAGENT_LLM_FALLBACKS_JSON=payload,
    )
    client = build_llm_client()
    assert isinstance(client, FallbackLLMClient)
    snap = client.snapshot()
    names = [item["name"] for item in snap["targets"]]
    assert names == ["primary", "local-mock"]
    dumped = json.dumps(snap)
    assert "api_key" not in dumped
    assert SECRET_KEY not in dumped


def test_snapshot_and_health_redact_secrets(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setenv("BACKUP_LLM_API_KEY", SECRET_KEY)
    payload = json.dumps(
        [
            {
                "name": "backup-openai",
                "provider": "openai_compat",
                "base_url": "https://backup.example.invalid/v1",
                "model": "gpt-4o-mini",
                "api_key_env": "BACKUP_LLM_API_KEY",
            }
        ]
    )
    _use_env(
        monkeypatch,
        PROAGENT_LLM_PROVIDER="mock",
        PROAGENT_LLM_FALLBACKS_JSON=payload,
    )
    reset_services()
    from fastapi.testclient import TestClient

    from proagent_os.main import create_app

    with caplog.at_level(logging.DEBUG):
        client = TestClient(create_app())
        health = client.get("/health")
    assert health.status_code == 200
    body = health.json()
    assert "llm_fallback" in body
    dumped = json.dumps(body)
    assert SECRET_KEY not in dumped
    fallback = body["llm_fallback"]
    fallback_dump = json.dumps(fallback)
    assert SECRET_KEY not in fallback_dump
    assert "api_key" not in fallback_dump
    logs = " ".join(record.getMessage() for record in caplog.records)
    assert SECRET_KEY not in logs
    snap = build_llm_client().snapshot()
    snap_dump = json.dumps(snap)
    assert SECRET_KEY not in snap_dump
    assert "api_key" not in snap_dump


def test_health_omits_fallback_when_unconfigured(monkeypatch: pytest.MonkeyPatch) -> None:
    _use_env(monkeypatch, PROAGENT_LLM_PROVIDER="mock", PROAGENT_LLM_FALLBACKS_JSON="")
    reset_services()
    from fastapi.testclient import TestClient

    from proagent_os.main import create_app

    body = TestClient(create_app()).get("/health").json()
    assert "llm_fallback" not in body
    assert body["llm"] == "mock"


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [503, 429])
async def test_orchestrator_run_task_succeeds_via_fallback(status: int) -> None:
    clock = FakeClock()
    primary = ScriptedLLM([StatusError(status)] * 20, model="primary-down")
    fallback = MockLLMProvider()
    client = _chain(primary, [fallback], clock)
    svc = get_services()
    svc.orchestrator.llm = client
    tid = _tenant()
    svc.kb.ingest_text(tid, "manual", "Product", "Acme conversion rate is below target at 1.8 percent.")
    result = await svc.orchestrator.run_task(tid, "Why is conversion low and what should we do?")
    assert result["status"] == "completed"
    assert result["result"]
    assert primary.calls >= 1


@pytest.mark.asyncio
async def test_winning_fallback_usage_passes_through() -> None:
    clock = FakeClock()
    primary = ScriptedLLM([StatusError(503)], model="p")
    fallback = ScriptedLLM(
        [
            LLMResponse(
                content="accounted",
                model="backup-gpt",
                usage={"prompt_tokens": 11, "completion_tokens": 7, "total_tokens": 18},
            )
        ],
        model="backup-gpt",
    )
    client = _chain(primary, [fallback], clock)
    response = await client.chat([LLMMessage(role="user", content="hello")])
    assert response.model == "backup-gpt"
    assert response.usage["prompt_tokens"] == 11
    assert response.usage["completion_tokens"] == 7
    assert response.content == "accounted"
