"""Opt-in role-based LLM routing for planner / specialist / judge / synthesizer."""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

import pytest
from pydantic import ValidationError

from proagent_os.config import Settings, get_settings
from proagent_os.db import get_db, new_id, utcnow
from proagent_os.harness.orchestrator import Orchestrator
from proagent_os.llm.base import LLMMessage, LLMProvider, LLMResponse
from proagent_os.llm.factory import get_llm, reset_llm_cache
from proagent_os.llm.fallback import FallbackLLMClient
from proagent_os.llm.mock import MockLLMProvider
from proagent_os.llm.openai_compat import OpenAICompatProvider
from proagent_os.llm.router import (
    RoleLLMRouter,
    build_llm_router,
    get_llm_router,
    parse_llm_role_models,
)
from proagent_os.services import get_services, reset_services


SECRET_KEY = "sk-role-secret-do-not-leak"


class RecordingLLM(LLMProvider):
    def __init__(self, inner: LLMProvider, *, model: str) -> None:
        self.inner = inner
        self.model = model
        self.calls = 0
        self.roles_seen: List[str] = []

    async def chat(self, messages, **kwargs):  # type: ignore[no-untyped-def]
        self.calls += 1
        response = await self.inner.chat(messages, **kwargs)
        return LLMResponse(
            content=response.content,
            model=self.model,
            usage=dict(response.usage or {}),
            raw=response.raw,
            tool_calls=list(response.tool_calls or []),
        )


class FailingLLM(LLMProvider):
    def __init__(self, status_code: int = 503, *, model: str = "role-down") -> None:
        self.status_code = int(status_code)
        self.model = model
        self.calls = 0

    async def chat(self, messages, **kwargs):  # type: ignore[no-untyped-def]
        self.calls += 1
        err = RuntimeError(f"http {self.status_code}")
        err.status_code = self.status_code  # type: ignore[attr-defined]
        raise err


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
            "name": "Role Route Co",
            "api_key": "pk_role",
            "goals": "Route models by role",
            "constraints": "No secrets in health",
            "tone": "professional",
            "created_at": utcnow(),
        },
    )
    return tid


def test_unset_role_models_has_zero_overhead(monkeypatch: pytest.MonkeyPatch) -> None:
    _use_env(monkeypatch, PROAGENT_LLM_PROVIDER="mock", PROAGENT_LLM_ROLE_MODELS_JSON="")
    assert get_settings().llm_role_models_json == ""
    assert build_llm_router() is None
    assert get_llm_router() is None
    reset_services()
    svc = get_services()
    assert svc.llm_router is None
    assert svc.orchestrator.llm_router is None
    assert svc.orchestrator._llm_for("planner") is svc.orchestrator.llm
    assert svc.orchestrator._llm_for("specialist") is svc.orchestrator.llm
    assert svc.orchestrator._llm_for("judge") is svc.orchestrator.llm
    assert svc.orchestrator._llm_for("synthesizer") is svc.orchestrator.llm


def test_health_omits_role_routing_when_unconfigured(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _use_env(monkeypatch, PROAGENT_LLM_PROVIDER="mock", PROAGENT_LLM_ROLE_MODELS_JSON="")
    reset_services()
    from fastapi.testclient import TestClient

    from proagent_os.main import create_app

    body = TestClient(create_app()).get("/health").json()
    assert "llm_role_routing" not in body
    assert body["llm"] == "mock"


def test_string_shorthand_and_object_spec_parsing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ROLE_PLANNER_KEY", "planner-secret")
    settings = Settings(
        llm_provider="openai",
        llm_base_url="https://primary.example.invalid/v1",
        llm_api_key="primary-secret",
        llm_model="gpt-4o-mini",
        llm_role_models_json=json.dumps(
            {
                "planner": "gpt-4.1-mini",
                "judge": {
                    "model": "gpt-4.1-nano",
                    "provider": "openai_compat",
                    "base_url": "https://judge.example.invalid/v1",
                    "api_key_env": "ROLE_PLANNER_KEY",
                    "timeout_s": 30,
                },
                "specialist": {"model": "gpt-4.1-mini"},
            }
        ),
    )
    specs = parse_llm_role_models(settings.llm_role_models_json, settings)
    assert specs["planner"].model == "gpt-4.1-mini"
    assert specs["planner"].provider == "openai_compat"
    assert specs["planner"].base_url == "https://primary.example.invalid/v1"
    assert specs["planner"].api_key == "primary-secret"
    assert specs["judge"].model == "gpt-4.1-nano"
    assert specs["judge"].base_url == "https://judge.example.invalid/v1"
    assert specs["judge"].api_key == "planner-secret"
    assert specs["judge"].timeout_s == 30
    assert specs["specialist"].provider == "openai_compat"
    assert specs["specialist"].base_url == "https://primary.example.invalid/v1"
    assert specs["specialist"].api_key == "primary-secret"
    assert "synthesizer" not in specs
    dumped = json.dumps({role: spec.public_dict() for role, spec in specs.items()})
    assert "primary-secret" not in dumped
    assert "planner-secret" not in dumped
    assert SECRET_KEY not in repr(specs["planner"])


def test_mock_shorthand_builds_mock_client(monkeypatch: pytest.MonkeyPatch) -> None:
    _use_env(
        monkeypatch,
        PROAGENT_LLM_PROVIDER="mock",
        PROAGENT_LLM_ROLE_MODELS_JSON=json.dumps({"planner": "gpt-4.1-mini"}),
    )
    router = build_llm_router()
    assert router is not None
    planner = router.for_role("planner")
    inner = getattr(planner, "inner", planner)
    assert isinstance(inner, MockLLMProvider)
    assert inner.model == "gpt-4.1-mini"
    specialist = router.for_role("specialist")
    assert specialist is router.default
    snap = router.snapshot()
    assert snap["planner"]["model"] == "gpt-4.1-mini"
    assert snap["planner"]["provider"] == "mock"
    assert snap["specialist"]["provider"] == "mock"


def test_object_spec_builds_openai_client(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ROLE_JUDGE_KEY", SECRET_KEY)
    settings = Settings(
        llm_provider="openai",
        llm_base_url="https://primary.example.invalid/v1",
        llm_api_key="primary-secret",
        llm_model="gpt-4o-mini",
        llm_role_models_json=json.dumps(
            {
                "judge": {
                    "model": "gpt-4.1-nano",
                    "api_key_env": "ROLE_JUDGE_KEY",
                    "timeout_s": 15,
                }
            }
        ),
    )
    spec = parse_llm_role_models(settings.llm_role_models_json, settings)["judge"]
    from proagent_os.llm.router import build_role_client

    client = build_role_client(spec)
    assert isinstance(client, OpenAICompatProvider)
    assert client.model == "gpt-4.1-nano"
    assert client.base_url == "https://primary.example.invalid/v1"
    assert client.api_key == SECRET_KEY
    assert client.timeout_s == 15


@pytest.mark.parametrize(
    "raw,match",
    [
        ("{not-json", "not valid JSON"),
        ('["planner"]', "JSON object"),
        ('{"writer": "gpt-4.1-mini"}', "unknown role"),
        ('{"planner": {"provider": "mock"}}', "missing model"),
        ('{"planner": ""}', "non-empty string"),
        ('{"planner": 12}', "model string or an object"),
        ('{"judge": {"model": "x", "provider": "anthropic"}}', "unsupported provider"),
    ],
)
def test_role_model_validation_errors(raw: str, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        parse_llm_role_models(raw)


def test_settings_reject_invalid_role_json(monkeypatch: pytest.MonkeyPatch) -> None:
    _use_env(monkeypatch, PROAGENT_LLM_ROLE_MODELS_JSON="{not-json")
    with pytest.raises((ValueError, ValidationError)):
        get_settings()
    get_settings.cache_clear()
    _use_env(monkeypatch, PROAGENT_LLM_ROLE_MODELS_JSON='{"critic": "gpt-4.1-mini"}')
    with pytest.raises((ValueError, ValidationError)):
        get_settings()


@pytest.mark.asyncio
async def test_orchestrator_routes_each_role(monkeypatch: pytest.MonkeyPatch) -> None:
    _use_env(
        monkeypatch,
        PROAGENT_LLM_PROVIDER="mock",
        PROAGENT_REPLAN_ENABLED="true",
        PROAGENT_REPLAN_JUDGE="llm",
        PROAGENT_REPLAN_MAX="1",
    )
    reset_services()
    svc = get_services()
    default = RecordingLLM(MockLLMProvider(), model="default-model")
    planner = RecordingLLM(MockLLMProvider(model="planner-model"), model="planner-model")
    specialist = RecordingLLM(
        MockLLMProvider(model="specialist-model"), model="specialist-model"
    )
    judge = RecordingLLM(MockLLMProvider(model="judge-model"), model="judge-model")
    synthesizer = RecordingLLM(
        MockLLMProvider(model="synthesizer-model"), model="synthesizer-model"
    )
    router = RoleLLMRouter(
        default,
        {
            "planner": planner,
            "specialist": specialist,
            "judge": judge,
            "synthesizer": synthesizer,
        },
        default_provider="mock",
        default_model="default-model",
        role_meta={
            "planner": {"provider": "mock", "model": "planner-model"},
            "specialist": {"provider": "mock", "model": "specialist-model"},
            "judge": {"provider": "mock", "model": "judge-model"},
            "synthesizer": {"provider": "mock", "model": "synthesizer-model"},
        },
    )
    svc.orchestrator = Orchestrator(
        default, svc.agents, svc.tools, svc.skills, llm_router=router
    )
    tid = _tenant()
    svc.kb.ingest_text(
        tid, "manual", "Product", "Acme conversion rate is below target at 1.8 percent."
    )
    result = await svc.orchestrator.run_task(
        tid, "Why is conversion low and what should we do?"
    )
    assert result["status"] == "completed"
    assert planner.calls >= 1
    assert specialist.calls >= 1
    assert judge.calls >= 1
    assert synthesizer.calls >= 1
    assert default.calls == 0
    plan_models = [row.get("model") for row in result["trace"] if row.get("phase") == "plan"]
    specialist_models = [
        row.get("model") for row in result["trace"] if row.get("phase") == "specialist"
    ]
    agg_models = [
        row.get("model") for row in result["trace"] if row.get("phase") == "aggregate"
    ]
    assert "planner-model" in plan_models
    assert "specialist-model" in specialist_models
    assert "synthesizer-model" in agg_models


@pytest.mark.asyncio
async def test_unconfigured_roles_use_default_client(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _use_env(monkeypatch, PROAGENT_LLM_PROVIDER="mock")
    reset_services()
    svc = get_services()
    default = RecordingLLM(MockLLMProvider(), model="default-model")
    planner = RecordingLLM(MockLLMProvider(model="planner-model"), model="planner-model")
    router = RoleLLMRouter(
        default,
        {"planner": planner},
        default_provider="mock",
        default_model="default-model",
        role_meta={"planner": {"provider": "mock", "model": "planner-model"}},
    )
    svc.orchestrator = Orchestrator(
        default, svc.agents, svc.tools, svc.skills, llm_router=router
    )
    tid = _tenant()
    svc.kb.ingest_text(
        tid, "manual", "Product", "Acme conversion rate is below target at 1.8 percent."
    )
    result = await svc.orchestrator.run_task(
        tid, "Why is conversion low and what should we do?"
    )
    assert result["status"] == "completed"
    assert planner.calls >= 1
    assert default.calls >= 1
    plan_models = [row.get("model") for row in result["trace"] if row.get("phase") == "plan"]
    specialist_models = [
        row.get("model") for row in result["trace"] if row.get("phase") == "specialist"
    ]
    assert "planner-model" in plan_models
    assert "default-model" in specialist_models


@pytest.mark.asyncio
async def test_role_target_falls_back_to_default_chain() -> None:
    default = RecordingLLM(MockLLMProvider(), model="default-model")
    role = FailingLLM(503, model="planner-down")
    from proagent_os.llm.fallback import CircuitBreaker, LLMTarget

    wrapped = FallbackLLMClient(
        role,
        [
            LLMTarget(
                name="default",
                model="default-model",
                client=default,
                breaker=CircuitBreaker(name="default", model="default-model"),
            )
        ],
        primary_name="planner",
        primary_model="planner-down",
    )
    router = RoleLLMRouter(default, {"planner": wrapped})
    response = await router.for_role("planner").chat(
        [
            LLMMessage(role="system", content="You are the Planner agent. Create a short plan"),
            LLMMessage(role="user", content="Task: overview"),
        ]
    )
    assert role.calls == 1
    assert default.calls == 1
    assert response.model == "default-model"


def test_factory_composes_role_override_with_fallbacks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    payload = json.dumps([{"name": "local-mock", "provider": "mock"}])
    _use_env(
        monkeypatch,
        PROAGENT_LLM_PROVIDER="mock",
        PROAGENT_LLM_FALLBACKS_JSON=payload,
        PROAGENT_LLM_ROLE_MODELS_JSON=json.dumps({"planner": "gpt-4.1-mini"}),
    )
    router = build_llm_router()
    assert router is not None
    planner = router.for_role("planner")
    inner = getattr(planner, "inner", planner)
    assert isinstance(inner, FallbackLLMClient)
    names = [target.name for target in inner.targets]
    assert names[0] == "planner"
    assert "default" in names
    specialist = router.for_role("specialist")
    assert specialist is router.default


def test_health_returns_non_sensitive_role_routing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ROLE_JUDGE_KEY", SECRET_KEY)
    _use_env(
        monkeypatch,
        PROAGENT_LLM_PROVIDER="openai",
        PROAGENT_LLM_API_KEY="primary-secret",
        PROAGENT_LLM_BASE_URL="https://primary.example.invalid/v1",
        PROAGENT_LLM_MODEL="gpt-4o-mini",
        PROAGENT_LLM_ROLE_MODELS_JSON=json.dumps(
            {
                "planner": "gpt-4.1-mini",
                "judge": {
                    "model": "gpt-4.1-nano",
                    "provider": "openai_compat",
                    "api_key_env": "ROLE_JUDGE_KEY",
                    "api_key": SECRET_KEY,
                },
            }
        ),
    )
    reset_services()
    from fastapi.testclient import TestClient

    from proagent_os.main import create_app

    body = TestClient(create_app()).get("/health").json()
    assert "llm_role_routing" in body
    routing = body["llm_role_routing"]
    dumped = json.dumps(body)
    routing_dump = json.dumps(routing)
    assert SECRET_KEY not in dumped
    assert "primary-secret" not in dumped
    assert "api_key" not in routing_dump
    assert routing["planner"]["model"] == "gpt-4.1-mini"
    assert routing["judge"]["model"] == "gpt-4.1-nano"
    assert routing["specialist"]["model"] == "gpt-4o-mini"
    snap = get_llm_router().snapshot()  # type: ignore[union-attr]
    snap_dump = json.dumps(snap)
    assert SECRET_KEY not in snap_dump
    assert "api_key" not in snap_dump


@pytest.mark.asyncio
async def test_orchestrator_without_router_uses_custom_llm() -> None:
    custom = RecordingLLM(MockLLMProvider(), model="custom-only")
    reset_services()
    svc = get_services()
    orch = Orchestrator(custom, svc.agents, svc.tools, svc.skills)
    assert orch.llm_router is None
    tid = _tenant()
    svc.kb.ingest_text(
        tid, "manual", "Product", "Acme conversion rate is below target at 1.8 percent."
    )
    result = await orch.run_task(tid, "Why is conversion low and what should we do?")
    assert result["status"] == "completed"
    assert custom.calls >= 3
    models = {row.get("model") for row in result["trace"] if row.get("model")}
    assert "custom-only" in models


@pytest.mark.asyncio
async def test_mock_role_model_is_stamped_on_response() -> None:
    client = MockLLMProvider(model="gpt-4.1-mini")
    response = await client.chat(
        [
            LLMMessage(role="system", content="You are the Planner agent."),
            LLMMessage(role="user", content="Task: overview"),
        ]
    )
    assert response.model == "gpt-4.1-mini"
    assert response.content
