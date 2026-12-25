"""Opt-in role-based LLM routing for planner / specialist / judge / synthesizer.

When ``PROAGENT_LLM_ROLE_MODELS_JSON`` is empty, the factory does not build a
router and the orchestrator keeps using the single default client. When at
least one role is configured, ``RoleLLMRouter.for_role`` returns that role's
client; unconfigured roles use ``default``.

A role entry may be a model-id string (clone the primary provider settings)
or an object that inherits unspecified fields from the primary settings.
When ``PROAGENT_LLM_FALLBACKS_JSON`` is also set, each role override is
wrapped as ``FallbackLLMClient([role_target, default])`` so a retryable
role failure fails over to the existing primary/fallback chain. Circuit
breaker logic stays in ``FallbackLLMClient``.

API keys are never written to logs, snapshots, or ``GET /health``.
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any, Dict, Mapping, Optional

from proagent_os.llm.base import LLMClient

logger = logging.getLogger("proagent.llm.router")

ROLE_NAMES = ("planner", "specialist", "judge", "synthesizer")
ROLE_NAME_SET = frozenset(ROLE_NAMES)
ALLOWED_PROVIDERS = frozenset({"openai_compat", "mock"})


class _InertSettings:
    llm_provider = "mock"
    llm_model = "gpt-4o-mini"
    llm_base_url = "https://api.openai.com/v1"
    llm_api_key = ""
    llm_fallbacks_json = ""
    llm_cb_failure_threshold = 3
    llm_cb_cooldown_s = 30.0
    llm_role_models_json = ""


_INERT_SETTINGS = _InertSettings()


@dataclass
class LLMRoleModelSpec:
    """Parsed role target. ``api_key`` is resolved at parse/build time and never logged."""

    role: str
    provider: str
    model: str
    base_url: str = ""
    api_key: str = field(default="", repr=False)
    timeout_s: float = 90.0

    def public_dict(self) -> Dict[str, Any]:
        return {
            "role": self.role,
            "provider": self.provider,
            "model": self.model,
            "timeout_s": self.timeout_s,
        }


def _primary_provider_name(settings: Any) -> str:
    provider = str(getattr(settings, "llm_provider", "mock") or "mock").strip().lower()
    if provider == "openai":
        return "openai_compat"
    return "mock"


def _normalize_provider(raw: Any, *, default: str) -> str:
    provider = str(raw or "").strip().lower() or default
    if provider in {"openai", "openai-compat"}:
        provider = "openai_compat"
    if provider not in ALLOWED_PROVIDERS:
        raise ValueError(
            "PROAGENT_LLM_ROLE_MODELS_JSON has unsupported provider "
            f"{provider!r}; expected openai_compat or mock"
        )
    return provider


def _parse_timeout(raw: Any, *, default: float, label: str) -> float:
    if raw is None or raw == "":
        return default
    try:
        timeout_s = float(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} has invalid timeout_s") from exc
    if timeout_s <= 0:
        raise ValueError(f"{label} timeout_s must be > 0")
    return timeout_s


def parse_llm_role_models(
    raw: Any,
    settings: Any = None,
) -> Dict[str, LLMRoleModelSpec]:
    """Parse role-model JSON. Empty input returns {}. Invalid input raises ValueError."""
    if settings is None:
        settings = _INERT_SETTINGS

    if raw is None:
        return {}
    if isinstance(raw, Mapping):
        data: Any = dict(raw)
        text = json.dumps(data, ensure_ascii=False)
    else:
        text = str(raw).strip()
        if not text:
            return {}
        try:
            data = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ValueError(
                "PROAGENT_LLM_ROLE_MODELS_JSON is not valid JSON"
            ) from exc

    if not isinstance(data, dict):
        raise ValueError("PROAGENT_LLM_ROLE_MODELS_JSON must be a JSON object")
    if not data:
        return {}

    unknown = sorted(str(key) for key in data.keys() if str(key) not in ROLE_NAME_SET)
    if unknown:
        raise ValueError(
            "PROAGENT_LLM_ROLE_MODELS_JSON has unknown role name(s): "
            + ", ".join(unknown)
            + f"; supported roles are {', '.join(ROLE_NAMES)}"
        )

    specs: Dict[str, LLMRoleModelSpec] = {}
    for role in ROLE_NAMES:
        if role not in data:
            continue
        specs[role] = _parse_one_role(role, data[role], settings)
    return specs


def _parse_one_role(role: str, item: Any, settings: Any) -> LLMRoleModelSpec:
    label = f"PROAGENT_LLM_ROLE_MODELS_JSON[{role!r}]"
    primary_provider = _primary_provider_name(settings)
    primary_model = str(getattr(settings, "llm_model", "") or "").strip() or "gpt-4o-mini"
    primary_base_url = str(getattr(settings, "llm_base_url", "") or "").strip()
    primary_api_key = str(getattr(settings, "llm_api_key", "") or "")
    default_timeout = 90.0

    if isinstance(item, str):
        model = item.strip()
        if not model:
            raise ValueError(f"{label} model shorthand must be a non-empty string")
        provider = primary_provider
        # Match the factory: openai without a key boots as mock.
        if provider == "openai_compat" and not primary_api_key:
            provider = "mock"
        return LLMRoleModelSpec(
            role=role,
            provider=provider,
            model=model,
            base_url=primary_base_url,
            api_key=primary_api_key,
            timeout_s=default_timeout,
        )

    if not isinstance(item, dict):
        raise ValueError(f"{label} must be a model string or an object")

    model = str(item.get("model") or "").strip()
    if not model:
        raise ValueError(f"{label} is missing model")

    provider = _normalize_provider(item.get("provider"), default=primary_provider)
    base_url = str(item.get("base_url") or "").strip() or primary_base_url
    timeout_s = _parse_timeout(
        item.get("timeout_s", default_timeout),
        default=default_timeout,
        label=label,
    )

    api_key = ""
    api_key_env = str(item.get("api_key_env") or "").strip()
    if api_key_env:
        api_key = str(os.environ.get(api_key_env) or "")
        if not api_key:
            raise ValueError(f"{label} api_key_env {api_key_env} is unset or empty")
    elif item.get("api_key"):
        api_key = str(item.get("api_key") or "")
    else:
        api_key = primary_api_key

    if provider == "openai_compat":
        if not api_key:
            # Same boot rule as the primary factory: missing key uses mock.
            provider = "mock"
        elif not base_url:
            raise ValueError(f"{label} is missing base_url")

    if not model:
        model = primary_model

    return LLMRoleModelSpec(
        role=role,
        provider=provider,
        model=model,
        base_url=base_url,
        api_key=api_key,
        timeout_s=timeout_s,
    )


def build_role_client(spec: LLMRoleModelSpec) -> LLMClient:
    if spec.provider == "mock":
        from proagent_os.llm.mock import MockLLMProvider

        return MockLLMProvider(model=spec.model)
    from proagent_os.llm.openai_compat import OpenAICompatProvider

    return OpenAICompatProvider(
        base_url=spec.base_url,
        api_key=spec.api_key,
        model=spec.model,
        timeout_s=spec.timeout_s,
    )


def _client_model(client: Any, fallback: str = "") -> str:
    inner = getattr(client, "inner", client)
    model = str(getattr(inner, "model", "") or "").strip()
    if model:
        return model
    primary_model = str(getattr(inner, "primary_model", "") or "").strip()
    if primary_model:
        return primary_model
    targets = getattr(inner, "targets", None)
    if targets:
        first = targets[0]
        nested = str(getattr(first, "model", "") or "").strip()
        if nested:
            return nested
    return fallback


def _client_provider(client: Any, fallback: str = "mock") -> str:
    inner = getattr(client, "inner", client)
    name = type(inner).__name__
    if name == "FallbackLLMClient":
        targets = getattr(inner, "targets", None) or []
        if targets:
            return _client_provider(getattr(targets[0], "client", None), fallback)
    if name == "MockLLMProvider":
        return "mock"
    if name == "OpenAICompatProvider":
        return "openai_compat"
    return fallback


def _unwrap_close_targets(client: Any) -> list[Any]:
    found: list[Any] = []
    stack = [client]
    seen: set[int] = set()
    while stack:
        current = stack.pop()
        if current is None:
            continue
        ident = id(current)
        if ident in seen:
            continue
        seen.add(ident)
        found.append(current)
        inner = getattr(current, "inner", None)
        if inner is not None:
            stack.append(inner)
        targets = getattr(current, "targets", None)
        if targets:
            for target in targets:
                stack.append(getattr(target, "client", None))
    return found


class RoleLLMRouter:
    """Holds a default client plus optional per-role overrides."""

    def __init__(
        self,
        default: LLMClient,
        overrides: Optional[Mapping[str, LLMClient]] = None,
        *,
        default_provider: str = "mock",
        default_model: str = "",
        role_meta: Optional[Mapping[str, Mapping[str, str]]] = None,
    ) -> None:
        self.default = default
        self.overrides: Dict[str, LLMClient] = dict(overrides or {})
        self._default_provider = default_provider
        self._default_model = default_model
        self._role_meta: Dict[str, Dict[str, str]] = {
            role: dict(meta) for role, meta in dict(role_meta or {}).items()
        }

    @property
    def configured(self) -> bool:
        return bool(self.overrides)

    def for_role(self, role: str) -> LLMClient:
        key = str(role or "").strip().lower()
        client = self.overrides.get(key)
        if client is not None:
            return client
        return self.default

    def snapshot(self) -> Dict[str, Dict[str, str]]:
        """Non-sensitive routing summary. Never includes API keys or auth headers."""
        default_provider = self._default_provider or _client_provider(self.default)
        default_model = self._default_model or _client_model(self.default)
        summary: Dict[str, Dict[str, str]] = {}
        for role in ROLE_NAMES:
            meta = self._role_meta.get(role)
            if meta:
                summary[role] = {
                    "provider": str(meta.get("provider") or default_provider),
                    "model": str(meta.get("model") or default_model),
                }
                continue
            if role in self.overrides:
                client = self.overrides[role]
                summary[role] = {
                    "provider": _client_provider(client, default_provider),
                    "model": _client_model(client, default_model),
                }
                continue
            summary[role] = {"provider": default_provider, "model": default_model}
        return summary

    def close(self) -> None:
        seen: set[int] = set()
        for client in [self.default, *self.overrides.values()]:
            for target in _unwrap_close_targets(client):
                ident = id(target)
                if ident in seen:
                    continue
                seen.add(ident)
                closer = getattr(target, "close", None)
                if callable(closer) and target is not self:
                    try:
                        closer()
                    except Exception:
                        logger.exception("failed to close role LLM client")


def _observe(client: LLMClient) -> LLMClient:
    from proagent_os.llm.factory import ObservedLLMProvider

    if isinstance(client, ObservedLLMProvider):
        return client
    return ObservedLLMProvider(client)


def _wrap_role_with_default_fallback(
    role_client: LLMClient,
    default_inner: LLMClient,
    *,
    role: str,
    role_model: str,
    default_model: str,
    settings: Any,
) -> LLMClient:
    from proagent_os.llm.fallback import (
        CircuitBreaker,
        FallbackLLMClient,
        LLMTarget,
        parse_llm_fallback_targets,
    )

    specs = parse_llm_fallback_targets(str(getattr(settings, "llm_fallbacks_json", "") or ""))
    if not specs:
        return role_client
    threshold = int(getattr(settings, "llm_cb_failure_threshold", 3) or 3)
    cooldown = float(getattr(settings, "llm_cb_cooldown_s", 30.0) or 30.0)
    return FallbackLLMClient(
        role_client,
        [
            LLMTarget(
                name="default",
                model=default_model,
                client=default_inner,
                breaker=CircuitBreaker(
                    name="default",
                    model=default_model,
                    failure_threshold=threshold,
                    cooldown_s=cooldown,
                ),
            )
        ],
        primary_name=role,
        primary_model=role_model,
        failure_threshold=threshold,
        cooldown_s=cooldown,
    )


def build_llm_router(settings: Any = None) -> Optional[RoleLLMRouter]:
    """Return a role router when configured; otherwise ``None`` (zero overhead)."""
    if settings is None:
        from proagent_os.config import get_settings

        settings = get_settings()
    raw = str(getattr(settings, "llm_role_models_json", "") or "").strip()
    if not raw:
        return None
    specs = parse_llm_role_models(raw, settings)
    if not specs:
        return None

    from proagent_os.llm.factory import build_llm_client, get_llm

    default = get_llm()
    default_inner = getattr(default, "inner", None) or build_llm_client()
    default_provider = _primary_provider_name(settings)
    if default_provider == "openai_compat" and not str(
        getattr(settings, "llm_api_key", "") or ""
    ):
        default_provider = "mock"
    default_model = str(getattr(settings, "llm_model", "") or "").strip()
    if default_provider == "mock" and not default_model:
        default_model = "mock"

    overrides: Dict[str, LLMClient] = {}
    role_meta: Dict[str, Dict[str, str]] = {}
    for role, spec in specs.items():
        raw_client = build_role_client(spec)
        wrapped = _wrap_role_with_default_fallback(
            raw_client,
            default_inner,
            role=role,
            role_model=spec.model,
            default_model=default_model or spec.model,
            settings=settings,
        )
        overrides[role] = _observe(wrapped)
        role_meta[role] = {"provider": spec.provider, "model": spec.model}

    return RoleLLMRouter(
        default,
        overrides,
        default_provider=default_provider,
        default_model=default_model,
        role_meta=role_meta,
    )


@lru_cache
def get_llm_router() -> Optional[RoleLLMRouter]:
    return build_llm_router()


def reset_llm_router_cache() -> None:
    get_llm_router.cache_clear()


def llm_role_routing_status() -> Optional[Dict[str, Dict[str, str]]]:
    """Health helper: snapshot only when role routing is configured."""
    try:
        router = get_llm_router()
    except Exception:
        return None
    if router is None or not router.configured:
        return None
    try:
        payload = router.snapshot()
    except Exception:
        return None
    if not isinstance(payload, dict):
        return None
    return payload
