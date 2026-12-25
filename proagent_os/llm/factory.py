from __future__ import annotations

from functools import lru_cache
from typing import Any, Dict, List, Optional

from proagent_os.config import get_settings
from proagent_os.llm.base import LLMMessage, LLMProvider, LLMResponse, ToolChoice
from proagent_os.llm.fallback import (
    FallbackLLMClient,
    LLMTarget,
    CircuitBreaker,
    build_fallback_client,
    parse_llm_fallback_targets,
)
from proagent_os.llm.mock import MockLLMProvider
from proagent_os.llm.openai_compat import OpenAICompatProvider
from proagent_os.metering import current_tenant_id, llm_token_quantity, record_usage
from proagent_os.observability import (
    SPAN_LLM_CHAT,
    chat_span,
    record_chat_usage,
    span,
)
from proagent_os.observability.otel import maybe_capture_content


class ObservedLLMProvider(LLMProvider):
    """Span and usage row around the configured provider. No network of its own."""

    def __init__(self, inner: LLMProvider) -> None:
        self.inner = inner

    async def chat(
        self,
        messages: List[LLMMessage],
        *,
        temperature: float = 0.2,
        max_tokens: int = 2048,
        tools: Optional[List[Dict[str, Any]]] = None,
        tool_choice: ToolChoice = None,
        response_format: Optional[Dict[str, Any]] = None,
    ) -> LLMResponse:
        settings = get_settings()
        system = (settings.llm_provider or "mock").strip().lower() or "mock"
        request_model = str(getattr(self.inner, "model", "") or "") or (
            settings.llm_model or ""
        )
        with span(SPAN_LLM_CHAT, {"llm.provider": type(self.inner).__name__}) as current:
            with chat_span(system=system, model=request_model) as genai:
                if messages:
                    maybe_capture_content(
                        genai,
                        "gen_ai.prompt",
                        "\n".join(
                            (getattr(message, "content", None) or "")[:500]
                            for message in messages[:8]
                        ),
                    )
                response = await self.inner.chat(
                    messages,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    tools=tools,
                    tool_choice=tool_choice,
                    response_format=response_format,
                )
                from proagent_os.metering import normalize_provider_usage

                usage = getattr(response, "usage", None) or {}
                normalized = normalize_provider_usage(usage)
                if not getattr(response, "cached_input_tokens", 0):
                    response.cached_input_tokens = int(normalized["cached_input_tokens"])
                if not getattr(response, "cache_write_tokens", 0):
                    response.cache_write_tokens = int(normalized["cache_write_tokens"])
                quantity = llm_token_quantity(response)
                if current is not None:
                    current.set_attribute("llm.model", response.model)
                    current.set_attribute("llm.total_tokens", quantity)
                record_chat_usage(
                    genai,
                    response,
                    messages=messages,
                    request_model=request_model,
                )
                tenant_id = current_tenant_id()
                if tenant_id:
                    record_usage(tenant_id, "llm_tokens", quantity)
                try:
                    from proagent_os.metering import (
                        estimate_llm_cost_usd,
                        llm_usage_breakdown,
                    )
                    from proagent_os.observability.prometheus import record_llm_usage

                    breakdown = llm_usage_breakdown(response, messages)
                    prompt_tokens = int(breakdown.get("prompt_tokens") or 0)
                    completion_tokens = int(breakdown.get("completion_tokens") or 0)
                    # Mock chat() omits usage. When the message estimate consumes
                    # the whole quantity, still count a completion token if the
                    # model produced text or a tool call.
                    if completion_tokens <= 0 and (
                        getattr(response, "content", None) or getattr(response, "tool_calls", None)
                    ):
                        completion_tokens = max(1, quantity - prompt_tokens) if quantity > prompt_tokens else 1
                    record_llm_usage(
                        input_tokens=prompt_tokens,
                        output_tokens=completion_tokens,
                        cached_tokens=int(breakdown.get("cached_input_tokens") or 0),
                        cost_usd=estimate_llm_cost_usd(
                            int(breakdown.get("prompt_tokens") or 0),
                            int(breakdown.get("completion_tokens") or 0),
                            usage=usage if isinstance(usage, dict) else {},
                            cached_input_tokens=int(
                                breakdown.get("cached_input_tokens") or 0
                            ),
                            cache_write_tokens=int(
                                breakdown.get("cache_write_tokens") or 0
                            ),
                        ),
                    )
                except Exception:
                    pass
                return response


def build_primary_llm_client() -> LLMProvider:
    settings = get_settings()
    if settings.llm_provider == "openai":
        if not settings.llm_api_key:
            # Fall back to mock when key missing so boot never hard-fails
            return MockLLMProvider()
        return OpenAICompatProvider(
            base_url=settings.llm_base_url,
            api_key=settings.llm_api_key,
            model=settings.llm_model,
        )
    return MockLLMProvider()


def build_llm_client() -> LLMProvider:
    """Return the primary client, wrapped only when valid fallbacks exist."""
    settings = get_settings()
    primary = build_primary_llm_client()
    specs = parse_llm_fallback_targets(settings.llm_fallbacks_json)
    if not specs:
        return primary
    fallbacks: List[LLMTarget] = []
    threshold = settings.llm_cb_failure_threshold
    cooldown = settings.llm_cb_cooldown_s
    for spec in specs:
        client = build_fallback_client(spec)
        fallbacks.append(
            LLMTarget(
                name=spec.name,
                model=spec.model,
                client=client,
                breaker=CircuitBreaker(
                    name=spec.name,
                    model=spec.model,
                    failure_threshold=threshold,
                    cooldown_s=cooldown,
                ),
            )
        )
    if not fallbacks:
        return primary
    primary_model = settings.llm_model or str(getattr(primary, "model", "") or "")
    return FallbackLLMClient(
        primary,
        fallbacks,
        primary_name="primary",
        primary_model=primary_model,
        failure_threshold=threshold,
        cooldown_s=cooldown,
    )


@lru_cache
def get_llm() -> LLMProvider:
    return ObservedLLMProvider(build_llm_client())


def reset_llm_cache() -> None:
    get_llm.cache_clear()
    try:
        from proagent_os.llm.router import reset_llm_router_cache

        reset_llm_router_cache()
    except Exception:
        pass
