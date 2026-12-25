from __future__ import annotations

from typing import Any, Dict, List, Optional

import httpx

from proagent_os.llm.base import (
    LLMMessage,
    LLMProvider,
    LLMResponse,
    ToolCall,
    ToolChoice,
    parse_tool_arguments,
)
from proagent_os.llm.prompt_cache import apply_prompt_cache_hints
from proagent_os.metering import normalize_provider_usage


class OpenAICompatProvider(LLMProvider):
    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str,
        timeout_s: float = 90.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        try:
            parsed_timeout = float(timeout_s)
        except (TypeError, ValueError):
            parsed_timeout = 90.0
        self.timeout_s = parsed_timeout if parsed_timeout > 0 else 90.0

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
        payload: Dict[str, Any] = {
            "model": self.model,
            "messages": [m.to_openai() for m in messages],
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = tool_choice if tool_choice is not None else "auto"
        elif isinstance(response_format, dict) and response_format:
            # json_schema / json_object only when the call is not a tool round.
            payload["response_format"] = response_format
        apply_prompt_cache_hints(payload, messages, tools=tools)

        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}
        async with httpx.AsyncClient(timeout=self.timeout_s) as client:
            resp = await client.post(f"{self.base_url}/chat/completions", json=payload, headers=headers)
            resp.raise_for_status()
            data = resp.json()

        message = data["choices"][0]["message"]
        content = message.get("content")
        tool_calls: List[ToolCall] = []
        for tc in message.get("tool_calls") or []:
            fn = tc.get("function") or {}
            args, raw = parse_tool_arguments(fn.get("arguments"))
            tool_calls.append(
                ToolCall(
                    id=tc.get("id") or f"call_{len(tool_calls)}",
                    name=fn.get("name") or "",
                    arguments=args,
                    raw_arguments=raw,
                )
            )
        usage = data.get("usage") or {}
        if not isinstance(usage, dict):
            usage = {}
        normalized = normalize_provider_usage(usage)
        usage = dict(usage)
        usage.setdefault("prompt_tokens", normalized["prompt_tokens"])
        usage.setdefault("completion_tokens", normalized["completion_tokens"])
        if usage.get("total_tokens") is None and normalized["total_tokens"]:
            usage["total_tokens"] = normalized["total_tokens"]
        usage["cached_input_tokens"] = normalized["cached_input_tokens"]
        usage["cache_write_tokens"] = normalized["cache_write_tokens"]
        return LLMResponse(
            content=content,
            model=data.get("model", self.model),
            usage=usage,
            raw=data,
            tool_calls=tool_calls,
            cached_input_tokens=int(normalized["cached_input_tokens"]),
            cache_write_tokens=int(normalized["cache_write_tokens"]),
        )
