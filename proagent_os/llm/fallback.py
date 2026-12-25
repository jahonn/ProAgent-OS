"""Opt-in LLM provider fallback chain with a per-target circuit breaker.

When ``PROAGENT_LLM_FALLBACKS_JSON`` is empty, the factory returns the primary
client unwrapped. When at least one valid fallback target is configured,
``FallbackLLMClient`` tries ``[primary, *fallbacks]`` in order.

Retryable failures (timeouts, connection errors, HTTP 408/429/5xx) trip the
per-target breaker and fail over. Auth, schema, and cancellation errors
propagate immediately and do not open a circuit.

If every circuit is open, the router does not give up blindly: it probes the
target whose cooldown is closest to expiring (ties keep chain order). A
successful last-resort probe resets that target to ``closed``. If the probe
still fails, the last error is raised.

API keys are never written to logs, snapshots, or span attributes.
"""

from __future__ import annotations

import asyncio
import logging
import os
import threading
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence

from proagent_os.llm.base import LLMClient, LLMMessage, LLMResponse, ToolChoice

logger = logging.getLogger("proagent.llm.fallback")

RETRYABLE_STATUS_CODES = frozenset({408, 429, 500, 502, 503, 504})
NON_RETRYABLE_STATUS_CODES = frozenset({400, 401, 403, 404, 422})

Clock = Callable[[], float]


class CircuitBreakerState(str, Enum):
    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


class AllLLMTargetsUnavailableError(RuntimeError):
    """Raised when every configured LLM target failed or stayed unavailable."""

    def __init__(self, message: str, *, last_error: Optional[BaseException] = None) -> None:
        super().__init__(message)
        self.last_error = last_error


@dataclass
class LLMFallbackTargetSpec:
    """Parsed fallback target. ``api_key`` is resolved at build time and never logged."""

    name: str
    provider: str
    model: str = ""
    base_url: str = ""
    api_key: str = field(default="", repr=False)
    timeout_s: float = 90.0

    def public_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "provider": self.provider,
            "model": self.model,
            "base_url": self.base_url,
            "timeout_s": self.timeout_s,
        }


class CircuitBreaker:
    """Per-target closed → open → half-open breaker. Thread- and async-safe."""

    def __init__(
        self,
        *,
        name: str,
        model: str = "",
        failure_threshold: int = 3,
        cooldown_s: float = 30.0,
        clock: Optional[Clock] = None,
    ) -> None:
        self.name = name
        self.model = model
        self.failure_threshold = max(1, int(failure_threshold))
        self.cooldown_s = float(cooldown_s)
        self._clock: Clock = clock or time.monotonic
        self._lock = threading.Lock()
        self._state = CircuitBreakerState.CLOSED
        self._consecutive_failures = 0
        self._opened_at: Optional[float] = None
        self._probe_in_flight = False
        self.total_requests = 0
        self.total_failures = 0
        self.total_fallbacks = 0

    def _now(self) -> float:
        return float(self._clock())

    def _cooldown_remaining_unlocked(self, now: Optional[float] = None) -> float:
        if self._state != CircuitBreakerState.OPEN or self._opened_at is None:
            return 0.0
        elapsed = (now if now is not None else self._now()) - self._opened_at
        remaining = self.cooldown_s - elapsed
        return remaining if remaining > 0 else 0.0

    def _maybe_half_open_unlocked(self) -> None:
        if self._state != CircuitBreakerState.OPEN:
            return
        if self._cooldown_remaining_unlocked() <= 0:
            self._state = CircuitBreakerState.HALF_OPEN
            self._probe_in_flight = False

    def allow_request(self) -> bool:
        """True when this target may be called (closed, or one half-open probe)."""
        with self._lock:
            self._maybe_half_open_unlocked()
            if self._state == CircuitBreakerState.CLOSED:
                return True
            if self._state == CircuitBreakerState.HALF_OPEN and not self._probe_in_flight:
                self._probe_in_flight = True
                return True
            return False

    def allow_last_resort_probe(self) -> bool:
        """Force one probe even while the circuit is still open."""
        with self._lock:
            if self._probe_in_flight:
                return False
            self._probe_in_flight = True
            if self._state == CircuitBreakerState.OPEN:
                self._state = CircuitBreakerState.HALF_OPEN
            return True

    def record_success(self) -> None:
        with self._lock:
            self.total_requests += 1
            self._consecutive_failures = 0
            self._state = CircuitBreakerState.CLOSED
            self._opened_at = None
            self._probe_in_flight = False

    def record_retryable_failure(self) -> None:
        with self._lock:
            self.total_requests += 1
            self.total_failures += 1
            self._consecutive_failures += 1
            self._probe_in_flight = False
            if (
                self._state == CircuitBreakerState.HALF_OPEN
                or self._consecutive_failures >= self.failure_threshold
            ):
                self._state = CircuitBreakerState.OPEN
                self._opened_at = self._now()

    def record_non_retryable(self) -> None:
        """Count the attempt without tripping the breaker."""
        with self._lock:
            self.total_requests += 1
            self._probe_in_flight = False
            if self._state == CircuitBreakerState.HALF_OPEN:
                # Probe did not fail retryably; restore closed so a later
                # caller is not stuck half-open after a 400/cancel.
                self._state = CircuitBreakerState.CLOSED
                self._opened_at = None

    def record_fallback(self) -> None:
        with self._lock:
            self.total_fallbacks += 1

    def is_open(self) -> bool:
        with self._lock:
            self._maybe_half_open_unlocked()
            return self._state == CircuitBreakerState.OPEN

    def cooldown_remaining_s(self) -> float:
        with self._lock:
            self._maybe_half_open_unlocked()
            return self._cooldown_remaining_unlocked()

    def opened_at(self) -> Optional[float]:
        with self._lock:
            return self._opened_at

    def snapshot(self) -> Dict[str, Any]:
        """Read-only status. Never includes API keys or secrets."""
        with self._lock:
            self._maybe_half_open_unlocked()
            remaining = self._cooldown_remaining_unlocked()
            return {
                "name": self.name,
                "model": self.model,
                "state": self._state.value,
                "consecutive_failures": self._consecutive_failures,
                "opened_at": self._opened_at,
                "cooldown_remaining_s": remaining,
                "total_requests": self.total_requests,
                "total_failures": self.total_failures,
                "total_fallbacks": self.total_fallbacks,
            }


@dataclass
class LLMTarget:
    name: str
    model: str
    client: LLMClient
    breaker: CircuitBreaker


def extract_status_code(exc: BaseException) -> Optional[int]:
    """Best-effort HTTP status from httpx, provider errors, or a status_code attr."""
    status = getattr(exc, "status_code", None)
    if isinstance(status, int):
        return status
    response = getattr(exc, "response", None)
    if response is not None:
        nested = getattr(response, "status_code", None)
        if isinstance(nested, int):
            return nested
    return None


def is_non_retryable_llm_error(exc: BaseException) -> bool:
    from proagent_os.harness.cancellation import TaskCanceledError

    if isinstance(exc, (TaskCanceledError, asyncio.CancelledError)):
        return True
    status = extract_status_code(exc)
    if status in NON_RETRYABLE_STATUS_CODES:
        return True
    return False


def is_retryable_llm_error(exc: BaseException) -> bool:
    """True when the error is failover-eligible and may trip the breaker."""
    if is_non_retryable_llm_error(exc):
        return False
    status = extract_status_code(exc)
    if status in RETRYABLE_STATUS_CODES:
        return True
    if isinstance(exc, (TimeoutError, asyncio.TimeoutError, ConnectionError, OSError)):
        return True
    try:
        import httpx
    except ImportError:
        httpx = None  # type: ignore[assignment]
    if httpx is not None and isinstance(
        exc, (httpx.TimeoutException, httpx.TransportError)
    ):
        return True
    if status is not None and status >= 500:
        return True
    return False


def parse_llm_fallback_targets(raw: str) -> List[LLMFallbackTargetSpec]:
    """Parse fallback JSON. Malformed entries are logged and skipped."""
    import json

    text = (raw or "").strip()
    if not text:
        return []
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        logger.warning(
            "PROAGENT_LLM_FALLBACKS_JSON is not valid JSON; ignoring fallbacks"
        )
        return []
    if not isinstance(data, list):
        logger.warning(
            "PROAGENT_LLM_FALLBACKS_JSON must be a JSON array; ignoring fallbacks"
        )
        return []
    specs: List[LLMFallbackTargetSpec] = []
    for index, item in enumerate(data):
        spec = _parse_one_target(index, item)
        if spec is not None:
            specs.append(spec)
    return specs


def _parse_one_target(index: int, item: Any) -> Optional[LLMFallbackTargetSpec]:
    label = f"PROAGENT_LLM_FALLBACKS_JSON[{index}]"
    if not isinstance(item, dict):
        logger.warning("%s is not an object; skipping", label)
        return None
    provider = str(item.get("provider") or "").strip().lower()
    if provider in {"openai", "openai-compat"}:
        provider = "openai_compat"
    if provider not in {"openai_compat", "mock"}:
        logger.warning("%s has unsupported provider %r; skipping", label, provider)
        return None
    name = str(item.get("name") or "").strip() or f"fallback-{index + 1}"
    model = str(item.get("model") or "").strip()
    base_url = str(item.get("base_url") or "").strip()
    timeout_raw = item.get("timeout_s", 90.0)
    try:
        timeout_s = float(timeout_raw)
    except (TypeError, ValueError):
        logger.warning("%s has invalid timeout_s; using 90", label)
        timeout_s = 90.0
    if timeout_s <= 0:
        timeout_s = 90.0

    api_key = ""
    api_key_env = str(item.get("api_key_env") or "").strip()
    if api_key_env:
        api_key = str(os.environ.get(api_key_env) or "")
        if not api_key:
            logger.warning(
                "%s api_key_env %s is unset or empty; skipping",
                label,
                api_key_env,
            )
            if provider == "openai_compat":
                return None
    elif item.get("api_key"):
        api_key = str(item.get("api_key") or "")

    if provider == "openai_compat":
        if not base_url:
            logger.warning("%s is missing base_url; skipping", label)
            return None
        if not api_key:
            logger.warning("%s is missing an API key; skipping", label)
            return None
        if not model:
            model = "gpt-4o-mini"
    else:
        if not model:
            model = "mock"

    return LLMFallbackTargetSpec(
        name=name,
        provider=provider,
        model=model,
        base_url=base_url,
        api_key=api_key,
        timeout_s=timeout_s,
    )


def build_fallback_client(spec: LLMFallbackTargetSpec) -> LLMClient:
    if spec.provider == "mock":
        from proagent_os.llm.mock import MockLLMProvider

        return MockLLMProvider()
    from proagent_os.llm.openai_compat import OpenAICompatProvider

    return OpenAICompatProvider(
        base_url=spec.base_url,
        api_key=spec.api_key,
        model=spec.model,
        timeout_s=spec.timeout_s,
    )


def _record_span_attrs(attributes: Mapping[str, Any]) -> None:
    """Attach fallback attributes to the active GenAI span when one exists."""
    try:
        from proagent_os.observability.otel import current_span
    except Exception:
        return
    span = current_span()
    if span is None:
        return
    setter = getattr(span, "set_attribute", None)
    if setter is None:
        return
    for key, value in attributes.items():
        if value is None:
            continue
        setter(key, value)


class FallbackLLMClient(LLMClient):
    """Ordered ``[primary, *fallbacks]`` router with per-target circuit breakers."""

    def __init__(
        self,
        primary: LLMClient,
        fallbacks: Sequence[LLMTarget],
        *,
        primary_name: str = "primary",
        primary_model: str = "",
        failure_threshold: int = 3,
        cooldown_s: float = 30.0,
        clock: Optional[Clock] = None,
    ) -> None:
        self._clock: Clock = clock or time.monotonic
        primary_model = primary_model or str(getattr(primary, "model", "") or "")
        self._targets: List[LLMTarget] = [
            LLMTarget(
                name=primary_name,
                model=primary_model,
                client=primary,
                breaker=CircuitBreaker(
                    name=primary_name,
                    model=primary_model,
                    failure_threshold=failure_threshold,
                    cooldown_s=cooldown_s,
                    clock=self._clock,
                ),
            )
        ]
        for target in fallbacks:
            target.breaker._clock = self._clock
            self._targets.append(target)

    @property
    def targets(self) -> List[LLMTarget]:
        return list(self._targets)

    def snapshot(self) -> Dict[str, Any]:
        """Non-sensitive chain status for health / admin surfaces."""
        return {
            "configured": True,
            "targets": [target.breaker.snapshot() for target in self._targets],
        }

    def _pick_last_resort(self) -> LLMTarget:
        def _key(target: LLMTarget) -> tuple[float, int]:
            remaining = target.breaker.cooldown_remaining_s()
            order = self._targets.index(target)
            return (remaining, order)

        return min(self._targets, key=_key)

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
        from proagent_os.harness.cancellation import raise_if_current_canceled

        last_error: Optional[BaseException] = None
        attempted = False
        previous_name = ""

        for index, target in enumerate(self._targets):
            if index > 0:
                raise_if_current_canceled()
            allowed = target.breaker.allow_request()
            if not allowed:
                _record_span_attrs(
                    {
                        "proagent.llm.target": target.name,
                        "proagent.llm.circuit_open": True,
                    }
                )
                target.breaker.record_fallback()
                previous_name = target.name
                continue

            _record_span_attrs(
                {
                    "proagent.llm.target": target.name,
                    "proagent.llm.circuit_open": False,
                }
            )
            if previous_name:
                _record_span_attrs(
                    {
                        "proagent.llm.fallback_from": previous_name,
                        "proagent.llm.fallback_to": target.name,
                    }
                )
            attempted = True
            try:
                response = await target.client.chat(
                    messages,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    tools=tools,
                    tool_choice=tool_choice,
                    response_format=response_format,
                )
            except BaseException as exc:
                if is_non_retryable_llm_error(exc) or isinstance(
                    exc, asyncio.CancelledError
                ):
                    target.breaker.record_non_retryable()
                    raise
                if not is_retryable_llm_error(exc):
                    target.breaker.record_non_retryable()
                    raise
                target.breaker.record_retryable_failure()
                last_error = exc
                target.breaker.record_fallback()
                previous_name = target.name
                logger.warning(
                    "llm target %s failed with retryable error %s; trying next",
                    target.name,
                    type(exc).__name__,
                )
                continue
            target.breaker.record_success()
            return response

        # All circuits were open, so nothing was attempted. Probe the target
        # whose cooldown is closest to expiring (chain order breaks ties).
        if not attempted:
            raise_if_current_canceled()
            probe = self._pick_last_resort()
            if probe.breaker.allow_last_resort_probe():
                _record_span_attrs(
                    {
                        "proagent.llm.target": probe.name,
                        "proagent.llm.circuit_open": True,
                    }
                )
                try:
                    response = await probe.client.chat(
                        messages,
                        temperature=temperature,
                        max_tokens=max_tokens,
                        tools=tools,
                        tool_choice=tool_choice,
                        response_format=response_format,
                    )
                except BaseException as exc:
                    if is_non_retryable_llm_error(exc) or isinstance(
                        exc, asyncio.CancelledError
                    ):
                        probe.breaker.record_non_retryable()
                        raise
                    if is_retryable_llm_error(exc):
                        probe.breaker.record_retryable_failure()
                        last_error = exc
                    else:
                        probe.breaker.record_non_retryable()
                        raise
                else:
                    probe.breaker.record_success()
                    return response

        if last_error is not None:
            raise last_error
        raise AllLLMTargetsUnavailableError(
            "all LLM targets are unavailable",
            last_error=last_error,
        )


def llm_fallback_status() -> Optional[Dict[str, Any]]:
    """Health helper: snapshot only when the live client is a fallback router."""
    try:
        from proagent_os.llm.factory import get_llm

        llm = get_llm()
    except Exception:
        return None
    inner = getattr(llm, "inner", llm)
    snapshot = getattr(inner, "snapshot", None)
    if not callable(snapshot):
        return None
    try:
        payload = snapshot()
    except Exception:
        return None
    if not isinstance(payload, dict):
        return None
    return payload
