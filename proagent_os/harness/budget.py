"""Per-run token and cost budgets for one orchestrator task.

``PROAGENT_RUN_MAX_TOKENS`` and ``PROAGENT_RUN_MAX_COST_USD`` default to
``0`` / ``0.0`` (unlimited), so mock demos and CI keep the historical loop.
A positive cap is checked at safe boundaries: before a new specialist tool
round, and before a new outer replan. Exhaustion never raises; the run
finishes with the best partial answer and a structured trace row.

Token totals reuse :func:`proagent_os.metering.llm_usage_breakdown` so they
match ``usage_events`` ``llm_tokens`` quantities. Cost prefers a provider
``usage.cost_usd`` when present, otherwise the shared estimate in
:func:`proagent_os.metering.estimate_llm_cost_usd`.
"""

from __future__ import annotations

from contextvars import ContextVar, Token
from typing import Any, Dict, Optional

from proagent_os.metering import estimate_llm_cost_usd, llm_usage_breakdown

TOKEN_BUDGET_EXCEEDED = "token_budget_exceeded"
COST_BUDGET_EXCEEDED = "cost_budget_exceeded"

_run_budget: ContextVar[Optional["RunBudget"]] = ContextVar(
    "proagent_run_budget", default=None
)


class RunBudget:
    """Cumulative prompt/completion tokens and estimated USD for one task run."""

    def __init__(
        self,
        *,
        max_tokens: int = 0,
        max_cost_usd: float = 0.0,
        parent: Optional["RunBudget"] = None,
    ) -> None:
        self.max_tokens = max(0, int(max_tokens or 0))
        try:
            cost_cap = float(max_cost_usd or 0.0)
        except (TypeError, ValueError):
            cost_cap = 0.0
        self.max_cost_usd = cost_cap if cost_cap > 0 else 0.0
        self.parent = parent
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.total_tokens = 0
        self.cached_input_tokens = 0
        self.cache_write_tokens = 0
        self.cost_usd = 0.0
        # Child-run usage rolled into this budget for run caps. Tenant
        # metering subtracts these so each task ledger row stays own-LLM only.
        self.delegated_prompt_tokens = 0
        self.delegated_completion_tokens = 0
        self.delegated_total_tokens = 0
        self.delegated_cached_input_tokens = 0
        self.delegated_cache_write_tokens = 0
        self.delegated_cost_usd = 0.0

    def _apply_local(
        self,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        cost_usd: float = 0.0,
        *,
        cached_input_tokens: int = 0,
        cache_write_tokens: int = 0,
        total_tokens: Optional[int] = None,
    ) -> tuple[int, int, int, float, int, int]:
        prompt = max(0, int(prompt_tokens or 0))
        completion = max(0, int(completion_tokens or 0))
        cached = max(0, int(cached_input_tokens or 0))
        write = max(0, int(cache_write_tokens or 0))
        try:
            cost = max(0.0, float(cost_usd or 0.0))
        except (TypeError, ValueError):
            cost = 0.0
        total = prompt + completion
        if total_tokens is not None:
            requested = max(0, int(total_tokens or 0))
            if requested > total:
                completion += requested - total
                total = requested
            elif prompt + completion == 0:
                completion = requested
                total = requested
        self.prompt_tokens += prompt
        self.completion_tokens += completion
        self.total_tokens += total
        self.cached_input_tokens += cached
        self.cache_write_tokens += write
        self.cost_usd += cost
        return prompt, completion, total, cost, cached, write

    def record(
        self,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        cost_usd: float = 0.0,
        *,
        cached_input_tokens: int = 0,
        cache_write_tokens: int = 0,
    ) -> None:
        prompt, completion, total, cost, cached, write = self._apply_local(
            prompt_tokens,
            completion_tokens,
            cost_usd,
            cached_input_tokens=cached_input_tokens,
            cache_write_tokens=cache_write_tokens,
        )
        if self.parent is not None:
            self.parent.record_delegated_usage(
                prompt_tokens=prompt,
                completion_tokens=completion,
                total_tokens=total,
                cost_usd=cost,
                cached_input_tokens=cached,
                cache_write_tokens=write,
            )

    def remaining_tokens(self) -> Optional[int]:
        """Tokens left under this cap and any ancestor cap. ``None`` means unlimited."""
        own: Optional[int]
        if self.max_tokens <= 0:
            own = None
        else:
            own = max(0, int(self.max_tokens) - int(self.total_tokens or 0))
        if self.parent is None:
            return own
        parent_remaining = self.parent.remaining_tokens()
        if own is None:
            return parent_remaining
        if parent_remaining is None:
            return own
        return min(own, parent_remaining)

    def remaining_cost_usd(self) -> Optional[float]:
        """USD left under this cap and any ancestor cap. ``None`` means unlimited."""
        own: Optional[float]
        if self.max_cost_usd <= 0:
            own = None
        else:
            own = max(0.0, float(self.max_cost_usd) - float(self.cost_usd or 0.0))
        if self.parent is None:
            return own
        parent_remaining = self.parent.remaining_cost_usd()
        if own is None:
            return parent_remaining
        if parent_remaining is None:
            return own
        return min(own, parent_remaining)

    def record_delegated_usage(
        self,
        *,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        total_tokens: int = 0,
        cost_usd: float = 0.0,
        cached_input_tokens: int = 0,
        cache_write_tokens: int = 0,
    ) -> None:
        """Roll a child run into this budget and mark it as delegated."""
        prompt, completion, total, cost, cached, write = self._apply_local(
            prompt_tokens,
            completion_tokens,
            cost_usd,
            cached_input_tokens=cached_input_tokens,
            cache_write_tokens=cache_write_tokens,
            total_tokens=total_tokens,
        )
        self.delegated_prompt_tokens += prompt
        self.delegated_completion_tokens += completion
        self.delegated_total_tokens += total
        self.delegated_cached_input_tokens += cached
        self.delegated_cache_write_tokens += write
        self.delegated_cost_usd += cost
        if self.parent is not None:
            self.parent.record_delegated_usage(
                prompt_tokens=prompt,
                completion_tokens=completion,
                total_tokens=total,
                cost_usd=cost,
                cached_input_tokens=cached,
                cache_write_tokens=write,
            )

    def own_usage(self) -> Dict[str, Any]:
        """Usage from this run's own LLM calls, excluding rolled-up children."""
        prompt = max(0, int(self.prompt_tokens or 0) - int(self.delegated_prompt_tokens or 0))
        completion = max(
            0, int(self.completion_tokens or 0) - int(self.delegated_completion_tokens or 0)
        )
        total = max(0, int(self.total_tokens or 0) - int(self.delegated_total_tokens or 0))
        cached = max(
            0,
            int(self.cached_input_tokens or 0) - int(self.delegated_cached_input_tokens or 0),
        )
        write = max(
            0,
            int(self.cache_write_tokens or 0) - int(self.delegated_cache_write_tokens or 0),
        )
        cost = max(0.0, float(self.cost_usd or 0.0) - float(self.delegated_cost_usd or 0.0))
        return {
            "prompt_tokens": prompt,
            "completion_tokens": completion,
            "total_tokens": total,
            "cached_input_tokens": cached,
            "cache_write_tokens": write,
            "cost_usd": cost,
        }

    def record_response(self, response: Any, messages: Any = None) -> None:
        """Add one LLM response using the shared metering helpers."""
        breakdown = llm_usage_breakdown(response, messages=messages)
        usage = getattr(response, "usage", None) or {}
        if not isinstance(usage, dict):
            usage = {}
        cost = estimate_llm_cost_usd(
            breakdown["prompt_tokens"],
            breakdown["completion_tokens"],
            usage=usage,
            cached_input_tokens=int(breakdown.get("cached_input_tokens") or 0),
            cache_write_tokens=int(breakdown.get("cache_write_tokens") or 0),
        )
        # Prefer the metered total when the provider sent total_tokens that
        # does not equal prompt+completion (some gateways round).
        prompt = breakdown["prompt_tokens"]
        completion = breakdown["completion_tokens"]
        metered = breakdown["total_tokens"]
        if prompt + completion != metered and metered >= 0:
            if prompt + completion == 0:
                completion = metered
            elif metered > prompt + completion:
                completion += metered - (prompt + completion)
        self.record(
            prompt,
            completion,
            cost,
            cached_input_tokens=int(breakdown.get("cached_input_tokens") or 0),
            cache_write_tokens=int(breakdown.get("cache_write_tokens") or 0),
        )

    def exceeded(self) -> Optional[str]:
        """``token_budget_exceeded``, ``cost_budget_exceeded``, or ``None``.

        A child budget also reports an ancestor cap once combined spend
        reaches that ancestor's limit.
        """
        if self.max_tokens > 0 and self.total_tokens >= self.max_tokens:
            return TOKEN_BUDGET_EXCEEDED
        if self.max_cost_usd > 0 and self.cost_usd >= self.max_cost_usd:
            return COST_BUDGET_EXCEEDED
        if self.parent is not None:
            parent_remaining_tokens = self.parent.remaining_tokens()
            if parent_remaining_tokens is not None and parent_remaining_tokens <= 0:
                return TOKEN_BUDGET_EXCEEDED
            parent_remaining_cost = self.parent.remaining_cost_usd()
            if parent_remaining_cost is not None and parent_remaining_cost <= 0:
                return COST_BUDGET_EXCEEDED
            return self.parent.exceeded()
        return None

    def snapshot(self) -> Dict[str, Any]:
        reason = self.exceeded()
        from proagent_os.metering import cache_hit_rate

        return {
            "max_tokens": self.max_tokens,
            "max_cost_usd": self.max_cost_usd,
            "used_tokens": self.total_tokens,
            "used_cost_usd": round(self.cost_usd, 8),
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "cached_input_tokens": self.cached_input_tokens,
            "cache_write_tokens": self.cache_write_tokens,
            "cache_hit_rate": cache_hit_rate(
                self.cached_input_tokens, self.prompt_tokens
            ),
            "exceeded": reason is not None,
            "reason": reason,
        }


def current_run_budget() -> Optional[RunBudget]:
    return _run_budget.get()


def bind_run_budget(budget: RunBudget) -> Token[Optional[RunBudget]]:
    return _run_budget.set(budget)


def unbind_run_budget(token: Token[Optional[RunBudget]]) -> None:
    _run_budget.reset(token)


def record_run_usage(response: Any, messages: Any = None) -> None:
    budget = current_run_budget()
    if budget is None:
        return
    budget.record_response(response, messages=messages)


def budget_from_settings(settings: Any) -> RunBudget:
    max_tokens = int(getattr(settings, "run_max_tokens", 0) or 0)
    max_cost = float(getattr(settings, "run_max_cost_usd", 0.0) or 0.0)
    return RunBudget(max_tokens=max_tokens, max_cost_usd=max_cost)
