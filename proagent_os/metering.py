"""SQLite usage-event stub.

Rows are local totals for a tenant. Nothing here contacts a payment provider,
creates an invoice, or charges a card. ``GET /api/v1/usage`` labels the
response ``billing: stub``.
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar, Token
from typing import Any, Dict, Iterator, List, Optional

from proagent_os.db import get_db, new_id, utcnow

# Stable kinds. Append a new name here and in the docs together; do not
# rename one that has already been written to usage_events.
# eval_run: one row when a golden-eval call finishes. quantity is the number
# of cases in that call (run_golden_task passes 1). See docs/EVAL.md.
USAGE_KINDS = ("llm_tokens", "kb_search", "recommendation_execute", "eval_run")

BILLING_STUB = "stub"
BILLING_DETAIL = (
    "Usage metering stub. Totals are stored in SQLite. "
    "This is not a payment integration and does not create charges."
)

_tenant_id: ContextVar[Optional[str]] = ContextVar("proagent_metering_tenant", default=None)


def current_tenant_id() -> Optional[str]:
    return _tenant_id.get()


def bind_tenant(tenant_id: str) -> Token[Optional[str]]:
    return _tenant_id.set(tenant_id)


def unbind_tenant(token: Token[Optional[str]]) -> None:
    _tenant_id.reset(token)


@contextmanager
def use_tenant(tenant_id: str) -> Iterator[None]:
    token = bind_tenant(tenant_id)
    try:
        yield
    finally:
        unbind_tenant(token)


def _safe_nonneg_int(value: Any) -> int:
    """Parse a token count. Missing / malformed / negative values become 0."""
    if value is None or value == "":
        return 0
    if isinstance(value, bool):
        return 0
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        try:
            parsed = int(float(value))
        except (TypeError, ValueError):
            return 0
    return parsed if parsed > 0 else 0


def parse_cache_token_counts(usage: Any) -> tuple[int, int]:
    """Return ``(cached_input_tokens, cache_write_tokens)`` from a usage block.

    Accepts OpenAI ``prompt_tokens_details.cached_tokens`` and Anthropic
    ``cache_read_input_tokens`` / ``cache_creation_input_tokens``. Missing or
    malformed fields become 0.
    """
    if not isinstance(usage, dict):
        return 0, 0
    cached = 0
    details = usage.get("prompt_tokens_details")
    if isinstance(details, dict):
        cached = _safe_nonneg_int(details.get("cached_tokens"))
    if cached == 0:
        cached = _safe_nonneg_int(usage.get("cached_input_tokens"))
    if cached == 0:
        cached = _safe_nonneg_int(usage.get("cached_tokens"))
    if cached == 0:
        cached = _safe_nonneg_int(usage.get("cache_read_input_tokens"))
    write = _safe_nonneg_int(usage.get("cache_write_tokens"))
    if write == 0:
        write = _safe_nonneg_int(usage.get("cache_creation_input_tokens"))
    return cached, write


def cache_hit_rate(cached_input_tokens: int, input_tokens: int) -> float:
    """``cached / input``, or ``0.0`` when ``input_tokens`` is 0."""
    cached = max(0, int(cached_input_tokens or 0))
    total = max(0, int(input_tokens or 0))
    if total <= 0:
        return 0.0
    return float(cached) / float(total)


def normalize_provider_usage(usage: Any) -> Dict[str, int]:
    """Normalize OpenAI- and Anthropic-shaped usage into prompt/completion counts.

    OpenAI ``prompt_tokens`` already includes cached reads. Anthropic
    ``input_tokens`` excludes cache reads and cache writes, so when those
    cache fields are present and ``prompt_tokens`` is absent the total input
    is ``input_tokens + cache_read + cache_creation``.
    """
    block = usage if isinstance(usage, dict) else {}
    cached, write = parse_cache_token_counts(block)
    prompt = _safe_nonneg_int(block.get("prompt_tokens"))
    completion = _safe_nonneg_int(block.get("completion_tokens"))
    anthropic_input = _safe_nonneg_int(block.get("input_tokens"))
    anthropic_output = _safe_nonneg_int(block.get("output_tokens"))
    has_anthropic_cache = (
        "cache_read_input_tokens" in block or "cache_creation_input_tokens" in block
    )
    if prompt == 0 and anthropic_input:
        if has_anthropic_cache:
            prompt = anthropic_input + cached + write
        else:
            prompt = anthropic_input
    elif prompt == 0 and has_anthropic_cache:
        prompt = cached + write
    if completion == 0 and anthropic_output:
        completion = anthropic_output
    if prompt > 0 and cached > prompt:
        cached = prompt
    total = _safe_nonneg_int(block.get("total_tokens"))
    if total == 0 and (prompt or completion):
        total = prompt + completion
    return {
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "total_tokens": total,
        "cached_input_tokens": cached,
        "cache_write_tokens": write,
    }


def llm_token_quantity(response: Any) -> int:
    """Tokens to store for one chat response.

    Prefers ``usage.total_tokens``, then ``prompt_tokens`` + ``completion_tokens``.
    The mock provider sends no usage block; the quantity is then
    ``len(content) // 4`` (at least 1 when there is text or a tool call) so an
    offline run still writes a row. That estimate is not a provider bill.
    """
    usage = getattr(response, "usage", None) or {}
    if isinstance(usage, dict) and usage.get("total_tokens") is not None:
        try:
            return max(0, int(usage["total_tokens"]))
        except (TypeError, ValueError):
            pass
    normalized = normalize_provider_usage(usage)
    prompt = int(normalized["prompt_tokens"])
    completion = int(normalized["completion_tokens"])
    if prompt or completion:
        return max(0, prompt + completion)
    text = getattr(response, "content", None) or ""
    tool_calls = getattr(response, "tool_calls", None) or []
    if not text and tool_calls:
        text = " ".join(getattr(call, "name", "") or "" for call in tool_calls)
    estimated = len(text) // 4
    if estimated > 0:
        return estimated
    if text or tool_calls:
        return 1
    return 0


# USD per 1M tokens. Matches the default ``gpt-4o-mini`` list prices so a
# cost cap is comparable when the provider usage block has no ``cost_usd``.
# Mock runs use the same token estimate as ``llm_token_quantity``.
_DEFAULT_INPUT_USD_PER_MILLION = 0.15
_DEFAULT_OUTPUT_USD_PER_MILLION = 0.60


def llm_usage_breakdown(response: Any, messages: Any = None) -> Dict[str, Any]:
    """Prompt / completion / total tokens for one chat response.

    ``total_tokens`` matches :func:`llm_token_quantity` so a run budget and
    ``usage_events`` ``llm_tokens`` rows stay aligned. When the provider omits
    a usage block, prompt tokens are estimated from message text
    (``len // 4``) and completion tokens take the remainder of the metered
    total. Cache counts default to 0 and ``cache_hit_rate`` is ``0.0`` when
    input tokens are 0.
    """
    usage = getattr(response, "usage", None) or {}
    if not isinstance(usage, dict):
        usage = {}
    normalized = normalize_provider_usage(usage)
    prompt = int(normalized["prompt_tokens"])
    completion = int(normalized["completion_tokens"])
    cached = int(normalized["cached_input_tokens"])
    write = int(normalized["cache_write_tokens"])
    # Response-level fields win when the provider object already parsed them.
    cached = max(cached, _safe_nonneg_int(getattr(response, "cached_input_tokens", 0)))
    write = max(write, _safe_nonneg_int(getattr(response, "cache_write_tokens", 0)))
    total = llm_token_quantity(response)
    if prompt or completion:
        if usage.get("total_tokens") is None:
            total = max(0, prompt + completion)
        if prompt > 0 and cached > prompt:
            cached = prompt
        return {
            "prompt_tokens": max(0, prompt),
            "completion_tokens": max(0, completion),
            "total_tokens": max(0, total),
            "cached_input_tokens": max(0, cached),
            "cache_write_tokens": max(0, write),
            "cache_hit_rate": cache_hit_rate(cached, prompt),
        }
    prompt_est = 0
    if messages:
        text = ""
        for message in messages:
            text += str(getattr(message, "content", None) or "")
        prompt_est = max(0, len(text) // 4)
        if prompt_est > total:
            prompt_est = total
    completion_est = max(0, total - prompt_est)
    return {
        "prompt_tokens": prompt_est,
        "completion_tokens": completion_est,
        "total_tokens": max(0, total),
        "cached_input_tokens": 0,
        "cache_write_tokens": 0,
        "cache_hit_rate": 0.0,
    }


def _cache_pricing_multipliers() -> tuple[float, float]:
    try:
        from proagent_os.config import get_settings

        settings = get_settings()
        read_mult = float(getattr(settings, "llm_cache_read_multiplier", 0.5))
        write_mult = float(getattr(settings, "llm_cache_write_multiplier", 1.0))
    except Exception:
        read_mult = 0.5
        write_mult = 1.0
    if read_mult != read_mult or read_mult < 0:
        read_mult = 0.5
    if write_mult != write_mult or write_mult < 0:
        write_mult = 1.0
    return read_mult, write_mult


def estimate_llm_cost_usd(
    prompt_tokens: int,
    completion_tokens: int,
    *,
    usage: Optional[Dict[str, Any]] = None,
    cached_input_tokens: int = 0,
    cache_write_tokens: int = 0,
) -> float:
    """Estimated USD for one chat call.

    Prefers ``usage.cost_usd`` / ``usage.cost`` / ``usage.total_cost`` when the
    provider sends a number. Otherwise uses the default per-million rates
    above. Uncached input is ``max(0, input_tokens - cached_input_tokens)``.
    Cached reads use ``PROAGENT_LLM_CACHE_READ_MULTIPLIER`` (default 0.5).
    Cache writes use ``PROAGENT_LLM_CACHE_WRITE_MULTIPLIER`` (default 1.0) and
    are removed from the full-rate bucket when they are included in
    ``input_tokens``, so a zero-cache call stays identical to the historical
    estimate. The result is a stub estimate, not an invoice.
    """
    block = usage or {}
    if not isinstance(block, dict):
        block = {}
    for key in ("cost_usd", "cost", "total_cost"):
        raw = block.get(key)
        if raw is None or raw == "":
            continue
        try:
            return max(0.0, float(raw))
        except (TypeError, ValueError):
            continue
    prompt = max(0, int(prompt_tokens or 0))
    completion = max(0, int(completion_tokens or 0))
    parsed_cached, parsed_write = parse_cache_token_counts(block)
    cached = max(_safe_nonneg_int(cached_input_tokens), parsed_cached)
    write = max(_safe_nonneg_int(cache_write_tokens), parsed_write)
    if prompt > 0 and cached > prompt:
        cached = prompt
    uncached = max(0, prompt - cached)
    # Cache writes included in input_tokens are billed at the write multiplier
    # instead of the full input rate. When write is 0 this is a no-op.
    full_rate_input = max(0, uncached - write)
    read_mult, write_mult = _cache_pricing_multipliers()
    cost = (
        full_rate_input * _DEFAULT_INPUT_USD_PER_MILLION
        + cached * _DEFAULT_INPUT_USD_PER_MILLION * read_mult
        + write * _DEFAULT_INPUT_USD_PER_MILLION * write_mult
        + completion * _DEFAULT_OUTPUT_USD_PER_MILLION
    ) / 1_000_000.0
    return max(0.0, cost)


def record_usage(tenant_id: str, kind: str, quantity: int = 1) -> Dict[str, Any]:
    """Insert one usage event. ``quantity`` is a non-negative integer."""
    if kind not in USAGE_KINDS:
        allowed = ", ".join(USAGE_KINDS)
        raise ValueError(f"usage kind must be one of: {allowed}")
    if not tenant_id:
        raise ValueError("tenant_id is required")
    amount = int(quantity)
    if amount < 0:
        raise ValueError("quantity must be >= 0")
    row = {
        "id": new_id("use"),
        "tenant_id": tenant_id,
        "kind": kind,
        "quantity": amount,
        "created_at": utcnow(),
    }
    get_db().insert("usage_events", row)
    return row


def usage_report(tenant_id: Optional[str]) -> Dict[str, Any]:
    """Aggregate counts. ``tenant_id`` None returns every tenant."""
    db = get_db()
    if tenant_id is None:
        rows = db.fetchall(
            """
            SELECT tenant_id, kind, COUNT(*) AS events, SUM(quantity) AS quantity
            FROM usage_events
            GROUP BY tenant_id, kind
            ORDER BY tenant_id, kind
            """
        )
    else:
        rows = db.fetchall(
            """
            SELECT kind, COUNT(*) AS events, SUM(quantity) AS quantity
            FROM usage_events
            WHERE tenant_id=?
            GROUP BY kind
            ORDER BY kind
            """,
            (tenant_id,),
        )
    totals: List[Dict[str, Any]] = []
    for row in rows:
        item: Dict[str, Any] = {
            "kind": row["kind"],
            "events": int(row["events"]),
            "quantity": int(row["quantity"]),
        }
        if tenant_id is None:
            item["tenant_id"] = row["tenant_id"]
        totals.append(item)
    return {
        "billing": BILLING_STUB,
        "payment": None,
        "detail": BILLING_DETAIL,
        "tenant_id": tenant_id,
        "totals": totals,
    }
