"""Opt-in per-tool, per-tenant rate limits for ``ToolRegistry.invoke``.

Default is off: ``PROAGENT_TOOL_RATE_LIMITS`` is empty and ``Tool.rate_limit``
is ``None``, so mock demos and CI stay unlimited. When a rule applies, this
module keeps an in-memory sliding window keyed by ``(tenant_id, tool_name)``
so one noisy tenant cannot starve another. It does not share counters across
processes and it is not the HTTP ``/api/v1`` request limiter.

Resolution order (first match wins):

1. Exact operator override for that registered name in
   ``PROAGENT_TOOL_RATE_LIMITS``.
2. Longest matching prefix glob operator override (``mcp_*``).
3. ``*`` operator override.
4. ``Tool.rate_limit`` when it is a usable ``RateLimitRule``.

``0`` or ``off`` at an operator level explicitly disables a tool's built-in
default. Invalid entries are logged and skipped, so startup does not fail.

The limiter accepts an injectable monotonic ``clock`` so tests can advance
the window without ``time.sleep``. Stale timestamps are pruned, and the
number of tracked keys is capped so a long-running multi-tenant process
cannot grow memory without bound.
"""

from __future__ import annotations

import json
import logging
import math
import re
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Any, Callable, Deque, Dict, List, Mapping, Optional, Tuple, Union

logger = logging.getLogger("proagent.tools")

DEFAULT_MAX_TRACKED_KEYS = 4096
_MAX_OVERRIDE_ENTRIES = 64
_EXACT = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,63}$")
_PREFIX = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,62}$")
_COMPACT = re.compile(
    r"^(?P<calls>[0-9]+)\s*/\s*(?P<window>[0-9]*\.?[0-9]+)$"
)

Clock = Callable[[], float]


@dataclass(frozen=True)
class RateLimitRule:
    """Sliding-window cap: at most ``max_calls`` admitted invokes per ``window_s``."""

    max_calls: int
    window_s: float


# Explicit operator disable. Distinct from "no override at this level".
_OFF = object()
ParsedLimit = Union[RateLimitRule, None]


@dataclass(frozen=True)
class ToolRateLimitPolicy:
    """Parsed ``PROAGENT_TOOL_RATE_LIMITS``. Empty means no operator overrides."""

    exact: Mapping[str, ParsedLimit]
    prefixes: Tuple[Tuple[str, ParsedLimit], ...]
    match_all: ParsedLimit
    match_all_set: bool = False

    @property
    def is_empty(self) -> bool:
        return not self.exact and not self.prefixes and not self.match_all_set


@dataclass(frozen=True)
class RateLimitDecision:
    allowed: bool
    retry_after_s: float
    rule: RateLimitRule


def rate_limit_observation(
    tool_name: str,
    rule: RateLimitRule,
    retry_after_s: float,
) -> Dict[str, Any]:
    """Structured observation the specialist can read after a limited invoke."""
    return {
        "tool": tool_name,
        "error": "tool_rate_limited",
        "limit": rule.max_calls,
        "window_s": rule.window_s,
        "retry_after_s": round(float(retry_after_s), 3),
    }


def rate_limit_error_message(
    tool_name: str,
    rule: RateLimitRule,
    retry_after_s: float,
) -> str:
    return (
        f"tool {tool_name!r} rate limited ({rule.max_calls}/{rule.window_s}s); "
        f"retry after {retry_after_s:.1f}s"
    )


def parse_tool_rate_limits(raw: object) -> ToolRateLimitPolicy:
    """Parse ``PROAGENT_TOOL_RATE_LIMITS``. Invalid entries are skipped, not raised.

    Accepts a JSON object or a comma-separated ``pattern=max_calls/window_s``
    list. ``0`` or ``off`` disables that pattern. Empty / whitespace is no
    operator policy.
    """
    if raw is None:
        return ToolRateLimitPolicy(exact={}, prefixes=(), match_all=None)
    if not isinstance(raw, str):
        logger.warning("PROAGENT_TOOL_RATE_LIMITS is not a string; ignoring")
        return ToolRateLimitPolicy(exact={}, prefixes=(), match_all=None)
    text = raw.strip()
    if not text:
        return ToolRateLimitPolicy(exact={}, prefixes=(), match_all=None)
    if text.startswith("{"):
        items = _parse_json_object(text)
    else:
        items = _parse_compact_list(text)
    return _policy_from_items(items)


def resolve_tool_rate_limit(
    tool_name: str,
    *,
    tool_rate_limit: object = None,
    policy: Optional[ToolRateLimitPolicy] = None,
) -> Optional[RateLimitRule]:
    """Return the effective rule, or ``None`` when this invoke is unlimited.

    Order: exact operator override > longest matching glob > ``*`` >
    ``Tool.rate_limit``.
    """
    parsed = policy or ToolRateLimitPolicy(exact={}, prefixes=(), match_all=None)
    if isinstance(tool_name, str) and tool_name:
        if tool_name in parsed.exact:
            return parsed.exact[tool_name]
        for prefix, rule in parsed.prefixes:
            if tool_name.startswith(prefix):
                return rule
        if parsed.match_all_set:
            return parsed.match_all
    return _coerce_tool_default(tool_name, tool_rate_limit)


def _coerce_tool_default(tool_name: str, value: object) -> Optional[RateLimitRule]:
    if value is None:
        return None
    if isinstance(value, RateLimitRule):
        try:
            return _bound_rule(value.max_calls, value.window_s)
        except ValueError:
            logger.warning(
                "tool %r rate_limit %r is not a usable rule; treating as unlimited",
                tool_name,
                value,
            )
            return None
    logger.warning(
        "tool %r rate_limit %r is not a RateLimitRule; treating as unlimited",
        tool_name,
        value,
    )
    return None


def _parse_json_object(text: str) -> List[Tuple[str, object]]:
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        logger.warning("PROAGENT_TOOL_RATE_LIMITS is not valid JSON (%s)", exc.msg)
        return []
    if not isinstance(data, dict):
        logger.warning("PROAGENT_TOOL_RATE_LIMITS JSON must be an object")
        return []
    items = list(data.items())
    if len(items) > _MAX_OVERRIDE_ENTRIES:
        logger.warning(
            "PROAGENT_TOOL_RATE_LIMITS lists %s entries; using the first %s",
            len(items),
            _MAX_OVERRIDE_ENTRIES,
        )
        items = items[:_MAX_OVERRIDE_ENTRIES]
    return [(str(key) if not isinstance(key, str) else key, value) for key, value in items]


def _parse_compact_list(text: str) -> List[Tuple[str, object]]:
    tokens = [part.strip() for part in text.split(",")]
    if len(tokens) > _MAX_OVERRIDE_ENTRIES:
        logger.warning(
            "PROAGENT_TOOL_RATE_LIMITS lists %s tokens; using the first %s",
            len(tokens),
            _MAX_OVERRIDE_ENTRIES,
        )
        tokens = tokens[:_MAX_OVERRIDE_ENTRIES]
    items: List[Tuple[str, object]] = []
    for token in tokens:
        if not token:
            continue
        if "=" not in token:
            logger.warning(
                "PROAGENT_TOOL_RATE_LIMITS token %r is not pattern=max_calls/window_s; skipping",
                token,
            )
            continue
        name, _, raw_value = token.partition("=")
        items.append((name.strip(), raw_value.strip()))
    return items


def _policy_from_items(items: List[Tuple[str, object]]) -> ToolRateLimitPolicy:
    exact: Dict[str, ParsedLimit] = {}
    prefixes: Dict[str, ParsedLimit] = {}
    match_all: ParsedLimit = None
    match_all_set = False
    for raw_name, raw_value in items:
        pattern = _usable_pattern(raw_name)
        if pattern is None:
            continue
        parsed = _parse_limit_value(raw_value, pattern=pattern)
        if parsed is _SKIP:
            continue
        limit: ParsedLimit = None if parsed is _OFF else parsed  # type: ignore[assignment]
        if pattern == "*":
            match_all = limit
            match_all_set = True
            continue
        if pattern.endswith("*"):
            prefixes[pattern[:-1]] = limit
            continue
        exact[pattern] = limit
    ordered_prefixes = tuple(
        sorted(prefixes.items(), key=lambda item: len(item[0]), reverse=True)
    )
    return ToolRateLimitPolicy(
        exact=exact,
        prefixes=ordered_prefixes,
        match_all=match_all,
        match_all_set=match_all_set,
    )


_SKIP = object()


def _usable_pattern(name: object) -> Optional[str]:
    if not isinstance(name, str):
        logger.warning(
            "PROAGENT_TOOL_RATE_LIMITS name %r is not a usable tool pattern; skipping",
            name,
        )
        return None
    token = name.strip()
    if token == "*":
        return "*"
    if token.endswith("*"):
        prefix = token[:-1]
        if _PREFIX.fullmatch(prefix) is None:
            logger.warning(
                "PROAGENT_TOOL_RATE_LIMITS token %r is not a usable prefix; skipping",
                token,
            )
            return None
        return token
    if _EXACT.fullmatch(token) is None:
        logger.warning(
            "PROAGENT_TOOL_RATE_LIMITS name %r is not a usable tool name; skipping",
            name,
        )
        return None
    return token


def _parse_limit_value(value: object, *, pattern: str) -> object:
    if _is_disable(value):
        return _OFF
    if isinstance(value, RateLimitRule):
        try:
            return _bound_rule(value.max_calls, value.window_s)
        except ValueError:
            logger.warning(
                "PROAGENT_TOOL_RATE_LIMITS value for %r is not a usable rule; skipping",
                pattern,
            )
            return _SKIP
    if isinstance(value, dict):
        if _is_disable(value.get("max_calls")) and "window_s" not in value:
            return _OFF
        try:
            return _bound_rule(value.get("max_calls"), value.get("window_s"))
        except ValueError:
            logger.warning(
                "PROAGENT_TOOL_RATE_LIMITS value for %r is not a usable rule; skipping",
                pattern,
            )
            return _SKIP
    if isinstance(value, str):
        text = value.strip()
        if _is_disable(text):
            return _OFF
        matched = _COMPACT.fullmatch(text)
        if matched is None:
            logger.warning(
                "PROAGENT_TOOL_RATE_LIMITS value for %r is not a usable rule; skipping",
                pattern,
            )
            return _SKIP
        try:
            return _bound_rule(matched.group("calls"), matched.group("window"))
        except ValueError:
            logger.warning(
                "PROAGENT_TOOL_RATE_LIMITS value for %r is not a usable rule; skipping",
                pattern,
            )
            return _SKIP
    logger.warning(
        "PROAGENT_TOOL_RATE_LIMITS value for %r is not a usable rule; skipping",
        pattern,
    )
    return _SKIP


def _is_disable(value: object) -> bool:
    if value is False:
        return False
    if isinstance(value, bool):
        return False
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value) == 0.0
    if isinstance(value, str):
        text = value.strip().lower()
        return text in {"0", "off", "none", "disabled"}
    return False


def _bound_rule(max_calls: object, window_s: object) -> RateLimitRule:
    calls = _as_positive_int(max_calls)
    window = _as_positive_float(window_s)
    return RateLimitRule(max_calls=calls, window_s=window)


def _as_positive_int(value: object) -> int:
    if isinstance(value, bool) or value is None:
        raise ValueError("max_calls must be a positive integer")
    if isinstance(value, str):
        text = value.strip()
        if not text or not re.fullmatch(r"[0-9]+", text):
            raise ValueError("max_calls must be a positive integer")
        number = int(text)
    elif isinstance(value, int):
        number = value
    elif isinstance(value, float) and value.is_integer():
        number = int(value)
    else:
        raise ValueError("max_calls must be a positive integer")
    if number <= 0:
        raise ValueError("max_calls must be a positive integer")
    return number


def _as_positive_float(value: object) -> float:
    if isinstance(value, bool) or value is None:
        raise ValueError("window_s must be a positive finite number")
    if isinstance(value, str):
        text = value.strip()
        if not text:
            raise ValueError("window_s must be a positive finite number")
        try:
            number = float(text)
        except ValueError as exc:
            raise ValueError("window_s must be a positive finite number") from exc
    elif isinstance(value, (int, float)):
        number = float(value)
    else:
        raise ValueError("window_s must be a positive finite number")
    if not math.isfinite(number) or number <= 0:
        raise ValueError("window_s must be a positive finite number")
    return number


class SlidingWindowRateLimiter:
    """Thread-safe sliding window keyed by ``(tenant_id, tool_name)``.

    ``clock`` defaults to ``time.monotonic``. Tests inject a fake clock.
    Denied checks do not record a timestamp. Schema failures never call this.
    """

    def __init__(
        self,
        *,
        clock: Optional[Clock] = None,
        max_tracked_keys: int = DEFAULT_MAX_TRACKED_KEYS,
    ) -> None:
        self._clock: Clock = clock or time.monotonic
        self.max_tracked_keys = max(1, int(max_tracked_keys))
        self._lock = threading.Lock()
        self._buckets: Dict[Tuple[str, str], Deque[float]] = {}
        self._windows: Dict[Tuple[str, str], float] = {}
        self._last_seen: Dict[Tuple[str, str], float] = {}

    def reset(self) -> None:
        with self._lock:
            self._buckets.clear()
            self._windows.clear()
            self._last_seen.clear()

    def tracked_keys(self) -> int:
        with self._lock:
            return len(self._buckets)

    def check(
        self,
        tenant_id: str,
        tool_name: str,
        rule: RateLimitRule,
    ) -> RateLimitDecision:
        now = float(self._clock())
        tenant = tenant_id if isinstance(tenant_id, str) and tenant_id else "_"
        tool = tool_name if isinstance(tool_name, str) and tool_name else "_"
        key = (tenant, tool)
        window = float(rule.window_s)
        limit = int(rule.max_calls)
        with self._lock:
            self._prune_locked(now)
            stamps = self._buckets.get(key)
            if stamps is None:
                self._ensure_capacity_locked()
                stamps = deque()
                self._buckets[key] = stamps
            cutoff = now - window
            while stamps and stamps[0] <= cutoff:
                stamps.popleft()
            self._windows[key] = window
            self._last_seen[key] = now
            if len(stamps) >= limit:
                retry_after = (stamps[0] + window) - now
                if retry_after < 0:
                    retry_after = 0.0
                return RateLimitDecision(
                    allowed=False,
                    retry_after_s=retry_after,
                    rule=rule,
                )
            stamps.append(now)
            return RateLimitDecision(allowed=True, retry_after_s=0.0, rule=rule)

    def prune(self) -> None:
        """Drop expired timestamps and empty keys. Safe to call from tests."""
        with self._lock:
            self._prune_locked(float(self._clock()))

    def _prune_locked(self, now: float) -> None:
        stale: List[Tuple[str, str]] = []
        for key, stamps in self._buckets.items():
            window = self._windows.get(key, 0.0)
            cutoff = now - window if window > 0 else now
            while stamps and stamps[0] <= cutoff:
                stamps.popleft()
            if not stamps:
                stale.append(key)
        for key in stale:
            self._drop_key_locked(key)
        self._evict_overflow_locked()

    def _ensure_capacity_locked(self) -> None:
        if len(self._buckets) < self.max_tracked_keys:
            return
        self._evict_overflow_locked(need_slot=True)

    def _evict_overflow_locked(self, *, need_slot: bool = False) -> None:
        limit = self.max_tracked_keys - (1 if need_slot else 0)
        if limit < 0:
            limit = 0
        while len(self._buckets) > limit:
            oldest_key = min(self._last_seen, key=self._last_seen.get)  # type: ignore[arg-type]
            self._drop_key_locked(oldest_key)

    def _drop_key_locked(self, key: Tuple[str, str]) -> None:
        self._buckets.pop(key, None)
        self._windows.pop(key, None)
        self._last_seen.pop(key, None)
