"""Per-tool execution timeouts for ``ToolRegistry.invoke``.

A stalled ``tool.run`` must not hang a specialist round or a HITL resume.
This module only resolves the bound. ``base.py`` applies ``asyncio.wait_for``
and turns a timeout into a structured observation. It does not rate-limit
tools and it does not add Pydantic strict mode.

Resolution order (first match wins):

1. Operator override for that registered name in ``PROAGENT_TOOL_TIMEOUTS``.
2. ``Tool.timeout_s`` when it is not ``None``.
3. Registry default from ``PROAGENT_TOOL_TIMEOUT_S`` (default ``30.0``).

Exact numeric rule at the winning level:

* A finite value ``<= 0`` disables the timeout for that invocation.
* A finite value ``> 0`` is used as seconds, clamped to ``MAX_TOOL_TIMEOUT_S``
  (``300.0``) when it is larger.
* An invalid operator entry is logged and skipped, so the next level applies.
* An invalid ``Tool.timeout_s`` is logged and skipped, so the registry default
  applies.
* An invalid registry default falls back to ``30.0``.

``PROAGENT_TOOL_TIMEOUTS`` accepts a JSON object ``{"http_fetch": 10}`` or a
comma-separated ``name=seconds`` list (``http_fetch=10,kb_search=5``). Empty
means no overrides. Invalid entries never stop startup.
"""

from __future__ import annotations

import json
import logging
import math
import re
from typing import Any, Dict, Mapping, Optional

logger = logging.getLogger("proagent.tools")

DEFAULT_TOOL_TIMEOUT_S = 30.0
MAX_TOOL_TIMEOUT_S = 300.0
_MAX_OVERRIDE_ENTRIES = 64
_TOOL_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,63}$")


def bound_timeout_s(value: object) -> Optional[float]:
    """Return a positive bounded timeout, or ``None`` when the value disables it.

    Raises ``ValueError`` when ``value`` is not a finite number.
    """
    if isinstance(value, bool) or value is None:
        raise ValueError("timeout must be a finite number")
    if isinstance(value, str):
        text = value.strip()
        if not text:
            raise ValueError("timeout must be a finite number")
        try:
            number = float(text)
        except ValueError as exc:
            raise ValueError("timeout must be a finite number") from exc
    elif isinstance(value, (int, float)):
        number = float(value)
    else:
        raise ValueError("timeout must be a finite number")
    if not math.isfinite(number):
        raise ValueError("timeout must be a finite number")
    if number <= 0:
        return None
    if number > MAX_TOOL_TIMEOUT_S:
        return MAX_TOOL_TIMEOUT_S
    return number


def normalize_default_timeout_s(value: object) -> Optional[float]:
    """Normalize ``PROAGENT_TOOL_TIMEOUT_S``. Invalid values fall back to 30s."""
    try:
        return bound_timeout_s(value)
    except ValueError:
        logger.warning(
            "PROAGENT_TOOL_TIMEOUT_S value %r is not a usable timeout; using default %s",
            value,
            DEFAULT_TOOL_TIMEOUT_S,
        )
        return DEFAULT_TOOL_TIMEOUT_S


def parse_tool_timeouts(raw: object) -> Dict[str, float]:
    """Parse ``PROAGENT_TOOL_TIMEOUTS``. Invalid entries are skipped, not raised.

    Stored values keep the operator's number, including ``<= 0`` (disable) and
    values above the cap. ``resolve_tool_timeout_s`` applies the bound later.
    """
    if raw is None:
        return {}
    if not isinstance(raw, str):
        logger.warning("PROAGENT_TOOL_TIMEOUTS is not a string; ignoring")
        return {}
    text = raw.strip()
    if not text:
        return {}
    if text.startswith("{"):
        return _parse_json_object(text)
    return _parse_name_seconds(text)


def _parse_json_object(text: str) -> Dict[str, float]:
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        logger.warning("PROAGENT_TOOL_TIMEOUTS is not valid JSON (%s)", exc.msg)
        return {}
    if not isinstance(data, dict):
        logger.warning("PROAGENT_TOOL_TIMEOUTS JSON must be an object")
        return {}
    items = list(data.items())
    if len(items) > _MAX_OVERRIDE_ENTRIES:
        logger.warning(
            "PROAGENT_TOOL_TIMEOUTS lists %s entries; using the first %s",
            len(items),
            _MAX_OVERRIDE_ENTRIES,
        )
        items = items[:_MAX_OVERRIDE_ENTRIES]
    out: Dict[str, float] = {}
    for key, value in items:
        parsed = _store_override(key, value, source="JSON")
        if parsed is not None:
            name, seconds = parsed
            out[name] = seconds
    return out


def _parse_name_seconds(text: str) -> Dict[str, float]:
    tokens = [part.strip() for part in text.split(",")]
    if len(tokens) > _MAX_OVERRIDE_ENTRIES:
        logger.warning(
            "PROAGENT_TOOL_TIMEOUTS lists %s tokens; using the first %s",
            len(tokens),
            _MAX_OVERRIDE_ENTRIES,
        )
        tokens = tokens[:_MAX_OVERRIDE_ENTRIES]
    out: Dict[str, float] = {}
    for token in tokens:
        if not token:
            continue
        if "=" not in token:
            logger.warning(
                "PROAGENT_TOOL_TIMEOUTS token %r is not name=seconds; skipping",
                token,
            )
            continue
        name, _, raw_seconds = token.partition("=")
        parsed = _store_override(name, raw_seconds, source="token")
        if parsed is not None:
            tool_name, seconds = parsed
            out[tool_name] = seconds
    return out


def _store_override(name: object, value: object, *, source: str) -> Optional[tuple[str, float]]:
    if not isinstance(name, str) or _TOOL_NAME.fullmatch(name.strip()) is None:
        logger.warning(
            "PROAGENT_TOOL_TIMEOUTS %s name %r is not a usable tool name; skipping",
            source,
            name,
        )
        return None
    tool_name = name.strip()
    try:
        # Validate shape only. Keep <= 0 and over-cap values so resolution can
        # disable or clamp them instead of dropping the override.
        if isinstance(value, bool) or value is None:
            raise ValueError("timeout must be a finite number")
        if isinstance(value, str):
            text = value.strip()
            if not text:
                raise ValueError("timeout must be a finite number")
            seconds = float(text)
        elif isinstance(value, (int, float)):
            seconds = float(value)
        else:
            raise ValueError("timeout must be a finite number")
        if not math.isfinite(seconds):
            raise ValueError("timeout must be a finite number")
    except (TypeError, ValueError):
        logger.warning(
            "PROAGENT_TOOL_TIMEOUTS %s value for %r is not a usable timeout; skipping",
            source,
            tool_name,
        )
        return None
    return tool_name, seconds


def resolve_tool_timeout_s(
    tool_name: str,
    *,
    tool_timeout_s: object = None,
    default_timeout_s: object = DEFAULT_TOOL_TIMEOUT_S,
    overrides: Optional[Mapping[str, Any]] = None,
) -> Optional[float]:
    """Return the effective timeout in seconds, or ``None`` when disabled.

    Order: operator override > ``tool.timeout_s`` > registry default.
    """
    mapping = overrides or {}
    if isinstance(tool_name, str) and tool_name in mapping:
        try:
            return bound_timeout_s(mapping[tool_name])
        except ValueError:
            logger.warning(
                "PROAGENT_TOOL_TIMEOUTS value for %r is not a usable timeout; skipping override",
                tool_name,
            )
    if tool_timeout_s is not None:
        try:
            return bound_timeout_s(tool_timeout_s)
        except ValueError:
            logger.warning(
                "tool %r timeout_s %r is not a usable timeout; using registry default",
                tool_name,
                tool_timeout_s,
            )
    return normalize_default_timeout_s(default_timeout_s)


def timeout_observation(tool_name: str, timeout_s: float) -> Dict[str, Any]:
    """Structured observation the specialist can read after a timed-out run."""
    return {
        "tool": tool_name,
        "error": "tool_timeout",
        "timeout_s": timeout_s,
    }


def timeout_error_message(tool_name: str, timeout_s: float) -> str:
    return f"Tool '{tool_name}' timed out after {timeout_s:g}s"
