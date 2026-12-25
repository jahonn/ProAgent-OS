"""Pluggable pre-tool / post-tool guardrails for the specialist tool loop.

Aligned with OpenAI Agents SDK tool guardrails and Anthropic Claude Agent SDK
``PreToolUse`` / ``PostToolUse`` hooks. Hooks are stdlib-only callables. The
default engine is empty: no env knobs are set, so mock demos and existing
tests keep the historical invoke path.

Pre-tool evaluation short-circuits on the first non-``ALLOW`` decision.
A raising hook fails closed with ``DENY`` and never leaks a traceback into
the specialist observation. Post-tool ``REDACT`` transforms run in order;
``DENY`` replaces the tool output with a structured policy-blocked
observation so disallowed content never enters the LLM context.
"""

from __future__ import annotations

import fnmatch
import inspect
import json
import logging
import os
import re
from copy import deepcopy
from dataclasses import dataclass, field
from enum import Enum
from typing import (
    Any,
    Awaitable,
    Callable,
    Dict,
    Iterable,
    List,
    Mapping,
    Optional,
    Sequence,
    Union,
)

logger = logging.getLogger("proagent.guardrails")

_SAFE_HOOK_ERROR = "guardrail hook failed"
_REDACTED = "[redacted]"
_MAX_REASON_CHARS = 500
_MAX_RULE_CHARS = 128
_MAX_PATTERNS = 64
_MAX_PATTERN_CHARS = 256
_MAX_REGEX_CHARS = 512

# Common bearer / API-key shapes. Used only when PROAGENT_TOOL_REDACT_SECRETS
# is enabled. Matching is intentionally conservative so ordinary tool output
# is left alone.
_SECRET_RES: tuple[re.Pattern[str], ...] = (
    re.compile(r"(?i)Bearer\s+\S+"),
    re.compile(r"sk-[A-Za-z0-9_\-]{8,}"),
    re.compile(r"ghp_[A-Za-z0-9]{8,}"),
    re.compile(r"github_pat_[A-Za-z0-9_]{8,}"),
    re.compile(r"xox[baprs]-[A-Za-z0-9\-]{8,}"),
    re.compile(r"AKIA[0-9A-Z]{16}"),
    re.compile(r"(?i)(?:api[_-]?key|secret|token|password)\s*[:=]\s*\S+"),
)


class GuardrailAction(str, Enum):
    """Decision returned by a pre-tool or post-tool hook."""

    ALLOW = "allow"
    DENY = "deny"
    REQUIRE_APPROVAL = "require_approval"
    REDACT = "redact"


_PRE_ACTIONS = frozenset(
    {GuardrailAction.ALLOW, GuardrailAction.DENY, GuardrailAction.REQUIRE_APPROVAL}
)
_POST_ACTIONS = frozenset(
    {GuardrailAction.ALLOW, GuardrailAction.DENY, GuardrailAction.REDACT}
)
_ACTION_ALIASES = {
    "allow": GuardrailAction.ALLOW,
    "deny": GuardrailAction.DENY,
    "require_approval": GuardrailAction.REQUIRE_APPROVAL,
    "require-approval": GuardrailAction.REQUIRE_APPROVAL,
    "redact": GuardrailAction.REDACT,
}


def parse_guardrail_action(raw: Any) -> GuardrailAction:
    """Normalize an action value. Unknown values raise ``ValueError``."""
    if isinstance(raw, GuardrailAction):
        return raw
    if isinstance(raw, str):
        key = raw.strip().lower().replace(" ", "_")
        action = _ACTION_ALIASES.get(key)
        if action is not None:
            return action
    raise ValueError(f"invalid guardrail action: {raw!r}")


def _clip(text: Any, limit: int) -> str:
    value = "" if text is None else str(text)
    if len(value) <= limit:
        return value
    return value[: max(0, limit - 3)] + "..."


@dataclass
class GuardrailDecision:
    """One hook result. ``metadata`` is optional structured context."""

    action: GuardrailAction
    reason: str = ""
    rule: str = ""
    redacted_output: Any = None
    metadata: Optional[Dict[str, Any]] = None

    def __post_init__(self) -> None:
        self.action = parse_guardrail_action(self.action)
        self.reason = _clip(self.reason, _MAX_REASON_CHARS)
        self.rule = _clip(self.rule, _MAX_RULE_CHARS)
        if self.metadata is not None and not isinstance(self.metadata, dict):
            self.metadata = {"value": self.metadata}

    @property
    def is_allow(self) -> bool:
        return self.action == GuardrailAction.ALLOW

    def to_trace_fields(self) -> Dict[str, Any]:
        """Compact fields recorded on a tool-phase trace row."""
        payload: Dict[str, Any] = {
            "guardrail_action": self.action.value,
        }
        if self.rule:
            payload["guardrail_rule"] = self.rule
        if self.reason:
            payload["guardrail_reason"] = self.reason
        return payload


ALLOW_DECISION = GuardrailDecision(action=GuardrailAction.ALLOW)


@dataclass(frozen=True)
class ToolGuardrailContext:
    """Read-only snapshot of one tool call in a specialist batch."""

    tenant_id: str
    task_id: str
    agent_id: str
    tool_name: str
    tool_call_id: str
    arguments: Mapping[str, Any]
    batch_index: int
    batch_size: int

    def serialized_arguments(self) -> str:
        try:
            return json.dumps(dict(self.arguments), ensure_ascii=False, default=str, sort_keys=True)
        except TypeError:
            return str(self.arguments)


PreToolGuardrail = Callable[
    [ToolGuardrailContext],
    Union[GuardrailDecision, Awaitable[GuardrailDecision]],
]
PostToolGuardrail = Callable[
    [ToolGuardrailContext, Any],
    Union[GuardrailDecision, Awaitable[GuardrailDecision]],
]


def make_tool_guardrail_context(
    *,
    tenant_id: str = "",
    task_id: str = "",
    agent_id: str = "",
    tool_name: str = "",
    tool_call_id: str = "",
    arguments: Any = None,
    batch_index: int = 0,
    batch_size: int = 1,
) -> ToolGuardrailContext:
    """Build a frozen context with a copied argument object."""
    args = arguments if isinstance(arguments, dict) else {}
    return ToolGuardrailContext(
        tenant_id=str(tenant_id or ""),
        task_id=str(task_id or ""),
        agent_id=str(agent_id or ""),
        tool_name=str(tool_name or ""),
        tool_call_id=str(tool_call_id or ""),
        arguments=deepcopy(args),
        batch_index=int(batch_index) if isinstance(batch_index, int) else 0,
        batch_size=int(batch_size) if isinstance(batch_size, int) and batch_size > 0 else 1,
    )


def blocked_observation(
    *,
    error: str,
    rule: str = "",
    reason: str = "",
) -> Dict[str, Any]:
    """Structured tool-role observation for a pre-tool or post-tool block."""
    payload = {
        "error": error,
        "rule": rule or "",
        "reason": reason or "",
    }
    return {
        "ok": False,
        "output": dict(payload),
        "error": error,
        "rule": rule or "",
        "reason": reason or "",
    }


def _deny(reason: str, rule: str = "") -> GuardrailDecision:
    return GuardrailDecision(
        action=GuardrailAction.DENY,
        reason=_clip(reason, _MAX_REASON_CHARS),
        rule=_clip(rule, _MAX_RULE_CHARS) or "guardrail",
    )


def _normalize_decision(raw: Any, *, post: bool) -> GuardrailDecision:
    if isinstance(raw, GuardrailDecision):
        decision = raw
    elif isinstance(raw, Mapping):
        decision = GuardrailDecision(
            action=raw.get("action", GuardrailAction.DENY),
            reason=str(raw.get("reason") or ""),
            rule=str(raw.get("rule") or ""),
            redacted_output=raw.get("redacted_output"),
            metadata=raw.get("metadata") if isinstance(raw.get("metadata"), dict) else None,
        )
    else:
        return _deny("guardrail returned an invalid decision", "invalid_decision")
    allowed = _POST_ACTIONS if post else _PRE_ACTIONS
    if decision.action not in allowed:
        # Pre-tool REDACT and post-tool REQUIRE_APPROVAL are not meaningful
        # at that stage. Fail closed rather than guessing.
        return _deny(
            f"guardrail returned {decision.action.value} at the wrong stage",
            decision.rule or "invalid_stage",
        )
    return decision


async def _call_hook(hook: Callable[..., Any], *args: Any) -> Any:
    result = hook(*args)
    if inspect.isawaitable(result):
        return await result
    return result


def _hook_name(hook: Any) -> str:
    name = getattr(hook, "rule", None) or getattr(hook, "__name__", None)
    if isinstance(name, str) and name:
        return name[:_MAX_RULE_CHARS]
    cls = getattr(hook, "__class__", None)
    if cls is not None and getattr(cls, "__name__", ""):
        return str(cls.__name__)[:_MAX_RULE_CHARS]
    return "guardrail"


class GuardrailEngine:
    """Ordered pre-tool and post-tool hooks.

    An empty engine is a no-op: ``evaluate_pre`` / ``evaluate_post`` return
    ``ALLOW`` without inspecting arguments or output.
    """

    def __init__(
        self,
        pre_tool: Optional[Sequence[PreToolGuardrail]] = None,
        post_tool: Optional[Sequence[PostToolGuardrail]] = None,
    ) -> None:
        self.pre_tool: List[PreToolGuardrail] = list(pre_tool or [])
        self.post_tool: List[PostToolGuardrail] = list(post_tool or [])

    @property
    def is_noop(self) -> bool:
        return not self.pre_tool and not self.post_tool

    @classmethod
    def from_env(cls, environ: Optional[Mapping[str, str]] = None) -> "GuardrailEngine":
        """Build the opt-in env engine. Missing / empty knobs stay off."""
        env = environ if environ is not None else os.environ
        pre: List[PreToolGuardrail] = []
        post: List[PostToolGuardrail] = []

        deny_patterns = _parse_pattern_list(env.get("PROAGENT_TOOL_DENY_PATTERNS", ""))
        if deny_patterns:
            pre.append(ToolNameDenyGuardrail(deny_patterns))

        arg_raw = str(env.get("PROAGENT_TOOL_ARG_DENY_REGEX", "") or "").strip()
        if arg_raw:
            arg_hook = ArgPatternGuardrail.from_env_value(arg_raw)
            if arg_hook is not None:
                pre.append(arg_hook)

        redact_patterns = _parse_regex_list(env.get("PROAGENT_TOOL_OUTPUT_REDACT_PATTERNS", ""))
        if redact_patterns:
            post.append(OutputRedactGuardrail(redact_patterns))

        if _env_flag(env.get("PROAGENT_TOOL_REDACT_SECRETS", "")):
            post.append(SecretRedactionGuardrail())

        return cls(pre_tool=pre, post_tool=post)

    async def evaluate_pre(self, ctx: ToolGuardrailContext) -> GuardrailDecision:
        """Run pre-tool hooks. First non-ALLOW wins. Exceptions fail closed."""
        if not self.pre_tool:
            return ALLOW_DECISION
        for hook in self.pre_tool:
            rule = _hook_name(hook)
            try:
                raw = await _call_hook(hook, ctx)
                decision = _normalize_decision(raw, post=False)
            except Exception:
                logger.warning(
                    "pre_tool guardrail failed closed rule=%s tool=%s",
                    rule,
                    ctx.tool_name,
                )
                return _deny(_SAFE_HOOK_ERROR, rule)
            if not decision.rule:
                decision.rule = rule
            if decision.action != GuardrailAction.ALLOW:
                return decision
        return ALLOW_DECISION

    async def evaluate_post(
        self,
        ctx: ToolGuardrailContext,
        output: Any,
    ) -> GuardrailDecision:
        """Run post-tool hooks. REDACT chains; DENY short-circuits.

        On ALLOW with no redaction, ``redacted_output`` stays ``None`` and
        the caller keeps the original output. After one or more REDACT
        decisions, ``redacted_output`` is the transformed value.
        """
        if not self.post_tool:
            return ALLOW_DECISION
        current = output
        redacted = False
        last_rule = ""
        last_reason = ""
        last_meta: Optional[Dict[str, Any]] = None
        for hook in self.post_tool:
            rule = _hook_name(hook)
            try:
                raw = await _call_hook(hook, ctx, current)
                decision = _normalize_decision(raw, post=True)
            except Exception:
                logger.warning(
                    "post_tool guardrail failed closed rule=%s tool=%s",
                    rule,
                    ctx.tool_name,
                )
                return _deny(_SAFE_HOOK_ERROR, rule)
            if not decision.rule:
                decision.rule = rule
            if decision.action == GuardrailAction.DENY:
                return decision
            if decision.action == GuardrailAction.REDACT:
                if decision.redacted_output is not None:
                    current = decision.redacted_output
                redacted = True
                last_rule = decision.rule
                last_reason = decision.reason
                last_meta = decision.metadata
        if redacted:
            return GuardrailDecision(
                action=GuardrailAction.REDACT,
                reason=last_reason,
                rule=last_rule,
                redacted_output=current,
                metadata=last_meta,
            )
        return ALLOW_DECISION


def _env_flag(raw: Any) -> bool:
    if raw is None:
        return False
    return str(raw).strip().lower() in {"1", "true", "yes", "on"}


def _parse_pattern_list(raw: Any) -> List[str]:
    if raw is None:
        return []
    text = str(raw).strip()
    if not text:
        return []
    patterns: List[str] = []
    for part in text.split(","):
        token = part.strip()
        if not token:
            continue
        if len(token) > _MAX_PATTERN_CHARS:
            logger.warning("skipping oversized tool deny pattern")
            continue
        patterns.append(token)
        if len(patterns) >= _MAX_PATTERNS:
            break
    return patterns


def _compile_regex(pattern: str) -> Optional[re.Pattern[str]]:
    if not pattern or len(pattern) > _MAX_REGEX_CHARS:
        logger.warning("skipping invalid or oversized guardrail regex")
        return None
    try:
        return re.compile(pattern)
    except re.error:
        logger.warning("skipping invalid guardrail regex")
        return None


def _parse_regex_list(raw: Any) -> List[re.Pattern[str]]:
    if raw is None:
        return []
    text = str(raw).strip()
    if not text:
        return []
    items: Iterable[Any]
    if text.startswith("["):
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            logger.warning("PROAGENT_TOOL_OUTPUT_REDACT_PATTERNS JSON is invalid; ignoring")
            return []
        if not isinstance(parsed, list):
            return []
        items = parsed
    else:
        items = [part.strip() for part in text.split(",") if part.strip()]
    compiled: List[re.Pattern[str]] = []
    for item in items:
        if not isinstance(item, str):
            continue
        regex = _compile_regex(item.strip())
        if regex is not None:
            compiled.append(regex)
        if len(compiled) >= _MAX_PATTERNS:
            break
    return compiled


def _name_matches(tool_name: str, patterns: Sequence[str]) -> Optional[str]:
    for pattern in patterns:
        if fnmatch.fnmatchcase(tool_name, pattern):
            return pattern
    return None


def redact_value(value: Any, patterns: Sequence[re.Pattern[str]]) -> Any:
    """Copy JSON-ish data and mask regex matches in strings."""
    if not patterns:
        return value
    if isinstance(value, str):
        text = value
        for regex in patterns:
            text = regex.sub(_REDACTED, text)
        return text
    if isinstance(value, dict):
        return {str(key): redact_value(item, patterns) for key, item in value.items()}
    if isinstance(value, list):
        return [redact_value(item, patterns) for item in value]
    if isinstance(value, tuple):
        return [redact_value(item, patterns) for item in value]
    return value


def _value_changed(before: Any, after: Any) -> bool:
    try:
        return json.dumps(before, ensure_ascii=False, default=str, sort_keys=True) != json.dumps(
            after, ensure_ascii=False, default=str, sort_keys=True
        )
    except TypeError:
        return before != after


@dataclass
class ToolNameDenyGuardrail:
    """Pre-tool DENY when the tool name matches an fnmatch pattern."""

    patterns: Sequence[str]
    rule: str = "tool_deny_patterns"

    def __call__(self, ctx: ToolGuardrailContext) -> GuardrailDecision:
        matched = _name_matches(ctx.tool_name, list(self.patterns))
        if matched is None:
            return ALLOW_DECISION
        return GuardrailDecision(
            action=GuardrailAction.DENY,
            reason=f"tool name matched deny pattern {matched}",
            rule=self.rule,
            metadata={"pattern": matched, "tool_name": ctx.tool_name},
        )


@dataclass
class ArgPatternGuardrail:
    """Inspect serialized arguments. Match returns DENY or REQUIRE_APPROVAL."""

    rules: List[Dict[str, Any]] = field(default_factory=list)
    rule: str = "tool_arg_deny_regex"

    @classmethod
    def from_env_value(cls, raw: str) -> Optional["ArgPatternGuardrail"]:
        text = (raw or "").strip()
        if not text:
            return None
        rules: List[Dict[str, Any]] = []
        if text.startswith("{"):
            try:
                parsed = json.loads(text)
            except json.JSONDecodeError:
                logger.warning("PROAGENT_TOOL_ARG_DENY_REGEX JSON is invalid; ignoring")
                return None
            if not isinstance(parsed, dict):
                logger.warning("PROAGENT_TOOL_ARG_DENY_REGEX JSON must be an object; ignoring")
                return None
            for tool_pattern, spec in parsed.items():
                rule = _arg_rule_from_spec(str(tool_pattern), spec)
                if rule is not None:
                    rules.append(rule)
        else:
            compiled = _compile_regex(text)
            if compiled is None:
                return None
            rules.append(
                {
                    "tool_pattern": "*",
                    "regex": compiled,
                    "action": GuardrailAction.DENY,
                }
            )
        if not rules:
            return None
        return cls(rules=rules)

    def __call__(self, ctx: ToolGuardrailContext) -> GuardrailDecision:
        blob = ctx.serialized_arguments()
        for item in self.rules:
            pattern = str(item.get("tool_pattern") or "*")
            if pattern != "*" and not fnmatch.fnmatchcase(ctx.tool_name, pattern):
                continue
            regex = item.get("regex")
            if not isinstance(regex, re.Pattern):
                continue
            if regex.search(blob) is None:
                continue
            action = item.get("action") or GuardrailAction.DENY
            try:
                parsed_action = parse_guardrail_action(action)
            except ValueError:
                parsed_action = GuardrailAction.DENY
            if parsed_action not in {GuardrailAction.DENY, GuardrailAction.REQUIRE_APPROVAL}:
                parsed_action = GuardrailAction.DENY
            return GuardrailDecision(
                action=parsed_action,
                reason=f"tool arguments matched {self.rule}",
                rule=self.rule,
                metadata={"tool_pattern": pattern, "tool_name": ctx.tool_name},
            )
        return ALLOW_DECISION


def _arg_rule_from_spec(tool_pattern: str, spec: Any) -> Optional[Dict[str, Any]]:
    action = GuardrailAction.DENY
    regex_text = ""
    if isinstance(spec, str):
        regex_text = spec
    elif isinstance(spec, dict):
        regex_text = str(spec.get("regex") or spec.get("pattern") or "")
        raw_action = spec.get("action") or "deny"
        try:
            action = parse_guardrail_action(raw_action)
        except ValueError:
            action = GuardrailAction.DENY
        if action not in {GuardrailAction.DENY, GuardrailAction.REQUIRE_APPROVAL}:
            action = GuardrailAction.DENY
    else:
        return None
    compiled = _compile_regex(regex_text.strip())
    if compiled is None:
        return None
    pattern = tool_pattern.strip() or "*"
    if len(pattern) > _MAX_PATTERN_CHARS:
        return None
    return {"tool_pattern": pattern, "regex": compiled, "action": action}


@dataclass
class OutputRedactGuardrail:
    """Post-tool REDACT using operator-supplied regexes."""

    patterns: Sequence[re.Pattern[str]]
    rule: str = "tool_output_redact_patterns"

    def __call__(self, ctx: ToolGuardrailContext, output: Any) -> GuardrailDecision:
        del ctx
        redacted = redact_value(output, list(self.patterns))
        if not _value_changed(output, redacted):
            return ALLOW_DECISION
        return GuardrailDecision(
            action=GuardrailAction.REDACT,
            reason="tool output matched a redact pattern",
            rule=self.rule,
            redacted_output=redacted,
        )


@dataclass
class SecretRedactionGuardrail:
    """Post-tool REDACT for common bearer tokens and API-key shapes."""

    rule: str = "secret_redaction"
    patterns: Sequence[re.Pattern[str]] = field(default_factory=lambda: _SECRET_RES)

    def __call__(self, ctx: ToolGuardrailContext, output: Any) -> GuardrailDecision:
        del ctx
        redacted = redact_value(output, list(self.patterns))
        if not _value_changed(output, redacted):
            return ALLOW_DECISION
        return GuardrailDecision(
            action=GuardrailAction.REDACT,
            reason="tool output matched a secret pattern",
            rule=self.rule,
            redacted_output=redacted,
        )


def guardrail_requires_approval(pending: Any, checkpoint: Any = None) -> bool:
    """True when a pause was triggered by a pre-tool REQUIRE_APPROVAL hook."""
    if isinstance(pending, dict):
        marker = pending.get("guardrail")
        if isinstance(marker, dict) and str(marker.get("action") or "") == GuardrailAction.REQUIRE_APPROVAL.value:
            return True
        if pending.get("guardrail_require_approval") is True:
            return True
    if isinstance(checkpoint, dict) and checkpoint.get("guardrail_require_approval") is True:
        return True
    return False
