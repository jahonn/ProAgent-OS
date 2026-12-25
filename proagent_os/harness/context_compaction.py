"""Boundary-aware context compaction and observation pruning.

This is the specialist tool-loop defense against context rot. It is separate
from session / conversation compaction in ``compaction.py``:

* Tier 1 — prune bulky ``role == "tool"`` observations outside a protected
  recent window into compact stubs (tool name, status, original size, preview).
* Tier 2 — if the character budget is still exceeded, fold the oldest middle
  atomic groups into one ``[Compacted earlier steps]`` user message.

Atomic groups keep an ``assistant`` message that carries ``tool_calls`` with
every immediately following matching ``role == "tool"`` response, so
OpenAI-compatible APIs never see an unpaired ``tool_call_id``.

``compact_messages`` is pure and deterministic: it copies inputs and does not
mutate the caller's dicts. ``max_context_chars <= 0`` disables the pass
(the process default), so mock demos and CI stay unchanged.

See docs/ARCHITECTURE.md.
"""

from __future__ import annotations

import copy
import json
import logging
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

logger = logging.getLogger("proagent.context_compaction")

COMPACTED_STEPS_PREFIX = "[Compacted earlier steps]"
COMPACTED_STEPS_ROLE = "user"

_DEFAULT_KEEP_RECENT_GROUPS = 4
_DEFAULT_MAX_TOOL_RESULT_CHARS = 2000
_DEFAULT_PREVIEW_CHARS = 240
_MIN_SUMMARY_CHARS = 64


@dataclass(frozen=True)
class ContextCompactionPolicy:
    """Thresholds for tool-loop observation pruning and middle-group folding.

    ``max_context_chars <= 0`` disables compaction entirely.
    """

    max_context_chars: int = 0
    keep_recent_groups: int = _DEFAULT_KEEP_RECENT_GROUPS
    max_tool_result_chars: int = _DEFAULT_MAX_TOOL_RESULT_CHARS
    preview_chars: int = _DEFAULT_PREVIEW_CHARS

    def __post_init__(self) -> None:
        object.__setattr__(self, "max_context_chars", _clamp_max_context_chars(self.max_context_chars))
        object.__setattr__(
            self,
            "keep_recent_groups",
            _clamp_positive_int(self.keep_recent_groups, default=_DEFAULT_KEEP_RECENT_GROUPS, minimum=1),
        )
        object.__setattr__(
            self,
            "max_tool_result_chars",
            _clamp_positive_int(
                self.max_tool_result_chars,
                default=_DEFAULT_MAX_TOOL_RESULT_CHARS,
                minimum=1,
            ),
        )
        object.__setattr__(
            self,
            "preview_chars",
            _clamp_positive_int(self.preview_chars, default=_DEFAULT_PREVIEW_CHARS, minimum=1),
        )

    @property
    def enabled(self) -> bool:
        return self.max_context_chars > 0


@dataclass(frozen=True)
class CompactionStats:
    """Outcome of one ``compact_messages`` pass."""

    compacted: bool
    pruned_tool_results: int
    compacted_groups: int
    chars_before: int
    chars_after: int
    chars_saved: int


def policy_from_settings(settings: Any) -> ContextCompactionPolicy:
    """Build a policy from a Settings-like object."""
    return ContextCompactionPolicy(
        max_context_chars=getattr(settings, "context_compact_max_chars", 0),
        keep_recent_groups=getattr(
            settings, "context_compact_keep_recent_groups", _DEFAULT_KEEP_RECENT_GROUPS
        ),
        max_tool_result_chars=getattr(
            settings, "context_compact_max_tool_result_chars", _DEFAULT_MAX_TOOL_RESULT_CHARS
        ),
        preview_chars=getattr(settings, "context_compact_preview_chars", _DEFAULT_PREVIEW_CHARS),
    )


def compact_messages(
    messages: Sequence[Mapping[str, Any]],
    policy: ContextCompactionPolicy,
) -> Tuple[List[Dict[str, Any]], CompactionStats]:
    """Return a compacted copy of ``messages`` plus stats.

    Does not mutate ``messages`` or any nested dict the caller owns.
    """
    copied = [_copy_message(m) for m in messages]
    chars_before = total_chars(copied)
    if not policy.enabled:
        return copied, _stats(
            compacted=False,
            pruned=0,
            groups=0,
            before=chars_before,
            after=chars_before,
        )

    groups = group_atomic_messages(copied)
    prefix_end, suffix_start = _pinned_bounds(groups, policy.keep_recent_groups)

    pruned = 0
    over_budget = chars_before > policy.max_context_chars
    oversized_old = _has_oversized_old_tool_result(
        groups, prefix_end, suffix_start, policy.max_tool_result_chars
    )
    if over_budget or oversized_old:
        pruned = _prune_old_tool_results(groups, prefix_end, suffix_start, policy)

    folded = 0
    after_tier1 = _flatten(groups)
    if total_chars(after_tier1) > policy.max_context_chars:
        folded = _fold_middle_groups(groups, prefix_end, suffix_start, policy)
        # Bounds shift after a fold: prefix stays, one summary group is inserted,
        # suffix is unchanged. Recompute so a later shrink still sees the tail.
        prefix_end, suffix_start = _pinned_bounds(groups, policy.keep_recent_groups)

    out = _flatten(groups)
    out = _cap_summary_to_budget(out, policy.max_context_chars)
    chars_after = total_chars(out)
    compacted = pruned > 0 or folded > 0 or chars_after < chars_before
    return out, _stats(
        compacted=compacted,
        pruned=pruned,
        groups=folded,
        before=chars_before,
        after=chars_after,
    )


def group_atomic_messages(
    messages: Sequence[Mapping[str, Any]],
) -> List[List[Dict[str, Any]]]:
    """Split messages into atomic groups that never split tool-call pairs."""
    groups: List[List[Dict[str, Any]]] = []
    i = 0
    n = len(messages)
    while i < n:
        msg = _copy_message(messages[i])
        call_ids = _assistant_tool_call_ids(msg)
        if str(msg.get("role") or "") == "assistant" and call_ids:
            group = [msg]
            i += 1
            pending = set(call_ids)
            while i < n and str(messages[i].get("role") or "") == "tool":
                tool_msg = _copy_message(messages[i])
                tool_id = str(tool_msg.get("tool_call_id") or "")
                if pending and tool_id and tool_id not in pending and tool_id not in call_ids:
                    break
                group.append(tool_msg)
                if tool_id in pending:
                    pending.discard(tool_id)
                i += 1
                if not pending:
                    # Keep consuming immediately following tool rows that still
                    # belong to this assistant turn (duplicate / extra ids).
                    while i < n and str(messages[i].get("role") or "") == "tool":
                        extra = _copy_message(messages[i])
                        extra_id = str(extra.get("tool_call_id") or "")
                        if extra_id and extra_id not in call_ids:
                            break
                        group.append(extra)
                        i += 1
                    break
            groups.append(group)
            continue
        groups.append([msg])
        i += 1
    return groups


def total_chars(messages: Sequence[Mapping[str, Any]]) -> int:
    """Character estimate used as the compaction budget (not tiktoken)."""
    total = 0
    for msg in messages:
        total += _message_chars(msg)
    return total


def llm_messages_to_dicts(messages: Sequence[Any]) -> List[Dict[str, Any]]:
    """Convert ``LLMMessage`` objects (or dicts) to compaction wire dicts."""
    out: List[Dict[str, Any]] = []
    for message in messages:
        if isinstance(message, Mapping):
            out.append(_copy_message(message))
            continue
        row: Dict[str, Any] = {
            "role": getattr(message, "role", "user"),
            "content": getattr(message, "content", None),
        }
        tool_calls = getattr(message, "tool_calls", None)
        if tool_calls:
            serialized = []
            for tc in tool_calls:
                to_openai = getattr(tc, "to_openai", None)
                if callable(to_openai):
                    serialized.append(to_openai())
                elif isinstance(tc, Mapping):
                    serialized.append(copy.deepcopy(dict(tc)))
            row["tool_calls"] = serialized
        tool_call_id = getattr(message, "tool_call_id", None)
        if tool_call_id:
            row["tool_call_id"] = tool_call_id
        name = getattr(message, "name", None)
        if name:
            row["name"] = name
        out.append(row)
    return out


def dicts_to_llm_messages(rows: Sequence[Mapping[str, Any]]) -> List[Any]:
    """Convert compaction dicts back to ``LLMMessage`` objects."""
    from proagent_os.llm.base import LLMMessage, ToolCall, parse_tool_arguments

    out: List[Any] = []
    for row in rows:
        tool_calls = None
        raw_calls = row.get("tool_calls")
        if raw_calls:
            tool_calls = []
            for i, tc in enumerate(raw_calls):
                if not isinstance(tc, Mapping):
                    continue
                fn = tc.get("function") if isinstance(tc.get("function"), Mapping) else {}
                args, raw = parse_tool_arguments(fn.get("arguments") if fn else tc.get("arguments"))
                name = ""
                if fn:
                    name = str(fn.get("name") or "")
                if not name:
                    name = str(tc.get("name") or "")
                tool_calls.append(
                    ToolCall(
                        id=str(tc.get("id") or f"call_{i}"),
                        name=name,
                        arguments=args,
                        raw_arguments=raw,
                    )
                )
        content = row.get("content")
        out.append(
            LLMMessage(
                role=str(row.get("role") or "user"),
                content=None if content is None else str(content),
                tool_calls=tool_calls,
                tool_call_id=str(row["tool_call_id"]) if row.get("tool_call_id") else None,
                name=str(row["name"]) if row.get("name") else None,
            )
        )
    return out


def compact_llm_messages(
    messages: Sequence[Any],
    policy: ContextCompactionPolicy,
) -> Tuple[List[Any], CompactionStats]:
    """Compact a specialist ``LLMMessage`` list without mutating the original."""
    dicts = llm_messages_to_dicts(messages)
    compacted, stats = compact_messages(dicts, policy)
    if not stats.compacted:
        # Preserve original objects when nothing changed so callers that
        # identity-compare keep working; still return copies of dict inputs.
        if all(not isinstance(m, Mapping) for m in messages) and stats.chars_before == stats.chars_after:
            return list(messages), stats
    return dicts_to_llm_messages(compacted), stats


def _stats(
    *,
    compacted: bool,
    pruned: int,
    groups: int,
    before: int,
    after: int,
) -> CompactionStats:
    saved = max(0, before - after)
    return CompactionStats(
        compacted=compacted,
        pruned_tool_results=pruned,
        compacted_groups=groups,
        chars_before=before,
        chars_after=after,
        chars_saved=saved,
    )


def _clamp_max_context_chars(value: Any) -> int:
    parsed = _parse_int(value, default=0)
    if parsed is None or parsed <= 0:
        return 0
    return parsed


def _clamp_positive_int(value: Any, *, default: int, minimum: int) -> int:
    parsed = _parse_int(value, default=default)
    if parsed is None:
        return default
    if parsed < minimum:
        return minimum
    return parsed


def _parse_int(value: Any, *, default: int) -> Optional[int]:
    if value is None or value == "":
        return default
    if isinstance(value, bool):
        return default
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value)
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return default
        try:
            return int(text)
        except ValueError:
            try:
                return int(float(text))
            except ValueError:
                return default
    return default


def _copy_message(msg: Mapping[str, Any]) -> Dict[str, Any]:
    return copy.deepcopy(dict(msg))


def _message_chars(msg: Mapping[str, Any]) -> int:
    total = len(str(msg.get("role") or ""))
    content = msg.get("content")
    if content is not None:
        total += len(str(content))
    tool_calls = msg.get("tool_calls")
    if tool_calls:
        try:
            total += len(json.dumps(tool_calls, ensure_ascii=False, default=str))
        except TypeError:
            total += len(str(tool_calls))
    if msg.get("tool_call_id"):
        total += len(str(msg.get("tool_call_id")))
    if msg.get("name"):
        total += len(str(msg.get("name")))
    return total


def _assistant_tool_call_ids(msg: Mapping[str, Any]) -> List[str]:
    raw = msg.get("tool_calls") or []
    if not isinstance(raw, list):
        return []
    ids: List[str] = []
    for i, tc in enumerate(raw):
        if isinstance(tc, Mapping):
            call_id = tc.get("id")
            ids.append(str(call_id) if call_id else f"call_{i}")
        else:
            call_id = getattr(tc, "id", None)
            ids.append(str(call_id) if call_id else f"call_{i}")
    return ids


def _flatten(groups: Sequence[Sequence[Mapping[str, Any]]]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for group in groups:
        for msg in group:
            out.append(_copy_message(msg))
    return out


def _pinned_bounds(
    groups: Sequence[Sequence[Mapping[str, Any]]],
    keep_recent_groups: int,
) -> Tuple[int, int]:
    """Return ``(prefix_end, suffix_start)`` group indexes.

    Prefix is leading ``system`` groups plus the first ``user`` group.
    Suffix is the last ``keep_recent_groups`` groups that are not in the prefix.
    """
    n = len(groups)
    prefix_end = 0
    while prefix_end < n and _group_is_leading_system(groups[prefix_end]):
        prefix_end += 1
    if prefix_end < n and _group_is_first_user(groups[prefix_end]):
        prefix_end += 1
    elif prefix_end < n:
        # First user may sit after a non-system, non-user group; still pin it.
        for i in range(prefix_end, n):
            if _group_is_first_user(groups[i]):
                # Pin through that first user so it cannot be folded away.
                prefix_end = i + 1
                break

    remaining = n - prefix_end
    keep = max(1, int(keep_recent_groups))
    if remaining <= keep:
        return prefix_end, prefix_end
    suffix_start = n - keep
    if suffix_start < prefix_end:
        suffix_start = prefix_end
    return prefix_end, suffix_start


def _group_is_leading_system(group: Sequence[Mapping[str, Any]]) -> bool:
    return len(group) == 1 and str(group[0].get("role") or "") == "system"


def _group_is_first_user(group: Sequence[Mapping[str, Any]]) -> bool:
    return len(group) == 1 and str(group[0].get("role") or "") == "user"


def _is_compacted_summary(msg: Mapping[str, Any]) -> bool:
    content = str(msg.get("content") or "")
    return content.startswith(COMPACTED_STEPS_PREFIX)


def _is_pruned_stub(content: Any) -> bool:
    parsed = _parse_json_object(content)
    return bool(parsed and parsed.get("pruned") is True)


def _parse_json_object(content: Any) -> Optional[Dict[str, Any]]:
    if isinstance(content, Mapping):
        return dict(content)
    if not isinstance(content, str):
        return None
    text = content.strip()
    if not text:
        return None
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None


def _tool_content_chars(msg: Mapping[str, Any]) -> int:
    content = msg.get("content")
    if content is None:
        return 0
    return len(str(content))


def _has_oversized_old_tool_result(
    groups: Sequence[Sequence[Mapping[str, Any]]],
    prefix_end: int,
    suffix_start: int,
    max_tool_result_chars: int,
) -> bool:
    for group in groups[prefix_end:suffix_start]:
        for msg in group:
            if str(msg.get("role") or "") != "tool":
                continue
            if _is_pruned_stub(msg.get("content")):
                continue
            if _tool_content_chars(msg) > max_tool_result_chars:
                return True
    return False


def _prune_old_tool_results(
    groups: List[List[Dict[str, Any]]],
    prefix_end: int,
    suffix_start: int,
    policy: ContextCompactionPolicy,
) -> int:
    pruned = 0
    for gi in range(prefix_end, suffix_start):
        group = groups[gi]
        for mi, msg in enumerate(group):
            if str(msg.get("role") or "") != "tool":
                continue
            content = msg.get("content")
            if _is_pruned_stub(content):
                continue
            if _tool_content_chars(msg) <= policy.max_tool_result_chars:
                continue
            group[mi] = _pruned_tool_message(msg, policy.preview_chars)
            pruned += 1
    return pruned


def _pruned_tool_message(msg: Mapping[str, Any], preview_chars: int) -> Dict[str, Any]:
    original = "" if msg.get("content") is None else str(msg.get("content"))
    stub: Dict[str, Any] = {
        "pruned": True,
        "original_chars": len(original),
        "preview": _preview(original, preview_chars),
    }
    tool_call_id = msg.get("tool_call_id")
    if tool_call_id:
        stub["tool_call_id"] = tool_call_id
    name = msg.get("name")
    if name:
        stub["name"] = name
    status = _status_hint(original)
    stub.update(status)
    out = _copy_message(msg)
    out["content"] = json.dumps(stub, ensure_ascii=False, separators=(",", ":"))
    return out


def _status_hint(content: str) -> Dict[str, Any]:
    parsed = _parse_json_object(content)
    hint: Dict[str, Any] = {}
    if not parsed:
        return hint
    if "ok" in parsed:
        hint["ok"] = parsed.get("ok")
    error = parsed.get("error")
    if error:
        hint["error"] = error if isinstance(error, (str, int, float, bool)) else str(error)
    elif parsed.get("ok") is False and "error" not in hint:
        hint["error"] = "tool_error"
    return hint


def _preview(text: str, preview_chars: int) -> str:
    limit = max(1, int(preview_chars))
    if len(text) <= limit:
        return text
    if limit <= 3:
        return text[:limit]
    head = max(1, (limit - 1) // 2)
    tail = max(1, limit - 1 - head)
    return text[:head] + "…" + text[-tail:]


def _fold_middle_groups(
    groups: List[List[Dict[str, Any]]],
    prefix_end: int,
    suffix_start: int,
    policy: ContextCompactionPolicy,
) -> int:
    middle = groups[prefix_end:suffix_start]
    if not middle:
        return 0
    # A lone existing summary is already folded; only shrink its body later.
    if len(middle) == 1 and len(middle[0]) == 1 and _is_compacted_summary(middle[0][0]):
        return 0

    summary = _build_summary_message(middle, policy)
    folded = 0
    for group in middle:
        if len(group) == 1 and _is_compacted_summary(group[0]):
            continue
        folded += 1
    groups[prefix_end:suffix_start] = [[summary]]
    return folded if folded else 1


def _build_summary_message(
    middle: Sequence[Sequence[Mapping[str, Any]]],
    policy: ContextCompactionPolicy,
) -> Dict[str, Any]:
    lines: List[str] = [COMPACTED_STEPS_PREFIX]
    tool_count = 0
    for group in middle:
        if len(group) == 1 and _is_compacted_summary(group[0]):
            prior = str(group[0].get("content") or "")
            extra = prior[len(COMPACTED_STEPS_PREFIX) :].strip()
            if extra:
                lines.append(extra)
            continue
        digest = _digest_group(group, policy.preview_chars)
        if digest:
            lines.extend(digest)
        tool_count += sum(1 for msg in group if str(msg.get("role") or "") == "tool")
    if tool_count:
        lines.append(f"- folded_tool_results={tool_count}")
    body = "\n".join(lines)
    cap = max(_MIN_SUMMARY_CHARS, policy.max_context_chars)
    if len(body) > cap:
        body = body[: cap - 1] + "…"
    return {"role": COMPACTED_STEPS_ROLE, "content": body}


def _digest_group(group: Sequence[Mapping[str, Any]], preview_chars: int) -> List[str]:
    lines: List[str] = []
    assistant = next((m for m in group if str(m.get("role") or "") == "assistant"), None)
    tools = [m for m in group if str(m.get("role") or "") == "tool"]
    if assistant is not None and (assistant.get("tool_calls") or tools):
        names = _tool_names_from_assistant(assistant, tools)
        label = ",".join(names) if names else "tool"
        outcomes = [_tool_outcome_line(m, preview_chars) for m in tools]
        if outcomes:
            lines.append(f"- tools {label}: " + "; ".join(outcomes))
        else:
            lines.append(f"- tools {label}: (no observation)")
        return lines
    for msg in group:
        role = str(msg.get("role") or "unknown")
        content = str(msg.get("content") or "").strip()
        if not content:
            continue
        lines.append(f"- {role}: {_preview(content, preview_chars)}")
    return lines


def _tool_names_from_assistant(
    assistant: Mapping[str, Any],
    tools: Sequence[Mapping[str, Any]],
) -> List[str]:
    names: List[str] = []
    raw = assistant.get("tool_calls") or []
    if isinstance(raw, list):
        for tc in raw:
            name = ""
            if isinstance(tc, Mapping):
                fn = tc.get("function") if isinstance(tc.get("function"), Mapping) else {}
                name = str((fn or {}).get("name") or tc.get("name") or "")
            else:
                name = str(getattr(tc, "name", "") or "")
            if name:
                names.append(name)
    if not names:
        for tool in tools:
            if tool.get("name"):
                names.append(str(tool.get("name")))
    return names


def _tool_outcome_line(msg: Mapping[str, Any], preview_chars: int) -> str:
    name = str(msg.get("name") or "tool")
    content = "" if msg.get("content") is None else str(msg.get("content"))
    parsed = _parse_json_object(content)
    bits = [name]
    if parsed:
        if parsed.get("pruned") is True:
            bits.append("pruned")
        if "ok" in parsed:
            bits.append(f"ok={parsed.get('ok')}")
        if parsed.get("error"):
            bits.append(f"error={parsed.get('error')}")
        preview = parsed.get("preview")
        if preview:
            bits.append(_preview(str(preview), preview_chars))
        elif not parsed.get("pruned"):
            bits.append(_preview(content, preview_chars))
    else:
        bits.append(_preview(content, preview_chars))
    return " ".join(str(b) for b in bits if b != "")


def _cap_summary_to_budget(messages: List[Dict[str, Any]], max_chars: int) -> List[Dict[str, Any]]:
    if max_chars <= 0 or total_chars(messages) <= max_chars:
        return messages
    for i, msg in enumerate(messages):
        if not _is_compacted_summary(msg):
            continue
        overflow = total_chars(messages) - max_chars
        content = str(msg.get("content") or "")
        keep = max(_MIN_SUMMARY_CHARS, len(content) - overflow)
        if keep < len(content):
            trimmed = content[: max(_MIN_SUMMARY_CHARS, keep - 1)] + "…"
            messages[i] = {**msg, "content": trimmed}
        break
    return messages


def assert_tool_call_pairing(messages: Sequence[Mapping[str, Any]]) -> Optional[str]:
    """Return an error string if tool_call pairing is broken, else ``None``.

    Used by tests. Folded history may omit whole groups; remaining assistant
    tool-call turns must still be followed by matching tool rows, and tool
    rows must not appear without their assistant turn.
    """
    pending: Dict[str, str] = {}
    seen_tool_ids: set[str] = set()
    for i, msg in enumerate(messages):
        role = str(msg.get("role") or "")
        if pending and role != "tool":
            missing = ", ".join(sorted(pending))
            return f"messages[{i}] dangling assistant tool_calls missing tool results: {missing}"
        if role == "assistant":
            ids = _assistant_tool_call_ids(msg)
            if ids:
                pending = {call_id: call_id for call_id in ids}
            continue
        if role == "tool":
            tool_id = str(msg.get("tool_call_id") or "")
            if not pending:
                return f"messages[{i}] orphaned tool message tool_call_id={tool_id!r}"
            if tool_id and tool_id not in pending:
                return f"messages[{i}] tool_call_id={tool_id!r} does not match open assistant tool_calls"
            if tool_id:
                pending.pop(tool_id, None)
                seen_tool_ids.add(tool_id)
            elif pending:
                # Tool row without an id: consume one pending call.
                pending.pop(next(iter(pending)))
            continue
        if pending:
            missing = ", ".join(sorted(pending))
            return f"messages[{i}] dangling assistant tool_calls missing tool results: {missing}"
    if pending:
        missing = ", ".join(sorted(pending))
        return f"trailing dangling assistant tool_calls missing tool results: {missing}"
    return None


def log_compaction_stats(stats: CompactionStats, *, agent: str = "", round_i: Optional[int] = None) -> None:
    """Structured log line for a compaction pass that changed the window."""
    if not stats.compacted:
        return
    extra = ""
    if agent:
        extra += f" agent={agent}"
    if round_i is not None:
        extra += f" round={round_i}"
    logger.info(
        "context_compacted pruned_tool_results=%s compacted_groups=%s chars_saved=%s "
        "chars_before=%s chars_after=%s%s",
        stats.pruned_tool_results,
        stats.compacted_groups,
        stats.chars_saved,
        stats.chars_before,
        stats.chars_after,
        extra,
    )
