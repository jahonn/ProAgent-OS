"""Task-run HITL pause / resume (mid-loop continue).

Industry alignment (product pauses, not a new chat turn):

* OpenAI Agents — run interruptions + RunState approve/resume
  https://openai.github.io/openai-agents-python/human_in_the_loop/
* Anthropic computer use — confirm consequential actions before they run
  https://platform.claude.com/docs/en/agents-and-tools/tool-use/computer-use-tool
* LangGraph — interrupt + Command(resume=...) with a checkpointer
  https://docs.langchain.com/oss/python/langgraph/interrupts

This path is **separate** from the proactive recommendation inbox
(``proagent_os.proactive``). Recommendations stay as-is; a task run that needs
confirmation can move to ``awaiting_human`` instead.

``pending_action_json`` is opaque JSON data for humans and auditors. It is
never treated as a URL, shell command, or code to execute (same rule as
recommendation executors). When a tool with ``requires_human_approval`` pauses
the run, the payload is a structured snapshot (``kind=gated_tool``, tool name,
validated arguments). Approve may re-invoke that tool through ``ToolRegistry``
only — never by interpreting free text as a URL or shell command.

``hitl_checkpoint_json`` is orchestrator resume state (plan, completed steps,
pause locus, argument snapshot, and the specialist message window at pause).
Also opaque — never URL/shell. Older checkpoints without
``specialist_messages`` still resume through the seed-observation path.

**Resume:** when ``PROAGENT_HITL_RESUME_CONTINUE`` is true (default) and a
checkpoint exists, approve re-opens the task to ``running``. If
``PROAGENT_HITL_EXECUTE_ON_APPROVE`` is also true (default) and the pending
payload is a gated-tool snapshot, the orchestrator runs that tool once
(schema checked again) and injects the observation, then continues remaining
plan steps. That execute path is guarded by ``hitl_execute_receipts``
(migration ``0007``): a ``started`` row is committed before ``invoke``, and
the same row is updated to ``succeeded`` or ``failed`` with an observation
snippet before the task leaves ``awaiting_human``. A later resume reuses a
``succeeded`` or ``failed`` observation and does not invoke again. A
``started`` row (crash mid-flight, task still ``awaiting_human``) fails
closed: no automatic re-run; ``reexecute=true`` on resume is the explicit
re-approve, and it may duplicate a side effect. A ``succeeded`` receipt is
never run again. If the process dies after the task is already ``running``
and the receipt is ``succeeded`` or ``failed``, the same resume route
re-injects that observation and finishes the open checkpoint. It does not
invoke. A ``running`` task with a ``started`` receipt fails closed (409),
including when ``reexecute`` is true. Execute flag false: continue with an
ack and do not run the tool. Without a checkpoint, or when the continue flag
is false, approve still marks ``completed`` (legacy stub) and does not run
the tool. Reject cancels ``awaiting_human``, and also a ``running`` task that
still has an open checkpoint. It never executes the gated tool.

``GET /api/v1/tasks/{id}`` and the task list return
:func:`public_execute_receipt` summaries so an operator can see
``started`` / ``succeeded`` / ``failed`` without opening SQLite. That read
does not claim a receipt, call ``invoke``, or change this path.

A gated pause also stores a redacted :class:`ActionPreview` on
``pending_action["preview"]``. Reviewers read it as ``hitl_action_preview``.
The preview is computed only when pausing, never on resume, and it does
not change the ``arguments`` snapshot used for the execute fingerprint.

Cross-process continue is fenced by ``hitl_run_leases`` (migration ``0010``).
Resume and reject acquire a lease before mutating the task. A live lease
returns HTTP 409. After ``expires_at``, another worker may take over with
``fence_token + 1``. Renew, release, and final task writes match
``(owner_id, fence_token)`` so a stalled worker cannot clobber the newer one.
See :mod:`proagent_os.harness.hitl_leases`.

Resume ``scope`` defaults to ``once`` (this invocation only). ``run`` stores
the paused gated tool name on ``hitl_checkpoint_json`` as ``approved_tools``
so later calls to that same tool in this task skip a second pause. ``session``
also records that tool on the current run and writes a TTL-bounded grant on
``session_tool_grants`` for the task's ``(tenant_id, session_id)``. Grants
are task-scoped for ``run`` and session-scoped for ``session``.
``request_run_approval`` is never granted. Manual pauses ignore ``run`` and
``session``.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import sqlite3
from copy import deepcopy
from typing import Any, Dict, List, Optional

from proagent_os.db import dumps, get_db, loads, new_id, utcnow
from proagent_os.professional.tools.base import (
    ACTION_PREVIEW_RISK_LEVELS,
    ACTION_PREVIEW_SOURCES,
    ACTION_PREVIEW_SUMMARY_CHARS,
    coerce_action_preview,
)
from proagent_os.harness.hitl_leases import (
    HitlLease,
    HitlLeaseConflict,
    HitlLeaseLost,
    acquire_hitl_lease,
    get_hitl_lease,
    hitl_lease_is_active,
    hold_hitl_lease,
    hold_hitl_lease_async,
    is_lease_valid,
    release_hitl_lease,
    renew_hitl_lease,
    require_hitl_lease,
    resolve_hitl_lease_ttl_s,
)
from proagent_os.harness.loop import LoopPhase, event

logger = logging.getLogger("proagent.hitl")

STATUS_RUNNING = "running"
STATUS_AWAITING_HUMAN = "awaiting_human"
STATUS_COMPLETED = "completed"
STATUS_CANCELLED = "cancelled"

DECISION_APPROVED = "approved"
DECISION_REJECTED = "rejected"

CHECKPOINT_VERSION = 1

# Structured pending_action written when a requires_human_approval tool pauses.
# ``arguments`` is the validated snapshot. It is not a shell string or a URL.
GATED_TOOL_KIND = "gated_tool"
GATED_PENDING_VERSION = 1
_TOOL_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,63}$")

# Builtin checkpoint tool. A run-scoped grant never covers this name, even
# when resume is called with ``scope="run"``.
REQUEST_RUN_APPROVAL_TOOL = "request_run_approval"
APPROVAL_SCOPE_ONCE = "once"
APPROVAL_SCOPE_RUN = "run"
APPROVAL_SCOPE_SESSION = "session"
APPROVAL_SCOPES = frozenset(
    {APPROVAL_SCOPE_ONCE, APPROVAL_SCOPE_RUN, APPROVAL_SCOPE_SESSION}
)
_MAX_APPROVED_TOOLS = 64

_MAX_REASON_LEN = 2000
_MAX_PAYLOAD_CHARS = 16_000
# Raised so a bounded specialist window can sit beside the existing checkpoint
# fields. Oversized windows are compacted first; the whole row is not dropped.
_MAX_CHECKPOINT_CHARS = 96_000
_MAX_OBSERVATION_CHARS = 8_000
_MAX_RECEIPT_ERROR_CHARS = 500

# Bound the specialist ReAct window stored on ``hitl_checkpoint_json``.
SPECIALIST_MESSAGES_MAX_COUNT = 48
SPECIALIST_MESSAGE_CONTENT_MAX_CHARS = 4_000
SPECIALIST_MESSAGES_MAX_TOTAL_CHARS = 32_000
SPECIALIST_TOOL_CALL_ARGS_MAX_CHARS = 2_000
_SPECIALIST_MESSAGE_ROLES = frozenset({"system", "user", "assistant", "tool"})

# hitl_execute_receipts.status. ``started`` is claimed before invoke.
# ``succeeded`` / ``failed`` mean the outcome was stored. Do not add a status
# that means "please retry the side effect automatically".
RECEIPT_STARTED = "started"
RECEIPT_SUCCEEDED = "succeeded"
RECEIPT_FAILED = "failed"


def sanitize_pending_action(raw: Any) -> Dict[str, Any]:
    """Keep only JSON-serializable object data. Never interpret as URL/shell."""
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        return {"_dropped_non_object": True, "type": type(raw).__name__}
    try:
        encoded = json.dumps(raw, ensure_ascii=False, default=str)
    except TypeError:
        return {"_dropped_unserializable": True}
    if len(encoded) > _MAX_PAYLOAD_CHARS:
        return {
            "_truncated": True,
            "preview": encoded[: _MAX_PAYLOAD_CHARS - 32] + "...",
        }
    parsed = json.loads(encoded)
    return parsed if isinstance(parsed, dict) else {"_dropped_non_object": True}


def build_gated_pending_action(
    *,
    tool_name: str,
    tool_call_id: str,
    arguments: Dict[str, Any],
    proposed: Optional[Dict[str, Any]] = None,
    preview: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Snapshot a paused tool call so approve can re-invoke that same tool.

    ``arguments`` must already have passed schema validation. ``proposed`` is
    optional human-facing context (often ``arguments["action"]``). Callers
    execute only ``arguments``, and only through ToolRegistry — never
    ``proposed``, and never as a URL or shell command.

    ``preview`` is an optional redacted :class:`ActionPreview` dict for human
    reviewers. It is stored beside the snapshot and is never used as the
    execute payload or the receipt fingerprint.
    """
    args = arguments if isinstance(arguments, dict) else {}
    proposed_obj = proposed if isinstance(proposed, dict) else {}
    name = tool_name if isinstance(tool_name, str) else ""
    call_id = tool_call_id if isinstance(tool_call_id, str) else ""
    payload: Dict[str, Any] = {
        "v": GATED_PENDING_VERSION,
        "kind": GATED_TOOL_KIND,
        "tool": name,
        "tool_call_id": call_id,
        "arguments": args,
        "proposed": proposed_obj,
    }
    if isinstance(preview, dict) and preview:
        payload["preview"] = preview
    return sanitize_pending_action(payload)


def parse_gated_tool_call(pending: Any) -> Optional[Dict[str, Any]]:
    """Return ``{tool, tool_call_id, arguments}`` for a gated snapshot.

    Returns None for opaque human JSON, non-objects, URLs, and shell-like
    names. This function does not execute anything.
    """
    if not isinstance(pending, dict):
        return None
    if pending.get("_truncated") or pending.get("_dropped_non_object"):
        return None
    if pending.get("kind") != GATED_TOOL_KIND:
        return None
    if pending.get("v") != GATED_PENDING_VERSION:
        return None
    tool = pending.get("tool")
    if not isinstance(tool, str) or _TOOL_NAME_RE.match(tool) is None:
        return None
    args = pending.get("arguments")
    if not isinstance(args, dict):
        return None
    call_id = pending.get("tool_call_id")
    if not isinstance(call_id, str) or not call_id.strip():
        call_id = "hitl_approved"
    else:
        call_id = call_id.strip()[:128]
    return {"tool": tool, "tool_call_id": call_id, "arguments": args}


# Bounded preview of gated arguments. Caps keep pending_action_json small.
_PREVIEW_FIELD_CHARS = 240
_PREVIEW_MAX_FIELDS = 24
_PREVIEW_MAX_LIST = 12
_PREVIEW_MAX_DEPTH = 4
_PREVIEW_SECRET_KEYS = frozenset(
    {
        "api_key",
        "apikey",
        "authorization",
        "cookie",
        "credential",
        "credentials",
        "password",
        "passwd",
        "private_key",
        "secret",
        "session",
        "token",
        "access_token",
        "refresh_token",
        "id_token",
        "x_api_key",
        "x_admin_key",
    }
)
_PREVIEW_SECRET_SUFFIXES = ("_api_key", "_secret", "_token", "_password")
_PREVIEW_REDACTED = "[redacted]"


def _preview_is_secret_key(name: str) -> bool:
    key = str(name).strip().lower().replace("-", "_")
    if key in _PREVIEW_SECRET_KEYS:
        return True
    return any(key.endswith(suffix) for suffix in _PREVIEW_SECRET_SUFFIXES)


def _redact_preview_secrets(obj: Any) -> Any:
    # Lazy import: replay.build_replay_bundle reads this module.
    from proagent_os.harness.replay import redact_secrets

    return redact_secrets(obj)


def _clip_preview_text(text: str, *, limit: int) -> str:
    if len(text) > limit:
        return text[: max(0, limit - 3)] + "..."
    return text


def _bound_preview_value(value: Any, *, depth: int = 0) -> Any:
    """Copy JSON-ish data with secret-like keys masked and strings capped."""
    if depth > _PREVIEW_MAX_DEPTH:
        return {"_truncated": True}
    if isinstance(value, dict):
        bounded: Dict[str, Any] = {}
        for index, (key, item) in enumerate(value.items()):
            if index >= _PREVIEW_MAX_FIELDS:
                bounded["_truncated"] = True
                break
            name = str(key)
            if _preview_is_secret_key(name):
                bounded[name] = _PREVIEW_REDACTED
            else:
                bounded[name] = _bound_preview_value(item, depth=depth + 1)
        return bounded
    if isinstance(value, list):
        items = [
            _bound_preview_value(item, depth=depth + 1) for item in value[:_PREVIEW_MAX_LIST]
        ]
        if len(value) > _PREVIEW_MAX_LIST:
            items.append({"_truncated": True})
        return items
    if isinstance(value, str):
        return _clip_preview_text(value, limit=_PREVIEW_FIELD_CHARS)
    if isinstance(value, (int, float, bool)) or value is None:
        return value
    return _clip_preview_text(str(value), limit=_PREVIEW_FIELD_CHARS)


def sanitize_preview_fields(fields: Any) -> Dict[str, Any]:
    """Redact and bound a preview field map. Always runs ``redact_secrets``."""
    raw = fields if isinstance(fields, dict) else {}
    bounded = _bound_preview_value(raw)
    redacted = _redact_preview_secrets(bounded)
    if not isinstance(redacted, dict):
        return {}
    # Re-bound after redaction so a rewritten JSON string cannot grow past the cap.
    clipped = _bound_preview_value(redacted)
    return clipped if isinstance(clipped, dict) else {}


def normalize_action_preview(
    raw: Any,
    *,
    default_source: str = "schema",
) -> Optional[Dict[str, Any]]:
    """Return a safe preview dict, or ``None`` when ``raw`` is unusable."""
    preview = coerce_action_preview(raw, default_source=default_source)
    if preview is None:
        return None
    summary = preview.summary.strip() if isinstance(preview.summary, str) else ""
    if not summary:
        return None
    redacted_summary = _redact_preview_secrets(summary)
    if not isinstance(redacted_summary, str):
        redacted_summary = str(redacted_summary or "")
    preview.summary = _clip_preview_text(
        redacted_summary, limit=ACTION_PREVIEW_SUMMARY_CHARS
    )
    if preview.risk_level not in ACTION_PREVIEW_RISK_LEVELS:
        preview.risk_level = "medium"
    if preview.source not in ACTION_PREVIEW_SOURCES:
        preview.source = default_source if default_source in ACTION_PREVIEW_SOURCES else "schema"
    preview.fields = sanitize_preview_fields(preview.fields)
    if not isinstance(preview.reversible, bool):
        preview.reversible = None
    return preview.to_dict()


def schema_action_preview(tool: Any, args: Dict[str, Any]) -> Dict[str, Any]:
    """Automatic fallback preview from tool name, description, and args."""
    name = str(getattr(tool, "name", "") or "tool")
    description = str(getattr(tool, "description", "") or "").strip()
    summary = f"Approve {name}"
    if description:
        summary = f"{summary}: {description}"
    built = normalize_action_preview(
        {
            "summary": summary,
            "risk_level": "medium",
            "reversible": None,
            "fields": args if isinstance(args, dict) else {},
            "source": "schema",
        },
        default_source="schema",
    )
    if built is not None:
        return built
    return {
        "summary": _clip_preview_text(f"Approve {name}", limit=ACTION_PREVIEW_SUMMARY_CHARS),
        "risk_level": "medium",
        "reversible": None,
        "fields": {},
        "source": "schema",
    }


async def build_action_preview(
    tool: Any,
    args: Dict[str, Any],
    ctx: Any,
) -> Dict[str, Any]:
    """Build a redacted dry-run preview for a gated HITL pause.

    Calls ``tool.preview`` when the tool overrides it. ``None``, an invalid
    return, or a raised exception falls back to the schema preview. The
    argument object is copied first so a preview cannot mutate the snapshot
    that approve will fingerprint and re-invoke.
    """
    if isinstance(args, dict):
        try:
            snapshot = deepcopy(args)
        except Exception:
            snapshot = dict(args)
    else:
        snapshot = {}
    custom: Any = None
    preview_fn = getattr(tool, "preview", None)
    if callable(preview_fn):
        try:
            custom = preview_fn(snapshot, ctx)
            if hasattr(custom, "__await__"):
                custom = await custom
        except Exception:
            logger.warning(
                "tool_preview_failed name=%s; falling back to schema preview",
                getattr(tool, "name", "") or "",
                exc_info=True,
            )
            custom = None
    if custom is not None:
        normalized = normalize_action_preview(custom, default_source="tool")
        if normalized is not None:
            # Custom hooks still go through the same redaction and caps.
            normalized["source"] = "tool"
            return normalized
    return schema_action_preview(tool, snapshot)


def public_hitl_action_preview(
    pending: Any,
    *,
    status: str = "",
) -> Optional[Dict[str, Any]]:
    """Safe preview for task GET / replay. ``None`` when not awaiting a gated tool.

    Existing paused rows without a ``preview`` field return ``None``. Manual
    pauses have no gated tool, so they also return ``None``. The stored
    preview is re-normalized on read so a malformed blob cannot leak secrets.
    """
    if status and status != STATUS_AWAITING_HUMAN:
        return None
    if not isinstance(pending, dict):
        return None
    if pending.get("kind") != GATED_TOOL_KIND:
        return None
    stored = pending.get("preview")
    if not isinstance(stored, dict) or not stored:
        return None
    return normalize_action_preview(stored, default_source=str(stored.get("source") or "schema"))


def _clip_text(text: str, *, limit: int) -> str:
    if len(text) > limit:
        return text[: max(0, limit - 3)] + "..."
    return text


def _clip_jsonish(value: Any, *, limit: int) -> Any:
    """Keep JSON-serializable data; clip oversized strings."""
    if isinstance(value, str):
        return _clip_text(value, limit=limit)
    if isinstance(value, dict):
        clipped: Dict[str, Any] = {}
        for key, item in value.items():
            clipped[str(key)] = _clip_jsonish(item, limit=limit)
        return clipped
    if isinstance(value, list):
        return [_clip_jsonish(item, limit=limit) for item in value[:64]]
    if isinstance(value, (int, float, bool)) or value is None:
        return value
    return _clip_text(str(value), limit=limit)


def _serialize_tool_call(raw: Any, *, index: int = 0) -> Optional[Dict[str, Any]]:
    """Normalize one tool call to ``{id, name, arguments}``."""
    if raw is None:
        return None
    call_id = ""
    name = ""
    arguments: Any = {}
    if isinstance(raw, dict):
        call_id = str(raw.get("id") or "")
        fn = raw.get("function") if isinstance(raw.get("function"), dict) else {}
        name = str((fn.get("name") if fn else None) or raw.get("name") or "")
        if fn and "arguments" in fn:
            arguments = fn.get("arguments")
        elif "arguments" in raw:
            arguments = raw.get("arguments")
    else:
        call_id = str(getattr(raw, "id", "") or "")
        name = str(getattr(raw, "name", "") or "")
        arguments = getattr(raw, "arguments", {})
        raw_arguments = getattr(raw, "raw_arguments", "") or ""
        if (not isinstance(arguments, dict) or not arguments) and raw_arguments:
            arguments = raw_arguments
    if isinstance(arguments, str):
        try:
            parsed = json.loads(arguments) if arguments.strip() else {}
        except json.JSONDecodeError:
            parsed = {"_raw": arguments}
        arguments = parsed if isinstance(parsed, dict) else {"value": parsed}
    if not isinstance(arguments, dict):
        arguments = {"value": arguments}
    arguments = _clip_jsonish(arguments, limit=SPECIALIST_TOOL_CALL_ARGS_MAX_CHARS)
    if not isinstance(arguments, dict):
        arguments = {}
    encoded_args = json.dumps(arguments, ensure_ascii=False, default=str)
    if len(encoded_args) > SPECIALIST_TOOL_CALL_ARGS_MAX_CHARS:
        arguments = {
            "_truncated": True,
            "preview": encoded_args[: SPECIALIST_TOOL_CALL_ARGS_MAX_CHARS - 32] + "...",
        }
    if not call_id:
        call_id = f"call_{index}"
    return {"id": call_id[:128], "name": name[:64], "arguments": arguments}


def serialize_specialist_message(raw: Any) -> Optional[Dict[str, Any]]:
    """Copy one specialist message into a bounded JSON dict.

    Preserves ``role``, ``content``, ``name``, ``tool_call_id``, and
    ``tool_calls`` (``id`` / ``name`` / ``arguments``). Unknown roles are dropped.
    """
    if raw is None:
        return None
    if isinstance(raw, dict):
        role = str(raw.get("role") or "")
        content = raw.get("content")
        name = raw.get("name")
        tool_call_id = raw.get("tool_call_id")
        tool_calls = raw.get("tool_calls")
    else:
        role = str(getattr(raw, "role", "") or "")
        content = getattr(raw, "content", None)
        name = getattr(raw, "name", None)
        tool_call_id = getattr(raw, "tool_call_id", None)
        tool_calls = getattr(raw, "tool_calls", None)
    if role not in _SPECIALIST_MESSAGE_ROLES:
        return None
    row: Dict[str, Any] = {"role": role}
    if content is None:
        row["content"] = None
    else:
        row["content"] = _clip_text(str(content), limit=SPECIALIST_MESSAGE_CONTENT_MAX_CHARS)
    if isinstance(name, str) and name:
        row["name"] = name[:64]
    if isinstance(tool_call_id, str) and tool_call_id:
        row["tool_call_id"] = tool_call_id[:128]
    if isinstance(tool_calls, list) and tool_calls:
        serialized_calls: List[Dict[str, Any]] = []
        for index, call in enumerate(tool_calls):
            item = _serialize_tool_call(call, index=index)
            if item is not None:
                serialized_calls.append(item)
        if serialized_calls:
            row["tool_calls"] = serialized_calls
    return row


def _message_window_chars(messages: List[Dict[str, Any]]) -> int:
    try:
        return len(json.dumps(messages, ensure_ascii=False, default=str))
    except TypeError:
        return SPECIALIST_MESSAGES_MAX_TOTAL_CHARS + 1


def _assistant_call_ids(message: Dict[str, Any]) -> List[str]:
    ids: List[str] = []
    for call in message.get("tool_calls") or []:
        if isinstance(call, dict) and call.get("id"):
            ids.append(str(call["id"]))
    return ids


def _group_specialist_messages(
    messages: List[Dict[str, Any]],
) -> List[List[Dict[str, Any]]]:
    """Keep assistant tool-call turns with their following tool observations."""
    groups: List[List[Dict[str, Any]]] = []
    index = 0
    total = len(messages)
    while index < total:
        message = messages[index]
        call_ids = _assistant_call_ids(message) if message.get("role") == "assistant" else []
        if call_ids:
            group = [message]
            index += 1
            pending = set(call_ids)
            while index < total and messages[index].get("role") == "tool":
                tool_id = str(messages[index].get("tool_call_id") or "")
                group.append(messages[index])
                if tool_id in pending:
                    pending.discard(tool_id)
                index += 1
                if not pending:
                    break
            groups.append(group)
            continue
        groups.append([message])
        index += 1
    return groups


def _flatten_groups(groups: List[List[Dict[str, Any]]]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for group in groups:
        out.extend(group)
    return out


def _compact_specialist_window(messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Prune bulky observations and fold older groups without splitting pairs."""
    from proagent_os.harness.context_compaction import (
        ContextCompactionPolicy,
        compact_messages,
        dicts_to_llm_messages,
    )

    wire = []
    for row in messages:
        item = dict(row)
        calls = item.get("tool_calls")
        if isinstance(calls, list):
            openai_calls = []
            for call in calls:
                if not isinstance(call, dict):
                    continue
                args = call.get("arguments") if isinstance(call.get("arguments"), dict) else {}
                openai_calls.append(
                    {
                        "id": call.get("id") or "",
                        "type": "function",
                        "function": {
                            "name": call.get("name") or "",
                            "arguments": json.dumps(args, ensure_ascii=False, default=str),
                        },
                    }
                )
            item["tool_calls"] = openai_calls
        wire.append(item)
    policy = ContextCompactionPolicy(
        max_context_chars=SPECIALIST_MESSAGES_MAX_TOTAL_CHARS,
        keep_recent_groups=4,
        max_tool_result_chars=SPECIALIST_MESSAGE_CONTENT_MAX_CHARS,
        preview_chars=240,
        enabled_override=True,
    )
    compacted, _stats = compact_messages(wire, policy)
    restored = []
    for message in dicts_to_llm_messages(compacted):
        serialized = serialize_specialist_message(message)
        if serialized is not None:
            restored.append(serialized)
    return restored or messages


def bound_specialist_messages(raw: Any) -> List[Dict[str, Any]]:
    """Return a bounded specialist window that keeps ``tool_call_id`` pairing.

    Caps message count and per-message content. When the window is still too
    large, reuse boundary-aware compaction so assistant tool-call turns stay
    with their tool observations. The trailing pause turn may still have
    unpaired ``tool_calls``; resume injects those observations.
    """
    if not isinstance(raw, list):
        return []
    messages: List[Dict[str, Any]] = []
    for item in raw:
        serialized = serialize_specialist_message(item)
        if serialized is not None:
            messages.append(serialized)
    if not messages:
        return []
    if (
        len(messages) > SPECIALIST_MESSAGES_MAX_COUNT
        or _message_window_chars(messages) > SPECIALIST_MESSAGES_MAX_TOTAL_CHARS
    ):
        messages = _compact_specialist_window(messages)
    if len(messages) > SPECIALIST_MESSAGES_MAX_COUNT:
        groups = _group_specialist_messages(messages)
        prefix: List[List[Dict[str, Any]]] = []
        rest = list(groups)
        if rest and rest[0] and rest[0][0].get("role") == "system":
            prefix.append(rest.pop(0))
        if rest and rest[0] and rest[0][0].get("role") == "user":
            prefix.append(rest.pop(0))
        kept_tail: List[List[Dict[str, Any]]] = []
        budget = SPECIALIST_MESSAGES_MAX_COUNT - sum(len(group) for group in prefix)
        while rest and budget > 0:
            group = rest.pop()
            if len(group) > budget and kept_tail:
                break
            kept_tail.append(group)
            budget -= len(group)
        kept_tail.reverse()
        messages = _flatten_groups(prefix + kept_tail)
        if len(messages) > SPECIALIST_MESSAGES_MAX_COUNT:
            messages = messages[-SPECIALIST_MESSAGES_MAX_COUNT:]
    if _message_window_chars(messages) > SPECIALIST_MESSAGES_MAX_TOTAL_CHARS:
        messages = _compact_specialist_window(messages)
    return messages


def serialize_specialist_messages(raw: Any) -> List[Dict[str, Any]]:
    """Serialize and bound a live specialist ``LLMMessage`` window."""
    return bound_specialist_messages(raw if isinstance(raw, list) else [])


def deserialize_specialist_messages(raw: Any) -> List[Any]:
    """Rebuild ``LLMMessage`` objects from a stored specialist window."""
    from proagent_os.llm.base import LLMMessage, ToolCall, parse_tool_arguments

    bounded = bound_specialist_messages(raw)
    out: List[Any] = []
    for row in bounded:
        tool_calls = None
        raw_calls = row.get("tool_calls")
        if isinstance(raw_calls, list) and raw_calls:
            tool_calls = []
            for index, call in enumerate(raw_calls):
                if not isinstance(call, dict):
                    continue
                args, raw_args = parse_tool_arguments(call.get("arguments"))
                tool_calls.append(
                    ToolCall(
                        id=str(call.get("id") or f"call_{index}"),
                        name=str(call.get("name") or ""),
                        arguments=args,
                        raw_arguments=raw_args,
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


def specialist_messages_from_checkpoint(checkpoint: Any) -> List[Dict[str, Any]]:
    """Read a bounded ``specialist_messages`` window from a checkpoint."""
    if not isinstance(checkpoint, dict):
        return []
    return bound_specialist_messages(checkpoint.get("specialist_messages"))


def sanitize_checkpoint(raw: Any) -> Dict[str, Any]:
    """Validate / clip orchestrator checkpoint JSON. Never interpret as code."""
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        return {}
    try:
        encoded = json.dumps(raw, ensure_ascii=False, default=str)
    except TypeError:
        return {}
    parsed = json.loads(encoded)
    if not isinstance(parsed, dict):
        return {}
    if "specialist_messages" in parsed:
        bounded = bound_specialist_messages(parsed.get("specialist_messages"))
        if bounded:
            parsed["specialist_messages"] = bounded
        else:
            parsed.pop("specialist_messages", None)
        try:
            encoded = json.dumps(parsed, ensure_ascii=False, default=str)
        except TypeError:
            parsed.pop("specialist_messages", None)
            try:
                encoded = json.dumps(parsed, ensure_ascii=False, default=str)
            except TypeError:
                return {}
    if len(encoded) > _MAX_CHECKPOINT_CHARS:
        # Prefer dropping the optional window over destroying resume state.
        if "specialist_messages" in parsed:
            parsed.pop("specialist_messages", None)
            try:
                encoded = json.dumps(parsed, ensure_ascii=False, default=str)
            except TypeError:
                return {"v": CHECKPOINT_VERSION, "_truncated": True}
        if len(encoded) > _MAX_CHECKPOINT_CHARS:
            return {"v": CHECKPOINT_VERSION, "_truncated": True}
    return parsed


def normalize_approval_scope(raw: Any) -> str:
    """Return ``once``, ``run``, or ``session``. Unknown values fall back to ``once``."""
    if isinstance(raw, str) and raw in APPROVAL_SCOPES:
        return raw
    return APPROVAL_SCOPE_ONCE


def normalize_approved_tools(raw: Any) -> List[str]:
    """Deduplicated, sorted tool names granted for this run.

    ``request_run_approval`` is never kept. Invalid names are dropped.
    """
    if not isinstance(raw, list):
        return []
    names: List[str] = []
    seen: set[str] = set()
    for item in raw:
        if not isinstance(item, str):
            continue
        name = item.strip()
        if _TOOL_NAME_RE.match(name) is None:
            continue
        if name == REQUEST_RUN_APPROVAL_TOOL:
            continue
        if name in seen:
            continue
        seen.add(name)
        names.append(name)
        if len(names) >= _MAX_APPROVED_TOOLS:
            break
    names.sort()
    return names


def approved_tools_from_checkpoint(checkpoint: Any) -> List[str]:
    """Read run-scoped grants from ``hitl_checkpoint_json``."""
    if not isinstance(checkpoint, dict):
        return []
    return normalize_approved_tools(checkpoint.get("approved_tools"))


def public_approved_tools(checkpoint: Any) -> List[str]:
    """Safe GET summary: tool names only, never arguments or secrets."""
    return approved_tools_from_checkpoint(checkpoint)


def grant_run_approval(
    existing: Any,
    *,
    pending: Any,
    checkpoint: Any,
    scope: str,
) -> List[str]:
    """Add this pause's gated tool when the reviewer chose ``scope="run"`` or ``session``.

    Manual pauses (no gated snapshot) ignore ``scope="run"`` and ``session``.
    The grant is the exact ``pending_action.tool`` name, and only when it
    matches the checkpoint. ``request_run_approval`` is never added.
    ``session`` also records the tool on this run so later calls in the
    current task skip a second pause.
    """
    approved = normalize_approved_tools(existing)
    chosen = normalize_approval_scope(scope)
    if chosen not in {APPROVAL_SCOPE_RUN, APPROVAL_SCOPE_SESSION}:
        return approved
    parsed = parse_gated_tool_call(pending)
    if parsed is None:
        return approved
    tool = parsed["tool"]
    if tool == REQUEST_RUN_APPROVAL_TOOL:
        return approved
    if isinstance(checkpoint, dict):
        ckpt_tool = checkpoint.get("tool_name")
        if isinstance(ckpt_tool, str) and ckpt_tool and ckpt_tool != tool:
            return approved
    if tool not in approved:
        approved.append(tool)
        approved.sort()
    return approved


def checkpoint_with_approved_tools(
    checkpoint: Any, approved_tools: Any
) -> Dict[str, Any]:
    """Copy a checkpoint and store normalized ``approved_tools`` when non-empty."""
    ckpt = dict(checkpoint) if isinstance(checkpoint, dict) else {}
    tools = normalize_approved_tools(approved_tools)
    if tools:
        ckpt["approved_tools"] = tools
    else:
        ckpt.pop("approved_tools", None)
    return ckpt


def leftover_checkpoint_after_run(approved_tools: Any) -> Dict[str, Any]:
    """Checkpoint remnant after complete: grants only, not resumable."""
    tools = normalize_approved_tools(approved_tools)
    if not tools:
        return {}
    return {"approved_tools": tools}


def run_grant_covers(tool_name: str, approved_tools: Any) -> bool:
    """True when a later call to ``tool_name`` may skip the HITL pause."""
    if not isinstance(tool_name, str) or not tool_name:
        return False
    if tool_name == REQUEST_RUN_APPROVAL_TOOL:
        return False
    return tool_name in normalize_approved_tools(approved_tools)


class HitlExecuteBlocked(Exception):
    """Fail-closed: a gated tool must not be invoked.

    The usual case is an in-flight (``started``) execute receipt. The side
    effect might already have run. While the task is still ``awaiting_human``,
    callers may invoke again only after an explicit ``reexecute=true``.
    A task already in ``running`` with a ``started`` receipt is never
    re-executed from this exception; cancel it instead.
    """

    def __init__(self, message: str, *, receipt_id: str = "") -> None:
        super().__init__(message)
        self.receipt_id = receipt_id


def execute_fingerprint(task_id: str, tool_name: str, arguments: Dict[str, Any]) -> tuple[str, str]:
    """Return ``(args_hash, fingerprint)`` for one gated execute.

    The fingerprint is ``sha256`` of canonical JSON ``{task_id, tool, args_hash}``.
    ``args_hash`` is ``sha256`` of the arguments with sorted keys. Raw arguments
    are not part of the receipt identity. Key order does not change the hash.
    """
    canonical_args = json.dumps(
        arguments if isinstance(arguments, dict) else {},
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        default=str,
    )
    args_hash = hashlib.sha256(canonical_args.encode("utf-8")).hexdigest()
    material = json.dumps(
        {"args_hash": args_hash, "task_id": task_id, "tool": tool_name},
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )
    fingerprint = hashlib.sha256(material.encode("utf-8")).hexdigest()
    return args_hash, fingerprint


def observation_snippet(payload: Dict[str, Any]) -> str:
    """JSON observation stored on the receipt. Clipped so one row stays small.

    The snippet is what a later resume re-injects. It is data, not a URL or
    a shell command.
    """
    encoded = dumps(payload)
    if len(encoded) <= _MAX_OBSERVATION_CHARS:
        return encoded
    error = payload.get("error")
    error_text = error if isinstance(error, str) else ""
    if len(error_text) > 500:
        error_text = error_text[:497] + "..."
    preview = dumps(payload.get("output"))
    clipped: Dict[str, Any] = {
        "ok": bool(payload.get("ok")),
        "error": error_text or None,
        "output": {"_truncated": True, "preview": preview[:3500]},
        "observation_truncated": True,
    }
    encoded = dumps(clipped)
    if len(encoded) <= _MAX_OBSERVATION_CHARS:
        return encoded
    clipped["output"] = {"_truncated": True, "preview": preview[:1000]}
    return dumps(clipped)


# Operator read model for hitl_execute_receipts. Not used by claim/invoke.
FINGERPRINT_PREFIX_LEN = 12
PUBLIC_RECEIPT_LIMIT = 50
_PUBLIC_OBSERVATION_CHARS = 1000
_PUBLIC_ERROR_CHARS = 500
_PUBLIC_STRING_CHARS = 240
_PUBLIC_OBJECT_KEYS = 40
_PUBLIC_LIST_ITEMS = 20
_REDACTED = "[redacted]"
_SECRET_KEYS = frozenset(
    {
        "api_key",
        "apikey",
        "args",
        "arguments",
        "authorization",
        "cookie",
        "credential",
        "credentials",
        "password",
        "passwd",
        "private_key",
        "raw_args",
        "raw_arguments",
        "secret",
        "session",
        "token",
        "access_token",
        "refresh_token",
        "id_token",
    }
)
_SECRET_KEY_SUFFIXES = ("_api_key", "_secret", "_token", "_password")
_SECRET_VALUE_RE = re.compile(
    r"(?i)("
    r"sk-[A-Za-z0-9_\-]{8,}|"
    r"pk_[A-Za-z0-9_\-]{8,}|"
    r"ghp_[A-Za-z0-9]{8,}|"
    r"github_pat_[A-Za-z0-9_]{8,}|"
    r"xox[baprs]-[A-Za-z0-9\-]+|"
    r"AKIA[0-9A-Z]{16}|"
    r"Bearer\s+\S+"
    r")"
)


def _is_secret_key(name: str) -> bool:
    key = name.strip().lower().replace("-", "_")
    if key in _SECRET_KEYS:
        return True
    return any(key.endswith(suffix) for suffix in _SECRET_KEY_SUFFIXES)


def _redact_public_text(text: str, *, limit: int) -> str:
    cleaned = _SECRET_VALUE_RE.sub(_REDACTED, text)
    if len(cleaned) > limit:
        return cleaned[: limit - 3] + "..."
    return cleaned


def _redact_public_value(value: Any, *, depth: int = 0) -> Any:
    """Copy JSON-ish data with secret-like keys and token-shaped strings removed."""
    if depth > 8:
        return {"_truncated": True}
    if isinstance(value, dict):
        redacted: Dict[str, Any] = {}
        for index, (key, item) in enumerate(value.items()):
            if index >= _PUBLIC_OBJECT_KEYS:
                redacted["_truncated"] = True
                break
            name = str(key)
            if _is_secret_key(name):
                redacted[name] = _REDACTED
            else:
                redacted[name] = _redact_public_value(item, depth=depth + 1)
        return redacted
    if isinstance(value, list):
        items = [
            _redact_public_value(item, depth=depth + 1)
            for item in value[:_PUBLIC_LIST_ITEMS]
        ]
        if len(value) > _PUBLIC_LIST_ITEMS:
            items.append({"_truncated": True})
        return items
    if isinstance(value, str):
        return _redact_public_text(value, limit=_PUBLIC_STRING_CHARS)
    if isinstance(value, (int, float, bool)) or value is None:
        return value
    return _redact_public_text(str(value), limit=_PUBLIC_STRING_CHARS)


def _public_observation(raw: str) -> tuple[Any, bool]:
    parsed = loads(raw or "", {})
    if not isinstance(parsed, (dict, list)):
        parsed = {}
    redacted = _redact_public_value(parsed)
    encoded = dumps(redacted)
    if len(encoded) <= _PUBLIC_OBSERVATION_CHARS:
        return redacted, False
    preview = encoded[:400]
    ok = redacted.get("ok") if isinstance(redacted, dict) else None
    err = None
    if isinstance(redacted, dict) and isinstance(redacted.get("error"), str):
        err = redacted["error"]
    return {
        "ok": ok,
        "error": err,
        "output": {"_truncated": True, "preview": preview},
    }, True


def public_execute_receipt(row: Dict[str, Any]) -> Dict[str, Any]:
    """Safe summary of one ``hitl_execute_receipts`` row.

    Includes the tool name, a fingerprint prefix, ``args_hash``, status, and
    timestamps. The raw argument object is not a column and is not added here.
    The full fingerprint is omitted. Observation and error are capped, and
    secret-like values are replaced with ``[redacted]``.
    """
    observation, truncated = _public_observation(str(row.get("observation_json") or ""))
    tool_call_id = _redact_public_text(str(row.get("tool_call_id") or ""), limit=128)
    fingerprint = str(row.get("fingerprint") or "")
    return {
        "id": str(row.get("id") or ""),
        "tool_name": str(row.get("tool_name") or "")[:64],
        "tool_call_id": tool_call_id,
        "fingerprint_prefix": fingerprint[:FINGERPRINT_PREFIX_LEN],
        "args_hash": str(row.get("args_hash") or ""),
        "status": str(row.get("status") or ""),
        "created_at": str(row.get("created_at") or ""),
        "updated_at": str(row.get("updated_at") or ""),
        "error": _redact_public_text(str(row.get("error") or ""), limit=_PUBLIC_ERROR_CHARS),
        "observation": observation,
        "observation_truncated": truncated,
    }


def public_execute_receipts(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Summaries, oldest first. Keeps the latest ``PUBLIC_RECEIPT_LIMIT`` rows."""
    if len(rows) > PUBLIC_RECEIPT_LIMIT:
        rows = rows[-PUBLIC_RECEIPT_LIMIT:]
    return [public_execute_receipt(row) for row in rows]


def checkpoint_is_resumable(checkpoint: Any) -> bool:
    """True when checkpoint carries enough state to continue after approve."""
    if not isinstance(checkpoint, dict):
        return False
    if checkpoint.get("v") != CHECKPOINT_VERSION:
        return False
    if checkpoint.get("_truncated"):
        return False
    if not checkpoint.get("conversation_id"):
        return False
    if not isinstance(checkpoint.get("input_text"), str):
        return False
    if not isinstance(checkpoint.get("plan"), dict):
        return False
    return True


def _clip_reason(reason: str) -> str:
    text = (reason or "").strip() or "human_approval_required"
    if len(text) > _MAX_REASON_LEN:
        return text[: _MAX_REASON_LEN - 3] + "..."
    return text


class TaskHitlService:
    """Pause / resume / reject helpers for the ``tasks`` row."""

    def __init__(self) -> None:
        self.db = get_db()

    def get_task(self, tenant_id: str, task_id: str) -> Optional[Dict[str, Any]]:
        row = self.db.fetchone(
            "SELECT * FROM tasks WHERE id=? AND tenant_id=?",
            (task_id, tenant_id),
        )
        if not row:
            return None
        return self._decode(row)

    def pause_task(
        self,
        tenant_id: str,
        task_id: str,
        *,
        reason: str,
        pending_action: Optional[Dict[str, Any]] = None,
        actor: str = "",
        trace_extra: Optional[Dict[str, Any]] = None,
        plan: Any = None,
        partial_result: str = "",
        checkpoint: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """running → awaiting_human. Stores reason + sanitized pending action."""
        row = self._require(tenant_id, task_id)
        current = row["status"]
        if current == STATUS_AWAITING_HUMAN:
            return row
        if current != STATUS_RUNNING:
            raise ValueError(
                f"cannot pause task in status {current!r}; expected {STATUS_RUNNING!r}"
            )
        reason_s = _clip_reason(reason)
        pending = sanitize_pending_action(pending_action or {})
        ckpt = sanitize_checkpoint(checkpoint or {})
        trace = list(row.get("trace") or [])
        hitl_event = event(
            LoopPhase.HITL,
            action="pause",
            reason=reason_s,
            pending_action_keys=sorted(pending.keys()),
            actor=actor or "",
            has_checkpoint=checkpoint_is_resumable(ckpt),
            **(trace_extra or {}),
        )
        trace.append(hitl_event)
        now = utcnow()
        fields: Dict[str, Any] = {
            "status": STATUS_AWAITING_HUMAN,
            "pause_reason": reason_s,
            "pending_action_json": dumps(pending),
            "hitl_checkpoint_json": dumps(ckpt),
            "hitl_decision": "",
            "hitl_decided_at": "",
            "trace_json": dumps(trace),
            "updated_at": now,
        }
        if plan is not None:
            fields["plan_json"] = dumps(plan)
        if partial_result:
            fields["result"] = partial_result
        self.db.update("tasks", fields, "id=? AND tenant_id=?", (task_id, tenant_id))
        logger.info(
            "task_hitl_pause task_id=%s tenant_id=%s reason=%s checkpoint=%s",
            task_id,
            tenant_id,
            reason_s[:120],
            checkpoint_is_resumable(ckpt),
        )
        paused = self._require(tenant_id, task_id)
        try:
            from proagent_os.harness.webhooks import (
                EVENT_HITL_PAUSED,
                dispatch_task_lifecycle,
            )

            dispatch_task_lifecycle(
                tenant_id,
                EVENT_HITL_PAUSED,
                paused,
                extra={"pause_reason": paused.get("pause_reason") or reason_s},
            )
        except Exception:
            logger.exception(
                "webhook hitl.paused dispatch failed task_id=%s tenant_id=%s",
                task_id,
                tenant_id,
            )
        return paused

    def resume_task(
        self,
        tenant_id: str,
        task_id: str,
        *,
        actor: str = "",
        note: str = "",
        reopen: bool = False,
    ) -> Dict[str, Any]:
        """Approve a paused run.

        * ``reopen=False`` (default for direct service calls): awaiting_human →
          completed (legacy stub; used when mid-loop continue is off or there is
          no checkpoint).
        * ``reopen=True``: awaiting_human → running so the orchestrator can
          continue remaining plan steps with the human decision injected.
        """
        row = self._require(tenant_id, task_id)
        if row["status"] == "canceled":
            raise ValueError("cannot resume a canceled task")
        if row["status"] != STATUS_AWAITING_HUMAN:
            raise ValueError(
                f"cannot resume task in status {row['status']!r}; "
                f"expected {STATUS_AWAITING_HUMAN!r}"
            )
        trace = list(row.get("trace") or [])
        if reopen:
            decision_note = (note or "").strip() or "approved; continuing run after HITL"
            next_status = STATUS_RUNNING
            stub = False
        else:
            decision_note = (note or "").strip() or "approved; run marked completed (HITL stub)"
            next_status = STATUS_COMPLETED
            stub = True
        trace.append(
            event(
                LoopPhase.HITL,
                action="resume",
                decision=DECISION_APPROVED,
                actor=actor or "",
                note=decision_note,
                stub=stub,
                reopen=reopen,
            )
        )
        prior = (row.get("result") or "").strip()
        # When reopening, keep partial result for continue; when stub-completing,
        # append the HITL note for auditors.
        if reopen:
            result_text = prior
        else:
            result_text = (
                f"{prior}\n\n[HITL] {decision_note}".strip()
                if prior
                else f"[HITL] {decision_note}"
            )
        now = utcnow()
        fields: Dict[str, Any] = {
            "status": next_status,
            "hitl_decision": DECISION_APPROVED,
            "hitl_decided_at": now,
            "result": result_text,
            "trace_json": dumps(trace),
            "updated_at": now,
        }
        if not reopen:
            # Clear checkpoint once the stub path finishes.
            fields["hitl_checkpoint_json"] = dumps(
                leftover_checkpoint_after_run(
                    approved_tools_from_checkpoint(row.get("hitl_checkpoint"))
                )
            )
        self.db.update(
            "tasks",
            fields,
            "id=? AND tenant_id=?",
            (task_id, tenant_id),
        )
        logger.info(
            "task_hitl_resume task_id=%s tenant_id=%s actor=%s reopen=%s permission=task.decide",
            task_id,
            tenant_id,
            actor or "",
            reopen,
        )
        resumed = self._require(tenant_id, task_id)
        try:
            from proagent_os.observability.prometheus import record_hitl_decision

            record_hitl_decision("approved")
        except Exception:
            pass
        try:
            from proagent_os.harness.webhooks import (
                EVENT_HITL_RESUMED,
                EVENT_TASK_COMPLETED,
                dispatch_task_lifecycle,
            )

            dispatch_task_lifecycle(
                tenant_id,
                EVENT_HITL_RESUMED,
                resumed,
                extra={"reopen": bool(reopen), "hitl_decision": "approved"},
            )
            if not reopen:
                dispatch_task_lifecycle(
                    tenant_id,
                    EVENT_TASK_COMPLETED,
                    resumed,
                    extra={"hitl": "stub", "hitl_decision": "approved"},
                )
        except Exception:
            logger.exception(
                "webhook hitl.resumed dispatch failed task_id=%s tenant_id=%s",
                task_id,
                tenant_id,
            )
        return resumed

    def store_approved_tools(
        self,
        tenant_id: str,
        task_id: str,
        approved_tools: Any,
        *,
        checkpoint: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Persist run-scoped grants on the open checkpoint. Does not invoke."""
        row = self._require(tenant_id, task_id)
        base = checkpoint if isinstance(checkpoint, dict) else (row.get("hitl_checkpoint") or {})
        ckpt = sanitize_checkpoint(checkpoint_with_approved_tools(base, approved_tools))
        self.db.update(
            "tasks",
            {"hitl_checkpoint_json": dumps(ckpt), "updated_at": utcnow()},
            "id=? AND tenant_id=?",
            (task_id, tenant_id),
        )
        return ckpt

    def clear_checkpoint(self, tenant_id: str, task_id: str) -> None:
        """Drop resume checkpoint after a successful continue or cancel."""
        self.db.update(
            "tasks",
            {"hitl_checkpoint_json": dumps({}), "updated_at": utcnow()},
            "id=? AND tenant_id=?",
            (task_id, tenant_id),
        )

    def get_execute_receipt(self, tenant_id: str, fingerprint: str) -> Optional[Dict[str, Any]]:
        """Return the receipt for this fingerprint, scoped to the tenant.

        A fingerprint that exists for another tenant fails closed. That row is
        not returned and the caller must not invoke.
        """
        row = self.db.fetchone(
            "SELECT * FROM hitl_execute_receipts WHERE fingerprint=?",
            (fingerprint,),
        )
        if not row:
            return None
        if row["tenant_id"] != tenant_id:
            raise HitlExecuteBlocked(
                "Execute receipt tenant does not match this task. Refusing to run the gated tool.",
                receipt_id=str(row.get("id") or ""),
            )
        return row

    def list_execute_receipts(self, tenant_id: str, task_id: str) -> List[Dict[str, Any]]:
        return self.db.fetchall(
            "SELECT * FROM hitl_execute_receipts WHERE tenant_id=? AND task_id=? "
            "ORDER BY created_at",
            (tenant_id, task_id),
        )

    def list_execute_receipts_many(
        self, keys: List[tuple[str, str]]
    ) -> Dict[str, List[Dict[str, Any]]]:
        """Raw rows for many tasks. Read-only; does not claim or invoke.

        ``keys`` are ``(tenant_id, task_id)``. A row is included only when
        both match, so a receipt stored under another tenant is dropped.
        Grouped by task id, oldest first. One indexed query per chunk.
        """
        grouped: Dict[str, List[Dict[str, Any]]] = {}
        allowed = set()
        task_ids: List[str] = []
        seen = set()
        for tenant_id, task_id in keys:
            allowed.add((tenant_id, task_id))
            grouped.setdefault(task_id, [])
            if task_id not in seen:
                seen.add(task_id)
                task_ids.append(task_id)
        if not task_ids:
            return grouped
        chunk_size = 200
        for start in range(0, len(task_ids), chunk_size):
            chunk = task_ids[start : start + chunk_size]
            placeholders = ", ".join("?" for _ in chunk)
            rows = self.db.fetchall(
                "SELECT * FROM hitl_execute_receipts WHERE task_id IN ("
                + placeholders
                + ") ORDER BY created_at",
                tuple(chunk),
            )
            for row in rows:
                pair = (row.get("tenant_id"), row.get("task_id"))
                if pair not in allowed:
                    continue
                grouped[str(row.get("task_id"))].append(row)
        return grouped

    def claim_execute_receipt(
        self,
        *,
        tenant_id: str,
        task_id: str,
        tool_call_id: str,
        tool_name: str,
        args_hash: str,
        fingerprint: str,
    ) -> tuple[Dict[str, Any], bool]:
        """Insert ``started`` or return the row that already owns ``fingerprint``.

        The bool is True only when this call inserted the row. Callers invoke
        only when they created it, or when the operator explicitly re-approves
        an existing ``started`` row. The insert commits before ``invoke``.
        """
        existing = self.get_execute_receipt(tenant_id, fingerprint)
        if existing is not None:
            return existing, False
        now = utcnow()
        receipt_id = new_id("rx")
        try:
            self.db.insert(
                "hitl_execute_receipts",
                {
                    "id": receipt_id,
                    "tenant_id": tenant_id,
                    "task_id": task_id,
                    "tool_call_id": tool_call_id,
                    "tool_name": tool_name,
                    "args_hash": args_hash,
                    "fingerprint": fingerprint,
                    "status": RECEIPT_STARTED,
                    "observation_json": "{}",
                    "error": "",
                    "created_at": now,
                    "updated_at": now,
                },
            )
        except sqlite3.IntegrityError:
            raced = self.get_execute_receipt(tenant_id, fingerprint)
            if raced is None:
                raise
            return raced, False
        stored = self.get_execute_receipt(tenant_id, fingerprint)
        if stored is None:
            raise HitlExecuteBlocked(
                "Execute receipt was not stored. Refusing to run the gated tool.",
            )
        return stored, True

    def finish_execute_receipt(
        self,
        receipt_id: str,
        *,
        status: str,
        observation: Dict[str, Any],
        error: str = "",
    ) -> None:
        """Record the outcome. This is the durable 'tool is done' write.

        ``succeeded`` means ``invoke`` returned ok. ``failed`` means it returned
        an error after the tool was entered (or schema failed after the claim).
        Leaving the row ``started`` is reserved for a crash before this update.
        """
        if status not in (RECEIPT_SUCCEEDED, RECEIPT_FAILED):
            raise ValueError("execute receipt finish status must be succeeded or failed")
        err = error or ""
        if len(err) > _MAX_RECEIPT_ERROR_CHARS:
            err = err[: _MAX_RECEIPT_ERROR_CHARS - 3] + "..."
        self.db.update(
            "hitl_execute_receipts",
            {
                "status": status,
                "observation_json": observation_snippet(observation),
                "error": err,
                "updated_at": utcnow(),
            },
            "id=?",
            (receipt_id,),
        )

    def resolve_execute_receipt(
        self,
        *,
        tenant_id: str,
        task_id: str,
        tool_call_id: str,
        tool_name: str,
        arguments: Dict[str, Any],
        reexecute: bool,
    ) -> Dict[str, Any]:
        """Claim or reuse the receipt for this pause.

        Returns ``{action, receipt, observation}``. ``action`` is ``invoke`` or
        ``reuse``. ``started`` without ``reexecute`` raises
        :class:`HitlExecuteBlocked` and does not invoke.

        Policy:

        * no row — insert ``started``, caller invokes, then ``finish``
        * ``succeeded`` or ``failed`` — reuse the stored observation; never invoke
          again, including when ``reexecute`` is true
        * ``started`` — fail closed unless ``reexecute`` (explicit re-approve).
          That second invoke may duplicate a side effect that ran before the
          crash. It updates the same row; it does not insert another one.
        """
        args_hash, fingerprint = execute_fingerprint(task_id, tool_name, arguments)
        receipt, created = self.claim_execute_receipt(
            tenant_id=tenant_id,
            task_id=task_id,
            tool_call_id=tool_call_id,
            tool_name=tool_name,
            args_hash=args_hash,
            fingerprint=fingerprint,
        )
        status = receipt.get("status")
        if status in (RECEIPT_SUCCEEDED, RECEIPT_FAILED):
            observation = loads(receipt.get("observation_json") or "", None)
            if not isinstance(observation, dict):
                raise HitlExecuteBlocked(
                    f"Gated tool {tool_name!r} has a {status} execute receipt "
                    f"({receipt.get('id')}) with no reusable observation. "
                    "Refusing to run the side effect again.",
                    receipt_id=str(receipt.get("id") or ""),
                )
            if reexecute:
                logger.info(
                    "hitl_execute_reexecute_ignored task_id=%s tool=%s status=%s",
                    task_id,
                    tool_name,
                    status,
                )
            return {"action": "reuse", "receipt": receipt, "observation": observation}
        if status == RECEIPT_STARTED and (created or reexecute):
            if reexecute and not created:
                logger.warning(
                    "hitl_execute_reexecute task_id=%s tool=%s receipt_id=%s",
                    task_id,
                    tool_name,
                    receipt.get("id") or "",
                )
            return {"action": "invoke", "receipt": receipt, "observation": None}
        if status == RECEIPT_STARTED:
            receipt_id = str(receipt.get("id") or "")
            raise HitlExecuteBlocked(
                f"Gated tool {tool_name!r} has an in-flight execute receipt ({receipt_id}) "
                "with status 'started'. The outcome was not recorded, so the side effect "
                "is not run again. The task stays awaiting_human. "
                'POST /resume with {"reexecute": true} to explicitly re-approve another '
                "attempt; that may duplicate the side effect. A succeeded receipt is never "
                "run again.",
                receipt_id=receipt_id,
            )
        raise HitlExecuteBlocked(
            f"Gated tool {tool_name!r} has an execute receipt with unexpected status "
            f"{status!r}. Refusing to run the side effect.",
            receipt_id=str(receipt.get("id") or ""),
        )

    def peek_execute_receipt(
        self,
        *,
        tenant_id: str,
        task_id: str,
        tool_name: str,
        arguments: Dict[str, Any],
    ) -> Optional[Dict[str, Any]]:
        """Read the receipt for this fingerprint. Does not insert or update."""
        _args_hash, fingerprint = execute_fingerprint(task_id, tool_name, arguments)
        return self.get_execute_receipt(tenant_id, fingerprint)

    def receipt_observation(self, receipt: Dict[str, Any]) -> Dict[str, Any]:
        """Decode a finished receipt's observation. Does not invoke.

        ``started`` and a non-object snippet fail closed. Callers decide
        whether ``reexecute`` is still appropriate; this method never runs
        the tool.
        """
        status = receipt.get("status")
        receipt_id = str(receipt.get("id") or "")
        tool_name = str(receipt.get("tool_name") or "")
        if status == RECEIPT_STARTED:
            raise HitlExecuteBlocked(
                f"Gated tool {tool_name!r} has an in-flight execute receipt ({receipt_id}) "
                "with status 'started'. The outcome was not recorded, so the side effect "
                "is not run again.",
                receipt_id=receipt_id,
            )
        if status not in (RECEIPT_SUCCEEDED, RECEIPT_FAILED):
            raise HitlExecuteBlocked(
                f"Gated tool {tool_name!r} has an execute receipt with unexpected status "
                f"{status!r}. Refusing to run the side effect.",
                receipt_id=receipt_id,
            )
        observation = loads(receipt.get("observation_json") or "", None)
        if not isinstance(observation, dict):
            raise HitlExecuteBlocked(
                f"Gated tool {tool_name!r} has a {status} execute receipt "
                f"({receipt_id}) with no reusable observation. "
                "Refusing to run the side effect again.",
                receipt_id=receipt_id,
            )
        return observation

    def reject_task(
        self,
        tenant_id: str,
        task_id: str,
        *,
        actor: str = "",
        note: str = "",
    ) -> Dict[str, Any]:
        """Cancel without executing.

        ``awaiting_human`` → ``cancelled`` (the pause decision).

        ``running`` with an open HITL checkpoint → ``cancelled`` as well.
        That is the force-cancel for a continue that died after approve, or
        for a ``running`` task whose execute receipt is still ``started``.
        A ``running`` task with no checkpoint is unchanged and rejected with
        ``ValueError``. This method never calls a tool.
        """
        self._require(tenant_id, task_id)
        with hold_hitl_lease(task_id) as lease:
            row = self._require(tenant_id, task_id)
            stuck_continue = row["status"] == STATUS_RUNNING and checkpoint_is_resumable(
                row.get("hitl_checkpoint")
            )
            if row["status"] == "canceled":
                raise ValueError("cannot reject a canceled task")
            if row["status"] != STATUS_AWAITING_HUMAN and not stuck_continue:
                raise ValueError(
                    f"cannot reject task in status {row['status']!r}; "
                    f"expected {STATUS_AWAITING_HUMAN!r}"
                )
            require_hitl_lease(lease)
            trace = list(row.get("trace") or [])
            decision_note = (note or "").strip() or "rejected; run cancelled"
            trace.append(
                event(
                    LoopPhase.HITL,
                    action="reject",
                    decision=DECISION_REJECTED,
                    actor=actor or "",
                    note=decision_note,
                    stub=True,
                    stuck_running=stuck_continue,
                )
            )
            prior = (row.get("result") or "").strip()
            result_text = (
                f"{prior}\n\n[HITL] {decision_note}".strip()
                if prior
                else f"[HITL] {decision_note}"
            )
            now = utcnow()
            self.db.update(
                "tasks",
                {
                    "status": STATUS_CANCELLED,
                    "hitl_decision": DECISION_REJECTED,
                    "hitl_decided_at": now,
                    "result": result_text,
                    "trace_json": dumps(trace),
                    "hitl_checkpoint_json": dumps({}),
                    "updated_at": now,
                },
                "id=? AND tenant_id=?",
                (task_id, tenant_id),
            )
            logger.info(
                "task_hitl_reject task_id=%s tenant_id=%s actor=%s permission=task.decide "
                "fence_token=%s",
                task_id,
                tenant_id,
                actor or "",
                lease.fence_token,
            )
            rejected = self._require(tenant_id, task_id)
            try:
                from proagent_os.harness.webhooks import (
                    EVENT_HITL_REJECTED,
                    dispatch_task_lifecycle,
                )

                dispatch_task_lifecycle(
                    tenant_id,
                    EVENT_HITL_REJECTED,
                    rejected,
                    extra={"hitl_decision": "rejected"},
                )
            except Exception:
                logger.exception(
                    "webhook hitl.rejected dispatch failed task_id=%s tenant_id=%s",
                    task_id,
                    tenant_id,
                )
            try:
                from proagent_os.observability.prometheus import record_hitl_decision

                record_hitl_decision("rejected")
            except Exception:
                pass
            return rejected

    def _require(self, tenant_id: str, task_id: str) -> Dict[str, Any]:
        row = self.get_task(tenant_id, task_id)
        if not row:
            raise KeyError("task not found")
        return row

    def _decode(self, row: Dict[str, Any]) -> Dict[str, Any]:
        out = dict(row)
        out["plan"] = loads(out.pop("plan_json", "[]"), [])
        out["trace"] = loads(out.pop("trace_json", "[]"), [])
        out["pending_action"] = loads(out.pop("pending_action_json", "{}"), {})
        out["hitl_checkpoint"] = loads(out.pop("hitl_checkpoint_json", "{}"), {})
        return out


class RunPaused(Exception):
    """Raised inside the orchestrator when a tool requires human approval."""

    def __init__(
        self,
        *,
        reason: str,
        pending_action: Dict[str, Any],
        agent_id: str = "",
        tool_name: str = "",
        tool_call_id: str = "",
        step_index: int = 0,
        step_goal: str = "",
        specialist_messages: Optional[List[Any]] = None,
    ) -> None:
        self.reason = reason
        self.pending_action = pending_action
        self.agent_id = agent_id
        self.tool_name = tool_name
        self.tool_call_id = tool_call_id
        self.step_index = step_index
        self.step_goal = step_goal
        self.specialist_messages = list(specialist_messages or [])
        super().__init__(reason)
