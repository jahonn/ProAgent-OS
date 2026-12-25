"""Unit and integration tests for boundary-aware context compaction."""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

import pytest

from proagent_os.db import get_db, new_id, utcnow
from proagent_os.harness.context_compaction import (
    COMPACTED_STEPS_PREFIX,
    CompactionStats,
    ContextCompactionPolicy,
    assert_tool_call_pairing,
    compact_messages,
    group_atomic_messages,
    total_chars,
)
from proagent_os.harness.loop import LoopPhase
from proagent_os.llm.base import LLMResponse, ToolCall
from proagent_os.services import get_services


def _policy(**kwargs: Any) -> ContextCompactionPolicy:
    defaults = dict(
        max_context_chars=800,
        keep_recent_groups=2,
        max_tool_result_chars=80,
        preview_chars=40,
    )
    defaults.update(kwargs)
    return ContextCompactionPolicy(**defaults)


def _assistant_tool(call_id: str, name: str, content: Optional[str] = None) -> Dict[str, Any]:
    return {
        "role": "assistant",
        "content": content,
        "tool_calls": [
            {
                "id": call_id,
                "type": "function",
                "function": {"name": name, "arguments": "{}"},
            }
        ],
    }


def _tool(call_id: str, name: str, content: str) -> Dict[str, Any]:
    return {"role": "tool", "tool_call_id": call_id, "name": name, "content": content}


def _loop_messages(
    *,
    rounds: int = 5,
    tool_chars: int = 200,
    extra_tools_on_first: int = 0,
    chinese: bool = False,
    non_json: bool = False,
) -> List[Dict[str, Any]]:
    blob = ("资料检索结果" if chinese else "tool-output-") + ("Z" * tool_chars)
    msgs: List[Dict[str, Any]] = [
        {"role": "system", "content": "You are the researcher specialist."},
        {"role": "user", "content": "Overall task: find conversion facts\nYour goal: gather evidence"},
    ]
    for i in range(rounds):
        call_id = f"call_{i}"
        msgs.append(_assistant_tool(call_id, "kb_search"))
        if non_json:
            payload = blob + f"-{i}"
        else:
            payload = json.dumps(
                {"ok": True, "output": {"hits": [blob + f"-{i}"]}, "error": None},
                ensure_ascii=False,
            )
        msgs.append(_tool(call_id, "kb_search", payload))
        if i == 0 and extra_tools_on_first:
            # First assistant turn requested extra tools; rewrite that group.
            extra_calls = [
                {
                    "id": call_id,
                    "type": "function",
                    "function": {"name": "kb_search", "arguments": "{}"},
                }
            ]
            for j in range(extra_tools_on_first):
                extra_id = f"call_{i}_extra_{j}"
                extra_calls.append(
                    {
                        "id": extra_id,
                        "type": "function",
                        "function": {"name": "clock", "arguments": "{}"},
                    }
                )
                extra_payload = json.dumps(
                    {"ok": j % 2 == 0, "output": blob, "error": None if j % 2 == 0 else "clock_failed"},
                    ensure_ascii=False,
                )
                msgs.append(_tool(extra_id, "clock", extra_payload))
            msgs[-2 - extra_tools_on_first]["tool_calls"] = extra_calls
    return msgs


def test_disabled_is_noop_and_preserves_exact_messages():
    msgs = _loop_messages(rounds=4, tool_chars=400)
    original = json.dumps(msgs, ensure_ascii=False)
    out, stats = compact_messages(msgs, ContextCompactionPolicy(max_context_chars=0))
    assert stats.compacted is False
    assert stats.pruned_tool_results == 0
    assert stats.compacted_groups == 0
    assert stats.chars_saved == 0
    assert out == msgs
    assert json.dumps(msgs, ensure_ascii=False) == original
    # Returned list is a copy, not the caller's objects.
    out[0]["content"] = "mutated"
    assert msgs[0]["content"] != "mutated"


def test_tier1_prunes_only_old_bulky_tool_results():
    msgs = _loop_messages(rounds=5, tool_chars=300)
    policy = _policy(max_context_chars=50_000, keep_recent_groups=2, max_tool_result_chars=80)
    out, stats = compact_messages(msgs, policy)
    assert stats.compacted is True
    assert stats.pruned_tool_results >= 1
    assert stats.compacted_groups == 0
    assert_tool_call_pairing(out) is None

    groups = group_atomic_messages(out)
    # prefix: system + first user; tail: last 2 groups kept verbatim
    recent_tools = [m for g in groups[-2:] for m in g if m.get("role") == "tool"]
    assert recent_tools
    for tool in recent_tools:
        parsed = json.loads(tool["content"])
        assert parsed.get("pruned") is not True
        assert parsed.get("ok") is True

    old_tools = [
        m
        for g in groups[2:-2]
        for m in g
        if m.get("role") == "tool"
    ]
    assert old_tools
    for tool in old_tools:
        stub = json.loads(tool["content"])
        assert stub["pruned"] is True
        assert stub["tool_call_id"] == tool["tool_call_id"]
        assert stub["name"] == "kb_search"
        assert stub["original_chars"] > 80
        assert stub["ok"] is True
        assert "preview" in stub
        assert tool["tool_call_id"]
        assert tool["name"] == "kb_search"


def test_tier1_preserves_error_status_hint():
    msgs = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "goal"},
        _assistant_tool("call_err", "file_read"),
        _tool(
            "call_err",
            "file_read",
            json.dumps({"ok": False, "output": None, "error": "not_found", "detail": "X" * 200}),
        ),
        _assistant_tool("call_ok", "clock"),
        _tool("call_ok", "clock", json.dumps({"ok": True, "output": {"utc": "now"}})),
    ]
    policy = _policy(max_context_chars=50_000, keep_recent_groups=1, max_tool_result_chars=40)
    out, stats = compact_messages(msgs, policy)
    assert stats.pruned_tool_results == 1
    stub = json.loads(out[3]["content"])
    assert stub["pruned"] is True
    assert stub["ok"] is False
    assert stub["error"] == "not_found"
    assert out[3]["tool_call_id"] == "call_err"
    # Recent clock result stays verbatim.
    assert json.loads(out[-1]["content"])["ok"] is True
    assert json.loads(out[-1]["content"]).get("pruned") is not True


def test_tier2_folds_middle_groups_without_splitting_tool_pairs():
    msgs = _loop_messages(rounds=6, tool_chars=250)
    policy = _policy(max_context_chars=900, keep_recent_groups=2, max_tool_result_chars=60)
    out, stats = compact_messages(msgs, policy)
    assert stats.compacted is True
    assert stats.compacted_groups >= 1
    assert stats.chars_after < stats.chars_before
    assert out[0]["role"] == "system"
    assert out[0]["content"].startswith("You are the researcher")
    assert out[1]["role"] == "user"
    assert "find conversion facts" in out[1]["content"]
    summaries = [m for m in out if str(m.get("content") or "").startswith(COMPACTED_STEPS_PREFIX)]
    assert len(summaries) == 1
    assert summaries[0]["role"] == "user"
    assert "kb_search" in summaries[0]["content"]
    pairing_error = assert_tool_call_pairing(out)
    assert pairing_error is None, pairing_error
    # Recent groups remain atomic and verbatim (tool results not pruned).
    recent_tools = [m for m in out if m.get("role") == "tool"]
    assert recent_tools
    for tool in recent_tools[-2:]:
        parsed = json.loads(tool["content"])
        assert parsed.get("pruned") is not True
        assert parsed.get("ok") is True
    # No orphaned tool rows and no dangling assistant tool_calls.
    roles = [m["role"] for m in out]
    assert "system" in roles
    assert roles[0] == "system"


def test_idempotent_second_pass_does_not_rewrap():
    msgs = _loop_messages(rounds=6, tool_chars=250)
    policy = _policy(max_context_chars=900, keep_recent_groups=2, max_tool_result_chars=60)
    first, stats1 = compact_messages(msgs, policy)
    second, stats2 = compact_messages(first, policy)
    assert stats1.compacted is True
    assert second == first
    assert stats2.pruned_tool_results == 0
    assert stats2.compacted_groups == 0
    summaries = [m for m in second if str(m.get("content") or "").startswith(COMPACTED_STEPS_PREFIX)]
    assert len(summaries) == 1
    assert summaries[0]["content"].count(COMPACTED_STEPS_PREFIX) == 1
    for msg in second:
        if msg.get("role") != "tool":
            continue
        parsed = json.loads(msg["content"]) if str(msg["content"]).startswith("{") else None
        if parsed and parsed.get("pruned") is True:
            assert "preview" in parsed
            # Preview itself is not a nested stub JSON wrap of a previous stub.
            assert '"pruned":true' not in str(parsed.get("preview"))


def test_empty_messages():
    out, stats = compact_messages([], _policy())
    assert out == []
    assert stats.compacted is False
    assert stats.chars_before == 0


def test_only_system_and_user_never_dropped():
    msgs = [
        {"role": "system", "content": "sys " + ("S" * 400)},
        {"role": "user", "content": "goal " + ("G" * 400)},
    ]
    out, stats = compact_messages(msgs, _policy(max_context_chars=50))
    assert out[0]["role"] == "system"
    assert out[1]["role"] == "user"
    assert out[0]["content"] == msgs[0]["content"]
    assert out[1]["content"] == msgs[1]["content"]
    assert stats.compacted_groups == 0


def test_multiple_consecutive_tool_results_stay_grouped():
    msgs = _loop_messages(rounds=4, tool_chars=180, extra_tools_on_first=2)
    groups = group_atomic_messages(msgs)
    first_tool_group = groups[2]
    assert first_tool_group[0]["role"] == "assistant"
    assert len(first_tool_group[0]["tool_calls"]) == 3
    assert [m["role"] for m in first_tool_group[1:]] == ["tool", "tool", "tool"]
    policy = _policy(max_context_chars=700, keep_recent_groups=1, max_tool_result_chars=50)
    out, stats = compact_messages(msgs, policy)
    assert stats.compacted is True
    pairing_error = assert_tool_call_pairing(out)
    assert pairing_error is None, pairing_error
    # Recent group still has the last assistant + its tool.
    assert out[-2]["role"] == "assistant"
    assert out[-1]["role"] == "tool"


def test_non_json_tool_outputs_and_unicode():
    msgs = _loop_messages(rounds=5, tool_chars=120, chinese=True, non_json=True)
    policy = _policy(max_context_chars=50_000, keep_recent_groups=2, max_tool_result_chars=40)
    out, stats = compact_messages(msgs, policy)
    assert stats.pruned_tool_results >= 1
    pruned = [
        json.loads(m["content"])
        for m in out
        if m.get("role") == "tool" and '"pruned":true' in str(m.get("content"))
    ]
    assert pruned
    assert "资料检索结果" in pruned[0]["preview"] or "…" in pruned[0]["preview"]
    assert pruned[0]["original_chars"] > 40
    pairing_error = assert_tool_call_pairing(out)
    assert pairing_error is None, pairing_error

    tight = _policy(max_context_chars=500, keep_recent_groups=2, max_tool_result_chars=40)
    folded, stats2 = compact_messages(msgs, tight)
    assert stats2.compacted is True
    assert folded[0]["role"] == "system"
    assert folded[1]["role"] == "user"
    assert assert_tool_call_pairing(folded) is None


def test_does_not_mutate_nested_tool_calls():
    msgs = _loop_messages(rounds=3, tool_chars=200)
    snapshot = json.dumps(msgs, ensure_ascii=False, sort_keys=True)
    compact_messages(msgs, _policy(max_context_chars=400, keep_recent_groups=1))
    assert json.dumps(msgs, ensure_ascii=False, sort_keys=True) == snapshot


def test_settings_default_disabled_and_invalid_values_clamp(monkeypatch):
    from proagent_os.config import get_settings

    monkeypatch.delenv("PROAGENT_CONTEXT_COMPACT_MAX_CHARS", raising=False)
    monkeypatch.delenv("PROAGENT_CONTEXT_COMPACT_ENABLED", raising=False)
    monkeypatch.delenv("PROAGENT_CONTEXT_COMPACT_MAX_TOKENS", raising=False)
    monkeypatch.delenv("PROAGENT_CONTEXT_COMPACT_TOKENIZER", raising=False)
    get_settings.cache_clear()
    settings = get_settings()
    assert settings.context_compact_enabled is False
    assert settings.context_compact_max_chars == 0
    assert settings.context_compact_max_tokens == 0
    assert settings.context_compact_keep_recent_groups == 4
    assert settings.context_compact_max_tool_result_chars == 2000
    assert settings.context_compact_preview_chars == 240
    assert settings.context_compact_tokenizer == "auto"

    monkeypatch.setenv("PROAGENT_CONTEXT_COMPACT_MAX_CHARS", "-12")
    monkeypatch.setenv("PROAGENT_CONTEXT_COMPACT_KEEP_RECENT_GROUPS", "0")
    monkeypatch.setenv("PROAGENT_CONTEXT_COMPACT_MAX_TOOL_RESULT_CHARS", "nope")
    monkeypatch.setenv("PROAGENT_CONTEXT_COMPACT_PREVIEW_CHARS", "")
    get_settings.cache_clear()
    settings = get_settings()
    assert settings.context_compact_max_chars == 0
    assert settings.context_compact_keep_recent_groups == 1
    assert settings.context_compact_max_tool_result_chars == 2000
    assert settings.context_compact_preview_chars == 240


def _tenant() -> str:
    tid = new_id("ten")
    get_db().insert(
        "tenants",
        {
            "id": tid,
            "name": "Context Compact Co",
            "api_key": "pk_ctx",
            "goals": "Test compaction",
            "constraints": "",
            "tone": "professional",
            "created_at": utcnow(),
        },
    )
    return tid


class _CapturingLoopLLM:
    """Planner/aggregator stay deterministic; specialist issues many bulky tool rounds."""

    def __init__(self, *, specialist_tool_rounds: int = 6) -> None:
        self.specialist_tool_rounds = specialist_tool_rounds
        self.specialist_round = 0
        self.captured: List[List[Dict[str, Any]]] = []

    async def chat(self, messages, *, tools=None, tool_choice=None, **kwargs):
        wire = []
        for m in messages:
            if hasattr(m, "to_openai"):
                wire.append(m.to_openai())
            else:
                wire.append(dict(m))
        role_hint = ""
        for m in messages:
            role = m.role if hasattr(m, "role") else m.get("role")
            content = m.content if hasattr(m, "content") else m.get("content")
            if role == "system":
                role_hint = (content or "").lower()
                break
        if not tools:
            if "planner" in role_hint:
                return LLMResponse(
                    content=json.dumps(
                        {
                            "steps": [
                                {
                                    "agent": "researcher",
                                    "goal": "Gather bulky knowledge",
                                    "tools": ["kb_search"],
                                }
                            ],
                            "summary": "Research only.",
                        }
                    ),
                    model="capture-planner",
                )
            return LLMResponse(content="Aggregated compacted run.", model="capture-agg")

        self.captured.append(wire)
        self.specialist_round += 1
        if self.specialist_round <= self.specialist_tool_rounds:
            call_id = f"call_loop_{self.specialist_round}"
            return LLMResponse(
                content=None,
                model="capture-specialist",
                tool_calls=[
                    ToolCall(
                        id=call_id,
                        name="kb_search",
                        arguments={"query": "conversion", "top_k": 5},
                        raw_arguments='{"query":"conversion","top_k":5}',
                    )
                ],
            )
        return LLMResponse(content="Research complete after compacted tool rounds.", model="capture-specialist")


@pytest.mark.asyncio
async def test_harness_loop_sends_bounded_paired_messages(monkeypatch):
    # Budget sits above the pinned specialist system prompt + two recent
    # bulky tool groups, and below an unbounded 6-round history.
    monkeypatch.setenv("PROAGENT_CONTEXT_COMPACT_MAX_CHARS", "5600")
    monkeypatch.setenv("PROAGENT_CONTEXT_COMPACT_KEEP_RECENT_GROUPS", "2")
    monkeypatch.setenv("PROAGENT_CONTEXT_COMPACT_MAX_TOOL_RESULT_CHARS", "240")
    monkeypatch.setenv("PROAGENT_CONTEXT_COMPACT_PREVIEW_CHARS", "80")
    monkeypatch.setenv("PROAGENT_MAX_TOOL_ROUNDS", "8")
    from proagent_os.config import get_settings
    from proagent_os.llm.factory import reset_llm_cache
    from proagent_os.services import reset_services

    get_settings.cache_clear()
    reset_llm_cache()
    reset_services()

    tid = _tenant()
    svc = get_services()
    bulky = "Conversion evidence paragraph. " + ("数据" * 80) + ("X" * 400)
    svc.kb.ingest_text(tid, "manual", "Bulky notes", bulky)
    llm = _CapturingLoopLLM(specialist_tool_rounds=6)
    svc.orchestrator.llm = llm
    svc.orchestrator.max_tool_rounds = 8

    result = await svc.orchestrator.run_task(tid, "Why is conversion low?")
    assert result["status"] == "completed"
    assert llm.captured, "specialist loop never called the LLM"
    assert len(llm.captured) >= 4

    sent_chars = []
    for i, wire in enumerate(llm.captured):
        pairing_error = assert_tool_call_pairing(wire)
        assert pairing_error is None, f"turn {i}: {pairing_error}"
        assert wire[0]["role"] == "system"
        assert any(m.get("role") == "user" for m in wire)
        chars = total_chars(wire)
        sent_chars.append(chars)
        # Later turns stay near the configured budget. Pinned system +
        # recent verbatim tool groups may slightly exceed the budget.
        if i >= 3:
            assert chars <= 5600 + 1500, f"turn {i} sent {chars} chars"

    # Compacted windows stop growing linearly with tool rounds.
    assert sent_chars[-1] < sent_chars[2] + 4000
    # History grew across rounds, but the window sent to the model did not
    # keep every bulky observation verbatim.
    later = llm.captured[-1]
    later_contents = [str(m.get("content") or "") for m in later]
    pruned_tools = []
    for msg in later:
        if msg.get("role") != "tool":
            continue
        raw = str(msg.get("content") or "")
        if raw.startswith("{"):
            parsed = json.loads(raw)
            if parsed.get("pruned") is True:
                pruned_tools.append(parsed)
    assert any(c.startswith(COMPACTED_STEPS_PREFIX) for c in later_contents) or pruned_tools
    context_events = [
        t
        for t in result["trace"]
        if t.get("phase") == LoopPhase.COMPACTION.value and t.get("kind") == "context"
    ]
    assert context_events
    assert any(int(t.get("chars_saved") or 0) > 0 for t in context_events)
    # Pairing of every captured tool_call_id that is still present.
    for wire in llm.captured:
        open_ids = []
        for msg in wire:
            if msg.get("role") == "assistant" and msg.get("tool_calls"):
                open_ids = [tc.get("id") for tc in msg["tool_calls"]]
            elif msg.get("role") == "tool":
                assert msg.get("tool_call_id") in open_ids or not open_ids
                if msg.get("tool_call_id") in open_ids:
                    open_ids.remove(msg.get("tool_call_id"))
        assert open_ids == []


def test_stats_fields_present():
    stats = CompactionStats(
        compacted=False,
        pruned_tool_results=0,
        compacted_groups=0,
        chars_before=10,
        chars_after=10,
        chars_saved=0,
    )
    assert stats.chars_saved == 0
