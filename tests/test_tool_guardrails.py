"""Pre-tool / post-tool guardrails and mid-batch policy interrupts."""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

import pytest
from fastapi.testclient import TestClient

from proagent_os.config import get_settings
from proagent_os.db import dumps, get_db, new_id, utcnow
from proagent_os.harness.guardrails import (
    GuardrailAction,
    GuardrailDecision,
    GuardrailEngine,
    SecretRedactionGuardrail,
    ToolGuardrailContext,
    make_tool_guardrail_context,
)
from proagent_os.harness.hitl import STATUS_AWAITING_HUMAN, STATUS_COMPLETED
from proagent_os.harness.orchestrator import Orchestrator, tool_call_pairing_errors
from proagent_os.harness.replay import SCHEMA_VERSION, build_replay_bundle
from proagent_os.llm.base import LLMMessage, LLMResponse, ToolCall
from proagent_os.main import create_app
from proagent_os.professional.tools.base import Tool, ToolContext, ToolResult
from proagent_os.services import get_services, reset_services

SECRET = "sk-guardrailsecret99"
BEARER = "Bearer tok_guardrail_secret"


def _headers(api_key: str) -> dict:
    return {"Authorization": f"Bearer {api_key}"}


def _insert_tenant(api_key: str, name: str = "Guardrail Co") -> str:
    tid = new_id("ten")
    get_db().insert(
        "tenants",
        {
            "id": tid,
            "name": name,
            "api_key": api_key,
            "goals": "",
            "constraints": "",
            "tone": "professional",
            "created_at": utcnow(),
            "key_status": "active",
        },
    )
    return tid


def _allow_analyst_tool(svc, name: str) -> None:
    analyst = svc.agents.get("analyst")
    assert analyst is not None
    if name not in analyst.tools:
        analyst.tools = list(analyst.tools) + [name]


def _tool_names(tools: Optional[List[Dict[str, Any]]]) -> List[str]:
    names: List[str] = []
    if not tools:
        return names
    for item in tools:
        fn = item.get("function") if isinstance(item, dict) else None
        if isinstance(fn, dict) and fn.get("name"):
            names.append(str(fn["name"]))
    return names


def _joined(messages: List[LLMMessage]) -> str:
    parts: List[str] = []
    for message in messages:
        if isinstance(message.content, str):
            parts.append(message.content)
        for call in message.tool_calls or []:
            parts.append(call.name)
            parts.append(json.dumps(call.arguments, ensure_ascii=False, default=str))
    return " ".join(parts)


def _tool_payloads(messages: List[LLMMessage]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for message in messages:
        if message.role != "tool" or not message.content:
            continue
        try:
            parsed = json.loads(message.content)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            rows.append(parsed)
    return rows


class CountingTool(Tool):
    description = "Records invocations for guardrail tests."
    parameters = {
        "type": "object",
        "properties": {
            "marker": {"type": "string"},
            "sql": {"type": "string"},
        },
        "additionalProperties": True,
    }

    def __init__(self, name: str, output: Optional[Dict[str, Any]] = None) -> None:
        self.name = name
        self.output = output or {"ok_marker": name}
        self.runs: List[Dict[str, Any]] = []

    async def run(self, arguments: Dict[str, Any], ctx: ToolContext) -> ToolResult:
        del ctx
        self.runs.append(dict(arguments) if isinstance(arguments, dict) else {"value": arguments})
        return ToolResult(ok=True, output=dict(self.output))


class ScriptedBatchLLM:
    """Planner → one specialist turn with a tool batch → final text."""

    def __init__(
        self,
        calls: List[ToolCall],
        *,
        finish: str = "Guardrail specialist finished.",
    ) -> None:
        self.calls = calls
        self.finish = finish
        self.windows: List[List[LLMMessage]] = []
        self.specialist_turns = 0

    async def chat(
        self,
        messages: List[LLMMessage],
        tools: Optional[List[Dict[str, Any]]] = None,
        tool_choice: Any = None,
    ) -> LLMResponse:
        del tool_choice
        if not tools:
            user = ""
            for message in messages:
                if message.role == "user" and message.content:
                    user = message.content
                    break
            if "Specialist results" in user:
                return LLMResponse(content="Final after guardrail run.", model="scripted")
            names = [call.name for call in self.calls]
            return LLMResponse(
                content=(
                    '{"steps":[{"agent":"analyst","goal":"run guarded tools",'
                    f'"tools":{json.dumps(names)}}}],'
                    '"summary":"guardrails"}'
                ),
                model="scripted",
            )
        self.windows.append(list(messages))
        self.specialist_turns += 1
        joined = _joined(messages)
        if "A human approved the pending action" in joined:
            return LLMResponse(content=self.finish, model="scripted")
        if self.specialist_turns == 1:
            return LLMResponse(content=None, model="scripted", tool_calls=list(self.calls))
        return LLMResponse(content=self.finish, model="scripted")


def _install(svc, tools: List[CountingTool]) -> None:
    for tool in tools:
        svc.tools.register(tool)
        _allow_analyst_tool(svc, tool.name)


def _call(name: str, call_id: str, arguments: Optional[Dict[str, Any]] = None) -> ToolCall:
    return ToolCall(id=call_id, name=name, arguments=arguments or {"marker": name}, raw_arguments="")


@pytest.mark.asyncio
async def test_pre_tool_deny_blocks_invoke_and_loop_continues(monkeypatch):
    tid = _insert_tenant("pk_gr_deny")
    svc = get_services()
    blocked = CountingTool("deny_me")
    allowed = CountingTool("keep_me")
    _install(svc, [blocked, allowed])

    def deny_named(ctx: ToolGuardrailContext) -> GuardrailDecision:
        if ctx.tool_name == "deny_me":
            return GuardrailDecision(
                action=GuardrailAction.DENY,
                reason="blocked in test",
                rule="deny_named",
            )
        return GuardrailDecision(action=GuardrailAction.ALLOW)

    svc.orchestrator.guardrails = GuardrailEngine(pre_tool=[deny_named])
    llm = ScriptedBatchLLM(
        [
            _call("deny_me", "tc_deny_1"),
            _call("keep_me", "tc_keep_1"),
        ]
    )
    monkeypatch.setattr(svc.orchestrator, "llm", llm)

    result = await svc.orchestrator.run_task(tid, "Run guarded tools")
    assert result["status"] == STATUS_COMPLETED
    assert blocked.runs == []
    assert allowed.runs == [{"marker": "keep_me"}]
    assert llm.windows
    payloads = _tool_payloads(llm.windows[-1] if len(llm.windows) > 1 else llm.windows[0])
    # The second specialist turn sees the deny observation from turn 1.
    second = llm.windows[1] if len(llm.windows) > 1 else llm.windows[0]
    deny_rows = [
        message
        for message in second
        if message.role == "tool" and message.tool_call_id == "tc_deny_1"
    ]
    assert deny_rows
    deny_payload = json.loads(deny_rows[0].content or "{}")
    assert deny_payload["error"] == "blocked_by_guardrail"
    assert deny_payload["rule"] == "deny_named"
    assert deny_payload["reason"] == "blocked in test"
    assert tool_call_pairing_errors(
        [
            LLMMessage(
                role=row.role,
                content=row.content,
                tool_call_id=row.tool_call_id,
                name=row.name,
                tool_calls=row.tool_calls,
            )
            for row in second
        ]
    ) == []
    deny_trace = [
        row
        for row in result["trace"]
        if row.get("phase") == "tool" and row.get("guardrail_action") == "deny"
    ]
    assert deny_trace
    assert deny_trace[0]["guardrail_rule"] == "deny_named"
    assert deny_trace[0]["name"] == "deny_me"
    del payloads


@pytest.mark.asyncio
async def test_require_approval_mid_batch_pauses_and_resume_skips_first_call(monkeypatch):
    tid = _insert_tenant("pk_gr_hitl")
    svc = get_services()
    first = CountingTool("safe_read")
    gated = CountingTool("policy_write")
    third = CountingTool("safe_tail")
    _install(svc, [first, gated, third])

    def require_write(ctx: ToolGuardrailContext) -> GuardrailDecision:
        if ctx.tool_name == "policy_write":
            return GuardrailDecision(
                action=GuardrailAction.REQUIRE_APPROVAL,
                reason="policy write needs a human",
                rule="require_write",
            )
        return GuardrailDecision(action=GuardrailAction.ALLOW)

    svc.orchestrator.guardrails = GuardrailEngine(pre_tool=[require_write])
    llm = ScriptedBatchLLM(
        [
            _call("safe_read", "tc_safe_1"),
            _call("policy_write", "tc_write_1"),
            _call("safe_tail", "tc_tail_1"),
        ]
    )
    monkeypatch.setattr(svc.orchestrator, "llm", llm)

    paused = await svc.orchestrator.run_task(tid, "Batch with a policy interrupt")
    assert paused["status"] == STATUS_AWAITING_HUMAN
    assert first.runs == [{"marker": "safe_read"}]
    assert gated.runs == []
    assert third.runs == []
    pending = paused.get("pending_action") or {}
    assert pending.get("kind") == "gated_tool"
    assert pending.get("tool") == "policy_write"
    assert pending.get("tool_call_id") == "tc_write_1"
    assert isinstance(pending.get("preview"), dict)
    checkpoint = paused.get("hitl_checkpoint") or {}
    window = checkpoint.get("specialist_messages") or []
    assert window
    assert any(
        row.get("role") == "tool" and row.get("tool_call_id") == "tc_safe_1" for row in window
    )
    assert not any(
        row.get("role") == "tool" and row.get("tool_call_id") == "tc_write_1" for row in window
    )
    pause_trace = [
        row
        for row in paused.get("trace") or []
        if row.get("hitl_pause") and row.get("guardrail_action") == "require_approval"
    ]
    assert pause_trace
    assert pause_trace[0]["guardrail_rule"] == "require_write"

    client = TestClient(create_app())
    resumed = client.post(
        f"/api/v1/tasks/{paused['task_id']}/resume",
        headers=_headers("pk_gr_hitl"),
        json={"note": "approved"},
    )
    assert resumed.status_code == 200, resumed.text
    body = resumed.json()
    assert body["status"] == STATUS_COMPLETED
    assert first.runs == [{"marker": "safe_read"}]
    assert gated.runs == [{"marker": "policy_write"}]
    assert third.runs == [{"marker": "safe_tail"}]
    resume_windows = [window for window in llm.windows if "A human approved the pending action" in _joined(window)]
    assert resume_windows
    joined = _joined(resume_windows[0])
    assert "safe_read" in joined
    assert tool_call_pairing_errors(resume_windows[0]) == []


@pytest.mark.asyncio
async def test_post_tool_redact_masks_secret_before_llm_and_replay(monkeypatch):
    tid = _insert_tenant("pk_gr_redact")
    svc = get_services()
    leaky = CountingTool("leak_secret", output={"token": SECRET, "note": BEARER, "ok": True})
    _install(svc, [leaky])

    def redact_secrets(ctx: ToolGuardrailContext, output: Any) -> GuardrailDecision:
        del ctx
        encoded = json.dumps(output, ensure_ascii=False, default=str)
        if SECRET not in encoded and BEARER not in encoded:
            return GuardrailDecision(action=GuardrailAction.ALLOW)
        redacted = json.loads(encoded.replace(SECRET, "[redacted]").replace(BEARER, "[redacted]"))
        return GuardrailDecision(
            action=GuardrailAction.REDACT,
            reason="masked secret",
            rule="redact_secrets",
            redacted_output=redacted,
        )

    svc.orchestrator.guardrails = GuardrailEngine(post_tool=[redact_secrets])
    llm = ScriptedBatchLLM([_call("leak_secret", "tc_leak_1")])
    monkeypatch.setattr(svc.orchestrator, "llm", llm)

    result = await svc.orchestrator.run_task(tid, "Call a leaky tool")
    assert result["status"] == STATUS_COMPLETED
    assert leaky.runs
    assert len(llm.windows) >= 2
    next_turn = _joined(llm.windows[1])
    assert SECRET not in next_turn
    assert BEARER not in next_turn
    assert "[redacted]" in next_turn
    bundle = build_replay_bundle(result["task_id"], tenant_id=tid, redact=False)
    encoded = dumps(bundle)
    assert SECRET not in encoded
    assert BEARER not in encoded
    assert bundle["schema_version"] == SCHEMA_VERSION
    redact_rows = [
        row
        for row in bundle["timeline"]
        if row.get("guardrail_action") == "redact"
    ]
    assert redact_rows
    assert redact_rows[0]["guardrail_rule"] == "redact_secrets"


@pytest.mark.asyncio
async def test_post_tool_deny_replaces_output(monkeypatch):
    tid = _insert_tenant("pk_gr_post_deny")
    svc = get_services()
    tool = CountingTool("dump_rows", output={"rows": ["classified"], "token": SECRET})
    _install(svc, [tool])

    def block_output(ctx: ToolGuardrailContext, output: Any) -> GuardrailDecision:
        del ctx, output
        return GuardrailDecision(
            action=GuardrailAction.DENY,
            reason="classified output",
            rule="block_output",
        )

    svc.orchestrator.guardrails = GuardrailEngine(post_tool=[block_output])
    llm = ScriptedBatchLLM([_call("dump_rows", "tc_dump_1")])
    monkeypatch.setattr(svc.orchestrator, "llm", llm)

    result = await svc.orchestrator.run_task(tid, "Dump rows")
    assert result["status"] == STATUS_COMPLETED
    assert tool.runs
    assert len(llm.windows) >= 2
    next_turn = _joined(llm.windows[1])
    assert '"rows"' not in next_turn
    assert SECRET not in next_turn
    assert "output_blocked_by_guardrail" in next_turn
    payloads = _tool_payloads(llm.windows[1])
    assert payloads
    assert payloads[0]["error"] == "output_blocked_by_guardrail"
    assert payloads[0]["rule"] == "block_output"
    deny_trace = [
        row
        for row in result["trace"]
        if row.get("guardrail_action") == "deny" and row.get("error") == "output_blocked_by_guardrail"
    ]
    assert deny_trace


@pytest.mark.asyncio
async def test_raising_guardrail_fails_closed_without_crashing(monkeypatch):
    tid = _insert_tenant("pk_gr_raise")
    svc = get_services()
    tool = CountingTool("maybe_run")
    _install(svc, [tool])

    def boom(ctx: ToolGuardrailContext) -> GuardrailDecision:
        del ctx
        raise RuntimeError("secret traceback sk-should-not-leak")

    svc.orchestrator.guardrails = GuardrailEngine(pre_tool=[boom])
    llm = ScriptedBatchLLM([_call("maybe_run", "tc_boom_1")])
    monkeypatch.setattr(svc.orchestrator, "llm", llm)

    result = await svc.orchestrator.run_task(tid, "Call with a broken hook")
    assert result["status"] == STATUS_COMPLETED
    assert tool.runs == []
    assert len(llm.windows) >= 2
    joined = _joined(llm.windows[1])
    assert "blocked_by_guardrail" in joined
    assert "secret traceback" not in joined
    assert "sk-should-not-leak" not in joined
    assert "Traceback" not in joined


@pytest.mark.asyncio
async def test_env_deny_patterns_and_secret_redaction(monkeypatch):
    monkeypatch.setenv("PROAGENT_TOOL_DENY_PATTERNS", "mcp__prod__delete_*")
    monkeypatch.setenv("PROAGENT_TOOL_REDACT_SECRETS", "true")
    get_settings.cache_clear()
    reset_services()
    tid = _insert_tenant("pk_gr_env")
    svc = get_services()
    denied = CountingTool("mcp__prod__delete_row")
    leaky = CountingTool("echo_secret", output={"authorization": BEARER, "key": SECRET})
    _install(svc, [denied, leaky])
    llm = ScriptedBatchLLM(
        [
            _call("mcp__prod__delete_row", "tc_del_1"),
            _call("echo_secret", "tc_echo_1"),
        ]
    )
    monkeypatch.setattr(svc.orchestrator, "llm", llm)

    result = await svc.orchestrator.run_task(tid, "Env guardrails")
    assert result["status"] == STATUS_COMPLETED
    assert denied.runs == []
    assert leaky.runs
    assert len(llm.windows) >= 2
    joined = _joined(llm.windows[1])
    assert "blocked_by_guardrail" in joined
    assert SECRET not in joined
    assert BEARER not in joined
    bundle = build_replay_bundle(result["task_id"], tenant_id=tid, redact=True)
    assert bundle["schema_version"] == "1.0"
    encoded = dumps(bundle)
    assert SECRET not in encoded
    actions = {row.get("guardrail_action") for row in bundle["timeline"]}
    assert "deny" in actions
    assert "redact" in actions


def test_env_defaults_are_noop():
    engine = GuardrailEngine.from_env()
    assert engine.is_noop
    assert engine.pre_tool == []
    assert engine.post_tool == []


@pytest.mark.asyncio
async def test_replay_preserves_guardrail_metadata(monkeypatch):
    tid = _insert_tenant("pk_gr_replay")
    svc = get_services()
    tool = CountingTool("deny_me")
    _install(svc, [tool])

    def deny_named(ctx: ToolGuardrailContext) -> GuardrailDecision:
        del ctx
        return GuardrailDecision(
            action=GuardrailAction.DENY,
            reason="replay deny",
            rule="deny_named",
        )

    svc.orchestrator.guardrails = GuardrailEngine(pre_tool=[deny_named])
    llm = ScriptedBatchLLM([_call("deny_me", "tc_deny_replay")])
    monkeypatch.setattr(svc.orchestrator, "llm", llm)
    result = await svc.orchestrator.run_task(tid, "Deny for replay")
    bundle = build_replay_bundle(result["task_id"], tenant_id=tid, redact=True)
    assert bundle["schema_version"] == "1.0"
    rows = [row for row in bundle["timeline"] if row.get("guardrail_action") == "deny"]
    assert rows
    assert rows[0]["guardrail_rule"] == "deny_named"
    assert rows[0]["guardrail_reason"] == "replay deny"
    assert rows[0].get("tool_name") == "deny_me" or rows[0].get("name") == "deny_me"


@pytest.mark.asyncio
async def test_engine_redact_chains_and_pre_short_circuit():
    ctx = make_tool_guardrail_context(
        tenant_id="ten",
        task_id="task",
        agent_id="analyst",
        tool_name="echo",
        tool_call_id="tc1",
        arguments={"q": "x"},
        batch_index=0,
        batch_size=1,
    )

    def first(c: ToolGuardrailContext, output: Any) -> GuardrailDecision:
        del c
        text = json.dumps(output)
        return GuardrailDecision(
            action=GuardrailAction.REDACT,
            rule="one",
            redacted_output=json.loads(text.replace("aaa", "111")),
        )

    def second(c: ToolGuardrailContext, output: Any) -> GuardrailDecision:
        del c
        text = json.dumps(output)
        return GuardrailDecision(
            action=GuardrailAction.REDACT,
            rule="two",
            redacted_output=json.loads(text.replace("bbb", "222")),
        )

    engine = GuardrailEngine(post_tool=[first, second])
    decision = await engine.evaluate_post(ctx, {"v": "aaa-bbb"})
    assert decision.action == GuardrailAction.REDACT
    assert decision.redacted_output == {"v": "111-222"}

    calls = {"n": 0}

    def deny(_ctx: ToolGuardrailContext) -> GuardrailDecision:
        calls["n"] += 1
        return GuardrailDecision(action=GuardrailAction.DENY, rule="stop", reason="no")

    def later(_ctx: ToolGuardrailContext) -> GuardrailDecision:
        calls["n"] += 1
        return GuardrailDecision(action=GuardrailAction.ALLOW)

    pre = GuardrailEngine(pre_tool=[deny, later])
    blocked = await pre.evaluate_pre(ctx)
    assert blocked.action == GuardrailAction.DENY
    assert calls["n"] == 1


def test_secret_redaction_guardrail_masks_bearer_and_sk():
    hook = SecretRedactionGuardrail()
    ctx = make_tool_guardrail_context(tool_name="echo")
    decision = hook(ctx, {"note": f"{BEARER} {SECRET}"})
    assert decision.action == GuardrailAction.REDACT
    encoded = json.dumps(decision.redacted_output)
    assert SECRET not in encoded
    assert BEARER not in encoded


@pytest.mark.asyncio
async def test_arg_deny_regex_from_env_require_approval():
    engine = GuardrailEngine.from_env(
        {
            "PROAGENT_TOOL_ARG_DENY_REGEX": json.dumps(
                {"sql_*": {"regex": "(?i)drop\\s+table", "action": "require_approval"}}
            )
        }
    )
    assert not engine.is_noop
    ctx = make_tool_guardrail_context(
        tool_name="sql_exec",
        arguments={"sql": "DROP TABLE users"},
    )
    decision = await engine.evaluate_pre(ctx)
    assert decision.action == GuardrailAction.REQUIRE_APPROVAL
