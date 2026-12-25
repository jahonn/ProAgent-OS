"""HITL specialist message-history checkpoint, restore, and replay."""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

import pytest
from fastapi.testclient import TestClient

from proagent_os.db import dumps, get_db, loads, new_id, utcnow
from proagent_os.harness.hitl import (
    SPECIALIST_MESSAGE_CONTENT_MAX_CHARS,
    STATUS_AWAITING_HUMAN,
    STATUS_COMPLETED,
    STATUS_RUNNING,
    bound_specialist_messages,
    execute_fingerprint,
    serialize_specialist_messages,
)
from proagent_os.harness.orchestrator import Orchestrator, tool_call_pairing_errors
from proagent_os.harness.replay import build_replay_bundle
from proagent_os.llm.base import LLMMessage, LLMResponse, ToolCall
from proagent_os.main import create_app
from proagent_os.professional.tools.base import Tool, ToolContext, ToolResult
from proagent_os.services import get_services

OBS_1 = "OBS_1"
SECRET_KEY = "sk-specialistsecret99"
BEARER = "Bearer tok_specialist_secret"
HUGE_MARK = "HUGE_OBS_"


def _client() -> TestClient:
    return TestClient(create_app())


def _headers(api_key: str) -> dict:
    return {"Authorization": f"Bearer {api_key}"}


def _insert_tenant(api_key: str, name: str = "Checkpoint Co") -> str:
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


def _joined(messages: List[LLMMessage]) -> str:
    parts: List[str] = []
    for message in messages:
        if isinstance(message.content, str):
            parts.append(message.content)
        for call in message.tool_calls or []:
            parts.append(call.name)
            parts.append(json.dumps(call.arguments, ensure_ascii=False, default=str))
    return " ".join(parts)


def _tool_names(tools: Optional[List[Dict[str, Any]]]) -> List[str]:
    names: List[str] = []
    if not tools:
        return names
    for item in tools:
        fn = item.get("function") if isinstance(item, dict) else None
        if isinstance(fn, dict) and fn.get("name"):
            names.append(str(fn["name"]))
    return names


class ObsReadTool(Tool):
    name = "obs_read"
    description = "Return a stable observation marker for checkpoint tests."
    parameters = {
        "type": "object",
        "properties": {
            "marker": {"type": "string"},
            "api_key": {"type": "string"},
        },
        "additionalProperties": True,
    }

    def __init__(self, marker: str = OBS_1, extra: Optional[Dict[str, Any]] = None) -> None:
        self.marker = marker
        self.extra = extra or {}
        self.runs = 0

    async def run(self, arguments: Dict[str, Any], ctx: ToolContext) -> ToolResult:
        del ctx
        self.runs += 1
        output = {"marker": arguments.get("marker") or self.marker, **self.extra}
        return ToolResult(ok=True, output=output)


class HugeReadTool(Tool):
    name = "huge_read"
    description = "Return an oversized observation for checkpoint bounding tests."
    parameters = {"type": "object", "properties": {}, "additionalProperties": True}

    async def run(self, arguments: Dict[str, Any], ctx: ToolContext) -> ToolResult:
        del arguments, ctx
        return ToolResult(ok=True, output={"blob": HUGE_MARK + ("x" * 20_000)})


class GatedLedgerTool(Tool):
    name = "gated_ledger"
    description = "Gated write used by specialist checkpoint tests."
    requires_human_approval = True
    parameters = {
        "type": "object",
        "properties": {
            "entry": {"type": "string"},
            "api_key": {"type": "string"},
        },
        "additionalProperties": True,
    }

    def __init__(self) -> None:
        self.runs: List[Dict[str, Any]] = []

    async def run(self, arguments: Dict[str, Any], ctx: ToolContext) -> ToolResult:
        self.runs.append(dict(arguments) if isinstance(arguments, dict) else {"value": arguments})
        return ToolResult(ok=True, output={"wrote": arguments.get("entry"), "task_id": ctx.task_id})


class MultiRoundLLM:
    """Round 1 reads OBS_1; round 2 pauses on a gated tool; resume finishes."""

    def __init__(
        self,
        *,
        read_tool: str = "obs_read",
        gated_tool: str = "gated_ledger",
        read_args: Optional[Dict[str, Any]] = None,
        gated_args: Optional[Dict[str, Any]] = None,
        read_call_id: str = "tc_obs_1",
        gated_call_id: str = "tc_gated_1",
    ) -> None:
        self.read_tool = read_tool
        self.gated_tool = gated_tool
        self.read_args = read_args or {"marker": OBS_1}
        self.gated_args = gated_args or {"entry": "deposit"}
        self.read_call_id = read_call_id
        self.gated_call_id = gated_call_id
        self.resume_windows: List[List[LLMMessage]] = []

    async def chat(
        self,
        messages: List[LLMMessage],
        tools: Optional[List[Dict[str, Any]]] = None,
        tool_choice: Any = None,
    ) -> LLMResponse:
        del tool_choice
        names = _tool_names(tools)
        if not tools:
            user = ""
            for message in messages:
                if message.role == "user" and message.content:
                    user = message.content
                    break
            if "Specialist results" in user:
                return LLMResponse(content="Final after restored specialist window.", model="scripted")
            return LLMResponse(
                content=(
                    '{"steps":[{"agent":"analyst","goal":"read then gate",'
                    f'"tools":["{self.read_tool}","{self.gated_tool}"]}}],'
                    '"summary":"hitl"}'
                ),
                model="scripted",
            )
        joined = _joined(messages)
        if "A human approved the pending action" in joined:
            self.resume_windows.append(list(messages))
            return LLMResponse(content="Continued with restored observations.", model="scripted")
        if OBS_1 in joined or HUGE_MARK in joined:
            if self.gated_tool in names:
                return LLMResponse(
                    content=None,
                    model="scripted",
                    tool_calls=[
                        ToolCall(
                            id=self.gated_call_id,
                            name=self.gated_tool,
                            arguments=dict(self.gated_args),
                            raw_arguments="",
                        )
                    ],
                )
        if self.read_tool in names:
            return LLMResponse(
                content=None,
                model="scripted",
                tool_calls=[
                    ToolCall(
                        id=self.read_call_id,
                        name=self.read_tool,
                        arguments=dict(self.read_args),
                        raw_arguments="",
                    )
                ],
            )
        return LLMResponse(content="unexpected specialist turn", model="scripted")


def _install_tools(svc, *, huge: bool = False, secret: bool = False) -> Dict[str, Any]:
    extra = {}
    if secret:
        extra = {"api_key": SECRET_KEY, "note": BEARER}
    read = HugeReadTool() if huge else ObsReadTool(extra=extra)
    gated = GatedLedgerTool()
    svc.tools.register(read)
    svc.tools.register(gated)
    _allow_analyst_tool(svc, read.name)
    _allow_analyst_tool(svc, gated.name)
    return {"read": read, "gated": gated}


def _checkpoint(task_id: str) -> Dict[str, Any]:
    row = get_db().fetchone("SELECT hitl_checkpoint_json FROM tasks WHERE id=?", (task_id,))
    return loads(row["hitl_checkpoint_json"], {})


def _assert_obs_and_pairing(messages: List[LLMMessage], *, gated_id: str, obs_marker: str) -> None:
    joined = _joined(messages)
    assert obs_marker in joined
    assert any(message.role == "tool" and message.tool_call_id == gated_id for message in messages)
    errors = tool_call_pairing_errors(messages)
    assert errors == [], errors
    tool_ids = [message.tool_call_id for message in messages if message.role == "tool"]
    assistant_ids: List[str] = []
    for message in messages:
        for call in message.tool_calls or []:
            assistant_ids.append(call.id)
    for call_id in assistant_ids:
        assert call_id in tool_ids


@pytest.mark.asyncio
async def test_pause_stores_round1_observation_in_specialist_messages(monkeypatch):
    tid = _insert_tenant("pk_ckpt_pause")
    svc = get_services()
    tools = _install_tools(svc)
    llm = MultiRoundLLM()
    monkeypatch.setattr(svc.orchestrator, "llm", llm)

    paused = await svc.orchestrator.run_task(tid, "Read then request approval")
    assert paused["status"] == STATUS_AWAITING_HUMAN
    assert tools["read"].runs == 1
    assert tools["gated"].runs == []

    checkpoint = paused.get("hitl_checkpoint") or _checkpoint(paused["task_id"])
    window = checkpoint.get("specialist_messages")
    assert isinstance(window, list) and window
    roles = [row.get("role") for row in window]
    assert "system" in roles
    assert "user" in roles
    assert any(
        row.get("role") == "assistant"
        and any(call.get("name") == "obs_read" for call in (row.get("tool_calls") or []))
        for row in window
    )
    assert any(
        row.get("role") == "tool"
        and row.get("name") == "obs_read"
        and OBS_1 in str(row.get("content") or "")
        and row.get("tool_call_id") == "tc_obs_1"
        for row in window
    )
    triggering = [
        row
        for row in window
        if row.get("role") == "assistant"
        and any(call.get("id") == "tc_gated_1" for call in (row.get("tool_calls") or []))
    ]
    assert triggering
    assert triggering[0]["tool_calls"][0]["name"] == "gated_ledger"
    assert "arguments" in triggering[0]["tool_calls"][0]
    restored = [
        LLMMessage(
            role=row["role"],
            content=row.get("content"),
            tool_call_id=row.get("tool_call_id"),
            name=row.get("name"),
            tool_calls=[
                ToolCall(id=call["id"], name=call["name"], arguments=call.get("arguments") or {})
                for call in (row.get("tool_calls") or [])
            ]
            or None,
        )
        for row in window
    ]
    assert tool_call_pairing_errors(restored, allow_trailing_unpaired=True) == []


@pytest.mark.asyncio
async def test_resume_restores_obs1_and_pairs_gated_observation(monkeypatch):
    tid = _insert_tenant("pk_ckpt_resume")
    svc = get_services()
    tools = _install_tools(svc)
    llm = MultiRoundLLM()
    monkeypatch.setattr(svc.orchestrator, "llm", llm)

    paused = await svc.orchestrator.run_task(tid, "Read then request approval")
    assert paused["status"] == STATUS_AWAITING_HUMAN
    fingerprint_before = execute_fingerprint(
        paused["task_id"], "gated_ledger", {"entry": "deposit"}
    )

    client = _client()
    resumed = client.post(
        f"/api/v1/tasks/{paused['task_id']}/resume",
        headers=_headers("pk_ckpt_resume"),
        json={"note": "ship it"},
    )
    assert resumed.status_code == 200, resumed.text
    body = resumed.json()
    assert body["status"] == STATUS_COMPLETED
    assert tools["gated"].runs == [{"entry": "deposit"}]
    assert llm.resume_windows
    _assert_obs_and_pairing(
        llm.resume_windows[0], gated_id="tc_gated_1", obs_marker=OBS_1
    )
    fingerprint_after = execute_fingerprint(
        paused["task_id"], "gated_ledger", {"entry": "deposit"}
    )
    assert fingerprint_before == fingerprint_after


@pytest.mark.asyncio
async def test_crash_recovery_restores_specialist_messages_without_reinvoke(monkeypatch):
    tid = _insert_tenant("pk_ckpt_recover")
    svc = get_services()
    tools = _install_tools(svc)
    llm = MultiRoundLLM()
    monkeypatch.setattr(svc.orchestrator, "llm", llm)
    paused = await svc.orchestrator.run_task(tid, "Read then request approval")
    assert paused["status"] == STATUS_AWAITING_HUMAN
    assert _checkpoint(paused["task_id"]).get("specialist_messages")

    original = Orchestrator._run_specialist
    armed = {"on": True}

    async def crash_after_reopen(self, *args, **kwargs):
        if armed["on"] and kwargs.get("hitl_resume_note"):
            armed["on"] = False
            raise RuntimeError("synthetic crash after task reopened to running")
        return await original(self, *args, **kwargs)

    monkeypatch.setattr(Orchestrator, "_run_specialist", crash_after_reopen)
    with pytest.raises(RuntimeError, match="reopened to running"):
        await svc.orchestrator.resume_after_hitl(
            tid, paused["task_id"], actor="ops", note="post it"
        )
    assert tools["gated"].runs == [{"entry": "deposit"}]
    crashed = svc.hitl.get_task(tid, paused["task_id"])
    assert crashed["status"] == STATUS_RUNNING
    assert crashed["hitl_checkpoint"].get("specialist_messages")

    monkeypatch.setattr(Orchestrator, "_run_specialist", original)
    client = _client()
    resumed = client.post(
        f"/api/v1/tasks/{paused['task_id']}/resume",
        headers=_headers("pk_ckpt_recover"),
        json={"note": "post it", "reexecute": True},
    )
    assert resumed.status_code == 200, resumed.text
    assert resumed.json()["status"] == STATUS_COMPLETED
    assert tools["gated"].runs == [{"entry": "deposit"}]
    assert llm.resume_windows
    _assert_obs_and_pairing(
        llm.resume_windows[-1], gated_id="tc_gated_1", obs_marker=OBS_1
    )


@pytest.mark.asyncio
async def test_legacy_checkpoint_without_specialist_messages_uses_seed_path(monkeypatch):
    tid = _insert_tenant("pk_ckpt_legacy")
    svc = get_services()
    tools = _install_tools(svc)
    llm = MultiRoundLLM()
    monkeypatch.setattr(svc.orchestrator, "llm", llm)
    paused = await svc.orchestrator.run_task(tid, "Read then request approval")
    assert paused["status"] == STATUS_AWAITING_HUMAN

    checkpoint = _checkpoint(paused["task_id"])
    checkpoint.pop("specialist_messages", None)
    get_db().update(
        "tasks",
        {"hitl_checkpoint_json": dumps(checkpoint)},
        "id=?",
        (paused["task_id"],),
    )

    client = _client()
    resumed = client.post(
        f"/api/v1/tasks/{paused['task_id']}/resume",
        headers=_headers("pk_ckpt_legacy"),
        json={"note": "legacy"},
    )
    assert resumed.status_code == 200, resumed.text
    assert resumed.json()["status"] == STATUS_COMPLETED
    assert tools["gated"].runs == [{"entry": "deposit"}]
    assert llm.resume_windows
    window = llm.resume_windows[0]
    joined = _joined(window)
    assert "A human approved the pending action" in joined
    # Legacy seed path starts cold: round-1 OBS_1 is not restored.
    assert OBS_1 not in joined
    assert tool_call_pairing_errors(window) == []


@pytest.mark.asyncio
async def test_replay_bundle_redacts_specialist_messages(monkeypatch):
    tid = _insert_tenant("pk_ckpt_replay")
    svc = get_services()
    _install_tools(svc, secret=True)
    llm = MultiRoundLLM(
        read_args={"marker": OBS_1, "api_key": SECRET_KEY},
        gated_args={"entry": "deposit", "api_key": SECRET_KEY},
    )
    monkeypatch.setattr(svc.orchestrator, "llm", llm)
    paused = await svc.orchestrator.run_task(tid, "Read then request approval")
    assert paused["status"] == STATUS_AWAITING_HUMAN

    client = _client()
    exported = client.get(
        f"/api/v1/tasks/{paused['task_id']}/replay",
        headers=_headers("pk_ckpt_replay"),
    )
    assert exported.status_code == 200, exported.text
    body = exported.json()
    assert body["schema_version"] == "1.0"
    window = body["hitl"]["specialist_messages"]
    assert isinstance(window, list) and window
    encoded = dumps(body)
    assert SECRET_KEY not in encoded
    assert BEARER not in encoded
    assert "[redacted]" in encoded
    raw = build_replay_bundle(paused["task_id"], tenant_id=tid, redact=False)
    assert SECRET_KEY in dumps(raw["hitl"]["specialist_messages"])

    completed = client.get(
        "/api/v1/tasks/task_missing/replay",
        headers=_headers("pk_ckpt_replay"),
    )
    assert completed.status_code == 404

    # A finished task with no stored window exports null.
    idle_id = new_id("task")
    now = utcnow()
    get_db().insert(
        "tasks",
        {
            "id": idle_id,
            "tenant_id": tid,
            "conversation_id": None,
            "status": STATUS_COMPLETED,
            "input": "done",
            "plan_json": "[]",
            "result": "ok",
            "trace_json": "[]",
            "created_at": now,
            "updated_at": now,
            "pause_reason": "",
            "pending_action_json": "{}",
            "hitl_decision": "",
            "hitl_decided_at": "",
            "hitl_checkpoint_json": "{}",
        },
    )
    idle = build_replay_bundle(idle_id, tenant_id=tid, redact=True)
    assert idle["schema_version"] == "1.0"
    assert idle["hitl"]["specialist_messages"] is None


@pytest.mark.asyncio
async def test_bounded_serialization_caps_oversized_content(monkeypatch):
    tid = _insert_tenant("pk_ckpt_bound")
    svc = get_services()
    _install_tools(svc, huge=True)
    llm = MultiRoundLLM(read_tool="huge_read", read_args={})
    monkeypatch.setattr(svc.orchestrator, "llm", llm)
    paused = await svc.orchestrator.run_task(tid, "Read a huge observation then gate")
    assert paused["status"] == STATUS_AWAITING_HUMAN
    window = _checkpoint(paused["task_id"]).get("specialist_messages") or []
    assert window
    huge_rows = [
        row
        for row in window
        if row.get("role") == "tool" and HUGE_MARK in str(row.get("content") or "")
    ]
    assert huge_rows
    content = str(huge_rows[0].get("content") or "")
    assert len(content) <= SPECIALIST_MESSAGE_CONTENT_MAX_CHARS
    assert content.endswith("...")
    restored = [
        LLMMessage(
            role=row["role"],
            content=row.get("content"),
            tool_call_id=row.get("tool_call_id"),
            name=row.get("name"),
            tool_calls=[
                ToolCall(id=call["id"], name=call["name"], arguments=call.get("arguments") or {})
                for call in (row.get("tool_calls") or [])
            ]
            or None,
        )
        for row in window
    ]
    assert tool_call_pairing_errors(restored, allow_trailing_unpaired=True) == []

    oversized = serialize_specialist_messages(
        [
            LLMMessage(role="system", content="sys"),
            LLMMessage(role="user", content="goal"),
            LLMMessage(
                role="assistant",
                content=None,
                tool_calls=[ToolCall(id="tc_big", name="huge_read", arguments={})],
            ),
            LLMMessage(
                role="tool",
                content="Z" * 12_000,
                tool_call_id="tc_big",
                name="huge_read",
            ),
        ]
    )
    assert oversized[-1]["tool_call_id"] == "tc_big"
    assert len(str(oversized[-1]["content"])) <= SPECIALIST_MESSAGE_CONTENT_MAX_CHARS
    bounded = bound_specialist_messages(oversized)
    assert bounded[-1]["tool_call_id"] == "tc_big"


@pytest.mark.asyncio
async def test_multi_tool_call_turn_pairs_remaining_sibling_on_resume(monkeypatch):
    tid = _insert_tenant("pk_ckpt_multi")
    svc = get_services()
    tools = _install_tools(svc)
    clock_runs = {"n": 0}
    clock = svc.tools.get("clock")
    original = clock.run

    async def counted(arguments, ctx):
        clock_runs["n"] += 1
        return await original(arguments, ctx)

    clock.run = counted

    class MultiCallLLM(MultiRoundLLM):
        async def chat(self, messages, tools=None, tool_choice=None):
            names = _tool_names(tools)
            if tools and "A human approved the pending action" in _joined(messages):
                self.resume_windows.append(list(messages))
                return LLMResponse(content="Continued after sibling clock.", model="scripted")
            if tools and OBS_1 in _joined(messages) and "gated_ledger" in names:
                return LLMResponse(
                    content=None,
                    model="scripted",
                    tool_calls=[
                        ToolCall(
                            id="tc_gated_1",
                            name="gated_ledger",
                            arguments={"entry": "deposit"},
                            raw_arguments="",
                        ),
                        ToolCall(
                            id="tc_clock_2",
                            name="clock",
                            arguments={},
                            raw_arguments="",
                        ),
                    ],
                )
            return await super().chat(messages, tools=tools, tool_choice=tool_choice)

    llm = MultiCallLLM()
    monkeypatch.setattr(svc.orchestrator, "llm", llm)
    paused = await svc.orchestrator.run_task(tid, "Read then gate with a sibling clock")
    assert paused["status"] == STATUS_AWAITING_HUMAN
    window = _checkpoint(paused["task_id"])["specialist_messages"]
    triggering = [
        row
        for row in window
        if row.get("role") == "assistant"
        and any(call.get("id") == "tc_gated_1" for call in (row.get("tool_calls") or []))
    ]
    assert triggering
    call_ids = [call["id"] for call in triggering[0]["tool_calls"]]
    assert call_ids == ["tc_gated_1", "tc_clock_2"]
    assert clock_runs["n"] == 0

    client = _client()
    resumed = client.post(
        f"/api/v1/tasks/{paused['task_id']}/resume",
        headers=_headers("pk_ckpt_multi"),
        json={"note": "ok"},
    )
    assert resumed.status_code == 200, resumed.text
    assert resumed.json()["status"] == STATUS_COMPLETED
    assert tools["gated"].runs == [{"entry": "deposit"}]
    assert clock_runs["n"] == 1
    assert llm.resume_windows
    window_msgs = llm.resume_windows[0]
    _assert_obs_and_pairing(window_msgs, gated_id="tc_gated_1", obs_marker=OBS_1)
    assert any(
        message.role == "tool" and message.tool_call_id == "tc_clock_2" for message in window_msgs
    )
