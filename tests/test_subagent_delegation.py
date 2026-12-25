"""Opt-in context-isolated sub-agent delegation."""

from __future__ import annotations

import asyncio
import json
from typing import Any, Dict, List, Optional

import pytest
from fastapi.testclient import TestClient
from httpx import ASGITransport, AsyncClient

from proagent_os.config import get_settings
from proagent_os.db import get_db, new_id, utcnow
from proagent_os.harness.budget import RunBudget, bind_run_budget, unbind_run_budget
from proagent_os.harness.subagent import (
    ERROR_MAX_CHILDREN,
    ERROR_MAX_DEPTH,
    _clamp_child_budget,
    run_delegate_subagent,
    subagent_max_children,
    subagent_max_depth,
)
from proagent_os.professional.tools.base import ToolContext
from proagent_os.llm.base import LLMMessage, LLMResponse, ToolCall
from proagent_os.main import create_app
from proagent_os.migrations import apply_migrations
from proagent_os.professional.tools.builtins import build_builtin_registry
from proagent_os.services import get_services, reset_services

ADMIN = {"Authorization": "Bearer test-admin-key"}
PARENT_SECRET = "PARENT_SECRET_TOKEN_XYZ"
CHILD_GOAL = "CHILD_GOAL_ONLY summarize the snippet"
NEST_GOAL = "NEST_GOAL delegate again from this child"
ONE_STEP_PLAN = {
    "steps": [{"agent": "researcher", "goal": "Work the assigned goal", "tools": ["delegate_subagent"]}],
    "summary": "one specialist step",
}


def _client() -> TestClient:
    return TestClient(create_app())


def _headers(api_key: str) -> dict:
    return {"Authorization": f"Bearer {api_key}"}


def _create(client: TestClient, name: str) -> dict:
    resp = client.post(
        "/api/v1/tenants",
        headers=ADMIN,
        json={"name": name, "tone": "concise"},
    )
    assert resp.status_code == 200, resp.text
    return resp.json()


def _enable(monkeypatch: pytest.MonkeyPatch, **env: str) -> None:
    monkeypatch.setenv("PROAGENT_SUBAGENT_ENABLED", "true")
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    get_settings.cache_clear()
    reset_services()


def _system_text(messages: List[LLMMessage]) -> str:
    for message in messages:
        if message.role == "system":
            return message.content or ""
    return ""


def _joined(messages: List[LLMMessage]) -> str:
    return "\n".join((m.content or "") for m in messages)


def _tool_names(tools: Optional[List[Dict[str, Any]]]) -> List[str]:
    names: List[str] = []
    for item in tools or []:
        fn = item.get("function") if isinstance(item, dict) else None
        if isinstance(fn, dict) and fn.get("name"):
            names.append(str(fn["name"]))
    return names


def _tc(name: str, arguments: Dict[str, Any]) -> ToolCall:
    return ToolCall(
        id=f"call_{name}",
        name=name,
        arguments=arguments,
        raw_arguments=json.dumps(arguments, ensure_ascii=False),
    )


class _DelegateLLM:
    """Planner + specialists that call ``delegate_subagent`` from marked goals."""

    def __init__(
        self,
        *,
        nest: bool = False,
        double: bool = False,
        child_goal: str = CHILD_GOAL,
        block_child: bool = False,
    ) -> None:
        self.nest = nest
        self.double = double
        self.child_goal = child_goal
        self.block_child = block_child
        self.child_started = asyncio.Event()
        self.child_release = asyncio.Event()
        self.seen_child_blobs: List[str] = []
        self.parent_tool_observations: List[str] = []
        self.delegate_calls = 0

    async def chat(
        self,
        messages: List[LLMMessage],
        *,
        temperature: float = 0.2,
        max_tokens: int = 2048,
        tools: Optional[List[Dict[str, Any]]] = None,
        tool_choice: Any = None,
        response_format: Any = None,
    ) -> LLMResponse:
        del temperature, max_tokens, tool_choice, response_format
        system = _system_text(messages).lower()
        joined = _joined(messages)
        names = _tool_names(tools)
        prior_tool_rounds = sum(1 for m in messages if m.role == "assistant" and m.tool_calls)

        if not tools and ("planner" in system or "create a short plan" in joined.lower()):
            return LLMResponse(content=json.dumps(ONE_STEP_PLAN), model="subagent-plan")
        if not tools and ("aggregator" in system or "synthesize" in joined.lower()):
            return LLMResponse(content="Aggregated parent or child answer.", model="subagent-agg")

        is_child = CHILD_GOAL in joined or NEST_GOAL in joined or "Delegated context" in joined
        if is_child:
            self.seen_child_blobs.append(joined)
            if self.block_child and not self.child_started.is_set():
                self.child_started.set()
                await self.child_release.wait()
            wants_nest = self.nest and "delegate_subagent" in names
            if wants_nest and prior_tool_rounds == 0:
                self.delegate_calls += 1
                return LLMResponse(
                    content=None,
                    model="subagent-child",
                    tool_calls=[_tc("delegate_subagent", {"goal": NEST_GOAL})],
                )
            return LLMResponse(content="Child distilled result.", model="subagent-child")

        for message in messages:
            if message.role == "tool":
                self.parent_tool_observations.append(message.content or "")

        if tools and "delegate_subagent" in names:
            if prior_tool_rounds == 0:
                self.delegate_calls += 1
                goal = NEST_GOAL if self.nest else self.child_goal
                return LLMResponse(
                    content=None,
                    model="subagent-parent",
                    tool_calls=[
                        _tc(
                            "delegate_subagent",
                            {
                                "goal": goal,
                                "context": {"topic": "conversion"},
                            },
                        )
                    ],
                )
            if self.double and prior_tool_rounds == 1:
                self.delegate_calls += 1
                return LLMResponse(
                    content=None,
                    model="subagent-parent",
                    tool_calls=[_tc("delegate_subagent", {"goal": "second child goal"})],
                )
        return LLMResponse(content="Parent specialist finished.", model="subagent-parent")


def _install(llm: _DelegateLLM) -> _DelegateLLM:
    reset_services()
    get_services().orchestrator.llm = llm
    get_services().orchestrator.llm_router = None
    return llm


def test_migration_0025_schema_and_idempotency() -> None:
    db = get_db()
    cols = {row["name"] for row in db.fetchall("PRAGMA table_info(tasks)")}
    assert "parent_task_id" in cols
    assert "root_task_id" in cols
    assert "delegation_depth" in cols
    indexes = {row["name"] for row in db.fetchall("PRAGMA index_list(tasks)")}
    assert "idx_tasks_parent_task" in indexes
    assert "idx_tasks_root_task" in indexes
    versions = [
        row["version"]
        for row in db.fetchall("SELECT version FROM schema_migrations ORDER BY version")
    ]
    assert versions[-1] == 33
    assert (
        db.fetchone("SELECT name FROM schema_migrations WHERE version=25")["name"]
        == "0025_subagent_delegation"
    )
    with db.connect() as conn:
        again = apply_migrations(conn)
        from proagent_os.migrations import _migration_0025_subagent_delegation

        _migration_0025_subagent_delegation(conn)
    assert again == []
    cols_after = {row["name"] for row in db.fetchall("PRAGMA table_info(tasks)")}
    assert cols_after >= {"parent_task_id", "root_task_id", "delegation_depth"}


def test_disabled_by_default() -> None:
    settings = get_settings()
    assert settings.subagent_enabled is False
    registry = build_builtin_registry()
    assert registry.get("delegate_subagent") is None
    with _client() as client:
        tenant = _create(client, "No Subagent Co")
        headers = _headers(tenant["api_key"])
        created = client.post(
            "/api/v1/tasks",
            headers=headers,
            json={"input": "Summarize conversion"},
        )
        assert created.status_code == 200, created.text
        body = created.json()
        assert body["status"] == "completed"
        task_id = body["task_id"]
        detail = client.get(f"/api/v1/tasks/{task_id}", headers=headers)
        assert detail.status_code == 200, detail.text
        payload = detail.json()
        assert payload.get("parent_task_id") in (None, "")
        assert int(payload.get("delegation_depth") or 0) == 0
        listed = client.get("/api/v1/tasks", headers=headers)
        assert listed.status_code == 200
        children = client.get(f"/api/v1/tasks/{task_id}/children", headers=headers)
        assert children.status_code == 200, children.text
        assert children.json()["children"] == []


def test_config_clamps() -> None:
    assert subagent_max_depth() == 2
    assert subagent_max_children() == 8


def test_budget_clamp_to_parent_remaining() -> None:
    parent = RunBudget(max_tokens=100, max_cost_usd=1.0)
    parent.record(40, 10, 0.25)
    settings = get_settings()
    child = _clamp_child_budget(
        parent, max_tokens=80, max_cost_usd=0.9, settings=settings
    )
    assert child.max_tokens == 50
    assert child.max_cost_usd == pytest.approx(0.75)


@pytest.mark.asyncio
async def test_context_isolation_and_compact_result(monkeypatch: pytest.MonkeyPatch) -> None:
    _enable(monkeypatch)
    llm = _install(_DelegateLLM())
    app = create_app()
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        tenant_resp = await client.post(
            "/api/v1/tenants",
            headers=ADMIN,
            json={"name": "Isolate Co", "tone": "concise"},
        )
        tenant = tenant_resp.json()
        headers = _headers(tenant["api_key"])
        created = await client.post(
            "/api/v1/tasks",
            headers=headers,
            json={"input": f"{PARENT_SECRET} please research conversion"},
        )
        assert created.status_code == 200, created.text
        body = created.json()
        assert body["status"] == "completed"
        parent_id = body["task_id"]
        assert llm.delegate_calls >= 1
        assert llm.seen_child_blobs
        for blob in llm.seen_child_blobs:
            assert PARENT_SECRET not in blob
            assert CHILD_GOAL in blob
        assert llm.parent_tool_observations
        observation = json.loads(llm.parent_tool_observations[0])
        output = observation.get("output") if isinstance(observation, dict) else observation
        if isinstance(observation, dict) and "child_task_id" not in observation:
            output = observation.get("output") or observation
        if isinstance(output, str):
            output = json.loads(output)
        assert isinstance(output, dict)
        assert output.get("child_task_id")
        assert output.get("status") == "completed"
        assert "summary" in output or "result" in output
        assert "usage" in output
        assert "trace" not in output
        children = await client.get(f"/api/v1/tasks/{parent_id}/children", headers=headers)
        assert children.status_code == 200, children.text
        kids = children.json()["children"]
        assert len(kids) == 1
        child = kids[0]
        assert child["parent_task_id"] == parent_id
        assert child["root_task_id"] == parent_id
        assert child["delegation_depth"] == 1
        child_row = get_db().fetchone("SELECT * FROM tasks WHERE id=?", (child["id"],))
        child_messages = get_db().fetchall(
            "SELECT content FROM messages WHERE conversation_id=?",
            (child_row["conversation_id"],),
        )
        joined_child = "\n".join(str(row["content"] or "") for row in child_messages)
        assert PARENT_SECRET not in joined_child
        parent_detail = await client.get(f"/api/v1/tasks/{parent_id}", headers=headers)
        assert parent_detail.json().get("delegation_depth") == 0
        top = await client.get("/api/v1/tasks?top_level_only=true", headers=headers)
        assert all(item.get("parent_task_id") in (None, "") for item in top.json())
        filtered = await client.get(
            f"/api/v1/tasks?parent_task_id={parent_id}", headers=headers
        )
        assert len(filtered.json()) == 1


@pytest.mark.asyncio
async def test_depth_guard_without_crashing_parent(monkeypatch: pytest.MonkeyPatch) -> None:
    _enable(monkeypatch, PROAGENT_SUBAGENT_MAX_DEPTH="1")
    llm = _install(_DelegateLLM(nest=True))
    app = create_app()
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        tenant = (
            await client.post(
                "/api/v1/tenants",
                headers=ADMIN,
                json={"name": "Depth One Co", "tone": "concise"},
            )
        ).json()
        headers = _headers(tenant["api_key"])
        created = await client.post(
            "/api/v1/tasks",
            headers=headers,
            json={"input": "Delegate with nesting"},
        )
        assert created.status_code == 200, created.text
        assert created.json()["status"] == "completed"
        parent_id = created.json()["task_id"]
        children = (
            await client.get(f"/api/v1/tasks/{parent_id}/children", headers=headers)
        ).json()["children"]
        assert len(children) == 1
        child_id = children[0]["id"]
        grand = get_db().fetchall(
            "SELECT id FROM tasks WHERE parent_task_id=?", (child_id,)
        )
        assert grand == []
        child_obs = get_db().fetchone("SELECT trace_json FROM tasks WHERE id=?", (child_id,))
        assert ERROR_MAX_DEPTH in str(child_obs["trace_json"])

    _enable(monkeypatch, PROAGENT_SUBAGENT_MAX_DEPTH="2")
    llm = _install(_DelegateLLM(nest=True))
    app = create_app()
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        tenant = (
            await client.post(
                "/api/v1/tenants",
                headers=ADMIN,
                json={"name": "Depth Two Co", "tone": "concise"},
            )
        ).json()
        headers = _headers(tenant["api_key"])
        created = await client.post(
            "/api/v1/tasks",
            headers=headers,
            json={"input": "Delegate with deeper nesting"},
        )
        assert created.status_code == 200, created.text
        assert created.json()["status"] == "completed"
        parent_id = created.json()["task_id"]
        child = get_db().fetchone(
            "SELECT id, delegation_depth FROM tasks WHERE parent_task_id=?",
            (parent_id,),
        )
        assert child is not None
        assert int(child["delegation_depth"]) == 1
        grandchild = get_db().fetchone(
            "SELECT id, delegation_depth FROM tasks WHERE parent_task_id=?",
            (child["id"],),
        )
        assert grandchild is not None
        assert int(grandchild["delegation_depth"]) == 2
        gg = get_db().fetchall(
            "SELECT id FROM tasks WHERE parent_task_id=?", (grandchild["id"],)
        )
        assert gg == []
        gtrace = get_db().fetchone(
            "SELECT trace_json FROM tasks WHERE id=?", (grandchild["id"],)
        )
        assert ERROR_MAX_DEPTH in str(gtrace["trace_json"])


@pytest.mark.asyncio
async def test_max_children_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    _enable(monkeypatch, PROAGENT_SUBAGENT_MAX_CHILDREN_PER_TASK="1")
    llm = _install(_DelegateLLM(double=True))
    app = create_app()
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        tenant = (
            await client.post(
                "/api/v1/tenants",
                headers=ADMIN,
                json={"name": "Fanout Co", "tone": "concise"},
            )
        ).json()
        headers = _headers(tenant["api_key"])
        created = await client.post(
            "/api/v1/tasks",
            headers=headers,
            json={"input": "Delegate twice"},
        )
        assert created.status_code == 200, created.text
        assert created.json()["status"] == "completed"
        parent_id = created.json()["task_id"]
        kids = get_db().fetchall(
            "SELECT id FROM tasks WHERE parent_task_id=?", (parent_id,)
        )
        assert len(kids) == 1
        parent = get_db().fetchone("SELECT trace_json FROM tasks WHERE id=?", (parent_id,))
        assert ERROR_MAX_CHILDREN in str(parent["trace_json"])
        assert llm.delegate_calls >= 2


@pytest.mark.asyncio
async def test_budget_inheritance_and_rollup(monkeypatch: pytest.MonkeyPatch) -> None:
    _enable(monkeypatch, PROAGENT_RUN_MAX_TOKENS="5000")
    llm = _install(_DelegateLLM())
    app = create_app()
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        tenant = (
            await client.post(
                "/api/v1/tenants",
                headers=ADMIN,
                json={"name": "Budget Co", "tone": "concise"},
            )
        ).json()
        headers = _headers(tenant["api_key"])
        created = await client.post(
            "/api/v1/tasks",
            headers=headers,
            json={"input": "Delegate under a token budget"},
        )
        assert created.status_code == 200, created.text
        parent_id = created.json()["task_id"]
        child = get_db().fetchone(
            "SELECT id FROM tasks WHERE parent_task_id=?", (parent_id,)
        )
        assert child is not None
        parent_ledger = get_db().fetchone(
            "SELECT total_tokens, cost_usd FROM tenant_usage_ledger WHERE task_id=?",
            (parent_id,),
        )
        child_ledger = get_db().fetchone(
            "SELECT total_tokens, cost_usd FROM tenant_usage_ledger WHERE task_id=?",
            (child["id"],),
        )
        assert child_ledger is not None
        assert int(child_ledger["total_tokens"] or 0) > 0
        # Parent ledger stays own-LLM only; child spend is a separate row and
        # is rolled into the parent RunBudget so the run cap cannot be bypassed.
        if parent_ledger is not None:
            assert int(parent_ledger["total_tokens"] or 0) > 0
        parent = RunBudget(max_tokens=100, max_cost_usd=1.0)
        parent.record(10, 10, 0.1)
        parent.record_delegated_usage(
            prompt_tokens=20,
            completion_tokens=5,
            total_tokens=25,
            cost_usd=0.05,
        )
        assert parent.total_tokens == 45
        assert parent.own_usage()["total_tokens"] == 20
        assert parent.remaining_tokens() == 55


@pytest.mark.asyncio
async def test_cancellation_propagates_to_child(monkeypatch: pytest.MonkeyPatch) -> None:
    _enable(monkeypatch)
    llm = _install(_DelegateLLM(block_child=True))
    app = create_app()
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        tenant = (
            await client.post(
                "/api/v1/tenants",
                headers=ADMIN,
                json={"name": "Cancel Child Co", "tone": "concise"},
            )
        ).json()
        headers = _headers(tenant["api_key"])
        run = asyncio.create_task(
            client.post(
                "/api/v1/tasks",
                headers=headers,
                json={"input": "Delegate then hang"},
            )
        )
        await asyncio.wait_for(llm.child_started.wait(), timeout=8.0)
        parent = get_db().fetchone(
            "SELECT id FROM tasks WHERE tenant_id=? AND (parent_task_id IS NULL OR parent_task_id='')",
            (tenant["id"],),
        )
        assert parent is not None
        child = get_db().fetchone(
            "SELECT id, status FROM tasks WHERE parent_task_id=?",
            (parent["id"],),
        )
        assert child is not None
        cancel = await client.post(
            f"/api/v1/tasks/{parent['id']}/cancel",
            headers=headers,
            json={"reason": "stop parent and child"},
        )
        assert cancel.status_code == 200, cancel.text
        llm.child_release.set()
        finished = await asyncio.wait_for(run, timeout=8.0)
        assert finished.status_code == 200, finished.text
        assert finished.json()["status"] == "canceled"
        child_row = get_db().fetchone("SELECT status FROM tasks WHERE id=?", (child["id"],))
        assert child_row["status"] == "canceled"


@pytest.mark.asyncio
async def test_children_api_tenant_isolation_and_scoped_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _enable(monkeypatch)
    _install(_DelegateLLM())
    app = create_app()
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        tenant_a = (
            await client.post(
                "/api/v1/tenants",
                headers=ADMIN,
                json={"name": "Tenant A", "tone": "concise"},
            )
        ).json()
        tenant_b = (
            await client.post(
                "/api/v1/tenants",
                headers=ADMIN,
                json={"name": "Tenant B", "tone": "concise"},
            )
        ).json()
        headers_a = _headers(tenant_a["api_key"])
        created = await client.post(
            "/api/v1/tasks",
            headers=headers_a,
            json={"input": "Delegate for tenant A"},
        )
        parent_id = created.json()["task_id"]
        own = await client.get(f"/api/v1/tasks/{parent_id}/children", headers=headers_a)
        assert own.status_code == 200, own.text
        assert len(own.json()["children"]) == 1
        cross = await client.get(
            f"/api/v1/tasks/{parent_id}/children",
            headers=_headers(tenant_b["api_key"]),
        )
        assert cross.status_code == 404
        missing = await client.get(
            "/api/v1/tasks/task_does_not_exist/children", headers=headers_a
        )
        assert missing.status_code == 404
        key_resp = await client.post(
            "/api/v1/tenants/me/keys",
            headers=headers_a,
            json={"name": "reader", "scopes": ["task.read"]},
        )
        assert key_resp.status_code == 200, key_resp.text
        scoped = await client.get(
            f"/api/v1/tasks/{parent_id}/children",
            headers=_headers(key_resp.json()["api_key"]),
        )
        assert scoped.status_code == 200, scoped.text
        assert len(scoped.json()["children"]) == 1


@pytest.mark.asyncio
async def test_audit_log_delegated_and_completed(monkeypatch: pytest.MonkeyPatch) -> None:
    _enable(monkeypatch)
    _install(_DelegateLLM())
    app = create_app()
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        tenant = (
            await client.post(
                "/api/v1/tenants",
                headers=ADMIN,
                json={"name": "Audit Co", "tone": "concise"},
            )
        ).json()
        headers = _headers(tenant["api_key"])
        created = await client.post(
            "/api/v1/tasks",
            headers=headers,
            json={"input": "Delegate and audit"},
        )
        parent_id = created.json()["task_id"]
        audit = await client.get(f"/api/v1/tasks/{parent_id}/audit", headers=headers)
        assert audit.status_code == 200, audit.text
        events = audit.json()["events"]
        types = [item["event_type"] for item in events]
        assert "subagent.delegated" in types
        assert "subagent.completed" in types
        delegated = next(item for item in events if item["event_type"] == "subagent.delegated")
        details = delegated["details"]
        assert details["parent_task_id"] == parent_id
        assert details["child_task_id"]
        assert details["root_task_id"] == parent_id
        assert int(details["delegation_depth"]) == 1


@pytest.mark.asyncio
async def test_concurrent_children_cannot_exceed_shared_parent_budget() -> None:
    parent = RunBudget(max_tokens=100, max_cost_usd=1.0)
    child_a = RunBudget(max_tokens=100, max_cost_usd=1.0, parent=parent)
    child_b = RunBudget(max_tokens=100, max_cost_usd=1.0, parent=parent)

    async def _spend(child: RunBudget) -> None:
        while child.exceeded() is None:
            remaining = child.remaining_tokens()
            if remaining is not None and remaining <= 0:
                break
            child.record(10, 0, 0.05)
            await asyncio.sleep(0)

    await asyncio.gather(_spend(child_a), _spend(child_b))
    assert parent.total_tokens <= 100
    assert parent.cost_usd <= 1.0 + 1e-9
    assert child_a.total_tokens + child_b.total_tokens == parent.total_tokens
    assert parent.exceeded() is not None
    assert child_a.exceeded() is not None
    assert child_b.exceeded() is not None


@pytest.mark.asyncio
async def test_cancelled_delegation_still_charges_parent_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _enable(monkeypatch)
    tenant_id = new_id("ten")
    parent_id = new_id("task")
    now = utcnow()
    get_db().insert(
        "tenants",
        {
            "id": tenant_id,
            "name": "Cancel Budget Co",
            "api_key": f"pk_{tenant_id}",
            "goals": "",
            "constraints": "",
            "tone": "concise",
            "created_at": now,
            "key_status": "active",
        },
    )
    get_db().insert(
        "tasks",
        {
            "id": parent_id,
            "tenant_id": tenant_id,
            "conversation_id": None,
            "status": "running",
            "input": "parent",
            "plan_json": "[]",
            "result": "",
            "trace_json": "[]",
            "created_at": now,
            "updated_at": now,
        },
    )

    class _PartialThenCancel:
        async def run_task(self, tenant_id: str, input_text: str, **kwargs: Any) -> dict:
            del tenant_id, input_text
            budget = kwargs.get("run_budget")
            assert isinstance(budget, RunBudget)
            budget.record(12, 8, 0.04)
            raise asyncio.CancelledError()

    parent_budget = RunBudget(max_tokens=500, max_cost_usd=2.0)
    token = bind_run_budget(parent_budget)
    try:
        ctx = ToolContext(
            tenant_id=tenant_id,
            task_id=parent_id,
            extras={"orchestrator": _PartialThenCancel()},
        )
        with pytest.raises(asyncio.CancelledError):
            await run_delegate_subagent({"goal": "partial child work"}, ctx)
    finally:
        unbind_run_budget(token)

    assert parent_budget.total_tokens == 20
    assert parent_budget.cost_usd == pytest.approx(0.04)
    assert parent_budget.own_usage()["total_tokens"] == 0
    assert parent_budget.delegated_total_tokens == 20
