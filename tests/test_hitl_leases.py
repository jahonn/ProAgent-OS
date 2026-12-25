"""Cross-process HITL run leases and monotonic fencing tokens."""

from __future__ import annotations

import threading
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional

import pytest
from fastapi.testclient import TestClient

from proagent_os.db import get_db, new_id, utcnow
from proagent_os.harness.hitl import (
    STATUS_AWAITING_HUMAN,
    STATUS_COMPLETED,
    STATUS_RUNNING,
    HitlLeaseConflict,
    acquire_hitl_lease,
    get_hitl_lease,
    is_lease_valid,
    release_hitl_lease,
    renew_hitl_lease,
    resolve_hitl_lease_ttl_s,
)
from proagent_os.harness.hitl_leases import LEASE_CONFLICT_MESSAGE
from proagent_os.llm.base import LLMMessage, LLMResponse, ToolCall
from proagent_os.main import create_app
from proagent_os.professional.tools.base import Tool, ToolContext, ToolResult
from proagent_os.services import get_services


def _tenant(api_key: str) -> str:
    tid = new_id("ten")
    get_db().insert(
        "tenants",
        {
            "id": tid,
            "name": "Lease Co",
            "api_key": api_key,
            "goals": "",
            "constraints": "",
            "tone": "professional",
            "created_at": utcnow(),
            "key_status": "active",
        },
    )
    return tid


def _seed_task(tenant_id: str, *, status: str = STATUS_AWAITING_HUMAN) -> str:
    task_id = new_id("task")
    now = utcnow()
    get_db().insert(
        "tasks",
        {
            "id": task_id,
            "tenant_id": tenant_id,
            "conversation_id": None,
            "status": status,
            "input": "Need human confirm",
            "plan_json": "[]",
            "result": "",
            "trace_json": "[]",
            "created_at": now,
            "updated_at": now,
            "pause_reason": "human_approval_required",
            "pending_action_json": "{}",
            "hitl_decision": "",
            "hitl_decided_at": "",
            "hitl_checkpoint_json": "{}",
        },
    )
    return task_id


def _insert_lease(
    task_id: str,
    *,
    owner_id: str,
    fence_token: int,
    expires_at: str,
    acquired_at: Optional[str] = None,
) -> None:
    get_db().insert(
        "hitl_run_leases",
        {
            "task_id": task_id,
            "owner_id": owner_id,
            "fence_token": fence_token,
            "acquired_at": acquired_at or utcnow(),
            "expires_at": expires_at,
        },
    )


def _lease_row(task_id: str) -> Optional[Dict[str, Any]]:
    return get_db().fetchone(
        "SELECT * FROM hitl_run_leases WHERE task_id=?",
        (task_id,),
    )


class _LedgerTool(Tool):
    name = "gated_ledger"
    description = "Append a ledger entry. Requires human approval."
    requires_human_approval = True
    parameters = {
        "type": "object",
        "properties": {
            "entry": {"type": "string"},
            "amount": {"type": "integer"},
        },
        "required": ["entry", "amount"],
    }

    def __init__(self) -> None:
        self.runs: List[Dict[str, Any]] = []

    async def run(self, arguments: Dict[str, Any], ctx: ToolContext) -> ToolResult:
        self.runs.append(dict(arguments))
        return ToolResult(ok=True, output={"recorded": True, **arguments})


class _LedgerLLM:
    async def chat(
        self,
        messages: List[LLMMessage],
        tools: Optional[List[Dict[str, Any]]] = None,
        tool_choice: Any = None,
    ) -> LLMResponse:
        tool_names = []
        if tools:
            for item in tools:
                fn = item.get("function") if isinstance(item, dict) else None
                if isinstance(fn, dict) and fn.get("name"):
                    tool_names.append(fn["name"])
        if not tools:
            user = ""
            for message in messages:
                if message.role == "user" and message.content:
                    user = message.content
                    break
            if "Specialist results" in user:
                return LLMResponse(content="Ledger recorded.", model="scripted")
            return LLMResponse(
                content='{"steps":[{"agent":"analyst","goal":"record","tools":["gated_ledger"]}],"summary":"hitl"}',
                model="scripted",
            )
        joined = " ".join(
            (message.content or "") for message in messages if isinstance(message.content, str)
        )
        if "A human approved the pending action" in joined:
            return LLMResponse(content="SECOND_STEP_OK", model="scripted")
        if "gated_ledger" in tool_names:
            return LLMResponse(
                content=None,
                model="scripted",
                tool_calls=[
                    ToolCall(
                        id="tc_ledger",
                        name="gated_ledger",
                        arguments={"entry": "deposit", "amount": 5},
                        raw_arguments="",
                    )
                ],
            )
        return LLMResponse(content="unexpected", model="scripted")


def _install_ledger(svc) -> _LedgerTool:
    ledger = _LedgerTool()
    svc.tools.register(ledger)
    analyst = svc.agents.get("analyst")
    if analyst is not None and "gated_ledger" not in (analyst.tools or []):
        analyst.tools = list(analyst.tools or []) + ["gated_ledger"]
    return ledger


def test_resolve_ttl_fallback_and_minimum(monkeypatch):
    assert resolve_hitl_lease_ttl_s(None) == 60.0
    assert resolve_hitl_lease_ttl_s(12) == 12.0
    assert resolve_hitl_lease_ttl_s(0.2) == 1.0
    assert resolve_hitl_lease_ttl_s("nope") == 60.0
    monkeypatch.setenv("PROAGENT_HITL_LEASE_TTL_S", "not-a-number")
    from proagent_os.config import get_settings

    get_settings.cache_clear()
    assert resolve_hitl_lease_ttl_s() == 60.0
    monkeypatch.setenv("PROAGENT_HITL_LEASE_TTL_S", "0.25")
    get_settings.cache_clear()
    assert resolve_hitl_lease_ttl_s() == 1.0


def test_concurrent_acquire_exactly_one_wins():
    tid = _tenant("pk_lease_race")
    task_id = _seed_task(tid)
    barrier = threading.Barrier(2)
    results: List[Any] = [None, None]

    def worker(index: int, owner: str) -> None:
        barrier.wait()
        try:
            results[index] = acquire_hitl_lease(task_id, owner_id=owner, ttl_s=30)
        except Exception as exc:  # noqa: BLE001 — collect the loser
            results[index] = exc

    threads = [
        threading.Thread(target=worker, args=(0, "worker-a")),
        threading.Thread(target=worker, args=(1, "worker-b")),
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    winners = [item for item in results if not isinstance(item, Exception)]
    losers = [item for item in results if isinstance(item, Exception)]
    assert len(winners) == 1
    assert len(losers) == 1
    assert winners[0].fence_token == 1
    assert isinstance(losers[0], HitlLeaseConflict)
    assert losers[0].task_id == task_id
    stored = _lease_row(task_id)
    assert stored is not None
    assert stored["fence_token"] == 1
    assert stored["owner_id"] == winners[0].owner_id


def test_renew_and_release_require_matching_fence():
    tid = _tenant("pk_lease_fence")
    task_id = _seed_task(tid)
    lease = acquire_hitl_lease(task_id, owner_id="owner-1", ttl_s=30)
    assert lease.fence_token == 1
    original = _lease_row(task_id)
    assert original is not None

    assert renew_hitl_lease(task_id, 99, owner_id="owner-1", ttl_s=30) is False
    assert renew_hitl_lease(task_id, lease.fence_token, owner_id="other", ttl_s=30) is False
    assert release_hitl_lease(task_id, 99, owner_id="owner-1") is False
    assert release_hitl_lease(task_id, lease.fence_token, owner_id="other") is False
    intact = _lease_row(task_id)
    assert intact is not None
    assert intact["owner_id"] == "owner-1"
    assert intact["fence_token"] == 1
    assert intact["expires_at"] == original["expires_at"]

    assert renew_hitl_lease(task_id, lease.fence_token, owner_id="owner-1", ttl_s=30) is True
    renewed = _lease_row(task_id)
    assert renewed is not None
    assert renewed["expires_at"] >= original["expires_at"]
    assert release_hitl_lease(task_id, lease.fence_token, owner_id="owner-1") is True
    assert _lease_row(task_id) is None


def test_expiry_takeover_increments_fence_and_fences_stale_worker():
    tid = _tenant("pk_lease_takeover")
    task_id = _seed_task(tid)
    past = datetime.now(timezone.utc) - timedelta(seconds=5)
    first = acquire_hitl_lease(
        task_id,
        owner_id="stale-worker",
        ttl_s=1.0,
        now=past,
    )
    assert first.fence_token == 1
    now = datetime.now(timezone.utc)
    second = acquire_hitl_lease(
        task_id,
        owner_id="fresh-worker",
        ttl_s=30,
        now=now,
    )
    assert second.fence_token == 2
    assert second.owner_id == "fresh-worker"

    assert renew_hitl_lease(task_id, first.fence_token, owner_id="stale-worker", ttl_s=30) is False
    assert release_hitl_lease(task_id, first.fence_token, owner_id="stale-worker") is False
    assert is_lease_valid(task_id, first.fence_token, owner_id="stale-worker") is False
    held = _lease_row(task_id)
    assert held is not None
    assert held["owner_id"] == "fresh-worker"
    assert held["fence_token"] == 2
    active = get_hitl_lease(task_id)
    assert active is not None
    assert active["fence_token"] == 2
    assert "owner_id" in active


@pytest.mark.asyncio
async def test_api_live_lease_returns_409_without_mutating(monkeypatch):
    tid = _tenant("pk_lease_409")
    svc = get_services()
    ledger = _install_ledger(svc)
    monkeypatch.setattr(svc.orchestrator, "llm", _LedgerLLM())
    paused = await svc.orchestrator.run_task(tid, "Record a deposit")
    assert paused["status"] == STATUS_AWAITING_HUMAN
    task_id = paused["task_id"]
    future = (datetime.now(timezone.utc) + timedelta(seconds=60)).isoformat()
    _insert_lease(task_id, owner_id="live-worker", fence_token=1, expires_at=future)

    app = create_app()
    client = TestClient(app)
    headers = {"Authorization": "Bearer pk_lease_409"}
    detail = client.get(f"/api/v1/tasks/{task_id}", headers=headers)
    assert detail.status_code == 200
    assert detail.json()["hitl_lease_active"] is True

    blocked_resume = client.post(
        f"/api/v1/tasks/{task_id}/resume",
        headers=headers,
        json={"note": "go"},
    )
    assert blocked_resume.status_code == 409, blocked_resume.text
    assert LEASE_CONFLICT_MESSAGE in blocked_resume.json()["detail"]
    blocked_reject = client.post(
        f"/api/v1/tasks/{task_id}/reject",
        headers=headers,
        json={"note": "stop"},
    )
    assert blocked_reject.status_code == 409, blocked_reject.text
    assert LEASE_CONFLICT_MESSAGE in blocked_reject.json()["detail"]
    assert ledger.runs == []
    row = get_db().fetchone("SELECT status FROM tasks WHERE id=?", (task_id,))
    assert row["status"] == STATUS_AWAITING_HUMAN
    receipts = get_db().fetchall(
        "SELECT id FROM hitl_execute_receipts WHERE task_id=?",
        (task_id,),
    )
    assert receipts == []
    held = _lease_row(task_id)
    assert held is not None
    assert held["owner_id"] == "live-worker"

    running_id = _seed_task(tid, status=STATUS_RUNNING)
    _insert_lease(running_id, owner_id="live-worker", fence_token=3, expires_at=future)
    running_resume = client.post(f"/api/v1/tasks/{running_id}/resume", headers=headers)
    running_reject = client.post(f"/api/v1/tasks/{running_id}/reject", headers=headers)
    assert running_resume.status_code == 409, running_resume.text
    assert running_reject.status_code == 409, running_reject.text
    still = get_db().fetchone("SELECT status FROM tasks WHERE id=?", (running_id,))
    assert still["status"] == STATUS_RUNNING
    assert ledger.runs == []


@pytest.mark.asyncio
async def test_expired_lease_recovery_takes_over_and_releases(monkeypatch):
    tid = _tenant("pk_lease_recover")
    svc = get_services()
    ledger = _install_ledger(svc)
    monkeypatch.setattr(svc.orchestrator, "llm", _LedgerLLM())
    paused = await svc.orchestrator.run_task(tid, "Record a deposit")
    task_id = paused["task_id"]

    from proagent_os.harness.orchestrator import Orchestrator

    original = Orchestrator._run_specialist

    async def crash_after_reopen(self, *args, **kwargs):
        if kwargs.get("hitl_resume_note"):
            raise RuntimeError("synthetic crash after task reopened to running")
        return await original(self, *args, **kwargs)

    monkeypatch.setattr(Orchestrator, "_run_specialist", crash_after_reopen)
    with pytest.raises(RuntimeError, match="reopened to running"):
        await svc.orchestrator.resume_after_hitl(tid, task_id, actor="ops")
    monkeypatch.setattr(Orchestrator, "_run_specialist", original)

    row = get_db().fetchone("SELECT status FROM tasks WHERE id=?", (task_id,))
    assert row["status"] == STATUS_RUNNING
    assert ledger.runs == [{"entry": "deposit", "amount": 5}]
    # Dead worker left an expired lease behind.
    past = (datetime.now(timezone.utc) - timedelta(seconds=5)).isoformat()
    if _lease_row(task_id) is None:
        _insert_lease(
            task_id,
            owner_id="dead-worker",
            fence_token=1,
            expires_at=past,
            acquired_at=past,
        )
    else:
        get_db().update(
            "hitl_run_leases",
            {"expires_at": past, "owner_id": "dead-worker", "fence_token": 1},
            "task_id=?",
            (task_id,),
        )

    app = create_app()
    client = TestClient(app)
    headers = {"Authorization": "Bearer pk_lease_recover"}
    resumed = client.post(
        f"/api/v1/tasks/{task_id}/resume",
        headers=headers,
        json={"note": "recover"},
    )
    assert resumed.status_code == 200, resumed.text
    body = resumed.json()
    assert body["status"] == STATUS_COMPLETED
    assert body.get("hitl") == "recovered"
    assert ledger.runs == [{"entry": "deposit", "amount": 5}]
    assert _lease_row(task_id) is None
    detail = client.get(f"/api/v1/tasks/{task_id}", headers=headers)
    assert detail.json()["hitl_lease_active"] is False


@pytest.mark.asyncio
async def test_normal_pause_resume_releases_lease(monkeypatch):
    tid = _tenant("pk_lease_e2e")
    svc = get_services()
    ledger = _install_ledger(svc)
    monkeypatch.setattr(svc.orchestrator, "llm", _LedgerLLM())
    paused = await svc.orchestrator.run_task(tid, "Record a deposit")
    task_id = paused["task_id"]
    assert _lease_row(task_id) is None

    app = create_app()
    client = TestClient(app)
    headers = {"Authorization": "Bearer pk_lease_e2e"}
    resumed = client.post(
        f"/api/v1/tasks/{task_id}/resume",
        headers=headers,
        json={"note": "ok"},
    )
    assert resumed.status_code == 200, resumed.text
    assert resumed.json()["status"] == STATUS_COMPLETED
    assert ledger.runs == [{"entry": "deposit", "amount": 5}]
    assert _lease_row(task_id) is None
    leftover = get_db().fetchall("SELECT task_id FROM hitl_run_leases")
    assert leftover == []
