"""Dedicated ``task.decide`` RBAC for task-run HITL resume/reject."""

from __future__ import annotations

from typing import Any, Dict, List

from fastapi.testclient import TestClient

from proagent_os.db import get_db
from proagent_os.harness.hitl import TaskHitlService, execute_fingerprint
from proagent_os.llm.mock import MOCK_HITL_DEMO_MARKER
from proagent_os.main import create_app
from proagent_os.rbac import Permission, Role, has_permission, set_tenant_role
from proagent_os.services import get_services

ADMIN = {"Authorization": "Bearer test-admin-key"}
HITL_PROMPT = (
    "Pause this run for human approval before continuing. " + MOCK_HITL_DEMO_MARKER
)


def _client() -> TestClient:
    return TestClient(create_app())


def _create(client: TestClient, name: str) -> dict:
    resp = client.post(
        "/api/v1/tenants",
        headers=ADMIN,
        json={"name": name, "tone": "concise"},
    )
    assert resp.status_code == 200, resp.text
    return resp.json()


def _headers(api_key: str) -> dict:
    return {"Authorization": f"Bearer {api_key}"}


def _set_role(client: TestClient, tenant_id: str, role: str) -> None:
    updated = client.put(
        f"/api/v1/tenants/{tenant_id}/role",
        headers=ADMIN,
        json={"role": role},
    )
    assert updated.status_code == 200, updated.text
    assert updated.json()["role"] == role


def _pause_task(client: TestClient, headers: dict) -> str:
    started = client.post(
        "/api/v1/tasks",
        headers=headers,
        json={"input": HITL_PROMPT},
    )
    assert started.status_code == 200, started.text
    body = started.json()
    assert body["status"] == "awaiting_human"
    return body["task_id"]


def _task_row(task_id: str) -> dict:
    row = get_db().fetchone(
        "SELECT status, hitl_decision, pending_action_json FROM tasks WHERE id=?",
        (task_id,),
    )
    assert row is not None
    return row


def _receipts(task_id: str) -> list:
    return get_db().fetchall(
        "SELECT id, status FROM hitl_execute_receipts WHERE task_id=?",
        (task_id,),
    )


def _spy_approval_runs() -> List[Dict[str, Any]]:
    tool = get_services().tools.get("request_run_approval")
    calls: List[Dict[str, Any]] = []
    original = tool.run

    async def wrapped(arguments, ctx):
        calls.append({"arguments": dict(arguments) if isinstance(arguments, dict) else arguments})
        return await original(arguments, ctx)

    tool.run = wrapped
    return calls


def test_task_decide_is_separate_from_write_and_run():
    assert has_permission("tenant_runner", Permission.TASK_WRITE)
    assert has_permission("tenant_runner", Permission.TASK_RUN)
    assert not has_permission("tenant_runner", Permission.TASK_DECIDE)
    assert has_permission("tenant_approver", Permission.TASK_DECIDE)
    assert has_permission("tenant_approver", Permission.TASK_READ)
    assert not has_permission("tenant_approver", Permission.TASK_WRITE)
    assert has_permission("tenant_operator", Permission.TASK_DECIDE)
    assert has_permission("admin", Permission.TASK_DECIDE)
    assert not has_permission("tenant_readonly", Permission.TASK_DECIDE)


def test_default_operator_key_can_still_resume_and_reject():
    """Default api_key / mock path: a new tenant key stays tenant_operator."""
    with _client() as client:
        created = _create(client, "Default Decide Co")
        headers = _headers(created["api_key"])
        me = client.get("/api/v1/tenants/me", headers=headers)
        assert me.status_code == 200
        assert me.json()["role"] == "tenant_operator"

        approved_id = _pause_task(client, headers)
        resumed = client.post(
            f"/api/v1/tasks/{approved_id}/resume",
            headers=headers,
            json={"note": "ok"},
        )
        assert resumed.status_code == 200, resumed.text
        assert resumed.json()["status"] == "completed"
        assert resumed.json()["hitl_decision"] == "approved"

        rejected_id = _pause_task(client, headers)
        rejected = client.post(
            f"/api/v1/tasks/{rejected_id}/reject",
            headers=headers,
            json={"note": "no"},
        )
        assert rejected.status_code == 200, rejected.text
        assert rejected.json()["status"] == "cancelled"
        assert rejected.json()["hitl_decision"] == "rejected"


def test_runner_cannot_resume_or_reject_and_task_stays_paused():
    with _client() as client:
        created = _create(client, "Runner Co")
        headers = _headers(created["api_key"])
        task_id = _pause_task(client, headers)
        _set_role(client, created["id"], Role.TENANT_RUNNER.value)

        runs = _spy_approval_runs()
        denied_resume = client.post(
            f"/api/v1/tasks/{task_id}/resume",
            headers=headers,
            json={"note": "self-approve"},
        )
        assert denied_resume.status_code == 403, denied_resume.text
        assert denied_resume.json()["detail"] == "Role tenant_runner cannot task.decide"

        denied_reject = client.post(
            f"/api/v1/tasks/{task_id}/reject",
            headers=headers,
            json={"note": "self-reject"},
        )
        assert denied_reject.status_code == 403, denied_reject.text
        assert denied_reject.json()["detail"] == "Role tenant_runner cannot task.decide"

        row = _task_row(task_id)
        assert row["status"] == "awaiting_human"
        assert row["hitl_decision"] == ""
        assert _receipts(task_id) == []
        assert runs == []

        listed = client.get("/api/v1/tasks", headers=headers)
        assert listed.status_code == 200
        assert any(item["id"] == task_id for item in listed.json())


def test_approver_can_inspect_resume_reexecute_and_reject():
    with _client() as client:
        created = _create(client, "Approver Co")
        operator = _headers(created["api_key"])
        resume_id = _pause_task(client, operator)
        reject_id = _pause_task(client, operator)
        reexecute_id = _pause_task(client, operator)

        _set_role(client, created["id"], Role.TENANT_APPROVER.value)
        headers = operator

        me = client.get("/api/v1/tenants/me", headers=headers)
        assert me.status_code == 200
        assert me.json()["role"] == "tenant_approver"

        denied_create = client.post(
            "/api/v1/tasks",
            headers=headers,
            json={"input": HITL_PROMPT},
        )
        assert denied_create.status_code == 403, denied_create.text
        assert denied_create.json()["detail"] == "Role tenant_approver cannot task.write"

        detail = client.get(f"/api/v1/tasks/{resume_id}", headers=headers)
        assert detail.status_code == 200, detail.text
        assert detail.json()["status"] == "awaiting_human"

        resumed = client.post(
            f"/api/v1/tasks/{resume_id}/resume",
            headers=headers,
            json={"note": "human ok"},
        )
        assert resumed.status_code == 200, resumed.text
        assert resumed.json()["status"] == "completed"
        assert resumed.json()["hitl_decision"] == "approved"
        receipts = get_services().hitl.list_execute_receipts(created["id"], resume_id)
        assert len(receipts) == 1
        assert receipts[0]["status"] == "succeeded"

        rejected = client.post(
            f"/api/v1/tasks/{reject_id}/reject",
            headers=headers,
            json={"note": "human no"},
        )
        assert rejected.status_code == 200, rejected.text
        assert rejected.json()["status"] == "cancelled"
        assert get_services().hitl.list_execute_receipts(created["id"], reject_id) == []

        # In-flight receipt: plain resume is 409; approver may send reexecute.
        fingerprint_ready = client.get(f"/api/v1/tasks/{reexecute_id}", headers=headers)
        assert fingerprint_ready.status_code == 200
        pending = fingerprint_ready.json()["pending_action"]
        args = pending["arguments"]
        tool_name = pending["tool"]
        args_hash, fingerprint = execute_fingerprint(reexecute_id, tool_name, args)
        TaskHitlService().claim_execute_receipt(
            tenant_id=created["id"],
            task_id=reexecute_id,
            tool_call_id=pending.get("tool_call_id") or "tc_reexec",
            tool_name=tool_name,
            args_hash=args_hash,
            fingerprint=fingerprint,
        )
        blocked = client.post(
            f"/api/v1/tasks/{reexecute_id}/resume",
            headers=headers,
            json={"note": "again"},
        )
        assert blocked.status_code == 409, blocked.text
        assert _task_row(reexecute_id)["status"] == "awaiting_human"

        reexecuted = client.post(
            f"/api/v1/tasks/{reexecute_id}/resume",
            headers=headers,
            json={"note": "retry", "reexecute": True},
        )
        assert reexecuted.status_code == 200, reexecuted.text
        assert reexecuted.json()["status"] == "completed"


def test_cross_tenant_approver_cannot_decide_foreign_task():
    with _client() as client:
        owner = _create(client, "Owner Co")
        stranger = _create(client, "Stranger Co")
        owner_headers = _headers(owner["api_key"])
        task_id = _pause_task(client, owner_headers)

        _set_role(client, stranger["id"], Role.TENANT_APPROVER.value)
        stranger_headers = _headers(stranger["api_key"])

        missing = client.get(f"/api/v1/tasks/{task_id}", headers=stranger_headers)
        assert missing.status_code == 404

        denied_resume = client.post(
            f"/api/v1/tasks/{task_id}/resume",
            headers=stranger_headers,
            json={"note": "not yours"},
        )
        assert denied_resume.status_code == 404, denied_resume.text

        denied_reject = client.post(
            f"/api/v1/tasks/{task_id}/reject",
            headers=stranger_headers,
            json={"note": "not yours"},
        )
        assert denied_reject.status_code == 404, denied_reject.text

        row = _task_row(task_id)
        assert row["status"] == "awaiting_human"
        assert row["hitl_decision"] == ""
        assert _receipts(task_id) == []


def test_admin_still_cannot_resume_or_reject_with_admin_key():
    with _client() as client:
        created = _create(client, "Admin Guard Co")
        headers = _headers(created["api_key"])
        task_id = _pause_task(client, headers)

        denied = client.post(f"/api/v1/tasks/{task_id}/resume", headers=ADMIN)
        assert denied.status_code == 400
        assert denied.json()["detail"] == "Use a tenant API key"
        denied_reject = client.post(f"/api/v1/tasks/{task_id}/reject", headers=ADMIN)
        assert denied_reject.status_code == 400
        assert _task_row(task_id)["status"] == "awaiting_human"


def test_readonly_still_cannot_decide_and_default_auth_mode_unchanged():
    from proagent_os.config import get_settings

    assert get_settings().auth_mode == "api_key"
    with _client() as client:
        created = _create(client, "Readonly Decide Co")
        headers = _headers(created["api_key"])
        task_id = _pause_task(client, headers)
        set_tenant_role(created["id"], Role.TENANT_READONLY.value)

        denied = client.post(f"/api/v1/tasks/{task_id}/resume", headers=headers)
        assert denied.status_code == 403
        assert denied.json()["detail"] == "Role tenant_readonly cannot task.decide"
        assert _task_row(task_id)["status"] == "awaiting_human"

        listed = client.get(f"/api/v1/tasks/{task_id}", headers=headers)
        assert listed.status_code == 200
        assert listed.json()["status"] == "awaiting_human"
