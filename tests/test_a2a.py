"""A2A protocol server adapter: discovery, JSON-RPC, HITL, isolation, RBAC."""

from __future__ import annotations

import json
import time
from typing import Any, Dict, List, Optional

import pytest
from fastapi.testclient import TestClient

from proagent_os.config import get_settings
from proagent_os.db import get_db, new_id, utcnow
from proagent_os.harness.a2a import (
    extract_goal_from_a2a_params,
    map_task_state_to_a2a,
    parse_jsonrpc_body,
    validate_jsonrpc_envelope,
    A2AError,
)
from proagent_os.llm.mock import MOCK_HITL_DEMO_MARKER
from proagent_os.main import create_app
from proagent_os.services import get_services

ADMIN = {"Authorization": "Bearer test-admin-key"}
HITL_PROMPT = "Pause this run for human approval before continuing. " + MOCK_HITL_DEMO_MARKER


def _enable_a2a(monkeypatch: pytest.MonkeyPatch, **extra: str) -> None:
    monkeypatch.setenv("PROAGENT_A2A_ENABLED", "true")
    for key, value in extra.items():
        monkeypatch.setenv(key, value)
    get_settings.cache_clear()


def _client() -> TestClient:
    return TestClient(create_app())


def _create_tenant(client: TestClient, name: str = "A2A Co") -> dict:
    resp = client.post("/api/v1/tenants", headers=ADMIN, json={"name": name, "tone": "concise"})
    assert resp.status_code == 200, resp.text
    return resp.json()


def _auth(api_key: str) -> dict:
    return {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}


def _rpc(
    method: str,
    params: Optional[dict] = None,
    *,
    rpc_id: Any = 1,
) -> dict:
    return {"jsonrpc": "2.0", "id": rpc_id, "method": method, "params": params or {}}


def _text_message(text: str, **extra: Any) -> dict:
    message = {
        "role": "user",
        "parts": [{"kind": "text", "text": text}],
        "messageId": "msg-test-1",
        "kind": "message",
    }
    message.update(extra)
    return message


def _post_rpc(client: TestClient, api_key: str, body: Any) -> Any:
    if isinstance(body, (dict, list)):
        return client.post("/api/v1/a2a", headers=_auth(api_key), json=body)
    return client.post(
        "/api/v1/a2a",
        headers=_auth(api_key),
        content=body,
    )


def _parse_sse_rpc(raw: str) -> List[Dict[str, Any]]:
    events: List[Dict[str, Any]] = []
    for block in raw.replace("\r\n", "\n").split("\n\n"):
        if not block.strip() or block.strip().startswith(":"):
            continue
        data_lines = [
            line.split(":", 1)[1].strip()
            for line in block.split("\n")
            if line.startswith("data:")
        ]
        if not data_lines:
            continue
        events.append(json.loads("\n".join(data_lines)))
    return events


def test_a2a_disabled_by_default_returns_404():
    with _client() as client:
        assert client.get("/.well-known/agent.json").status_code == 404
        assert client.get("/.well-known/agent-card.json").status_code == 404
        denied = client.post("/api/v1/a2a", json=_rpc("tasks/get", {"id": "missing"}))
        assert denied.status_code == 404


def test_agent_card_schema_and_public_url_override(monkeypatch: pytest.MonkeyPatch):
    _enable_a2a(
        monkeypatch,
        PROAGENT_A2A_PUBLIC_URL="https://agents.example.com",
    )
    with _client() as client:
        tenant = _create_tenant(client)
        for path in ("/.well-known/agent.json", "/.well-known/agent-card.json"):
            resp = client.get(path)
            assert resp.status_code == 200, resp.text
            card = resp.json()
            assert card["name"]
            assert card["description"]
            assert card["version"] == "0.1.1"
            assert card["protocolVersion"] == "0.2.5"
            assert card["url"] == "https://agents.example.com/api/v1/a2a"
            assert card["capabilities"]["streaming"] is True
            assert card["capabilities"]["pushNotifications"] is False
            assert card["capabilities"]["stateTransitionHistory"] is True
            assert card["defaultInputModes"] == ["text/plain", "application/json"]
            assert card["defaultOutputModes"] == ["text/plain", "application/json"]
            assert card["skills"]
            skill = card["skills"][0]
            assert skill["id"] and skill["name"] and skill["description"]
            assert isinstance(skill["tags"], list)
            dumped = json.dumps(card)
            assert tenant["api_key"] not in dumped
            assert "pk_" not in dumped
            assert "sk-" not in dumped
            assert tenant["id"] not in dumped
            assert "securitySchemes" in card
            assert "authentication" in card
            api_key_scheme = card["securitySchemes"]["apiKey"]
            assert isinstance(api_key_scheme, dict)
            assert api_key_scheme["type"] == "apiKey"
            assert api_key_scheme["name"] == "X-API-Key"
            assert card["security"][1]["apiKey"] == []


def test_agent_card_falls_back_to_request_base_url(monkeypatch: pytest.MonkeyPatch):
    _enable_a2a(monkeypatch)
    with _client() as client:
        resp = client.get("/.well-known/agent.json")
        assert resp.status_code == 200, resp.text
        assert resp.json()["url"].endswith("/api/v1/a2a")


def test_jsonrpc_validation_errors(monkeypatch: pytest.MonkeyPatch):
    _enable_a2a(monkeypatch)
    with _client() as client:
        tenant = _create_tenant(client)
        key = tenant["api_key"]

        parsed = _post_rpc(client, key, "{not-json")
        assert parsed.status_code == 200, parsed.text
        assert parsed.json()["error"]["code"] == -32700

        invalid = _post_rpc(client, key, {"jsonrpc": "1.0", "id": 1, "method": "tasks/get"})
        assert invalid.json()["error"]["code"] == -32600

        missing_method = _post_rpc(client, key, {"jsonrpc": "2.0", "id": 2})
        assert missing_method.json()["error"]["code"] == -32600

        unknown = _post_rpc(client, key, _rpc("tasks/unknown", {"id": "x"}))
        assert unknown.json()["error"]["code"] == -32601

        bad_params = _post_rpc(client, key, _rpc("message/send", {"message": {"role": "user"}}))
        assert bad_params.json()["error"]["code"] == -32602

        missing_id = _post_rpc(client, key, _rpc("tasks/get", {}))
        assert missing_id.json()["error"]["code"] == -32602


def test_message_send_and_legacy_alias_complete(monkeypatch: pytest.MonkeyPatch):
    _enable_a2a(monkeypatch)
    with _client() as client:
        tenant = _create_tenant(client)
        key = tenant["api_key"]
        for method in ("message/send", "tasks/send"):
            resp = _post_rpc(
                client,
                key,
                _rpc(method, {"message": _text_message("Summarize conversion risks")}),
            )
            assert resp.status_code == 200, resp.text
            body = resp.json()
            assert body["jsonrpc"] == "2.0"
            task = body["result"]
            assert task["kind"] == "task"
            assert task["id"]
            assert task["contextId"]
            assert task["status"]["state"] == "completed"
            assert task["artifacts"]
            kinds = {part["kind"] for part in task["artifacts"][0]["parts"]}
            assert "text" in kinds
            assert "tenant_id" not in (task.get("metadata") or {})
            assert task["metadata"]["proagent_status"] == "completed"


def test_nonblocking_send_then_get(monkeypatch: pytest.MonkeyPatch):
    _enable_a2a(monkeypatch)
    with _client() as client:
        tenant = _create_tenant(client)
        key = tenant["api_key"]
        resp = _post_rpc(
            client,
            key,
            _rpc(
                "message/send",
                {
                    "message": _text_message("Summarize conversion risks"),
                    "configuration": {"blocking": False},
                },
            ),
        )
        assert resp.status_code == 200, resp.text
        task = resp.json()["result"]
        assert task["status"]["state"] in {"submitted", "working"}
        task_id = task["id"]
        deadline = time.monotonic() + 8.0
        final = task
        while time.monotonic() < deadline:
            poll = _post_rpc(client, key, _rpc("tasks/get", {"id": task_id}))
            assert poll.status_code == 200, poll.text
            final = poll.json()["result"]
            if final["status"]["state"] in {"completed", "failed", "input-required"}:
                break
            time.sleep(0.05)
        assert final["status"]["state"] == "completed"
        assert final["artifacts"]


def test_hitl_pause_maps_to_input_required(monkeypatch: pytest.MonkeyPatch):
    _enable_a2a(monkeypatch)
    with _client() as client:
        tenant = _create_tenant(client)
        resp = _post_rpc(
            client,
            tenant["api_key"],
            _rpc("message/send", {"message": _text_message(HITL_PROMPT)}),
        )
        assert resp.status_code == 200, resp.text
        task = resp.json()["result"]
        assert task["status"]["state"] == "input-required"
        message = task["status"]["message"]
        assert message["role"] == "agent"
        text = message["parts"][0]["text"].lower()
        assert "approval" in text or "human" in text
        dumped = json.dumps(task)
        assert "arguments" not in dumped


def test_tasks_get_and_cancel_are_tenant_isolated(monkeypatch: pytest.MonkeyPatch):
    _enable_a2a(monkeypatch)
    with _client() as client:
        tenant_a = _create_tenant(client, "Tenant A")
        tenant_b = _create_tenant(client, "Tenant B")
        created = _post_rpc(
            client,
            tenant_a["api_key"],
            _rpc(
                "message/send",
                {
                    "message": _text_message("Summarize conversion risks"),
                    "configuration": {"blocking": False},
                },
            ),
        )
        task_id = created.json()["result"]["id"]

        own = _post_rpc(client, tenant_a["api_key"], _rpc("tasks/get", {"id": task_id}))
        assert own.json()["result"]["id"] == task_id

        cross_get = _post_rpc(client, tenant_b["api_key"], _rpc("tasks/get", {"id": task_id}))
        assert cross_get.json()["error"]["code"] == -32001

        cross_cancel = _post_rpc(
            client, tenant_b["api_key"], _rpc("tasks/cancel", {"id": task_id})
        )
        assert cross_cancel.json()["error"]["code"] == -32001

        missing = _post_rpc(client, tenant_a["api_key"], _rpc("tasks/get", {"id": "task_missing"}))
        assert missing.json()["error"]["code"] == -32001


def test_cancel_awaiting_human_task(monkeypatch: pytest.MonkeyPatch):
    _enable_a2a(monkeypatch)
    with _client() as client:
        tenant = _create_tenant(client)
        paused = _post_rpc(
            client,
            tenant["api_key"],
            _rpc("message/send", {"message": _text_message(HITL_PROMPT)}),
        )
        task_id = paused.json()["result"]["id"]
        canceled = _post_rpc(
            client, tenant["api_key"], _rpc("tasks/cancel", {"id": task_id})
        )
        assert canceled.status_code == 200, canceled.text
        assert canceled.json()["result"]["status"]["state"] == "canceled"

        again = _post_rpc(
            client, tenant["api_key"], _rpc("tasks/cancel", {"id": task_id})
        )
        assert again.json()["result"]["status"]["state"] == "canceled"


def test_cancel_completed_is_not_cancelable(monkeypatch: pytest.MonkeyPatch):
    _enable_a2a(monkeypatch)
    with _client() as client:
        tenant = _create_tenant(client)
        done = _post_rpc(
            client,
            tenant["api_key"],
            _rpc("message/send", {"message": _text_message("Summarize conversion risks")}),
        )
        task_id = done.json()["result"]["id"]
        canceled = _post_rpc(
            client, tenant["api_key"], _rpc("tasks/cancel", {"id": task_id})
        )
        assert canceled.json()["error"]["code"] == -32002


def test_message_stream_emits_status_artifact_and_final(monkeypatch: pytest.MonkeyPatch):
    _enable_a2a(monkeypatch)
    with _client() as client:
        tenant = _create_tenant(client)
        for method in ("message/stream", "tasks/sendSubscribe"):
            resp = client.post(
                "/api/v1/a2a",
                headers=_auth(tenant["api_key"]),
                json=_rpc(method, {"message": _text_message("Summarize conversion risks")}),
            )
            assert resp.status_code == 200, resp.text
            assert "text/event-stream" in (resp.headers.get("content-type") or "")
            events = _parse_sse_rpc(resp.text)
            assert events
            kinds = []
            finals = []
            for event in events:
                assert event["jsonrpc"] == "2.0"
                result = event["result"]
                kinds.append(result.get("kind"))
                if result.get("kind") == "status-update":
                    finals.append(result.get("final"))
            assert "status-update" in kinds
            assert "artifact-update" in kinds
            assert True in finals
            assert events[-1]["result"].get("final") is True


def test_scoped_key_rbac_enforcement(monkeypatch: pytest.MonkeyPatch):
    _enable_a2a(monkeypatch)
    with _client() as client:
        tenant = _create_tenant(client)
        reader = client.post(
            "/api/v1/tenants/me/keys",
            headers=_auth(tenant["api_key"]),
            json={"name": "reader", "scopes": ["task.read"]},
        )
        assert reader.status_code == 200, reader.text
        reader_key = reader.json()["api_key"]

        denied_send = _post_rpc(
            client,
            reader_key,
            _rpc("message/send", {"message": _text_message("Summarize conversion risks")}),
        )
        assert denied_send.status_code in {200, 403}
        if denied_send.status_code == 200:
            assert denied_send.json()["error"]["code"] == -32003

        created = _post_rpc(
            client,
            tenant["api_key"],
            _rpc("message/send", {"message": _text_message("Summarize conversion risks")}),
        )
        task_id = created.json()["result"]["id"]
        allowed_get = _post_rpc(client, reader_key, _rpc("tasks/get", {"id": task_id}))
        assert allowed_get.status_code == 200, allowed_get.text
        assert allowed_get.json()["result"]["id"] == task_id

        denied_cancel = _post_rpc(client, reader_key, _rpc("tasks/cancel", {"id": task_id}))
        assert denied_cancel.status_code in {200, 403}
        if denied_cancel.status_code == 200:
            assert denied_cancel.json()["error"]["code"] == -32003

        writer = client.post(
            "/api/v1/tenants/me/keys",
            headers=_auth(tenant["api_key"]),
            json={"name": "writer", "scopes": ["task.write"]},
        )
        writer_key = writer.json()["api_key"]
        denied_get = _post_rpc(client, writer_key, _rpc("tasks/get", {"id": task_id}))
        assert denied_get.status_code in {200, 403}
        if denied_get.status_code == 200:
            assert denied_get.json()["error"]["code"] == -32003


def test_follow_up_context_id_reuses_conversation(monkeypatch: pytest.MonkeyPatch):
    _enable_a2a(monkeypatch)
    with _client() as client:
        tenant = _create_tenant(client)
        first = _post_rpc(
            client,
            tenant["api_key"],
            _rpc("message/send", {"message": _text_message("Summarize conversion risks")}),
        )
        assert first.status_code == 200, first.text
        context_id = first.json()["result"]["contextId"]
        first_id = first.json()["result"]["id"]
        second = _post_rpc(
            client,
            tenant["api_key"],
            _rpc(
                "message/send",
                {"message": _text_message("Continue the same brief", contextId=context_id)},
            ),
        )
        assert second.status_code == 200, second.text
        second_id = second.json()["result"]["id"]
        assert second.json()["result"]["contextId"] == context_id
        rows = get_db().fetchall(
            "SELECT id, conversation_id FROM tasks WHERE id IN (?, ?)",
            (first_id, second_id),
        )
        conv_ids = {str(row["conversation_id"]) for row in rows}
        assert len(conv_ids) == 1
        assert context_id in conv_ids or get_db().fetchone(
            "SELECT id FROM conversations WHERE id=? AND tenant_id=?",
            (next(iter(conv_ids)), tenant["id"]),
        )


def test_stream_failure_ends_with_failed_state(monkeypatch: pytest.MonkeyPatch):
    _enable_a2a(monkeypatch)
    with _client() as client:
        tenant = _create_tenant(client)

        async def _boom(*_args, **kwargs):
            sink = kwargs.get("event_sink")
            task_id = new_id("task")
            conv = get_services().orchestrator.memory.create_conversation(
                tenant["id"], title="boom"
            )
            now = utcnow()
            get_db().insert(
                "tasks",
                {
                    "id": task_id,
                    "tenant_id": tenant["id"],
                    "conversation_id": conv,
                    "status": "running",
                    "input": "fail please",
                    "created_at": now,
                    "updated_at": now,
                },
            )
            if sink is not None:
                sink.set_task_id(task_id)
                await sink.emit("task.started", {"task_id": task_id}, task_id=task_id)
            raise RuntimeError("planner exploded")

        monkeypatch.setattr(get_services().orchestrator, "run_task", _boom)
        resp = client.post(
            "/api/v1/a2a",
            headers=_auth(tenant["api_key"]),
            json=_rpc("message/stream", {"message": _text_message("fail please")}),
        )
        assert resp.status_code == 200, resp.text
        events = _parse_sse_rpc(resp.text)
        assert events
        final = events[-1]["result"]
        assert final.get("kind") == "status-update"
        assert final.get("final") is True
        assert final["status"]["state"] == "failed"
        text = final["status"]["message"]["parts"][0]["text"]
        assert "planner exploded" in text or "RuntimeError" in text or "failed" in text.lower()


def test_unauthenticated_rpc_is_401_when_enabled(monkeypatch: pytest.MonkeyPatch):
    _enable_a2a(monkeypatch)
    with _client() as client:
        resp = client.post("/api/v1/a2a", json=_rpc("tasks/get", {"id": "x"}))
        assert resp.status_code == 401


def test_state_mapping_and_goal_extraction_helpers():
    assert map_task_state_to_a2a("pending") == "submitted"
    assert map_task_state_to_a2a("queued") == "submitted"
    assert map_task_state_to_a2a("running") == "working"
    assert map_task_state_to_a2a("in_progress") == "working"
    assert map_task_state_to_a2a("awaiting_human") == "input-required"
    assert map_task_state_to_a2a("completed") == "completed"
    assert map_task_state_to_a2a("done") == "completed"
    assert map_task_state_to_a2a("failed") == "failed"
    assert map_task_state_to_a2a("error") == "failed"
    assert map_task_state_to_a2a("canceled") == "canceled"
    assert map_task_state_to_a2a("cancelled") == "canceled"

    extracted = extract_goal_from_a2a_params(
        {
            "message": {
                "role": "user",
                "contextId": "sess_1",
                "parts": [
                    {"type": "text", "text": "Hello"},
                    {"kind": "data", "data": {"goal": "world"}},
                ],
            },
            "configuration": {"blocking": False},
            "metadata": {"session_id": "sess_override"},
        }
    )
    assert "Hello" in extracted["goal"]
    assert "world" in extracted["goal"]
    assert extracted["blocking"] is False
    assert extracted["session_id"] == "sess_override"

    with pytest.raises(A2AError) as parse_err:
        parse_jsonrpc_body("nope")
    assert parse_err.value.code == -32700

    with pytest.raises(A2AError) as invalid:
        validate_jsonrpc_envelope(["not", "an", "object"])
    assert invalid.value.code == -32600
