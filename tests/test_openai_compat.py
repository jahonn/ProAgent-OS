"""Opt-in OpenAI-compatible /v1/models and /v1/chat/completions gateway."""

from __future__ import annotations

import json
from typing import Any, Dict, List

import pytest
from fastapi.testclient import TestClient

from proagent_os.config import get_settings
from proagent_os.db import get_db
from proagent_os.harness.cache import invalidate_policy_cache, upsert_policy as upsert_cache_policy
from proagent_os.harness.dlp import invalidate_policy_cache as invalidate_dlp_cache
from proagent_os.llm.mock import MOCK_HITL_DEMO_MARKER
from proagent_os.main import create_app
from proagent_os.services import get_services

ADMIN = {"Authorization": "Bearer test-admin-key"}
HITL_PROMPT = "Pause this run for human approval before continuing. " + MOCK_HITL_DEMO_MARKER
EMAIL = "alice.openai@example.com"
PERSON_SCHEMA = {
    "type": "object",
    "properties": {
        "name": {"type": "string", "minLength": 1},
        "age": {"type": "integer", "minimum": 0, "maximum": 150},
        "tags": {
            "type": "array",
            "items": {"type": "string"},
            "minItems": 1,
            "maxItems": 4,
        },
        "role": {"type": "string", "enum": ["analyst", "researcher"]},
    },
    "required": ["name", "age", "tags", "role"],
    "additionalProperties": False,
}


@pytest.fixture(autouse=True)
def _clear_policy_caches():
    invalidate_dlp_cache()
    invalidate_policy_cache()
    yield
    invalidate_dlp_cache()
    invalidate_policy_cache()


def _enable(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PROAGENT_OPENAI_COMPAT_ENABLED", "true")
    get_settings.cache_clear()


def _client() -> TestClient:
    return TestClient(create_app())


def _create_tenant(client: TestClient, name: str = "OpenAI Co") -> dict:
    resp = client.post("/api/v1/tenants", headers=ADMIN, json={"name": name, "tone": "concise"})
    assert resp.status_code == 200, resp.text
    return resp.json()


def _auth(api_key: str) -> dict:
    return {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}


def _chat_body(**extra: Any) -> dict:
    body = {
        "model": "proagent-default",
        "messages": [{"role": "user", "content": "Summarize conversion risks"}],
    }
    body.update(extra)
    return body


def _parse_sse(raw: str) -> List[Any]:
    events: List[Any] = []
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
        payload = "\n".join(data_lines)
        if payload == "[DONE]":
            events.append("[DONE]")
        else:
            events.append(json.loads(payload))
    return events


def _assert_openai_error(resp, status: int) -> dict:
    assert resp.status_code == status, resp.text
    body = resp.json()
    assert "error" in body
    assert body["error"]["message"]
    assert body["error"]["type"]
    return body


def test_openai_compat_disabled_by_default_returns_404():
    with _client() as client:
        models = client.get("/v1/models")
        chat = client.post("/v1/chat/completions", json=_chat_body())
        assert models.status_code == 404
        assert chat.status_code == 404
        assert "disabled" in models.json()["error"]["message"].lower()
        assert "disabled" in chat.json()["error"]["message"].lower()


def test_auth_and_scoped_key_enforcement(monkeypatch: pytest.MonkeyPatch):
    _enable(monkeypatch)
    with _client() as client:
        missing = client.get("/v1/models")
        _assert_openai_error(missing, 401)

        bad = client.get("/v1/models", headers={"Authorization": "Bearer nope"})
        _assert_openai_error(bad, 401)

        tenant = _create_tenant(client)
        listed = client.get("/v1/models", headers=_auth(tenant["api_key"]))
        assert listed.status_code == 200, listed.text

        via_header = client.get("/v1/models", headers={"X-API-Key": tenant["api_key"]})
        assert via_header.status_code == 200, via_header.text

        reader = client.post(
            "/api/v1/tenants/me/keys",
            headers=_auth(tenant["api_key"]),
            json={"name": "reader", "scopes": ["task.read"]},
        )
        assert reader.status_code == 200, reader.text
        reader_key = reader.json()["api_key"]
        allowed_models = client.get("/v1/models", headers=_auth(reader_key))
        assert allowed_models.status_code == 200, allowed_models.text
        denied_chat = client.post(
            "/v1/chat/completions",
            headers=_auth(reader_key),
            json=_chat_body(),
        )
        _assert_openai_error(denied_chat, 403)

        writer = client.post(
            "/api/v1/tenants/me/keys",
            headers=_auth(tenant["api_key"]),
            json={"name": "writer", "scopes": ["task.write"]},
        )
        assert writer.status_code == 200, writer.text
        writer_key = writer.json()["api_key"]
        denied_models = client.get("/v1/models", headers=_auth(writer_key))
        _assert_openai_error(denied_models, 403)
        allowed_chat = client.post(
            "/v1/chat/completions",
            headers=_auth(writer_key),
            json=_chat_body(),
        )
        assert allowed_chat.status_code == 200, allowed_chat.text

        admin_chat = client.post(
            "/v1/chat/completions",
            headers=ADMIN,
            json=_chat_body(),
        )
        _assert_openai_error(admin_chat, 400)


def test_list_models_shape(monkeypatch: pytest.MonkeyPatch):
    _enable(monkeypatch)
    with _client() as client:
        tenant = _create_tenant(client)
        resp = client.get("/v1/models", headers=_auth(tenant["api_key"]))
        assert resp.status_code == 200, resp.text
        body = resp.json()
        assert body["object"] == "list"
        assert isinstance(body["data"], list)
        ids = [item["id"] for item in body["data"]]
        assert "proagent-default" in ids
        for item in body["data"]:
            assert item["object"] == "model"
            assert item["owned_by"] == "proagent-os"
            assert isinstance(item["created"], int)
            assert item["id"]
        dumped = json.dumps(body)
        assert tenant["api_key"] not in dumped


def test_chat_completions_non_streaming(monkeypatch: pytest.MonkeyPatch):
    _enable(monkeypatch)
    with _client() as client:
        tenant = _create_tenant(client)
        headers = _auth(tenant["api_key"])

        string_resp = client.post(
            "/v1/chat/completions",
            headers=headers,
            json=_chat_body(user="end-user-1", session_id="sess_openai_1"),
        )
        assert string_resp.status_code == 200, string_resp.text
        body = string_resp.json()
        assert body["object"] == "chat.completion"
        assert body["id"].startswith("chatcmpl-")
        assert body["model"] == "proagent-default"
        assert body["choices"][0]["message"]["role"] == "assistant"
        assert body["choices"][0]["message"]["content"]
        assert body["choices"][0]["finish_reason"] == "stop"
        assert set(body["usage"]) >= {"prompt_tokens", "completion_tokens", "total_tokens"}
        task_id = string_resp.headers["X-ProAgent-Task-Id"]
        assert task_id
        assert body["id"] == f"chatcmpl-{task_id}"
        assert string_resp.headers["X-ProAgent-Task-Status"] == "completed"
        task = client.get(f"/api/v1/tasks/{task_id}", headers=headers)
        assert task.status_code == 200, task.text
        assert task.json()["session_id"] == "sess_openai_1"

        multipart = client.post(
            "/v1/chat/completions",
            headers=headers,
            json={
                "messages": [
                    {"role": "system", "content": "Be concise."},
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "Summarize "},
                            {"type": "text", "text": "activation risks"},
                        ],
                    },
                ]
            },
        )
        assert multipart.status_code == 200, multipart.text
        assert multipart.json()["choices"][0]["message"]["content"]

        user_mapped = client.post(
            "/v1/chat/completions",
            headers=headers,
            json=_chat_body(user="openai_user_9"),
        )
        assert user_mapped.status_code == 200, user_mapped.text
        mapped_id = user_mapped.headers["X-ProAgent-Task-Id"]
        mapped_task = client.get(f"/api/v1/tasks/{mapped_id}", headers=headers)
        assert mapped_task.json()["session_id"] == "openai_user_9"

        header_session = client.post(
            "/v1/chat/completions",
            headers={**headers, "X-ProAgent-Session-Id": "sess_header_1"},
            json=_chat_body(session_id="sess_body_ignored", user="user_ignored"),
        )
        assert header_session.status_code == 200, header_session.text
        header_task = client.get(
            f"/api/v1/tasks/{header_session.headers['X-ProAgent-Task-Id']}",
            headers=headers,
        )
        assert header_task.json()["session_id"] == "sess_header_1"


def test_response_format_json_schema_and_bypass_cache(monkeypatch: pytest.MonkeyPatch):
    _enable(monkeypatch)
    with _client() as client:
        tenant = _create_tenant(client)
        headers = _auth(tenant["api_key"])
        upsert_cache_policy(tenant["id"], enabled=True, llm_cache_enabled=True)

        schema_resp = client.post(
            "/v1/chat/completions",
            headers=headers,
            json=_chat_body(
                response_format={
                    "type": "json_schema",
                    "json_schema": {"name": "person", "schema": PERSON_SCHEMA},
                }
            ),
        )
        assert schema_resp.status_code == 200, schema_resp.text
        content = schema_resp.json()["choices"][0]["message"]["content"]
        parsed = json.loads(content)
        assert parsed["name"]
        assert isinstance(parsed["age"], int)
        task_id = schema_resp.headers["X-ProAgent-Task-Id"]
        stored = client.get(f"/api/v1/tasks/{task_id}", headers=headers)
        assert stored.json().get("structured_output_valid") in {True, 1}

        first = client.post("/v1/chat/completions", headers=headers, json=_chat_body())
        assert first.status_code == 200, first.text
        second = client.post("/v1/chat/completions", headers=headers, json=_chat_body())
        assert second.status_code == 200, second.text
        assert second.headers.get("X-Cache") in {"HIT", "SEMANTIC_HIT", "MISS"}

        bypassed = client.post(
            "/v1/chat/completions",
            headers={**headers, "X-ProAgent-Bypass-Cache": "true"},
            json=_chat_body(),
        )
        assert bypassed.status_code == 200, bypassed.text
        assert bypassed.headers.get("X-Cache") == "BYPASS"

        body_bypass = client.post(
            "/v1/chat/completions",
            headers=headers,
            json=_chat_body(bypass_cache=True),
        )
        assert body_bypass.status_code == 200, body_bypass.text
        assert body_bypass.headers.get("X-Cache") == "BYPASS"


def test_chat_completions_streaming(monkeypatch: pytest.MonkeyPatch):
    _enable(monkeypatch)
    with _client() as client:
        tenant = _create_tenant(client)
        resp = client.post(
            "/v1/chat/completions",
            headers=_auth(tenant["api_key"]),
            json=_chat_body(stream=True, stream_options={"include_usage": True}),
        )
        assert resp.status_code == 200, resp.text
        assert "text/event-stream" in resp.headers.get("content-type", "")
        assert resp.headers.get("X-ProAgent-Task-Id")
        events = _parse_sse(resp.text)
        assert events[-1] == "[DONE]"
        chunks = [item for item in events if item != "[DONE]"]
        assert chunks
        assert all(item["object"] == "chat.completion.chunk" for item in chunks)
        assert chunks[0]["choices"][0]["delta"].get("role") == "assistant"
        content = "".join(
            str(item["choices"][0]["delta"].get("content") or "") for item in chunks
        )
        assert content
        assert chunks[-1]["choices"][0]["finish_reason"] == "stop"
        assert chunks[-1]["usage"]["total_tokens"] >= 0
        assert "prompt_tokens" in chunks[-1]["usage"]


def test_hitl_awaiting_approval_is_graceful(monkeypatch: pytest.MonkeyPatch):
    _enable(monkeypatch)
    with _client() as client:
        tenant = _create_tenant(client)
        resp = client.post(
            "/v1/chat/completions",
            headers=_auth(tenant["api_key"]),
            json=_chat_body(messages=[{"role": "user", "content": HITL_PROMPT}]),
        )
        assert resp.status_code == 200, resp.text
        body = resp.json()
        content = body["choices"][0]["message"]["content"]
        task_id = resp.headers["X-ProAgent-Task-Id"]
        assert task_id
        assert task_id in content
        assert "approval" in content.lower()
        assert resp.headers["X-ProAgent-Task-Status"] == "awaiting_approval"
        stored = get_db().fetchone("SELECT status FROM tasks WHERE id=?", (task_id,))
        assert stored is not None
        assert stored["status"] == "awaiting_human"


def test_dlp_outbound_redaction_streaming_and_non_streaming(monkeypatch: pytest.MonkeyPatch):
    _enable(monkeypatch)
    with _client() as client:
        tenant = _create_tenant(client, "DLP OpenAI Co")
        headers = _auth(tenant["api_key"])
        put = client.put(
            "/api/v1/dlp/policy",
            headers=headers,
            json={"enabled": True, "mode": "redact"},
        )
        assert put.status_code == 200, put.text

        original = get_services().orchestrator.run_task

        async def _inject_pii(*args: Any, **kwargs: Any) -> Dict[str, Any]:
            result = await original(*args, **kwargs)
            payload = dict(result or {})
            payload["result"] = f"Please contact {EMAIL} about the overview."
            return payload

        get_services().orchestrator.run_task = _inject_pii  # type: ignore[method-assign]
        try:
            plain = client.post(
                "/v1/chat/completions",
                headers=headers,
                json=_chat_body(),
            )
            assert plain.status_code == 200, plain.text
            plain_content = plain.json()["choices"][0]["message"]["content"]
            assert EMAIL not in plain_content
            assert "[REDACTED:EMAIL]" in plain_content

            streamed = client.post(
                "/v1/chat/completions",
                headers=headers,
                json=_chat_body(stream=True),
            )
            assert streamed.status_code == 200, streamed.text
            events = _parse_sse(streamed.text)
            streamed_content = "".join(
                str(item["choices"][0]["delta"].get("content") or "")
                for item in events
                if item != "[DONE]"
            )
            assert EMAIL not in streamed_content
            assert "[REDACTED:EMAIL]" in streamed_content
            assert EMAIL not in streamed.text
        finally:
            get_services().orchestrator.run_task = original  # type: ignore[method-assign]


def test_validation_errors_use_openai_envelope(monkeypatch: pytest.MonkeyPatch):
    _enable(monkeypatch)
    with _client() as client:
        tenant = _create_tenant(client)
        headers = _auth(tenant["api_key"])

        empty = client.post(
            "/v1/chat/completions",
            headers=headers,
            json={"model": "proagent-default", "messages": []},
        )
        body = _assert_openai_error(empty, 400)
        assert body["error"]["type"] == "invalid_request_error"

        missing_user = client.post(
            "/v1/chat/completions",
            headers=headers,
            json={"messages": [{"role": "system", "content": "Only system"}]},
        )
        _assert_openai_error(missing_user, 400)

        bad_json = client.post(
            "/v1/chat/completions",
            headers=headers,
            content="{",
        )
        _assert_openai_error(bad_json, 400)


def test_idempotency_retry_without_session_replays(monkeypatch: pytest.MonkeyPatch):
    _enable(monkeypatch)
    with _client() as client:
        tenant = _create_tenant(client, "Idem OpenAI Co")
        headers = {**_auth(tenant["api_key"]), "Idempotency-Key": "chat-retry-1"}
        first = client.post("/v1/chat/completions", headers=headers, json=_chat_body())
        assert first.status_code == 200, first.text
        second = client.post("/v1/chat/completions", headers=headers, json=_chat_body())
        assert second.status_code == 200, second.text
        assert second.headers.get("X-Idempotency-Replayed") == "true"
        assert second.json()["id"] == first.json()["id"]
        assert second.headers["X-ProAgent-Task-Id"] == first.headers["X-ProAgent-Task-Id"]


def test_dlp_block_uses_openai_envelope(monkeypatch: pytest.MonkeyPatch):
    _enable(monkeypatch)
    with _client() as client:
        tenant = _create_tenant(client, "DLP Block OpenAI")
        headers = _auth(tenant["api_key"])
        put = client.put(
            "/api/v1/dlp/policy",
            headers=headers,
            json={"enabled": True, "mode": "block", "scopes": ["llm_input"]},
        )
        assert put.status_code == 200, put.text
        resp = client.post(
            "/v1/chat/completions",
            headers=headers,
            json=_chat_body(
                messages=[{"role": "user", "content": f"Contact {EMAIL} immediately."}]
            ),
        )
        body = _assert_openai_error(resp, 400)
        assert body["error"]["code"] == "dlp_blocked"
        assert EMAIL not in resp.text
