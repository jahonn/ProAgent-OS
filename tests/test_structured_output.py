"""Opt-in JSON Schema structured task output."""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

import pytest
from fastapi.testclient import TestClient

from proagent_os.harness.structured_output import (
    MAX_SCHEMA_DEPTH,
    extract_json_value,
    parse_and_validate,
    validate_output_schema,
)
from proagent_os.llm.base import LLMMessage, LLMResponse
from proagent_os.llm.mock import MOCK_HITL_DEMO_MARKER, MockLLMProvider
from proagent_os.main import create_app
from proagent_os.professional.tools.validation import validate_json_value
from proagent_os.services import get_services, reset_services

ADMIN = {"Authorization": "Bearer test-admin-key"}
HITL_PROMPT = "Pause this run for human approval before continuing. " + MOCK_HITL_DEMO_MARKER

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


def _client() -> TestClient:
    return TestClient(create_app())


def _create_tenant(client: TestClient, name: str = "Schema Co") -> dict:
    resp = client.post("/api/v1/tenants", headers=ADMIN, json={"name": name, "tone": "concise"})
    assert resp.status_code == 200, resp.text
    return resp.json()


def _headers(api_key: str) -> dict:
    return {"Authorization": f"Bearer {api_key}"}


def _joined(messages: List[LLMMessage]) -> str:
    return "\n".join((m.content or "") for m in messages)


def _system(messages: List[LLMMessage]) -> str:
    for message in messages:
        if message.role == "system":
            return (message.content or "").lower()
    return ""


def _is_final_answer_call(messages: List[LLMMessage], tools: Optional[List[Dict[str, Any]]]) -> bool:
    if tools:
        return False
    blob = _joined(messages)
    system = _system(messages)
    return (
        "PROAGENT_STRUCTURED_OUTPUT" in blob
        or "aggregator" in system
        or "synthesize" in blob.lower()
    )


class _ScriptedFinalLLM:
    """Mock planner/specialists; script aggregator / repair completions."""

    def __init__(self, finals: List[str], *, usage: Optional[Dict[str, Any]] = None) -> None:
        self.inner = MockLLMProvider()
        self.finals = list(finals)
        self.final_calls = 0
        self.usage = usage

    async def chat(
        self,
        messages: List[LLMMessage],
        *,
        temperature: float = 0.2,
        max_tokens: int = 2048,
        tools: Optional[List[Dict[str, Any]]] = None,
        tool_choice: Any = None,
        response_format: Any = None,
        **kwargs: Any,
    ) -> LLMResponse:
        if _is_final_answer_call(messages, tools):
            self.final_calls += 1
            content = self.finals.pop(0) if self.finals else "still invalid"
            resp = LLMResponse(content=content, model="scripted-final")
        else:
            resp = await self.inner.chat(
                messages,
                temperature=temperature,
                max_tokens=max_tokens,
                tools=tools,
                tool_choice=tool_choice,
                response_format=response_format,
            )
        if self.usage:
            resp.usage = dict(self.usage)
        return resp


def test_validate_types_required_and_additional_properties():
    schema = PERSON_SCHEMA
    ok = validate_json_value(
        {"name": "Ada", "age": 36, "tags": ["math"], "role": "analyst"},
        schema,
    )
    assert ok.ok
    missing = validate_json_value({"name": "Ada", "age": 36, "tags": ["math"]}, schema)
    assert not missing.ok
    assert any(issue.code == "required" for issue in missing.issues)
    extra = validate_json_value(
        {"name": "Ada", "age": 36, "tags": ["math"], "role": "analyst", "x": 1},
        schema,
    )
    assert not extra.ok
    bad_type = validate_json_value(
        {"name": "Ada", "age": "36", "tags": ["math"], "role": "analyst"},
        schema,
    )
    assert not bad_type.ok


def test_validate_nested_enum_bounds_and_combinators():
    nested = {
        "type": "object",
        "properties": {
            "items": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {"n": {"type": "integer", "minimum": 2}},
                    "required": ["n"],
                    "additionalProperties": False,
                },
            }
        },
        "required": ["items"],
    }
    assert validate_json_value({"items": [{"n": 3}]}, nested).ok
    assert not validate_json_value({"items": [{"n": 1}]}, nested).ok
    union = {"type": ["string", "null"]}
    assert validate_json_value(None, union).ok
    assert validate_json_value("ok", union).ok
    assert not validate_json_value(3, union).ok
    any_of = {"anyOf": [{"type": "string"}, {"type": "integer"}]}
    assert validate_json_value("a", any_of).ok
    assert validate_json_value(2, any_of).ok
    assert not validate_json_value(True, any_of).ok
    one_of = {"oneOf": [{"type": "number"}, {"type": "integer"}]}
    # integers match both number and integer
    assert not validate_json_value(1, one_of).ok
    const_schema = {"const": "ready"}
    assert validate_json_value("ready", const_schema).ok
    assert not validate_json_value("nope", const_schema).ok
    length = {"type": "string", "minLength": 2, "maxLength": 4}
    assert validate_json_value("abcd", length).ok
    assert not validate_json_value("a", length).ok


def test_extract_fenced_json_and_raw_json():
    value, err = extract_json_value('{"ok": true}')
    assert err is None and value == {"ok": True}
    fenced = 'Here you go:\n```json\n{"ok": true, "n": 2}\n```\n'
    value, err = extract_json_value(fenced)
    assert err is None and value == {"ok": True, "n": 2}
    parsed = parse_and_validate(fenced, {"type": "object", "required": ["ok"]})
    assert parsed.ok
    bad = parse_and_validate("not json", {"type": "object"})
    assert not bad.ok
    assert "JSON" in bad.error_message()


def test_ingress_rejects_invalid_and_oversized_schemas():
    with pytest.raises(Exception):
        validate_output_schema(["not", "an", "object"])
    with pytest.raises(Exception):
        validate_output_schema({"type": "widget"})
    deep: Dict[str, Any] = {"type": "object", "properties": {}}
    cursor = deep
    for i in range(MAX_SCHEMA_DEPTH + 2):
        child: Dict[str, Any] = {"type": "object", "properties": {}}
        cursor["properties"][f"k{i}"] = child
        cursor = child
    with pytest.raises(Exception):
        validate_output_schema(deep)
    huge = {"type": "object", "description": "x" * 40_000}
    with pytest.raises(Exception):
        validate_output_schema(huge)


def test_api_invalid_schema_returns_422():
    client = _client()
    tenant = _create_tenant(client)
    headers = _headers(tenant["api_key"])
    bad = client.post(
        "/api/v1/tasks",
        headers=headers,
        json={"input": "hello", "output_schema": ["nope"]},
    )
    assert bad.status_code == 422
    bad_type = client.post(
        "/api/v1/tasks",
        headers=headers,
        json={"input": "hello", "output_schema": {"type": "widget"}},
    )
    assert bad_type.status_code == 422
    bad_name = client.post(
        "/api/v1/tasks",
        headers=headers,
        json={
            "input": "hello",
            "output_schema": {"type": "object"},
            "output_schema_name": "not a valid name!",
        },
    )
    assert bad_name.status_code == 422
    stream_bad = client.post(
        "/api/v1/tasks/stream",
        headers=headers,
        json={"input": "hello", "output_schema": "nope"},
    )
    assert stream_bad.status_code == 422


def test_create_task_with_valid_structured_output():
    client = _client()
    tenant = _create_tenant(client, "Valid Schema Co")
    headers = _headers(tenant["api_key"])
    resp = client.post(
        "/api/v1/tasks",
        headers=headers,
        json={
            "input": "Summarize conversion risks from the private KB",
            "output_schema": PERSON_SCHEMA,
            "output_schema_name": "person_card",
        },
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["status"] == "completed"
    assert body["structured_output_valid"] is True
    assert isinstance(body["structured_output"], dict)
    assert body["structured_output"]["role"] in {"analyst", "researcher"}
    detail = client.get(f"/api/v1/tasks/{body['task_id']}", headers=headers)
    assert detail.status_code == 200, detail.text
    row = detail.json()
    assert row["structured_output_valid"] is True
    assert row["structured_output"]["name"]
    assert row["output_schema"]["type"] == "object"


def test_stream_includes_structured_output_on_completed():
    client = _client()
    tenant = _create_tenant(client, "Stream Schema Co")
    headers = _headers(tenant["api_key"])
    with client.stream(
        "POST",
        "/api/v1/tasks/stream",
        headers=headers,
        json={
            "input": "Summarize conversion risks from the private KB",
            "output_schema": {
                "type": "object",
                "properties": {"summary": {"type": "string"}},
                "required": ["summary"],
                "additionalProperties": False,
            },
        },
    ) as resp:
        assert resp.status_code == 200
        raw = "".join(resp.iter_text())
    events = []
    for block in raw.replace("\r\n", "\n").split("\n\n"):
        if "event:" not in block:
            continue
        event_name = ""
        data = None
        for line in block.split("\n"):
            if line.startswith("event:"):
                event_name = line.split(":", 1)[1].strip()
            elif line.startswith("data:"):
                data = json.loads(line.split(":", 1)[1].strip())
        events.append((event_name, data))
    assert events[-1][0] == "task.completed"
    payload = events[-1][1]
    assert payload["structured_output_valid"] is True
    assert payload["structured_output"]["summary"]


def test_omitted_schema_keeps_backward_compatible_payload():
    client = _client()
    tenant = _create_tenant(client, "Compat Co")
    headers = _headers(tenant["api_key"])
    resp = client.post(
        "/api/v1/tasks",
        headers=headers,
        json={"input": "Summarize conversion risks from the private KB"},
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["status"] == "completed"
    assert "structured_output" not in body
    assert "MockLLM" in (body.get("result") or "")
    detail = client.get(f"/api/v1/tasks/{body['task_id']}", headers=headers).json()
    assert detail["structured_output"] is None
    assert detail["structured_output_valid"] is None


@pytest.mark.asyncio
async def test_repairable_invalid_output_succeeds_on_retry():
    client = _client()
    tenant = _create_tenant(client, "Repair Co")
    svc = get_services()
    valid = json.dumps(
        {"name": "Ada", "age": 36, "tags": ["math"], "role": "analyst"}
    )
    llm = _ScriptedFinalLLM(["this is not json", valid])
    svc.orchestrator.llm = llm
    result = await svc.orchestrator.run_task(
        tenant["id"],
        "Summarize conversion risks from the private KB",
        output_schema=PERSON_SCHEMA,
        output_schema_name="person_card",
    )
    assert result["status"] == "completed"
    assert result["structured_output_valid"] is True
    assert result["structured_output"]["name"] == "Ada"
    assert llm.final_calls == 2


@pytest.mark.asyncio
async def test_unrepairable_output_respects_retry_bound_and_persists_error():
    client = _client()
    tenant = _create_tenant(client, "Unrepair Co")
    headers = _headers(tenant["api_key"])
    svc = get_services()
    llm = _ScriptedFinalLLM(["nope", "still nope", "again nope", "never"])
    svc.orchestrator.llm = llm
    result = await svc.orchestrator.run_task(
        tenant["id"],
        "Summarize conversion risks from the private KB",
        output_schema=PERSON_SCHEMA,
    )
    assert result["status"] == "completed"
    assert result["structured_output_valid"] is False
    assert result["structured_output_error"]
    assert result["result"]
    # 1 initial + 2 repairs (default)
    assert llm.final_calls == 3
    detail = client.get(f"/api/v1/tasks/{result['task_id']}", headers=headers).json()
    assert detail["structured_output_valid"] is False
    assert detail["structured_output_error"]
    assert detail["result"]


@pytest.mark.asyncio
async def test_budget_exhaustion_stops_repair(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("PROAGENT_RUN_MAX_TOKENS", "1")
    from proagent_os.config import get_settings

    get_settings.cache_clear()
    reset_services()
    client = _client()
    tenant = _create_tenant(client, "Budget Schema Co")
    svc = get_services()
    llm = _ScriptedFinalLLM(
        ["not json", '{"name":"Ada","age":36,"tags":["math"],"role":"analyst"}'],
        usage={"prompt_tokens": 8, "completion_tokens": 8, "total_tokens": 16},
    )
    svc.orchestrator.llm = llm
    result = await svc.orchestrator.run_task(
        tenant["id"],
        "Summarize conversion risks from the private KB",
        output_schema=PERSON_SCHEMA,
    )
    assert result["status"] == "completed"
    assert result["structured_output_valid"] is False
    assert llm.final_calls == 1
    assert any(
        row.get("repair_stopped") == "budget" for row in result["trace"] if isinstance(row, dict)
    )


@pytest.mark.asyncio
async def test_hitl_pause_resume_preserves_output_schema():
    client = _client()
    tenant = _create_tenant(client, "HITL Schema Co")
    headers = _headers(tenant["api_key"])
    paused = client.post(
        "/api/v1/tasks",
        headers=headers,
        json={"input": HITL_PROMPT, "output_schema": PERSON_SCHEMA},
    )
    assert paused.status_code == 200, paused.text
    body = paused.json()
    assert body["status"] == "awaiting_human"
    checkpoint = body.get("hitl_checkpoint") or {}
    assert checkpoint.get("output_schema") == PERSON_SCHEMA
    resumed = client.post(
        f"/api/v1/tasks/{body['task_id']}/resume",
        headers=headers,
        json={"note": "ok"},
    )
    assert resumed.status_code == 200, resumed.text
    done = resumed.json()
    assert done["status"] == "completed"
    assert done["structured_output_valid"] is True
    assert done["structured_output"]["role"] in {"analyst", "researcher"}
    detail = client.get(f"/api/v1/tasks/{body['task_id']}", headers=headers).json()
    assert detail["structured_output_valid"] is True
    assert detail["output_schema"]["required"] == PERSON_SCHEMA["required"]
