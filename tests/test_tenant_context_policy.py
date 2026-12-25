"""Per-tenant context compaction policies and optional tiktoken counting."""

from __future__ import annotations

import json
import sys
import types
from typing import Any, Dict, List, Optional

import pytest
from fastapi.testclient import TestClient

from proagent_os.config import get_settings
from proagent_os.db import get_db, new_id, utcnow
from proagent_os.harness.audit import (
    EVENT_TENANT_CONTEXT_POLICY_DELETED,
    EVENT_TENANT_CONTEXT_POLICY_UPDATED,
    list_tenant_audit_events,
)
from proagent_os.harness.context_compaction import (
    ContextCompactionPolicy,
    compact_messages,
    estimate_messages_tokens,
    estimate_tokens,
    reset_token_estimator_cache,
)
from proagent_os.harness.context_policy import (
    delete_tenant_context_policy,
    get_tenant_context_policy,
    policy_from_resolved_config,
    resolve_context_compaction_config,
    set_tenant_context_policy,
)
from proagent_os.harness.loop import LoopPhase
from proagent_os.llm.base import LLMResponse, ToolCall
from proagent_os.main import create_app
from proagent_os.migrations import apply_migrations
from proagent_os.rbac import Role
from proagent_os.services import get_services, reset_services

ADMIN = {"Authorization": "Bearer test-admin-key"}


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


def _set_role(client: TestClient, tenant_id: str, role: str) -> None:
    updated = client.put(
        f"/api/v1/tenants/{tenant_id}/role",
        headers=ADMIN,
        json={"role": role},
    )
    assert updated.status_code == 200, updated.text


def _insert_tenant(name: str = "Context Policy Co") -> str:
    tid = new_id("ten")
    get_db().insert(
        "tenants",
        {
            "id": tid,
            "name": name,
            "api_key": f"pk_{tid}",
            "goals": "",
            "constraints": "",
            "tone": "professional",
            "created_at": utcnow(),
            "key_status": "active",
        },
    )
    return tid


def test_migration_0012_schema_and_idempotency() -> None:
    db = get_db()
    names = {row["name"] for row in db.fetchall("SELECT name FROM sqlite_master")}
    assert "tenant_context_policies" in names
    cols = {row["name"]: row for row in db.fetchall("PRAGMA table_info(tenant_context_policies)")}
    assert set(cols) == {
        "tenant_id",
        "enabled",
        "max_tokens",
        "keep_recent_groups",
        "observation_max_chars",
        "tokenizer",
        "updated_at",
        "updated_by",
    }
    assert cols["tenant_id"]["pk"] == 1
    assert cols["tokenizer"]["notnull"] == 1
    versions = [
        row["version"]
        for row in db.fetchall("SELECT version FROM schema_migrations ORDER BY version")
    ]
    assert versions[-1] == 17
    assert (
        db.fetchone("SELECT name FROM schema_migrations WHERE version=12")["name"]
        == "0012_tenant_context_policies"
    )
    with db.connect() as conn:
        again = apply_migrations(conn)
    assert again == []


def test_crud_helpers_validate_tenant_and_bounds() -> None:
    tid = _insert_tenant()
    assert get_tenant_context_policy(tid) is None
    stored = set_tenant_context_policy(
        tid,
        enabled=True,
        max_tokens=512,
        keep_recent_groups=2,
        observation_max_chars=128,
        tokenizer="heuristic",
        updated_by="ops",
    )
    assert stored["enabled"] is True
    assert stored["max_tokens"] == 512
    assert stored["keep_recent_groups"] == 2
    assert stored["observation_max_chars"] == 128
    assert stored["tokenizer"] == "heuristic"
    assert stored["updated_by"] == "ops"

    inherited = set_tenant_context_policy(tid, tokenizer="auto", updated_by="ops")
    assert inherited["enabled"] is None
    assert inherited["max_tokens"] is None
    assert inherited["tokenizer"] == "auto"

    with pytest.raises(KeyError):
        set_tenant_context_policy("ten_missing", max_tokens=512)
    with pytest.raises(KeyError):
        delete_tenant_context_policy("ten_missing")
    with pytest.raises(ValueError, match="max_tokens"):
        set_tenant_context_policy(tid, max_tokens=255)
    with pytest.raises(ValueError, match="max_tokens"):
        set_tenant_context_policy(tid, max_tokens=2_000_001)
    with pytest.raises(ValueError, match="keep_recent_groups"):
        set_tenant_context_policy(tid, keep_recent_groups=0)
    with pytest.raises(ValueError, match="keep_recent_groups"):
        set_tenant_context_policy(tid, keep_recent_groups=51)
    with pytest.raises(ValueError, match="observation_max_chars"):
        set_tenant_context_policy(tid, observation_max_chars=63)
    with pytest.raises(ValueError, match="tokenizer"):
        set_tenant_context_policy(tid, tokenizer="wordpiece")

    assert delete_tenant_context_policy(tid) is True
    assert get_tenant_context_policy(tid) is None
    assert delete_tenant_context_policy(tid) is False


def test_resolve_inherits_globals_and_applies_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PROAGENT_CONTEXT_COMPACT_MAX_CHARS", "0")
    monkeypatch.setenv("PROAGENT_CONTEXT_COMPACT_ENABLED", "false")
    monkeypatch.setenv("PROAGENT_CONTEXT_COMPACT_MAX_TOKENS", "0")
    get_settings.cache_clear()
    reset_services()

    tid = _insert_tenant()
    baseline = resolve_context_compaction_config(tid)
    assert baseline["enabled"] is False
    assert baseline["max_tokens"] == 0
    assert baseline["override"] is None
    policy = policy_from_resolved_config(baseline)
    assert policy.enabled is False

    set_tenant_context_policy(
        tid,
        enabled=True,
        max_tokens=256,
        keep_recent_groups=3,
        observation_max_chars=96,
        tokenizer="heuristic",
    )
    effective = resolve_context_compaction_config(tid)
    assert effective["enabled"] is True
    assert effective["max_tokens"] == 256
    assert effective["keep_recent_groups"] == 3
    assert effective["observation_max_chars"] == 96
    assert effective["tokenizer"] == "heuristic"
    resolved = policy_from_resolved_config(effective)
    assert resolved.enabled is True
    assert resolved.max_tokens == 256
    assert resolved.max_tool_result_chars == 96

    set_tenant_context_policy(tid, enabled=False, max_tokens=256)
    disabled = resolve_context_compaction_config(tid)
    assert disabled["enabled"] is False


def test_api_get_put_delete_validation_rbac_and_isolation() -> None:
    with _client() as client:
        owner = _create(client, "Context Owner")
        stranger = _create(client, "Context Stranger")
        owner_headers = _headers(owner["api_key"])
        stranger_headers = _headers(stranger["api_key"])
        path = f"/api/v1/tenants/{owner['id']}/context-policy"

        empty = client.get(path, headers=owner_headers)
        assert empty.status_code == 200, empty.text
        body = empty.json()
        assert body["tenant_id"] == owner["id"]
        assert body["override"] is None
        assert body["effective"]["enabled"] is False
        assert "tokenizer_backend" in body["effective"]

        saved = client.put(
            path,
            headers=owner_headers,
            json={
                "enabled": True,
                "max_tokens": 512,
                "keep_recent_groups": 2,
                "observation_max_chars": 128,
                "tokenizer": "heuristic",
            },
        )
        assert saved.status_code == 200, saved.text
        merged = saved.json()
        assert merged["override"]["enabled"] is True
        assert merged["override"]["max_tokens"] == 512
        assert merged["override"]["tokenizer"] == "heuristic"
        assert merged["override"]["updated_by"] == owner["id"]
        assert merged["effective"]["enabled"] is True
        assert merged["effective"]["max_tokens"] == 512
        assert merged["effective"]["keep_recent_groups"] == 2

        admin_get = client.get(path, headers=ADMIN)
        assert admin_get.status_code == 200, admin_get.text
        assert admin_get.json()["override"]["max_tokens"] == 512

        bad_tokens = client.put(path, headers=owner_headers, json={"max_tokens": 12})
        assert bad_tokens.status_code == 422
        bad_keep = client.put(path, headers=owner_headers, json={"keep_recent_groups": 99})
        assert bad_keep.status_code == 422
        bad_obs = client.put(path, headers=owner_headers, json={"observation_max_chars": 8})
        assert bad_obs.status_code == 422
        bad_tok = client.put(path, headers=owner_headers, json={"tokenizer": "wordpiece"})
        assert bad_tok.status_code == 422

        missing = client.get("/api/v1/tenants/ten_missing/context-policy", headers=ADMIN)
        assert missing.status_code == 404
        assert client.get(path, headers=stranger_headers).status_code == 404
        assert (
            client.put(path, headers=stranger_headers, json={"max_tokens": 512}).status_code
            == 404
        )
        assert client.delete(path, headers=stranger_headers).status_code == 404

        _set_role(client, owner["id"], Role.TENANT_READONLY.value)
        readable = client.get(path, headers=owner_headers)
        assert readable.status_code == 200, readable.text
        denied_put = client.put(
            path, headers=owner_headers, json={"enabled": True, "max_tokens": 512}
        )
        assert denied_put.status_code == 403, denied_put.text
        denied_delete = client.delete(path, headers=owner_headers)
        assert denied_delete.status_code == 403, denied_delete.text

        _set_role(client, owner["id"], Role.TENANT_OPERATOR.value)
        deleted = client.delete(path, headers=owner_headers)
        assert deleted.status_code == 200, deleted.text
        assert deleted.json()["override"] is None
        assert deleted.json()["effective"]["enabled"] is False


def test_durable_audit_events_on_put_and_delete() -> None:
    with _client() as client:
        tenant = _create(client, "Context Audit Co")
        headers = _headers(tenant["api_key"])
        path = f"/api/v1/tenants/{tenant['id']}/context-policy"
        saved = client.put(
            path,
            headers=headers,
            json={"enabled": True, "max_tokens": 400, "tokenizer": "heuristic"},
        )
        assert saved.status_code == 200, saved.text
        deleted = client.delete(path, headers=headers)
        assert deleted.status_code == 200, deleted.text

        events = list_tenant_audit_events(tenant["id"])
        types = [row["event_type"] for row in events]
        assert EVENT_TENANT_CONTEXT_POLICY_UPDATED in types
        assert EVENT_TENANT_CONTEXT_POLICY_DELETED in types
        updated = next(
            row for row in events if row["event_type"] == EVENT_TENANT_CONTEXT_POLICY_UPDATED
        )
        assert updated["task_id"] == ""
        assert updated["details"]["max_tokens"] == 400
        assert updated["details"]["tokenizer"] == "heuristic"
        removed = next(
            row for row in events if row["event_type"] == EVENT_TENANT_CONTEXT_POLICY_DELETED
        )
        assert removed["details"]["max_tokens"] == 400

        listed = client.get(
            f"/api/v1/tenants/{tenant['id']}/audit",
            headers=headers,
            params={"event_type": EVENT_TENANT_CONTEXT_POLICY_UPDATED},
        )
        assert listed.status_code == 200, listed.text
        assert listed.json()["events"][0]["event_type"] == EVENT_TENANT_CONTEXT_POLICY_UPDATED


def test_tiktoken_fallback_when_package_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    import proagent_os.harness.context_compaction as cc

    reset_token_estimator_cache()
    monkeypatch.setattr(cc, "_load_tiktoken", lambda: None)
    tokens, backend = estimate_tokens("abcd", tokenizer="auto")
    assert backend == "heuristic"
    assert tokens == 4
    tokens, backend = estimate_tokens("abcd", tokenizer="tiktoken")
    assert backend == "heuristic"
    assert tokens == 4
    tokens, backend = estimate_tokens("abcd", tokenizer="heuristic")
    assert backend == "heuristic"
    window, backend = estimate_messages_tokens(
        [{"role": "user", "content": "abcd"}], tokenizer="auto"
    )
    assert backend == "heuristic"
    assert window == estimate_messages_tokens(
        [{"role": "user", "content": "abcd"}], tokenizer="heuristic"
    )[0]


def test_tiktoken_path_uses_fake_module(monkeypatch: pytest.MonkeyPatch) -> None:
    import proagent_os.harness.context_compaction as cc

    class _FakeEncoding:
        def encode(self, text: str) -> List[int]:
            # Distinct from the character heuristic so the test can see the
            # fake backend was used: one token per whitespace-separated word,
            # plus a sentinel so empty strings still count as 1.
            words = str(text).split()
            return [1] * (len(words) + 1)

    fake = types.ModuleType("tiktoken")

    def encoding_for_model(model: str) -> _FakeEncoding:
        if model == "missing-model":
            raise KeyError(model)
        return _FakeEncoding()

    def get_encoding(name: str) -> _FakeEncoding:
        assert name == "cl100k_base"
        return _FakeEncoding()

    fake.encoding_for_model = encoding_for_model  # type: ignore[attr-defined]
    fake.get_encoding = get_encoding  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "tiktoken", fake)
    reset_token_estimator_cache()
    monkeypatch.setattr(cc, "_load_tiktoken", lambda: fake)

    tokens, backend = estimate_tokens("one two three", tokenizer="tiktoken", model="gpt-4o-mini")
    assert backend == "tiktoken"
    assert tokens == 4  # 3 words + sentinel

    fallback_tokens, fallback_backend = estimate_tokens(
        "one two", tokenizer="auto", model="missing-model"
    )
    assert fallback_backend == "tiktoken"
    assert fallback_tokens == 3

    msgs = [
        {"role": "system", "content": "You are helpful"},
        {"role": "user", "content": "Find conversion facts now"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "kb_search", "arguments": "{}"},
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "call_1",
            "name": "kb_search",
            "content": "bulky " + ("word " * 80),
        },
        {"role": "assistant", "content": "done"},
        {"role": "user", "content": "follow up please"},
        {"role": "assistant", "content": "final"},
    ]
    heuristic_tokens, heuristic_backend = estimate_messages_tokens(msgs, tokenizer="heuristic")
    fake_tokens, fake_backend = estimate_messages_tokens(
        msgs, tokenizer="tiktoken", model="gpt-4o-mini"
    )
    assert heuristic_backend == "heuristic"
    assert fake_backend == "tiktoken"
    assert fake_tokens != heuristic_tokens

    policy = ContextCompactionPolicy(
        max_tokens=20,
        keep_recent_groups=1,
        max_tool_result_chars=40,
        preview_chars=20,
        tokenizer="tiktoken",
        model="gpt-4o-mini",
        enabled_override=True,
    )
    out, stats = compact_messages(msgs, policy)
    assert stats.tokenizer_backend == "tiktoken"
    assert stats.tokens_before == fake_tokens
    assert stats.compacted is True
    assert stats.tokens_after <= stats.tokens_before
    assert out[0]["role"] == "system"


class _CapturingLoopLLM:
    """Planner/aggregator stay deterministic; specialist issues bulky tool rounds."""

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
        return LLMResponse(
            content="Research complete after compacted tool rounds.",
            model="capture-specialist",
        )


def _seed_tenant_with_bulky_kb(name: str) -> str:
    tid = _insert_tenant(name)
    get_services().kb.ingest_text(
        tid,
        "manual",
        "Bulky notes",
        "Conversion evidence paragraph. " + ("数据" * 80) + ("X" * 400),
    )
    return tid


@pytest.mark.asyncio
async def test_runtime_isolation_tight_budget_compacts_only_that_tenant(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("PROAGENT_CONTEXT_COMPACT_ENABLED", "false")
    monkeypatch.setenv("PROAGENT_CONTEXT_COMPACT_MAX_CHARS", "0")
    monkeypatch.setenv("PROAGENT_CONTEXT_COMPACT_MAX_TOKENS", "0")
    monkeypatch.setenv("PROAGENT_MAX_TOOL_ROUNDS", "8")
    get_settings.cache_clear()
    reset_services()

    tenant_a = _seed_tenant_with_bulky_kb("Tight Tenant A")
    tenant_b = _seed_tenant_with_bulky_kb("Open Tenant B")
    set_tenant_context_policy(
        tenant_a,
        enabled=True,
        max_tokens=256,
        keep_recent_groups=2,
        observation_max_chars=80,
        tokenizer="heuristic",
        updated_by="test",
    )

    svc = get_services()
    llm_a = _CapturingLoopLLM(specialist_tool_rounds=6)
    svc.orchestrator.llm = llm_a
    svc.orchestrator.max_tool_rounds = 8
    result_a = await svc.orchestrator.run_task(tenant_a, "Why is conversion low?")
    assert result_a["status"] == "completed"
    events_a = [
        t
        for t in result_a["trace"]
        if t.get("phase") == LoopPhase.COMPACTION.value and t.get("kind") == "context"
    ]
    assert events_a, "tenant A with a tight max_tokens budget should compact"
    assert any(t.get("tokenizer_backend") == "heuristic" for t in events_a)
    assert any(int(t.get("tokens_saved") or 0) > 0 or int(t.get("chars_saved") or 0) > 0 for t in events_a)

    llm_b = _CapturingLoopLLM(specialist_tool_rounds=6)
    svc.orchestrator.llm = llm_b
    result_b = await svc.orchestrator.run_task(tenant_b, "Why is conversion low?")
    assert result_b["status"] == "completed"
    events_b = [
        t
        for t in result_b["trace"]
        if t.get("phase") == LoopPhase.COMPACTION.value and t.get("kind") == "context"
    ]
    assert events_b == []
    later_b = llm_b.captured[-1]
    assert not any(
        str(m.get("content") or "").startswith("[Compacted earlier steps]") for m in later_b
    )


@pytest.mark.asyncio
async def test_runtime_tiktoken_backend_recorded_on_trace(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import proagent_os.harness.context_compaction as cc

    class _FakeEncoding:
        def encode(self, text: str) -> List[int]:
            return [1] * max(1, len(str(text)))

    fake = types.ModuleType("tiktoken")
    fake.encoding_for_model = lambda model: _FakeEncoding()  # type: ignore[attr-defined]
    fake.get_encoding = lambda name: _FakeEncoding()  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "tiktoken", fake)
    reset_token_estimator_cache()
    monkeypatch.setattr(cc, "_load_tiktoken", lambda: fake)
    monkeypatch.setenv("PROAGENT_MAX_TOOL_ROUNDS", "8")
    get_settings.cache_clear()
    reset_services()

    tid = _seed_tenant_with_bulky_kb("Tiktoken Tenant")
    set_tenant_context_policy(
        tid,
        enabled=True,
        max_tokens=256,
        keep_recent_groups=2,
        observation_max_chars=80,
        tokenizer="tiktoken",
        updated_by="test",
    )
    svc = get_services()
    llm = _CapturingLoopLLM(specialist_tool_rounds=6)
    svc.orchestrator.llm = llm
    svc.orchestrator.max_tool_rounds = 8
    result = await svc.orchestrator.run_task(tid, "Why is conversion low?")
    assert result["status"] == "completed"
    events = [
        t
        for t in result["trace"]
        if t.get("phase") == LoopPhase.COMPACTION.value and t.get("kind") == "context"
    ]
    assert events
    assert all(t.get("tokenizer_backend") == "tiktoken" for t in events)
