"""Persistent long-term agent memories: CRUD, search, RBAC, tools, inject."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import pytest
from fastapi.testclient import TestClient

from proagent_os.config import get_settings
from proagent_os.db import get_db, utcnow
from proagent_os.harness.memory import (
    MemoryValidationError,
    format_memories_for_prompt,
    get_memory,
    list_memories,
    save_memory,
    search_memories,
)
from proagent_os.llm.base import LLMMessage, LLMResponse
from proagent_os.llm.mock import MockLLMProvider
from proagent_os.main import create_app
from proagent_os.migrations import apply_migrations
from proagent_os.professional.tools.base import ToolContext
from proagent_os.professional.tools.builtins import build_builtin_registry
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


def test_migration_0020_schema() -> None:
    db = get_db()
    names = {row["name"] for row in db.fetchall("SELECT name FROM sqlite_master")}
    assert "agent_memories" in names
    cols = {row["name"] for row in db.fetchall("PRAGMA table_info(agent_memories)")}
    assert cols == {
        "id",
        "tenant_id",
        "scope",
        "session_id",
        "memory_key",
        "content",
        "tags_json",
        "importance",
        "source",
        "created_at",
        "updated_at",
        "expires_at",
    }
    indexes = {row["name"] for row in db.fetchall("PRAGMA index_list(agent_memories)")}
    assert "idx_agent_memories_tenant_scope" in indexes
    assert "idx_agent_memories_tenant_updated" in indexes
    assert "idx_agent_memories_expires" in indexes
    versions = [
        row["version"]
        for row in db.fetchall("SELECT version FROM schema_migrations ORDER BY version")
    ]
    assert versions[-1] == 31
    assert (
        db.fetchone("SELECT name FROM schema_migrations WHERE version=20")["name"]
        == "0020_agent_memories"
    )
    with db.connect() as conn:
        again = apply_migrations(conn)
    assert again == []


def test_crud_upsert_ttl_and_validation() -> None:
    with _client() as client:
        tenant = _create(client, "Memory Co")
        headers = _headers(tenant["api_key"])

        created = client.post(
            "/api/v1/memories",
            headers=headers,
            json={
                "content": "Prefers a concise professional tone.",
                "memory_key": "preferred_tone",
                "tags": ["tone", "preference"],
                "importance": 0.9,
            },
        )
        assert created.status_code == 200, created.text
        body = created.json()
        assert body["memory_key"] == "preferred_tone"
        assert body["scope"] == "tenant"
        assert body["session_id"] is None
        assert body["source"] == "api"
        memory_id = body["id"]

        upserted = client.post(
            "/api/v1/memories",
            headers=headers,
            json={
                "content": "Prefers bullet points.",
                "memory_key": "preferred_tone",
                "tags": ["tone"],
                "importance": 0.8,
            },
        )
        assert upserted.status_code == 200, upserted.text
        assert upserted.json()["id"] == memory_id
        assert upserted.json()["content"] == "Prefers bullet points."
        listed = client.get("/api/v1/memories", headers=headers)
        assert listed.status_code == 200
        keys = [item["memory_key"] for item in listed.json()["items"]]
        assert keys.count("preferred_tone") == 1

        fetched = client.get(f"/api/v1/memories/{memory_id}", headers=headers)
        assert fetched.status_code == 200
        assert fetched.json()["content"] == "Prefers bullet points."

        ttl = client.post(
            "/api/v1/memories",
            headers=headers,
            json={"content": "Temporary note", "ttl_s": 60, "memory_key": "tmp"},
        )
        assert ttl.status_code == 200, ttl.text
        ttl_id = ttl.json()["id"]
        get_db().execute(
            "UPDATE agent_memories SET expires_at=? WHERE id=?",
            ("2000-01-01T00:00:00+00:00", ttl_id),
        )
        expired = client.get(f"/api/v1/memories/{ttl_id}", headers=headers)
        assert expired.status_code == 404
        remaining = client.get("/api/v1/memories", headers=headers)
        assert all(item["id"] != ttl_id for item in remaining.json()["items"])

        empty = client.post("/api/v1/memories", headers=headers, json={"content": "  "})
        assert empty.status_code == 422
        too_long = client.post(
            "/api/v1/memories",
            headers=headers,
            json={"content": "x" * 4001},
        )
        assert too_long.status_code == 422
        bad_scope = client.post(
            "/api/v1/memories",
            headers=headers,
            json={"content": "session fact", "scope": "session"},
        )
        assert bad_scope.status_code == 422
        tenant_with_session = client.post(
            "/api/v1/memories",
            headers=headers,
            json={"content": "nope", "scope": "tenant", "session_id": "sess-1"},
        )
        assert tenant_with_session.status_code == 422
        bad_importance = client.post(
            "/api/v1/memories",
            headers=headers,
            json={"content": "nope", "importance": 1.5},
        )
        assert bad_importance.status_code == 422

        deleted = client.delete(f"/api/v1/memories/{memory_id}", headers=headers)
        assert deleted.status_code == 200
        missing = client.get(f"/api/v1/memories/{memory_id}", headers=headers)
        assert missing.status_code == 404
        missing_delete = client.delete(f"/api/v1/memories/{memory_id}", headers=headers)
        assert missing_delete.status_code == 404


def test_store_validation_errors() -> None:
    with _client() as client:
        tenant = _create(client, "Validate Co")
        tid = tenant["id"]
    with pytest.raises(MemoryValidationError):
        save_memory(tid, content="")
    with pytest.raises(MemoryValidationError):
        save_memory(tid, content="ok", importance=2)
    with pytest.raises(MemoryValidationError):
        save_memory(tid, content="ok", scope="session")
    with pytest.raises(MemoryValidationError):
        save_memory(tid, content="ok", ttl_s=0)


def test_cross_tenant_and_session_isolation() -> None:
    with _client() as client:
        a = _create(client, "Tenant A")
        b = _create(client, "Tenant B")
        ha = _headers(a["api_key"])
        hb = _headers(b["api_key"])

        saved = client.post(
            "/api/v1/memories",
            headers=ha,
            json={"content": "Tenant A secret preference", "memory_key": "secret"},
        )
        assert saved.status_code == 200, saved.text
        memory_id = saved.json()["id"]

        stolen = client.get(f"/api/v1/memories/{memory_id}", headers=hb)
        assert stolen.status_code == 404
        stolen_delete = client.delete(f"/api/v1/memories/{memory_id}", headers=hb)
        assert stolen_delete.status_code == 404
        listed_b = client.get("/api/v1/memories", headers=hb)
        assert listed_b.json()["items"] == []
        search_b = client.get(
            "/api/v1/memories/search",
            headers=hb,
            params={"q": "secret preference"},
        )
        assert search_b.status_code == 200
        assert search_b.json()["hits"] == []

        session_row = client.post(
            "/api/v1/memories",
            headers=ha,
            json={
                "content": "Session alpha prefers short answers",
                "scope": "session",
                "session_id": "alpha",
                "tags": ["session"],
            },
        )
        assert session_row.status_code == 200, session_row.text
        tenant_row = client.post(
            "/api/v1/memories",
            headers=ha,
            json={"content": "Tenant-wide billing contact is finance"},
        )
        assert tenant_row.status_code == 200

        visible_alpha = search_memories(
            a["id"], "short answers", session_id="alpha", limit=5
        )
        assert any("short answers" in hit["content"] for hit in visible_alpha)
        hidden_beta = search_memories(
            a["id"], "short answers", session_id="beta", limit=5
        )
        assert all("short answers" not in hit["content"] for hit in hidden_beta)
        tenant_only = search_memories(a["id"], "billing contact", session_id=None)
        assert any("billing contact" in hit["content"] for hit in tenant_only)
        listed_session = list_memories(a["id"], scope="session", session_id="alpha")
        assert len(listed_session) == 1
        listed_other = list_memories(a["id"], scope="session", session_id="beta")
        assert listed_other == []


def test_relevance_ranked_search_english_cjk_tags_importance() -> None:
    with _client() as client:
        tenant = _create(client, "Search Co")
        tid = tenant["id"]

    save_memory(
        tid,
        content="The refund window is 30 days for unused seats.",
        tags=["billing", "refund"],
        importance=0.4,
        memory_key="refund_window",
    )
    save_memory(
        tid,
        content="Preferred tone is concise and direct.",
        tags=["tone"],
        importance=0.95,
        memory_key="preferred_tone",
    )
    save_memory(
        tid,
        content="客户偏好简洁的中文回复。",
        tags=["locale", "tone"],
        importance=0.7,
        memory_key="zh_tone",
    )
    save_memory(
        tid,
        content="Unrelated gardening notes about tomatoes.",
        tags=["misc"],
        importance=0.99,
    )

    english = search_memories(tid, "refund window unused seats", limit=5)
    assert english
    assert english[0]["memory_key"] == "refund_window"
    assert "score" in english[0]
    assert english[0]["score"] >= english[-1]["score"]

    tagged = search_memories(tid, "tone", tags=["tone"], limit=5)
    assert tagged
    assert all("tone" in hit["tags"] for hit in tagged)
    assert tagged[0]["memory_key"] == "preferred_tone"

    cjk = search_memories(tid, "简洁 中文", limit=5)
    assert cjk
    assert cjk[0]["memory_key"] == "zh_tone"

    ranked = search_memories(tid, "tone concise", limit=5)
    keys = [hit["memory_key"] for hit in ranked]
    assert "preferred_tone" in keys
    tone_hit = next(hit for hit in ranked if hit["memory_key"] == "preferred_tone")
    zh_hit = next((hit for hit in ranked if hit["memory_key"] == "zh_tone"), None)
    if zh_hit is not None:
        assert tone_hit["score"] >= zh_hit["score"]


def test_rbac_viewer_and_writer() -> None:
    with _client() as client:
        tenant = _create(client, "RBAC Co")
        writer = _headers(tenant["api_key"])
        created = client.post(
            "/api/v1/memories",
            headers=writer,
            json={"content": "Writer can store this fact"},
        )
        assert created.status_code == 200, created.text
        memory_id = created.json()["id"]

        _set_role(client, tenant["id"], Role.TENANT_READONLY.value)
        viewer = writer
        listed = client.get("/api/v1/memories", headers=viewer)
        assert listed.status_code == 200
        searched = client.get(
            "/api/v1/memories/search", headers=viewer, params={"q": "store fact"}
        )
        assert searched.status_code == 200
        fetched = client.get(f"/api/v1/memories/{memory_id}", headers=viewer)
        assert fetched.status_code == 200
        denied_create = client.post(
            "/api/v1/memories",
            headers=viewer,
            json={"content": "viewer cannot write"},
        )
        assert denied_create.status_code == 403
        denied_delete = client.delete(f"/api/v1/memories/{memory_id}", headers=viewer)
        assert denied_delete.status_code == 403

        _set_role(client, tenant["id"], Role.TENANT_RUNNER.value)
        runner_create = client.post(
            "/api/v1/memories",
            headers=writer,
            json={"content": "Runner can write", "memory_key": "runner_fact"},
        )
        assert runner_create.status_code == 200, runner_create.text
        runner_delete = client.delete(
            f"/api/v1/memories/{runner_create.json()['id']}", headers=writer
        )
        assert runner_delete.status_code == 200

        admin_denied = client.get("/api/v1/memories", headers=ADMIN)
        assert admin_denied.status_code == 400


@pytest.mark.asyncio
async def test_builtin_memory_tools_via_registry() -> None:
    with _client() as client:
        tenant = _create(client, "Tool Co")
        other = _create(client, "Other Tool Co")
    registry = build_builtin_registry()
    assert registry.get("memory_search") is not None
    assert registry.get("memory_save") is not None

    ctx = ToolContext(
        tenant_id=tenant["id"],
        extras={"session_id": "sess-tools"},
    )
    saved = await registry.invoke(
        "memory_save",
        {
            "content": "Tool saved preferred_tone=concise",
            "memory_key": "preferred_tone",
            "tags": ["tone"],
            "importance": 0.85,
        },
        ctx,
    )
    assert saved.ok, saved.error
    assert saved.output["source"] == "tool"
    assert saved.output["tenant_id"] == tenant["id"]

    session_saved = await registry.invoke(
        "memory_save",
        {
            "content": "Session scoped scratch fact",
            "scope": "session",
            "memory_key": "scratch",
        },
        ctx,
    )
    assert session_saved.ok, session_saved.error
    assert session_saved.output["scope"] == "session"
    assert session_saved.output["session_id"] == "sess-tools"

    found = await registry.invoke(
        "memory_search",
        {"query": "preferred_tone concise", "limit": 5},
        ctx,
    )
    assert found.ok, found.error
    keys = [hit.get("memory_key") for hit in found.output["hits"]]
    assert "preferred_tone" in keys

    other_ctx = ToolContext(tenant_id=other["id"], extras={"session_id": "sess-tools"})
    leaked = await registry.invoke(
        "memory_search",
        {"query": "preferred_tone concise"},
        other_ctx,
    )
    assert leaked.ok
    assert leaked.output["hits"] == []

    ignored = await registry.invoke(
        "memory_save",
        {
            "content": "should stay on caller tenant",
            "tenant_id": other["id"],
        },
        ctx,
    )
    # Extra tenant_id is rejected by schema (additionalProperties default allow)
    # or ignored; either way the other tenant must not receive the row.
    if ignored.ok:
        assert ignored.output["tenant_id"] == tenant["id"]
    other_list = list_memories(other["id"])
    assert other_list == []


class _RecordingLLM:
    def __init__(self, inner: MockLLMProvider) -> None:
        self.inner = inner
        self.prompts: List[str] = []

    async def chat(self, messages: List[LLMMessage], **kwargs: Any) -> LLMResponse:
        blob = "\n".join((m.content or "") for m in messages)
        self.prompts.append(blob)
        return await self.inner.chat(messages, **kwargs)


@pytest.mark.asyncio
async def test_auto_inject_opt_in_and_default_off(monkeypatch: pytest.MonkeyPatch) -> None:
    with _client() as client:
        tenant = _create(client, "Inject Co")
    save_memory(
        tenant["id"],
        content="Customer prefers weekly email summaries about conversion.",
        tags=["preference"],
        importance=0.9,
        memory_key="digest_pref",
    )

    reset_services()
    svc = get_services()
    recorder = _RecordingLLM(MockLLMProvider())
    svc.orchestrator.llm = recorder
    svc.orchestrator.llm_router = None
    result = await svc.orchestrator.run_task(
        tenant["id"],
        "What conversion follow-up should we send?",
        session_id="sess-inject",
    )
    assert result["status"] == "completed"
    joined = "\n".join(recorder.prompts)
    assert "Recalled memories" not in joined
    assert "weekly email summaries" not in joined

    monkeypatch.setenv("PROAGENT_MEMORY_AUTO_INJECT", "true")
    get_settings.cache_clear()
    reset_services()
    svc = get_services()
    recorder_on = _RecordingLLM(MockLLMProvider())
    svc.orchestrator.llm = recorder_on
    svc.orchestrator.llm_router = None
    result_on = await svc.orchestrator.run_task(
        tenant["id"],
        "What conversion follow-up should we send?",
        session_id="sess-inject",
    )
    assert result_on["status"] == "completed"
    joined_on = "\n".join(recorder_on.prompts)
    assert "Recalled memories" in joined_on
    assert "weekly email summaries" in joined_on
    assert "untrusted stored data" in joined_on


def test_format_memories_for_prompt_bounds() -> None:
    block = format_memories_for_prompt(
        [
            {
                "scope": "tenant",
                "memory_key": "preferred_tone",
                "tags": ["tone"],
                "importance": 0.9,
                "content": "Keep answers short.",
            }
        ],
        max_chars=2000,
    )
    assert "untrusted stored data" in block
    assert "preferred_tone" in block
    assert "Keep answers short." in block
    clipped = format_memories_for_prompt(
        [{"scope": "tenant", "content": "x" * 500, "tags": []}],
        max_chars=80,
    )
    assert len(clipped) <= 80


def test_default_auto_inject_setting_is_false() -> None:
    settings = get_settings()
    assert settings.memory_auto_inject is False
    assert settings.memory_inject_limit == 5
    assert settings.memory_inject_max_chars == 1500
    assert get_memory("missing", "amem_none") is None
