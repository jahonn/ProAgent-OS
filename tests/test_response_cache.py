"""Per-tenant opt-in exact and semantic LLM / tool-result cache."""

from __future__ import annotations

import asyncio
from typing import Any, Dict, List

import pytest
from fastapi.testclient import TestClient

from proagent_os.db import get_db, new_id, utcnow
from proagent_os.harness.cache import (
    CACHE_HIT,
    CACHE_SEMANTIC_HIT,
    NAMESPACE_LLM,
    NAMESPACE_TOOL,
    CacheError,
    bind_bypass_response_cache,
    cosine_similarity,
    invalidate_policy_cache,
    llm_exact_key,
    llm_query_text,
    llm_scope_key,
    load_policy,
    lookup_entry,
    lookup_tool_result,
    store_entry,
    store_tool_result,
    tokenize_features,
    tool_exact_key,
    tool_is_cacheable,
    unbind_bypass_response_cache,
    upsert_policy,
)
from proagent_os.harness.dlp import upsert_policy as upsert_dlp_policy
from proagent_os.llm.base import LLMMessage, LLMResponse
from proagent_os.main import create_app
from proagent_os.migrations import apply_migrations
from proagent_os.professional.tools.base import Tool, ToolContext, ToolResult
from proagent_os.rbac import Permission, has_permission
from proagent_os.services import get_services, reset_services

ADMIN = {"Authorization": "Bearer test-admin-key"}
EMAIL = "alice.cache@example.com"


@pytest.fixture(autouse=True)
def _clear_cache_policy():
    invalidate_policy_cache()
    yield
    invalidate_policy_cache()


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


def _insert_tenant(name: str = "Cache Co") -> str:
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


def _enable(tenant_id: str, **kwargs: Any) -> None:
    payload = {"enabled": True}
    payload.update(kwargs)
    upsert_policy(tenant_id, **payload)


def test_migration_0030_schema_and_idempotency() -> None:
    db = get_db()
    names = {row["name"] for row in db.fetchall("SELECT name FROM sqlite_master")}
    for table in ("tenant_cache_policies", "response_cache_entries", "response_cache_stats"):
        assert table in names
    policy_cols = {row["name"] for row in db.fetchall("PRAGMA table_info(tenant_cache_policies)")}
    assert policy_cols == {
        "tenant_id",
        "enabled",
        "llm_cache_enabled",
        "tool_cache_enabled",
        "semantic_enabled",
        "similarity_threshold",
        "default_ttl_seconds",
        "max_entries",
        "cacheable_tools_json",
        "excluded_tools_json",
        "updated_at",
    }
    entry_cols = {row["name"] for row in db.fetchall("PRAGMA table_info(response_cache_entries)")}
    assert "exact_key" in entry_cols
    assert "token_weights_json" in entry_cols
    versions = [
        row["version"]
        for row in db.fetchall("SELECT version FROM schema_migrations ORDER BY version")
    ]
    assert versions[-1] == 31
    assert (
        db.fetchone("SELECT name FROM schema_migrations WHERE version=30")["name"]
        == "0030_response_cache"
    )
    with db.connect() as conn:
        again = apply_migrations(conn)
        from proagent_os.migrations import _migration_0030_response_cache

        _migration_0030_response_cache(conn)
    assert again == []


def test_default_off_writes_no_cache_rows() -> None:
    tenant_id = _insert_tenant()
    policy = load_policy(tenant_id)
    assert policy.enabled is False
    with _client() as client:
        tenant = get_db().fetchone("SELECT api_key FROM tenants WHERE id=?", (tenant_id,))
        headers = _headers(tenant["api_key"])
        first = client.post(
            "/api/v1/tasks",
            headers=headers,
            json={"input": "Summarize conversion"},
        )
        assert first.status_code == 200, first.text
        assert "cache" not in first.json()
        assert first.headers.get("X-Cache") in {None, ""}
        second = client.post(
            "/api/v1/tasks",
            headers=headers,
            json={"input": "Summarize conversion"},
        )
        assert second.status_code == 200
    rows = get_db().fetchall("SELECT id FROM response_cache_entries")
    assert rows == []


def test_policy_crud_validation_and_audit() -> None:
    with _client() as client:
        tenant = _create(client, "Cache Policy Co")
        headers = _headers(tenant["api_key"])
        empty = client.get("/api/v1/cache/policy", headers=headers)
        assert empty.status_code == 200, empty.text
        body = empty.json()
        assert body["enabled"] is False
        assert body["similarity_threshold"] == 0.92

        bad = client.put(
            "/api/v1/cache/policy",
            headers=headers,
            json={"similarity_threshold": 0.2},
        )
        assert bad.status_code == 422

        saved = client.put(
            "/api/v1/cache/policy",
            headers=headers,
            json={
                "enabled": True,
                "semantic_enabled": True,
                "similarity_threshold": 0.95,
                "default_ttl_seconds": 120,
                "max_entries": 25,
                "excluded_tools": ["http_fetch"],
            },
        )
        assert saved.status_code == 200, saved.text
        assert saved.json()["enabled"] is True
        assert saved.json()["semantic_enabled"] is True
        assert saved.json()["max_entries"] == 25

        listed = client.get(f"/api/v1/tenants/{tenant['id']}/audit", headers=headers)
        assert listed.status_code == 200, listed.text
        events = [item.get("event_type") for item in listed.json().get("events") or []]
        assert "cache.policy.updated" in events


def test_api_rbac_scoped_keys_and_tenant_isolation() -> None:
    with _client() as client:
        tenant = _create(client, "Cache RBAC Co")
        other = _create(client, "Cache Other Co")
        headers = _headers(tenant["api_key"])
        other_headers = _headers(other["api_key"])
        client.put("/api/v1/cache/policy", headers=headers, json={"enabled": True})

        isolated = client.get("/api/v1/cache/stats", headers=other_headers)
        assert isolated.status_code == 200
        assert isolated.json()["hits"] == 0

        reader = client.post(
            "/api/v1/tenants/me/keys",
            headers=headers,
            json={"name": "cache-reader", "scopes": ["cache.read"]},
        )
        assert reader.status_code == 200, reader.text
        reader_headers = _headers(reader.json()["api_key"])
        assert client.get("/api/v1/cache/policy", headers=reader_headers).status_code == 200
        denied = client.put(
            "/api/v1/cache/policy",
            headers=reader_headers,
            json={"enabled": False},
        )
        assert denied.status_code == 403

        writer = client.post(
            "/api/v1/tenants/me/keys",
            headers=headers,
            json={"name": "cache-writer", "scopes": ["cache.read", "cache.write"]},
        )
        assert writer.status_code == 200, writer.text
        writer_headers = _headers(writer.json()["api_key"])
        written = client.put(
            "/api/v1/cache/policy",
            headers=writer_headers,
            json={"max_entries": 10},
        )
        assert written.status_code == 200, written.text

        no_scope = client.post(
            "/api/v1/tenants/me/keys",
            headers=headers,
            json={"name": "task-only", "scopes": ["task.read"]},
        )
        no_headers = _headers(no_scope.json()["api_key"])
        assert client.get("/api/v1/cache/policy", headers=no_headers).status_code == 403

        readonly = _create(client, "Cache Readonly Co")
        role = client.put(
            f"/api/v1/tenants/{readonly['id']}/role",
            headers=ADMIN,
            json={"role": "tenant_readonly"},
        )
        assert role.status_code == 200
        readonly_headers = _headers(readonly["api_key"])
        assert client.get("/api/v1/cache/policy", headers=readonly_headers).status_code == 200
        blocked = client.put(
            "/api/v1/cache/policy",
            headers=readonly_headers,
            json={"enabled": True},
        )
        assert blocked.status_code == 403

        admin = client.get("/api/v1/cache/policy", headers=ADMIN)
        assert admin.status_code == 400

        assert has_permission("tenant_operator", Permission.CACHE_WRITE)
        assert has_permission("tenant_readonly", Permission.CACHE_READ)
        assert not has_permission("tenant_readonly", Permission.CACHE_WRITE)
        assert has_permission("admin", Permission.CACHE_READ)
        assert not has_permission("admin", Permission.CACHE_WRITE)


@pytest.mark.asyncio
async def test_exact_llm_cache_hit_miss_ttl_bypass_and_temperature() -> None:
    tenant_id = _insert_tenant("Exact LLM Co")
    _enable(tenant_id, default_ttl_seconds=3600)
    messages = [LLMMessage(role="user", content="cache exact please")]
    scope = llm_scope_key(model="mock", role="planner", tools=None)
    exact = llm_exact_key(
        tenant_id=tenant_id,
        scope_key=scope,
        model="mock",
        provider="MockLLMProvider",
        role="planner",
        messages=messages,
        tools=None,
        temperature=0.2,
        response_format=None,
        prompt_versions={},
    )
    miss = await lookup_entry(
        tenant_id=tenant_id,
        namespace=NAMESPACE_LLM,
        exact_key=exact,
        scope_key=scope,
        query_text=llm_query_text(messages),
    )
    assert miss.status == "MISS"
    await store_entry(
        tenant_id=tenant_id,
        namespace=NAMESPACE_LLM,
        exact_key=exact,
        scope_key=scope,
        query_text=llm_query_text(messages),
        payload={"content": "cached-answer", "model": "mock", "usage": {}, "tool_calls": []},
        estimated_cost_usd=0.0123,
    )
    hit = await lookup_entry(
        tenant_id=tenant_id,
        namespace=NAMESPACE_LLM,
        exact_key=exact,
        scope_key=scope,
        query_text=llm_query_text(messages),
    )
    assert hit.status == CACHE_HIT
    assert hit.payload["content"] == "cached-answer"
    stats = get_db().fetchone(
        "SELECT hits, misses, estimated_cost_saved_usd FROM response_cache_stats WHERE tenant_id=? AND namespace=?",
        (tenant_id, NAMESPACE_LLM),
    )
    assert stats["hits"] >= 1
    assert stats["misses"] >= 1
    assert float(stats["estimated_cost_saved_usd"]) >= 0.0123

    get_db().execute(
        "UPDATE response_cache_entries SET expires_at=? WHERE tenant_id=?",
        ("2000-01-01T00:00:00+00:00", tenant_id),
    )
    expired = await lookup_entry(
        tenant_id=tenant_id,
        namespace=NAMESPACE_LLM,
        exact_key=exact,
        scope_key=scope,
        query_text=llm_query_text(messages),
    )
    assert expired.status == "MISS"

    from proagent_os.harness.cache import bypass_cache_scope, llm_temperature_allows_cache

    assert llm_temperature_allows_cache(0.2) is True
    assert llm_temperature_allows_cache(0.9) is False
    with bypass_cache_scope(True):
        bypassed = await lookup_entry(
            tenant_id=tenant_id,
            namespace=NAMESPACE_LLM,
            exact_key=exact,
            scope_key=scope,
            query_text="x",
        )
        assert bypassed.status == "BYPASS"


@pytest.mark.asyncio
async def test_orchestrator_exact_llm_hit_and_bypass_header() -> None:
    with _client() as client:
        tenant = _create(client, "Orch Cache Co")
        headers = _headers(tenant["api_key"])
        enabled = client.put(
            "/api/v1/cache/policy",
            headers=headers,
            json={"enabled": True, "tool_cache_enabled": False},
        )
        assert enabled.status_code == 200, enabled.text
        first = client.post(
            "/api/v1/tasks",
            headers=headers,
            json={"input": "Summarize conversion"},
        )
        assert first.status_code == 200, first.text
        assert first.json().get("cache", {}).get("misses", 0) >= 1
        second = client.post(
            "/api/v1/tasks",
            headers=headers,
            json={"input": "Summarize conversion"},
        )
        assert second.status_code == 200, second.text
        cache_meta = second.json().get("cache") or {}
        assert cache_meta.get("hits", 0) >= 1
        assert second.headers.get("X-Cache") in {"HIT", "SEMANTIC_HIT"}

        bypassed = client.post(
            "/api/v1/tasks",
            headers={**headers, "X-Bypass-Cache": "true"},
            json={"input": "Summarize conversion"},
        )
        assert bypassed.status_code == 200, bypassed.text
        assert (bypassed.json().get("cache") or {}).get("bypass", 0) >= 1
        assert bypassed.headers.get("X-Cache") == "BYPASS"

        body_bypass = client.post(
            "/api/v1/tasks",
            headers=headers,
            json={"input": "Summarize conversion", "bypass_cache": True},
        )
        assert body_bypass.status_code == 200
        assert body_bypass.headers.get("X-Cache") == "BYPASS"


@pytest.mark.asyncio
async def test_semantic_cache_threshold_and_isolation() -> None:
    tenant_a = _insert_tenant("Semantic A")
    tenant_b = _insert_tenant("Semantic B")
    _enable(tenant_a, semantic_enabled=True, similarity_threshold=0.92)
    _enable(tenant_b, semantic_enabled=True, similarity_threshold=0.92)
    query = "summarize the quarterly conversion funnel results"
    near = "summarize the quarterly conversion funnel result"
    far = "rotate the database credentials tonight"
    scope = "scope-planner"
    await store_entry(
        tenant_id=tenant_a,
        namespace=NAMESPACE_LLM,
        exact_key="exact-a",
        scope_key=scope,
        query_text=query,
        payload={"content": "semantic-a"},
        estimated_cost_usd=0.01,
    )
    close = cosine_similarity(tokenize_features(query), tokenize_features(near))
    distant = cosine_similarity(tokenize_features(query), tokenize_features(far))
    assert close >= 0.92
    assert distant < 0.92

    hit = await lookup_entry(
        tenant_id=tenant_a,
        namespace=NAMESPACE_LLM,
        exact_key="other-key",
        scope_key=scope,
        query_text=near,
    )
    assert hit.status == CACHE_SEMANTIC_HIT
    assert hit.payload["content"] == "semantic-a"

    miss = await lookup_entry(
        tenant_id=tenant_a,
        namespace=NAMESPACE_LLM,
        exact_key="far-key",
        scope_key=scope,
        query_text=far,
    )
    assert miss.status == "MISS"

    other_scope = await lookup_entry(
        tenant_id=tenant_a,
        namespace=NAMESPACE_LLM,
        exact_key="scope-key",
        scope_key="different-scope",
        query_text=near,
    )
    assert other_scope.status == "MISS"

    other_tenant = await lookup_entry(
        tenant_id=tenant_b,
        namespace=NAMESPACE_LLM,
        exact_key="tenant-key",
        scope_key=scope,
        query_text=near,
    )
    assert other_tenant.status == "MISS"

    other_ns = await lookup_entry(
        tenant_id=tenant_a,
        namespace=NAMESPACE_TOOL,
        exact_key="ns-key",
        scope_key=scope,
        query_text=near,
    )
    assert other_ns.status == "MISS"


class _CountingReadTool(Tool):
    name = "kb_search"
    description = "count"
    read_only = True
    parameters = {"type": "object", "properties": {"query": {"type": "string"}}}

    def __init__(self) -> None:
        self.calls = 0

    async def run(self, arguments: Dict[str, Any], ctx: ToolContext) -> ToolResult:
        self.calls += 1
        return ToolResult(ok=True, output={"hits": self.calls, "query": arguments.get("query")})


class _GatedTool(Tool):
    name = "request_run_approval"
    description = "gated"
    requires_human_approval = True
    read_only = True

    async def run(self, arguments: Dict[str, Any], ctx: ToolContext) -> ToolResult:
        return ToolResult(ok=True, output={"approved": True})


@pytest.mark.asyncio
async def test_readonly_tool_cache_and_hitl_never_cached() -> None:
    tenant_id = _insert_tenant("Tool Cache Co")
    _enable(tenant_id)
    tool = _CountingReadTool()
    assert tool_is_cacheable(tenant_id=tenant_id, tool_name="kb_search", tool=tool) is True
    gated = _GatedTool()
    assert tool_is_cacheable(tenant_id=tenant_id, tool_name=gated.name, tool=gated) is False
    assert tool_is_cacheable(tenant_id=tenant_id, tool_name="clock", tool=None) is False
    assert tool_is_cacheable(tenant_id=tenant_id, tool_name="memory_save", tool=None) is False

    from proagent_os.harness.cache import lookup_tool_result, store_tool_result, tool_result_from_payload

    ctx = ToolContext(tenant_id=tenant_id)
    first = await tool.run({"query": "sla"}, ctx)
    await store_tool_result(
        tenant_id=tenant_id,
        tool_name="kb_search",
        arguments={"query": "sla"},
        result=first,
        tool=tool,
    )
    cached = await lookup_tool_result(
        tenant_id=tenant_id,
        tool_name="kb_search",
        arguments={"query": "sla"},
        tool=tool,
    )
    assert cached is not None
    assert cached.status == CACHE_HIT
    restored = tool_result_from_payload(cached.payload)
    assert restored.output["query"] == "sla"

    await store_tool_result(
        tenant_id=tenant_id,
        tool_name=gated.name,
        arguments={"reason": "x"},
        result=ToolResult(ok=True, output={"nope": True}),
        tool=gated,
    )
    rows = get_db().fetchall(
        "SELECT scope_key FROM response_cache_entries WHERE tenant_id=? AND namespace=?",
        (tenant_id, NAMESPACE_TOOL),
    )
    scopes = {row["scope_key"] for row in rows}
    assert "kb_search" in scopes
    assert "request_run_approval" not in scopes

    upsert_policy(tenant_id, excluded_tools=["kb_search"])
    assert tool_is_cacheable(tenant_id=tenant_id, tool_name="kb_search", tool=tool) is False


@pytest.mark.asyncio
async def test_dlp_redacts_or_blocks_cache_persistence() -> None:
    tenant_id = _insert_tenant("DLP Cache Co")
    _enable(tenant_id)
    upsert_dlp_policy(tenant_id, enabled=True, mode="redact")
    stored = await store_entry(
        tenant_id=tenant_id,
        namespace=NAMESPACE_LLM,
        exact_key="dlp-exact",
        scope_key="dlp-scope",
        query_text=f"email {EMAIL} please",
        payload={"content": f"contact {EMAIL}", "model": "mock", "usage": {}, "tool_calls": []},
    )
    assert stored
    row = get_db().fetchone(
        "SELECT query_text, payload_json FROM response_cache_entries WHERE tenant_id=?",
        (tenant_id,),
    )
    assert EMAIL not in str(row["query_text"])
    assert EMAIL not in str(row["payload_json"])

    upsert_dlp_policy(tenant_id, enabled=True, mode="block")
    skipped = await store_entry(
        tenant_id=tenant_id,
        namespace=NAMESPACE_LLM,
        exact_key="dlp-block",
        scope_key="dlp-scope",
        query_text=f"secret {EMAIL}",
        payload={"content": EMAIL},
    )
    assert skipped is None
    blocked = get_db().fetchone(
        "SELECT id FROM response_cache_entries WHERE tenant_id=? AND exact_key=?",
        (tenant_id, "dlp-block"),
    )
    assert blocked is None


@pytest.mark.asyncio
async def test_eviction_and_invalidation_endpoints() -> None:
    with _client() as client:
        tenant = _create(client, "Evict Co")
        headers = _headers(tenant["api_key"])
        client.put(
            "/api/v1/cache/policy",
            headers=headers,
            json={"enabled": True, "max_entries": 1},
        )
        tenant_id = tenant["id"]
        await store_entry(
            tenant_id=tenant_id,
            namespace=NAMESPACE_LLM,
            exact_key="one",
            scope_key="s",
            query_text="one",
            payload={"content": "one"},
        )
        await store_entry(
            tenant_id=tenant_id,
            namespace=NAMESPACE_LLM,
            exact_key="two",
            scope_key="s",
            query_text="two",
            payload={"content": "two"},
        )
        rows = get_db().fetchall(
            "SELECT exact_key FROM response_cache_entries WHERE tenant_id=?",
            (tenant_id,),
        )
        assert len(rows) == 1
        assert rows[0]["exact_key"] == "two"
        stats = client.get("/api/v1/cache/stats", headers=headers)
        assert stats.status_code == 200
        assert stats.json()["namespaces"]["llm"]["evictions"] >= 1

        listed = client.get("/api/v1/cache/entries", headers=headers)
        assert listed.status_code == 200
        items = listed.json()["items"]
        assert items
        entry_id = items[0]["id"]
        assert "payload_json" not in items[0]
        deleted = client.delete(f"/api/v1/cache/entries/{entry_id}", headers=headers)
        assert deleted.status_code == 200
        missing = client.delete(f"/api/v1/cache/entries/{entry_id}", headers=headers)
        assert missing.status_code == 404

        await store_entry(
            tenant_id=tenant_id,
            namespace=NAMESPACE_TOOL,
            exact_key="tool-one",
            scope_key="kb_search",
            query_text="kb",
            payload={"ok": True, "output": {"n": 1}},
        )
        cleared = client.delete(
            "/api/v1/cache/entries?namespace=tool&scope_key=kb_search",
            headers=headers,
        )
        assert cleared.status_code == 200
        assert cleared.json()["deleted"] >= 1
        leftover = get_db().fetchall(
            "SELECT id FROM response_cache_entries WHERE tenant_id=?",
            (tenant_id,),
        )
        assert leftover == []


def test_upsert_policy_rejects_bad_threshold() -> None:
    tenant_id = _insert_tenant()
    with pytest.raises(CacheError):
        upsert_policy(tenant_id, similarity_threshold=1.5)
    with pytest.raises(CacheError):
        upsert_policy(tenant_id, max_entries=0)


def test_llm_semantic_scope_includes_request_invariants() -> None:
    base = llm_scope_key(model="mock", role="planner", tools=None, provider="MockLLMProvider")
    other_format = llm_scope_key(
        model="mock",
        role="planner",
        tools=None,
        provider="MockLLMProvider",
        response_format={"type": "json_object"},
    )
    other_temp = llm_scope_key(
        model="mock",
        role="planner",
        tools=None,
        provider="MockLLMProvider",
        temperature=0.0,
    )
    other_prompt = llm_scope_key(
        model="mock",
        role="planner",
        tools=None,
        provider="MockLLMProvider",
        prompt_versions={"planner": {"version": 2}},
    )
    assert base != other_format
    assert base != other_temp
    assert base != other_prompt


@pytest.mark.asyncio
async def test_tool_cache_is_exact_and_session_scoped() -> None:
    tenant_id = _insert_tenant("Tool Isolation Co")
    _enable(tenant_id, semantic_enabled=True, similarity_threshold=0.92)
    path_a = "data/customer_invoice_10001.txt"
    path_b = "data/customer_invoice_10002.txt"
    close = cosine_similarity(
        tokenize_features(f'file_read {{"path":"{path_a}"}}'),
        tokenize_features(f'file_read {{"path":"{path_b}"}}'),
    )
    assert close >= 0.92
    await store_tool_result(
        tenant_id=tenant_id,
        tool_name="file_read",
        arguments={"path": path_a},
        result=ToolResult(ok=True, output={"text": "invoice-a"}),
        tool=type("T", (), {"read_only": True, "name": "file_read"})(),
    )
    miss = await lookup_tool_result(
        tenant_id=tenant_id,
        tool_name="file_read",
        arguments={"path": path_b},
        tool=type("T", (), {"read_only": True, "name": "file_read"})(),
    )
    assert miss is not None
    assert miss.status == "MISS"

    await store_tool_result(
        tenant_id=tenant_id,
        tool_name="memory_search",
        arguments={"query": "renewal"},
        result=ToolResult(ok=True, output={"hits": [{"content": "session-a-secret"}]}),
        tool=type("T", (), {"read_only": True, "name": "memory_search"})(),
        session_id="sess_a",
    )
    other_session = await lookup_tool_result(
        tenant_id=tenant_id,
        tool_name="memory_search",
        arguments={"query": "renewal"},
        tool=type("T", (), {"read_only": True, "name": "memory_search"})(),
        session_id="sess_b",
    )
    assert other_session is not None
    assert other_session.status == "MISS"
    same_session = await lookup_tool_result(
        tenant_id=tenant_id,
        tool_name="memory_search",
        arguments={"query": "renewal"},
        tool=type("T", (), {"read_only": True, "name": "memory_search"})(),
        session_id="sess_a",
    )
    assert same_session is not None
    assert same_session.status == CACHE_HIT
    assert tool_exact_key(
        tenant_id=tenant_id,
        tool_name="memory_search",
        arguments={"query": "renewal"},
        session_id="sess_a",
    ) != tool_exact_key(
        tenant_id=tenant_id,
        tool_name="memory_search",
        arguments={"query": "renewal"},
        session_id="sess_b",
    )


@pytest.mark.asyncio
async def test_inherited_bypass_and_background_bypass() -> None:
    with _client() as client:
        tenant = _create(client, "Bypass Inherit Co")
        headers = _headers(tenant["api_key"])
        client.put("/api/v1/cache/policy", headers=headers, json={"enabled": True})
        token = bind_bypass_response_cache(True)
        try:
            result = await get_services().orchestrator.run_task(
                tenant["id"],
                "Summarize conversion",
            )
        finally:
            unbind_bypass_response_cache(token)
        assert (result.get("cache") or {}).get("bypass", 0) >= 1
        rows = get_db().fetchall(
            "SELECT id FROM response_cache_entries WHERE tenant_id=?",
            (tenant["id"],),
        )
        assert rows == []

        accepted = client.post(
            "/api/v1/tasks",
            headers={**headers, "X-Bypass-Cache": "true"},
            json={"input": "Summarize conversion", "background": True},
        )
        assert accepted.status_code == 202, accepted.text
        await get_services().background.wait_idle(timeout_s=8.0)
        rows = get_db().fetchall(
            "SELECT id FROM response_cache_entries WHERE tenant_id=?",
            (tenant["id"],),
        )
        assert rows == []
