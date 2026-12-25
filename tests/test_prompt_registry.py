"""Per-tenant versioned prompt registry: versions, canary, RBAC, harness."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import pytest
from fastapi.testclient import TestClient

from proagent_os.config import get_settings
from proagent_os.db import get_db, new_id, utcnow
from proagent_os.harness.prompts import (
    PromptNotFound,
    PromptRegistryError,
    canary_bucket,
    create_prompt_version,
    delete_prompt,
    get_prompt_version,
    list_prompt_versions,
    promote_prompt_version,
    render_template,
    resolve_prompt,
    rollback_prompt,
    set_prompt_canary,
)
from proagent_os.harness.hitl import STATUS_AWAITING_HUMAN, STATUS_COMPLETED
from proagent_os.llm.base import LLMMessage, LLMResponse, ToolCall
from proagent_os.llm.mock import MockLLMProvider
from proagent_os.professional.tools.base import Tool, ToolContext, ToolResult
from proagent_os.main import create_app
from proagent_os.migrations import apply_migrations
from proagent_os.observability import get_finished_spans, reset_observability
from proagent_os.rbac import Permission, has_permission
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


def _insert_tenant(name: str = "Prompt Co") -> str:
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


def _audit(tenant_id: str, event_type: str) -> List[dict]:
    return get_db().fetchall(
        "SELECT * FROM task_audit_events WHERE tenant_id=? AND event_type=? ORDER BY created_at",
        (tenant_id, event_type),
    )


class _CaptureLLM(MockLLMProvider):
    def __init__(self) -> None:
        super().__init__()
        self.systems: List[str] = []

    async def chat(self, messages: List[LLMMessage], **kwargs: Any) -> LLMResponse:
        for message in messages:
            if message.role == "system" and message.content:
                self.systems.append(message.content)
        return await super().chat(messages, **kwargs)


def test_migration_0026_schema_and_idempotency() -> None:
    db = get_db()
    names = {row["name"] for row in db.fetchall("SELECT name FROM sqlite_master")}
    assert "prompt_versions" in names
    assert "prompt_deployments" in names
    version_cols = {row["name"] for row in db.fetchall("PRAGMA table_info(prompt_versions)")}
    assert version_cols == {
        "id",
        "tenant_id",
        "name",
        "version",
        "template",
        "variables_json",
        "metadata_json",
        "created_by",
        "created_at",
    }
    deployment_cols = {
        row["name"] for row in db.fetchall("PRAGMA table_info(prompt_deployments)")
    }
    assert deployment_cols == {
        "tenant_id",
        "name",
        "active_version",
        "canary_version",
        "canary_percent",
        "updated_at",
    }
    indexes = {row["name"] for row in db.fetchall("PRAGMA index_list(prompt_versions)")}
    assert "idx_prompt_versions_tenant_name" in indexes
    versions = [
        row["version"]
        for row in db.fetchall("SELECT version FROM schema_migrations ORDER BY version")
    ]
    assert versions[-1] == 27
    assert (
        db.fetchone("SELECT name FROM schema_migrations WHERE version=26")["name"]
        == "0026_prompt_registry"
    )
    with db.connect() as conn:
        again = apply_migrations(conn)
        from proagent_os.migrations import _migration_0026_prompt_registry

        _migration_0026_prompt_registry(conn)
    assert again == []
    cols_after = {row["name"] for row in db.fetchall("PRAGMA table_info(prompt_versions)")}
    assert cols_after == version_cols


def test_immutable_versions_promote_rollback_and_delete() -> None:
    tenant_id = _insert_tenant()
    v1 = create_prompt_version(tenant_id, "planner", "You are the Planner agent. v1")
    v2 = create_prompt_version(tenant_id, "planner", "You are the Planner agent. v2")
    v3 = create_prompt_version(tenant_id, "planner", "You are the Planner agent. v3")
    assert [v1["version"], v2["version"], v3["version"]] == [1, 2, 3]
    listed = list_prompt_versions(tenant_id, "planner")
    assert [row["version"] for row in listed] == [3, 2, 1]
    stored = get_prompt_version(tenant_id, "planner", 1)
    assert stored["template"].endswith("v1")

    undeployed = resolve_prompt(tenant_id, "planner", fallback="builtin-planner")
    assert undeployed.source == "default"
    assert undeployed.channel == "default"
    assert undeployed.version is None
    assert undeployed.text == "builtin-planner"

    promoted = promote_prompt_version(tenant_id, "planner", 2)
    assert promoted["active_version"] == 2
    resolved = resolve_prompt(tenant_id, "planner", fallback="builtin-planner")
    assert resolved.source == "registry"
    assert resolved.version == 2
    assert resolved.channel == "active"
    assert resolved.text.endswith("v2")
    assert _audit(tenant_id, "prompt.promoted")

    rolled = rollback_prompt(tenant_id, "planner")
    assert rolled["active_version"] == 1
    assert rolled["canary_version"] is None
    assert rolled["canary_percent"] == 0
    assert resolve_prompt(tenant_id, "planner", fallback="x").text.endswith("v1")
    assert _audit(tenant_id, "prompt.rolled_back")

    promote_prompt_version(tenant_id, "planner", 3)
    explicit = rollback_prompt(tenant_id, "planner", 2)
    assert explicit["active_version"] == 2

    promote_prompt_version(tenant_id, "planner", 1)
    with pytest.raises(PromptRegistryError, match="no previous"):
        rollback_prompt(tenant_id, "planner")

    deleted = delete_prompt(tenant_id, "planner")
    assert deleted["deleted"] is True
    assert deleted["versions_deleted"] == 3
    reverted = resolve_prompt(tenant_id, "planner", fallback="builtin-planner")
    assert reverted.source == "default"
    assert reverted.text == "builtin-planner"
    assert _audit(tenant_id, "prompt.deleted")
    with pytest.raises(PromptNotFound):
        get_prompt_version(tenant_id, "planner", 1)


def test_deterministic_canary_routing() -> None:
    tenant_id = _insert_tenant("Canary Co")
    create_prompt_version(tenant_id, "planner", "active-template", activate=True)
    create_prompt_version(tenant_id, "planner", "canary-template")
    set_prompt_canary(tenant_id, "planner", 2, 0)
    zero = resolve_prompt(tenant_id, "planner", seed="task-a", fallback="builtin")
    assert zero.channel == "active"
    assert zero.version == 1
    assert zero.text == "active-template"

    set_prompt_canary(tenant_id, "planner", 2, 100)
    full = resolve_prompt(tenant_id, "planner", seed="task-a", fallback="builtin")
    assert full.channel == "canary"
    assert full.version == 2
    assert full.text == "canary-template"
    again = resolve_prompt(tenant_id, "planner", seed="task-a", fallback="builtin")
    assert again.channel == full.channel
    assert again.version == full.version

    set_prompt_canary(tenant_id, "planner", 2, 50)
    canary_seed = None
    active_seed = None
    for index in range(400):
        seed = f"seed-{index}"
        bucket = canary_bucket(tenant_id, "planner", seed)
        if bucket < 50 and canary_seed is None:
            canary_seed = seed
        if bucket >= 50 and active_seed is None:
            active_seed = seed
        if canary_seed and active_seed:
            break
    assert canary_seed and active_seed
    hit = resolve_prompt(tenant_id, "planner", seed=canary_seed, fallback="builtin")
    miss = resolve_prompt(tenant_id, "planner", seed=active_seed, fallback="builtin")
    assert hit.channel == "canary" and hit.version == 2
    assert miss.channel == "active" and miss.version == 1
    repeat = resolve_prompt(tenant_id, "planner", seed=canary_seed, fallback="builtin")
    assert repeat.channel == "canary"
    assert _audit(tenant_id, "prompt.canary_updated")

    with pytest.raises(PromptRegistryError, match="between 0 and 100"):
        set_prompt_canary(tenant_id, "planner", 2, 101)


def test_safe_variable_rendering_preserves_json_braces() -> None:
    template = (
        'You are the Planner. Config {"mode": "fast", "n": 1} '
        "and {{goal}} plus {{missing}}."
    )
    rendered = render_template(template, {"goal": "ship it"})
    assert '{"mode": "fast", "n": 1}' in rendered
    assert "ship it" in rendered
    assert "{{missing}}" in rendered
    assert "{{goal}}" not in rendered

    tenant_id = _insert_tenant("Render Co")
    create_prompt_version(
        tenant_id,
        "planner",
        template,
        variables=["goal"],
        activate=True,
    )
    resolved = resolve_prompt(
        tenant_id,
        "planner",
        fallback="unused",
        variables={"goal": "ship it"},
    )
    assert '{"mode": "fast", "n": 1}' in resolved.text
    assert "ship it" in resolved.text


def test_name_and_template_validation() -> None:
    tenant_id = _insert_tenant("Validate Co")
    with pytest.raises(PromptRegistryError, match="name must match"):
        create_prompt_version(tenant_id, "bad name", "hello")
    with pytest.raises(PromptRegistryError, match="non-empty"):
        create_prompt_version(tenant_id, "planner", "   ")
    with pytest.raises(PromptRegistryError, match="at most"):
        create_prompt_version(tenant_id, "planner", "x" * (64 * 1024 + 1))


def test_tenant_isolation_on_service_reads() -> None:
    first = _insert_tenant("One")
    second = _insert_tenant("Two")
    create_prompt_version(first, "planner", "tenant-one", activate=True)
    other = resolve_prompt(second, "planner", fallback="builtin")
    assert other.source == "default"
    assert other.text == "builtin"
    with pytest.raises(PromptNotFound):
        get_prompt_version(second, "planner", 1)


@pytest.mark.asyncio
async def test_harness_uses_deployed_prompts_and_reverts_on_delete() -> None:
    tenant_id = _insert_tenant("Harness Co")
    create_prompt_version(
        tenant_id,
        "planner",
        "You are the Planner agent. CUSTOM_PLANNER_PROMPT_XYZ Create a short plan as JSON.",
        activate=True,
    )
    create_prompt_version(
        tenant_id,
        "specialist",
        "You are the researcher specialist. CUSTOM_SPECIALIST_PROMPT_XYZ",
        activate=True,
    )
    capture = _CaptureLLM()
    services = get_services()
    services.orchestrator.llm = capture
    result = await services.orchestrator.run_task(
        tenant_id, "Summarize conversion and recommend next steps."
    )
    assert result["status"] == "completed"
    joined = "\n".join(capture.systems)
    assert "CUSTOM_PLANNER_PROMPT_XYZ" in joined
    assert "CUSTOM_SPECIALIST_PROMPT_XYZ" in joined
    events = _audit(tenant_id, "prompt.resolved")
    assert events
    details = events[0]["details_json"]
    assert "planner" in details or "specialist" in details
    task_events = get_db().fetchall(
        "SELECT event_type, task_id, details_json FROM task_audit_events "
        "WHERE tenant_id=? AND event_type=? AND task_id=?",
        (tenant_id, "prompt.resolved", result["task_id"]),
    )
    assert task_events

    delete_prompt(tenant_id, "planner")
    delete_prompt(tenant_id, "specialist")
    capture.systems.clear()
    reverted = await services.orchestrator.run_task(
        tenant_id, "Summarize conversion and recommend next steps."
    )
    assert reverted["status"] == "completed"
    joined_after = "\n".join(capture.systems)
    assert "CUSTOM_PLANNER_PROMPT_XYZ" not in joined_after
    assert "CUSTOM_SPECIALIST_PROMPT_XYZ" not in joined_after
    assert "You are the Planner agent for ProAgent OS." in joined_after


class _GatedLedgerTool(Tool):
    name = "gated_ledger"
    description = "Gated write used by prompt resume tests."
    requires_human_approval = True
    parameters = {
        "type": "object",
        "properties": {"entry": {"type": "string"}},
        "additionalProperties": True,
    }

    async def run(self, arguments: Dict[str, Any], ctx: ToolContext) -> ToolResult:
        return ToolResult(ok=True, output={"wrote": arguments.get("entry"), "task_id": ctx.task_id})


class _PauseThenResumeLLM:
    def __init__(self) -> None:
        self.resume_systems: List[str] = []

    async def chat(
        self,
        messages: List[LLMMessage],
        tools: Optional[List[Dict[str, Any]]] = None,
        tool_choice: Any = None,
        **kwargs: Any,
    ) -> LLMResponse:
        del tool_choice, kwargs
        if not tools:
            user = ""
            for message in messages:
                if message.role == "user" and message.content:
                    user = message.content
                    break
            if "Specialist results" in user:
                return LLMResponse(content="Final after resume.", model="scripted")
            return LLMResponse(
                content=(
                    '{"steps":[{"agent":"analyst","goal":"gate","tools":["gated_ledger"]}],'
                    '"summary":"hitl"}'
                ),
                model="scripted",
            )
        joined = " ".join(
            str(message.content or "")
            for message in messages
            if isinstance(message.content, str)
        )
        if "A human approved the pending action" in joined:
            for message in messages:
                if message.role == "system" and message.content:
                    self.resume_systems.append(message.content)
            return LLMResponse(content="Continued with original prompt.", model="scripted")
        return LLMResponse(
            content=None,
            model="scripted",
            tool_calls=[
                ToolCall(
                    id="tc_gated_prompt",
                    name="gated_ledger",
                    arguments={"entry": "deposit"},
                    raw_arguments="",
                )
            ],
        )


@pytest.mark.asyncio
async def test_hitl_resume_keeps_original_specialist_prompt() -> None:
    tenant_id = _insert_tenant("Resume Prompt Co")
    create_prompt_version(
        tenant_id,
        "specialist",
        "You are the Analyst specialist. SPECIALIST_PROMPT_V1",
        activate=True,
    )
    services = get_services()
    services.tools.register(_GatedLedgerTool())
    analyst = services.agents.get("analyst")
    assert analyst is not None
    if "gated_ledger" not in analyst.tools:
        analyst.tools = list(analyst.tools) + ["gated_ledger"]
    llm = _PauseThenResumeLLM()
    services.orchestrator.llm = llm

    paused = await services.orchestrator.run_task(tenant_id, "Write the ledger")
    assert paused["status"] == STATUS_AWAITING_HUMAN
    checkpoint = paused.get("hitl_checkpoint") or {}
    assert checkpoint.get("prompt_resolution", {}).get("version") == 1
    first_events = _audit(tenant_id, "prompt.resolved")
    specialist_versions = []
    for row in first_events:
        payload = row["details_json"]
        if "specialist" in str(payload):
            specialist_versions.append(payload)
    assert specialist_versions

    create_prompt_version(
        tenant_id,
        "specialist",
        "You are the Analyst specialist. SPECIALIST_PROMPT_V2",
        activate=True,
    )
    resumed = _client().post(
        f"/api/v1/tasks/{paused['task_id']}/resume",
        headers=_headers(f"pk_{tenant_id}"),
        json={"note": "ship it"},
    )
    assert resumed.status_code == 200, resumed.text
    assert resumed.json()["status"] == STATUS_COMPLETED
    joined = "\n".join(llm.resume_systems)
    assert "SPECIALIST_PROMPT_V1" in joined
    assert "SPECIALIST_PROMPT_V2" not in joined
    later = get_db().fetchall(
        "SELECT details_json FROM task_audit_events "
        "WHERE tenant_id=? AND event_type=? AND task_id=?",
        (tenant_id, "prompt.resolved", paused["task_id"]),
    )
    for row in later:
        assert "SPECIALIST_PROMPT_V2" not in str(row["details_json"])
        if '"name": "specialist"' in str(row["details_json"]) or '"name":"specialist"' in str(row["details_json"]):
            assert '"version": 2' not in str(row["details_json"]) and '"version":2' not in str(row["details_json"])


@pytest.mark.asyncio
async def test_harness_records_prompt_span_attributes(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PROAGENT_OTEL_EXPORTER", "memory")
    get_settings.cache_clear()
    reset_observability()
    reset_services()
    tenant_id = _insert_tenant("Trace Co")
    create_prompt_version(
        tenant_id,
        "planner",
        "You are the Planner agent. TRACE_PLANNER_PROMPT",
        activate=True,
    )
    result = await get_services().orchestrator.run_task(tenant_id, "Plan a short overview.")
    assert result["status"] == "completed"
    found = False
    for span in get_finished_spans():
        attrs = span.attributes
        if attrs.get("proagent.prompt.name") == "planner":
            assert attrs.get("proagent.prompt.version") == 1
            assert attrs.get("proagent.prompt.channel") == "active"
            found = True
            break
    assert found


def test_api_rbac_scoped_keys_and_tenant_isolation() -> None:
    with _client() as client:
        tenant = _create(client, "API Prompt Co")
        other = _create(client, "Other Prompt Co")
        headers = _headers(tenant["api_key"])
        other_headers = _headers(other["api_key"])

        created = client.post(
            "/api/v1/prompts/planner/versions",
            headers=headers,
            json={
                "template": "You are the Planner agent. api-v1",
                "activate": True,
            },
        )
        assert created.status_code == 200, created.text
        assert created.json()["version"] == 1

        listed = client.get("/api/v1/prompts", headers=headers)
        assert listed.status_code == 200, listed.text
        names = {item["name"] for item in listed.json()["items"]}
        assert "planner" in names

        versions = client.get("/api/v1/prompts/planner/versions", headers=headers)
        assert versions.status_code == 200
        assert versions.json()["items"][0]["version"] == 1

        one = client.get("/api/v1/prompts/planner/versions/1", headers=headers)
        assert one.status_code == 200
        assert one.json()["template"].endswith("api-v1")

        preview = client.post(
            "/api/v1/prompts/planner/resolve",
            headers=headers,
            json={"seed": "preview", "variables": {}},
        )
        assert preview.status_code == 200, preview.text
        assert preview.json()["version"] == 1
        assert preview.json()["channel"] == "active"

        second = client.post(
            "/api/v1/prompts/planner/versions",
            headers=headers,
            json={"template": "You are the Planner agent. api-v2"},
        )
        assert second.status_code == 200
        promoted = client.post(
            "/api/v1/prompts/planner/promote",
            headers=headers,
            json={"version": 2},
        )
        assert promoted.status_code == 200
        assert promoted.json()["active_version"] == 2

        canary = client.put(
            "/api/v1/prompts/planner/canary",
            headers=headers,
            json={"version": 1, "percent": 25},
        )
        assert canary.status_code == 200, canary.text
        assert canary.json()["canary_percent"] == 25

        rolled = client.post(
            "/api/v1/prompts/planner/rollback",
            headers=headers,
            json={},
        )
        assert rolled.status_code == 200, rolled.text
        assert rolled.json()["active_version"] == 1
        assert rolled.json()["canary_percent"] == 0

        isolated = client.get("/api/v1/prompts/planner/versions/1", headers=other_headers)
        assert isolated.status_code == 404
        other_list = client.get("/api/v1/prompts", headers=other_headers)
        assert other_list.status_code == 200
        assert other_list.json()["items"] == []

        admin = client.get("/api/v1/prompts", headers=ADMIN)
        assert admin.status_code == 400

        reader = client.post(
            "/api/v1/tenants/me/keys",
            headers=headers,
            json={"name": "prompt-reader", "scopes": ["prompt.read"]},
        )
        assert reader.status_code == 200, reader.text
        reader_headers = _headers(reader.json()["api_key"])
        readable = client.get("/api/v1/prompts", headers=reader_headers)
        assert readable.status_code == 200
        denied = client.post(
            "/api/v1/prompts/planner/versions",
            headers=reader_headers,
            json={"template": "nope"},
        )
        assert denied.status_code == 403
        denied_promote = client.post(
            "/api/v1/prompts/planner/promote",
            headers=reader_headers,
            json={"version": 1},
        )
        assert denied_promote.status_code == 403

        writer = client.post(
            "/api/v1/tenants/me/keys",
            headers=headers,
            json={"name": "prompt-writer", "scopes": ["prompt.read", "prompt.write"]},
        )
        assert writer.status_code == 200, writer.text
        writer_headers = _headers(writer.json()["api_key"])
        written = client.post(
            "/api/v1/prompts/synthesizer/versions",
            headers=writer_headers,
            json={"template": "You are the Aggregator. scoped-write", "activate": True},
        )
        assert written.status_code == 200, written.text

        deleted = client.delete("/api/v1/prompts/planner", headers=headers)
        assert deleted.status_code == 200, deleted.text
        missing = client.get("/api/v1/prompts/planner/versions", headers=headers)
        assert missing.status_code == 404

        readonly_tenant = _create(client, "Readonly Prompt Co")
        role = client.put(
            f"/api/v1/tenants/{readonly_tenant['id']}/role",
            headers=ADMIN,
            json={"role": "tenant_readonly"},
        )
        assert role.status_code == 200
        readonly_headers = _headers(readonly_tenant["api_key"])
        assert client.get("/api/v1/prompts", headers=readonly_headers).status_code == 200
        blocked = client.post(
            "/api/v1/prompts/planner/versions",
            headers=readonly_headers,
            json={"template": "readonly-cannot-write"},
        )
        assert blocked.status_code == 403

        assert has_permission("tenant_operator", Permission.PROMPT_WRITE)
        assert has_permission("tenant_readonly", Permission.PROMPT_READ)
        assert not has_permission("tenant_readonly", Permission.PROMPT_WRITE)
