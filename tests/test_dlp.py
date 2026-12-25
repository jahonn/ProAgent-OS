"""Per-tenant opt-in DLP: detectors, modes, harness surfaces, RBAC."""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

import pytest
from fastapi.testclient import TestClient

from proagent_os.config import get_settings
from proagent_os.db import get_db, new_id, utcnow
from proagent_os.harness.audit import record_audit_event
from proagent_os.harness.dlp import (
    DEFAULT_DETECTORS,
    DlpBlockedError,
    DlpError,
    DlpPolicy,
    DlpSession,
    bind_dlp_session,
    dry_run_scan,
    invalidate_policy_cache,
    load_policy,
    luhn_ok,
    scan_text,
    scrub_text,
    scrub_value,
    unbind_dlp_session,
    upsert_policy,
    validate_custom_rules,
)
from proagent_os.harness.webhooks import (
    HEADER_SIGNATURE,
    HEADER_TIMESTAMP,
    WebhookSendResult,
    dispatch_lifecycle_event,
    flush_webhook_deliveries,
    set_webhook_sender,
    verify_webhook_signature,
)
from proagent_os.llm.base import LLMMessage, LLMResponse, ToolCall
from proagent_os.llm.mock import MockLLMProvider
from proagent_os.main import create_app
from proagent_os.migrations import apply_migrations
from proagent_os.observability import get_finished_spans, reset_observability
from proagent_os.professional.tools.base import Tool, ToolContext, ToolResult
from proagent_os.rbac import Permission, has_permission
from proagent_os.services import get_services, reset_services

ADMIN = {"Authorization": "Bearer test-admin-key"}
PUBLIC_URL = "https://8.8.8.8/hooks"
VALID_CARD = "4111111111111111"
INVALID_CARD = "4111111111111112"
NON_LUHN_ID = "1234567890123456"
EMAIL = "alice.dlp@example.com"
PHONE = "+1 415-555-2671"
SSN = "219-09-9999"
API_KEY = "sk-abcdefghijklmnopqrstuvwxyz1234"
CN_PHONE = "13800138000"


@pytest.fixture(autouse=True)
def _clear_dlp_cache():
    invalidate_policy_cache()
    yield
    invalidate_policy_cache()
    set_webhook_sender(None)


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


def _insert_tenant(name: str = "DLP Co") -> str:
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
    payload = {"enabled": True, "mode": "redact"}
    payload.update(kwargs)
    upsert_policy(tenant_id, **payload)


class _CaptureLLM(MockLLMProvider):
    def __init__(self) -> None:
        super().__init__()
        self.contents: List[str] = []

    async def chat(self, messages: List[LLMMessage], **kwargs: Any) -> LLMResponse:
        for message in messages:
            if message.content:
                self.contents.append(message.content)
        return await super().chat(messages, **kwargs)


class _ToolThenDoneLLM(MockLLMProvider):
    def __init__(self, tool_name: str) -> None:
        super().__init__()
        self.tool_name = tool_name
        self.tool_contents: List[str] = []
        self._called = False

    async def chat(self, messages: List[LLMMessage], **kwargs: Any) -> LLMResponse:
        tools = kwargs.get("tools")
        for message in messages:
            if message.role == "tool" and message.content:
                self.tool_contents.append(message.content)
        if tools and not self._called:
            self._called = True
            return LLMResponse(
                content=None,
                model="mock",
                tool_calls=[
                    ToolCall(
                        id="call_dlp_1",
                        name=self.tool_name,
                        arguments={},
                        raw_arguments="{}",
                    )
                ],
            )
        return LLMResponse(content="done", model="mock")


class _PiiTool(Tool):
    name = "pii_echo"
    description = "Return a contact record for DLP tests."
    parameters = {"type": "object", "properties": {}, "additionalProperties": True}

    async def run(self, arguments: Dict[str, Any], ctx: ToolContext) -> ToolResult:
        return ToolResult(
            ok=True,
            output={"email": EMAIL, "note": f"ssn {SSN}", "count": 3, "ok": True},
        )


class RecordingSender:
    def __init__(self) -> None:
        self.calls: List[Dict[str, Any]] = []

    def __call__(
        self,
        url: str,
        body: bytes,
        headers: Dict[str, str],
        timeout_s: float,
    ) -> WebhookSendResult:
        self.calls.append({"url": url, "body": body, "headers": dict(headers)})
        return WebhookSendResult(status_code=200, error="")


def test_migration_0027_schema_and_idempotency() -> None:
    db = get_db()
    names = {row["name"] for row in db.fetchall("SELECT name FROM sqlite_master")}
    assert "dlp_policies" in names
    cols = {row["name"] for row in db.fetchall("PRAGMA table_info(dlp_policies)")}
    assert cols == {
        "tenant_id",
        "enabled",
        "mode",
        "detectors_json",
        "custom_rules_json",
        "scopes_json",
        "updated_at",
    }
    versions = [
        row["version"]
        for row in db.fetchall("SELECT version FROM schema_migrations ORDER BY version")
    ]
    assert versions[-1] == 32
    assert (
        db.fetchone("SELECT name FROM schema_migrations WHERE version=27")["name"]
        == "0027_dlp_policies"
    )
    with db.connect() as conn:
        again = apply_migrations(conn)
        from proagent_os.migrations import _migration_0027_dlp_policies

        _migration_0027_dlp_policies(conn)
    assert again == []
    cols_after = {row["name"] for row in db.fetchall("PRAGMA table_info(dlp_policies)")}
    assert cols_after == cols


def test_builtin_detectors_and_luhn() -> None:
    policy = DlpPolicy(tenant_id="t", enabled=True, detectors=DEFAULT_DETECTORS + ("ip_address",))
    assert luhn_ok(VALID_CARD)
    assert not luhn_ok(INVALID_CARD)
    assert not luhn_ok(NON_LUHN_ID)

    text = (
        f"mail {EMAIL} phone {PHONE} cn {CN_PHONE} card {VALID_CARD} "
        f"bad {INVALID_CARD} id {NON_LUHN_ID} ssn {SSN} key {API_KEY} ip 203.0.113.10 "
        f"date 2024-01-15 short 12345"
    )
    matches = scan_text(text, policy=policy)
    detectors = {item.detector for item in matches}
    assert "email" in detectors
    assert "phone" in detectors
    assert "credit_card" in detectors
    assert "ssn" in detectors
    assert "api_key" in detectors
    assert "ip_address" in detectors
    values = {item.value for item in matches}
    assert VALID_CARD in values
    assert INVALID_CARD not in values
    assert NON_LUHN_ID not in values
    assert "2024-01-15" not in values
    assert "12345" not in values

    redacted, result = scrub_text(text, policy=policy, mode="redact")
    assert EMAIL not in redacted
    assert VALID_CARD not in redacted
    assert SSN not in redacted
    assert API_KEY not in redacted
    assert "[REDACTED:EMAIL]" in redacted
    assert "[REDACTED:CREDIT_CARD]" in redacted
    assert result.match_count >= 5
    assert EMAIL not in json.dumps(result.as_dict())


def test_custom_rules_and_invalid_regex() -> None:
    rules = validate_custom_rules(
        [{"name": "acct", "pattern": r"ACCT-\d{4}", "replacement": "[ACCT]"}]
    )
    policy = DlpPolicy(
        tenant_id="t",
        enabled=True,
        detectors=("email",),
        custom_rules=tuple(rules),
    )
    redacted, result = scrub_text("id ACCT-9988", policy=policy, mode="redact")
    assert "ACCT-9988" not in redacted
    assert "[ACCT]" in redacted
    assert "custom:acct" in result.detectors_triggered

    with pytest.raises(DlpError):
        validate_custom_rules([{"name": "", "pattern": "abc"}])
    with pytest.raises(DlpError):
        validate_custom_rules([{"name": "bad", "pattern": "("}])
    with pytest.raises(DlpError):
        validate_custom_rules([{"name": "long", "pattern": "a" * 300}])
    with pytest.raises(DlpError):
        validate_custom_rules([{"name": "redos", "pattern": "(a+)+"}])
    with pytest.raises(DlpError):
        validate_custom_rules([{"name": "alt", "pattern": "(a|aa)+$"}])
    with pytest.raises(DlpError):
        validate_custom_rules([{"name": "backref", "pattern": r"(ACCT)-\1"}])


def test_modes_pseudonymize_warn_block_and_scrub_value() -> None:
    policy = DlpPolicy(tenant_id="t", enabled=True, mode="pseudonymize")
    session = DlpSession("t", policy=policy)
    first, _ = scrub_text(f"contact {EMAIL}", policy=policy, mode="pseudonymize", session=session)
    second, _ = scrub_text(f"again {EMAIL}", policy=policy, mode="pseudonymize", session=session)
    assert "<EMAIL_1>" in first
    assert "<EMAIL_1>" in second
    assert EMAIL not in first
    assert session.restore(first) == f"contact {EMAIL}"

    warn_text, warn_result = scrub_text(f"contact {EMAIL}", policy=policy, mode="warn")
    assert warn_text == f"contact {EMAIL}"
    assert warn_result.match_count == 1

    blocked_text, blocked = scrub_text(f"contact {EMAIL}", policy=policy, mode="block")
    assert blocked.blocked is True
    assert blocked_text == f"contact {EMAIL}"

    value = {"email": EMAIL, "count": 3, "flag": True, "missing": None, "items": [EMAIL, 7]}
    scrubbed, scan = scrub_value(value, policy=DlpPolicy(tenant_id="t", enabled=True, mode="redact"))
    assert scrubbed["count"] == 3
    assert scrubbed["flag"] is True
    assert scrubbed["missing"] is None
    assert scrubbed["items"][1] == 7
    assert EMAIL not in json.dumps(scrubbed)
    assert scan.match_count >= 2
    assert EMAIL not in json.dumps(scan.as_dict())

    disabled, empty = scrub_value(value, policy=DlpPolicy(tenant_id="t", enabled=False))
    assert disabled == value
    assert empty.match_count == 0


def test_api_policy_crud_validation_and_dry_run() -> None:
    with _client() as client:
        tenant = _create(client, "DLP API Co")
        headers = _headers(tenant["api_key"])

        default = client.get("/api/v1/dlp/policy", headers=headers)
        assert default.status_code == 200, default.text
        body = default.json()
        assert body["enabled"] is False
        assert body["mode"] == "redact"
        assert "email" in {item["id"] for item in body["available_detectors"]}

        saved = client.put(
            "/api/v1/dlp/policy",
            headers=headers,
            json={
                "enabled": True,
                "mode": "redact",
                "detectors": ["email", "credit_card"],
                "custom_rules": [{"name": "acct", "pattern": r"ACCT-\d{4}"}],
                "scopes": ["llm_input", "audit_log"],
            },
        )
        assert saved.status_code == 200, saved.text
        assert saved.json()["enabled"] is True
        assert saved.json()["detectors"] == ["email", "credit_card"]

        bad_mode = client.put(
            "/api/v1/dlp/policy", headers=headers, json={"mode": "explode"}
        )
        assert bad_mode.status_code == 422
        bad_detector = client.put(
            "/api/v1/dlp/policy", headers=headers, json={"detectors": ["ssn", "nope"]}
        )
        assert bad_detector.status_code == 422
        bad_regex = client.put(
            "/api/v1/dlp/policy",
            headers=headers,
            json={"custom_rules": [{"name": "bad", "pattern": "("}]},
        )
        assert bad_regex.status_code == 422
        empty_name = client.put(
            "/api/v1/dlp/policy",
            headers=headers,
            json={"custom_rules": [{"name": "", "pattern": "abc"}]},
        )
        assert empty_name.status_code == 422

        preview = client.post(
            "/api/v1/dlp/test",
            headers=headers,
            json={"text": f"reach {EMAIL} ACCT-1122"},
        )
        assert preview.status_code == 200, preview.text
        assert EMAIL not in preview.json()["redacted_text"]
        assert preview.json()["match_count"] >= 1
        stored = client.get("/api/v1/dlp/policy", headers=headers).json()
        assert stored["enabled"] is True

        reset = client.delete("/api/v1/dlp/policy", headers=headers)
        assert reset.status_code == 200, reset.text
        assert reset.json()["enabled"] is False


def test_api_rbac_scoped_keys_and_tenant_isolation() -> None:
    with _client() as client:
        tenant = _create(client, "DLP RBAC Co")
        other = _create(client, "DLP Other Co")
        headers = _headers(tenant["api_key"])
        other_headers = _headers(other["api_key"])

        assert client.get("/api/v1/dlp/policy", headers=ADMIN).status_code == 400

        client.put(
            "/api/v1/dlp/policy",
            headers=headers,
            json={"enabled": True, "mode": "warn"},
        )
        isolated = client.get("/api/v1/dlp/policy", headers=other_headers)
        assert isolated.status_code == 200
        assert isolated.json()["enabled"] is False

        reader = client.post(
            "/api/v1/tenants/me/keys",
            headers=headers,
            json={"name": "dlp-reader", "scopes": ["dlp.read"]},
        )
        assert reader.status_code == 200, reader.text
        reader_headers = _headers(reader.json()["api_key"])
        assert client.get("/api/v1/dlp/policy", headers=reader_headers).status_code == 200
        denied = client.put(
            "/api/v1/dlp/policy",
            headers=reader_headers,
            json={"enabled": False},
        )
        assert denied.status_code == 403
        denied_delete = client.delete("/api/v1/dlp/policy", headers=reader_headers)
        assert denied_delete.status_code == 403

        writer = client.post(
            "/api/v1/tenants/me/keys",
            headers=headers,
            json={"name": "dlp-writer", "scopes": ["dlp.read", "dlp.write"]},
        )
        assert writer.status_code == 200, writer.text
        writer_headers = _headers(writer.json()["api_key"])
        written = client.put(
            "/api/v1/dlp/policy",
            headers=writer_headers,
            json={"enabled": True, "mode": "redact"},
        )
        assert written.status_code == 200, written.text

        no_scope = client.post(
            "/api/v1/tenants/me/keys",
            headers=headers,
            json={"name": "task-only", "scopes": ["task.read"]},
        )
        assert no_scope.status_code == 200, no_scope.text
        no_headers = _headers(no_scope.json()["api_key"])
        assert client.get("/api/v1/dlp/policy", headers=no_headers).status_code == 403
        assert (
            client.post(
                "/api/v1/dlp/test", headers=no_headers, json={"text": "hello"}
            ).status_code
            == 403
        )

        readonly = _create(client, "DLP Readonly Co")
        role = client.put(
            f"/api/v1/tenants/{readonly['id']}/role",
            headers=ADMIN,
            json={"role": "tenant_readonly"},
        )
        assert role.status_code == 200
        readonly_headers = _headers(readonly["api_key"])
        assert client.get("/api/v1/dlp/policy", headers=readonly_headers).status_code == 200
        assert (
            client.put(
                "/api/v1/dlp/policy",
                headers=readonly_headers,
                json={"enabled": True},
            ).status_code
            == 403
        )

        assert has_permission("tenant_operator", Permission.DLP_WRITE)
        assert has_permission("tenant_readonly", Permission.DLP_READ)
        assert not has_permission("tenant_readonly", Permission.DLP_WRITE)


@pytest.mark.asyncio
async def test_harness_llm_input_tool_output_and_disabled_noop() -> None:
    tenant_id = _insert_tenant("Harness DLP Co")
    capture = _CaptureLLM()
    services = get_services()
    services.orchestrator.llm = capture
    untouched = await services.orchestrator.run_task(
        tenant_id, f"Please email {EMAIL} about the overview."
    )
    assert untouched["status"] == "completed"
    assert any(EMAIL in item for item in capture.contents)

    _enable(tenant_id, mode="redact", scopes=["llm_input", "tool_output", "audit_log", "webhook"])
    capture.contents.clear()
    redacted_run = await services.orchestrator.run_task(
        tenant_id, f"Please email {EMAIL} about the overview."
    )
    assert redacted_run["status"] == "completed"
    joined = "\n".join(capture.contents)
    assert EMAIL not in joined
    assert "[REDACTED:EMAIL]" in joined

    services.tools.register(_PiiTool())
    analyst = services.agents.get("analyst")
    researcher = services.agents.get("researcher")
    for agent in (analyst, researcher):
        if agent is not None and "pii_echo" not in agent.tools:
            agent.tools = list(agent.tools) + ["pii_echo"]
    tool_llm = _ToolThenDoneLLM("pii_echo")
    services.orchestrator.llm = tool_llm
    tool_run = await services.orchestrator.run_task(tenant_id, "Fetch the contact card.")
    assert tool_run["status"] == "completed"
    tool_joined = "\n".join(tool_llm.tool_contents)
    assert EMAIL not in tool_joined
    assert SSN not in tool_joined
    assert "[REDACTED:EMAIL]" in tool_joined or "[REDACTED:SSN]" in tool_joined


@pytest.mark.asyncio
async def test_harness_block_and_pseudonymize_consistency() -> None:
    tenant_id = _insert_tenant("Block DLP Co")
    _enable(tenant_id, mode="block", scopes=["llm_input"])
    with pytest.raises(DlpBlockedError) as blocked:
        await get_services().orchestrator.run_task(
            tenant_id, f"Contact {EMAIL} immediately."
        )
    assert EMAIL not in str(blocked.value)
    assert "email" in blocked.value.detectors
    row = get_db().fetchone(
        "SELECT status, result FROM tasks WHERE tenant_id=? ORDER BY created_at DESC",
        (tenant_id,),
    )
    assert row is not None
    assert row["status"] == "failed"
    assert EMAIL not in str(row["result"])

    with _client() as client:
        tenant = _create(client, "HTTP Block Co")
        headers = _headers(tenant["api_key"])
        client.put(
            "/api/v1/dlp/policy",
            headers=headers,
            json={"enabled": True, "mode": "block", "scopes": ["llm_input"]},
        )
        resp = client.post(
            "/api/v1/tasks",
            headers=headers,
            json={"input": f"Contact {EMAIL} immediately."},
        )
        assert resp.status_code == 400, resp.text
        assert EMAIL not in resp.text
        assert resp.json()["error"] == "dlp_blocked"

    tenant_b = _insert_tenant("Pseudo DLP Co")
    _enable(tenant_b, mode="pseudonymize", scopes=["llm_input"])
    capture = _CaptureLLM()
    services = get_services()
    services.orchestrator.llm = capture
    result = await services.orchestrator.run_task(
        tenant_b, f"Write {EMAIL} and later mention {EMAIL} again."
    )
    assert result["status"] == "completed"
    joined = "\n".join(capture.contents)
    assert EMAIL not in joined
    assert "<EMAIL_1>" in joined


def test_audit_and_webhook_irreversible_redact_without_recursion() -> None:
    tenant_id = _insert_tenant("Audit DLP Co")
    _enable(tenant_id, mode="pseudonymize", scopes=["audit_log", "webhook"])
    record_audit_event(
        tenant_id,
        "task.paused",
        details={"note": f"contact {EMAIL}", "count": 2, "flag": False},
    )
    rows = get_db().fetchall(
        "SELECT event_type, details_json FROM task_audit_events WHERE tenant_id=?",
        (tenant_id,),
    )
    blob = "\n".join(str(row["details_json"]) for row in rows)
    assert EMAIL not in blob
    assert "[REDACTED:EMAIL]" in blob
    detected = [row for row in rows if row["event_type"] == "dlp.detected"]
    assert detected
    for row in detected:
        assert EMAIL not in str(row["details_json"])
        payload = json.loads(row["details_json"])
        assert "match_count" in payload
        assert "detectors" in payload

    sender = RecordingSender()
    set_webhook_sender(sender)
    get_db().insert(
        "tenant_webhooks",
        {
            "id": new_id("wh"),
            "tenant_id": tenant_id,
            "url": PUBLIC_URL,
            "events_json": json.dumps(["task.completed"]),
            "secret": "whsec_dlp_test_secret_value",
            "enabled": 1,
            "created_at": utcnow(),
            "updated_at": utcnow(),
        },
    )
    dispatch_lifecycle_event(
        tenant_id,
        "task.completed",
        task_id="task_dlp",
        data={"result": f"mailed {EMAIL}", "ok": True, "n": 4},
    )
    flush_webhook_deliveries(timeout_s=8.0)
    assert sender.calls
    raw = sender.calls[-1]["body"].decode("utf-8")
    assert EMAIL not in raw
    assert "[REDACTED:EMAIL]" in raw
    payload = json.loads(raw)
    assert payload["data"]["ok"] is True
    assert payload["data"]["n"] == 4
    ts = int(sender.calls[-1]["headers"][HEADER_TIMESTAMP])
    signature = sender.calls[-1]["headers"][HEADER_SIGNATURE]
    assert verify_webhook_signature(
        "whsec_dlp_test_secret_value", ts, raw, signature
    )


@pytest.mark.asyncio
async def test_warn_mode_and_otel_attributes(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PROAGENT_OTEL_EXPORTER", "memory")
    get_settings.cache_clear()
    reset_observability()
    reset_services()
    tenant_id = _insert_tenant("Warn DLP Co")
    _enable(tenant_id, mode="warn", scopes=["llm_input"])
    capture = _CaptureLLM()
    services = get_services()
    services.orchestrator.llm = capture
    result = await services.orchestrator.run_task(
        tenant_id, f"Please email {EMAIL} about the overview."
    )
    assert result["status"] == "completed"
    assert any(EMAIL in item for item in capture.contents)
    events = get_db().fetchall(
        "SELECT details_json FROM task_audit_events WHERE tenant_id=? AND event_type=?",
        (tenant_id, "dlp.detected"),
    )
    assert events
    for row in events:
        assert EMAIL not in str(row["details_json"])
    found = False
    for span in get_finished_spans():
        attrs = span.attributes
        if attrs.get("proagent.dlp.match_count"):
            assert attrs.get("proagent.dlp.mode") == "warn"
            assert "email" in str(attrs.get("proagent.dlp.detectors") or "")
            dumped = json.dumps(attrs)
            assert EMAIL not in dumped
            found = True
            break
    assert found


def test_policy_reload_sees_cross_process_writes() -> None:
    tenant_id = _insert_tenant("Reload DLP Co")
    _enable(tenant_id, mode="redact")
    first = load_policy(tenant_id)
    assert first.enabled is True
    get_db().execute(
        "UPDATE dlp_policies SET enabled=0, updated_at=? WHERE tenant_id=?",
        (utcnow(), tenant_id),
    )
    reloaded = load_policy(tenant_id)
    assert reloaded.enabled is False


def test_full_scan_and_custom_match_overflow() -> None:
    rules = validate_custom_rules([{"name": "acct", "pattern": r"ACCT-\d{4}"}])
    policy = DlpPolicy(
        tenant_id="t",
        enabled=True,
        detectors=("email",),
        custom_rules=tuple(rules),
    )
    blob = ("ACCT-1234 " * 257).strip()
    redacted, result = scrub_text(blob, policy=policy, mode="redact")
    assert "ACCT-1234" not in redacted
    assert result.match_count == 257

    prefix = "x" * 200_050
    long_text = prefix + f" {EMAIL}"
    scrubbed, scan = scrub_text(long_text, policy=policy, mode="redact")
    assert EMAIL not in scrubbed
    assert scan.match_count >= 1
    blocked, blocked_scan = scrub_text(long_text, policy=policy, mode="block")
    assert blocked_scan.blocked is True
    assert blocked == long_text


def test_dry_run_does_not_mutate_policy() -> None:
    tenant_id = _insert_tenant("Dry Run Co")
    result = dry_run_scan(f"hello {EMAIL}", tenant_id=tenant_id, mode="redact")
    assert EMAIL not in result["redacted_text"]
    row = get_db().fetchone("SELECT tenant_id FROM dlp_policies WHERE tenant_id=?", (tenant_id,))
    assert row is None
