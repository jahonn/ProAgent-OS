"""SQLite schema migrations: fresh files, stamped files, and one forward step."""

from __future__ import annotations

import sqlite3
import sys
from pathlib import Path

import pytest

from proagent_os.db import SCHEMA, get_db, reset_db, utcnow
from proagent_os.migrations import SchemaMigrationError, _TENANT_LIST_INDEXES_SQL, main


def _migration_rows(db):
    return db.fetchall(
        "SELECT version, name, applied_at FROM schema_migrations ORDER BY version"
    )


def _names(db):
    return {row["name"] for row in db.fetchall("SELECT name FROM sqlite_master")}


def test_stamp_fingerprint_matches_baseline_schema():
    """The stamp check must describe SCHEMA, not a later migration."""
    import re

    import proagent_os.migrations as migrations

    tables = re.findall(r"CREATE TABLE IF NOT EXISTS (\w+)", SCHEMA)
    indexes = re.findall(r"CREATE INDEX IF NOT EXISTS (\w+)", SCHEMA)
    assert list(migrations._BASELINE_TABLES) == tables
    assert list(migrations._BASELINE_INDEXES) == indexes


def test_fresh_database_applies_baseline_and_additive_indexes():
    db = get_db()
    assert [(c.version, c.name, c.action) for c in db.migration_changes] == [
        (1, "0001_baseline", "applied"),
        (2, "0002_tenant_list_indexes", "applied"),
        (3, "0003_usage_events", "applied"),
        (4, "0004_tenant_role_overrides", "applied"),
        (5, "0005_task_hitl_pause", "applied"),
        (6, "0006_hitl_checkpoint", "applied"),
        (7, "0007_hitl_execute_receipts", "applied"),
        (8, "0008_tenant_hitl_roles", "applied"),
        (9, "0009_tenant_approval_policies", "applied"),
        (10, "0010_hitl_run_leases", "applied"),
        (11, "0011_task_audit_log", "applied"),
        (12, "0012_tenant_context_policies", "applied"),
        (13, "0013_tenant_mcp_servers", "applied"),
        (14, "0014_session_tool_grants", "applied"),
        (15, "0015_task_structured_output", "applied"),
        (16, "0016_tenant_webhooks", "applied"),
        (17, "0017_task_idempotency", "applied"),
        (18, "0018_task_cancellation", "applied"),
        (19, "0019_tenant_quotas", "applied"),
        (20, "0020_agent_memories", "applied"),
        (21, "0021_usage_ledger_cache_tokens", "applied"),
        (22, "0022_kb_fts5", "applied"),
        (23, "0023_tenant_api_keys", "applied"),
        (24, "0024_task_schedules", "applied"),
        (25, "0025_subagent_delegation", "applied"),
        (26, "0026_prompt_registry", "applied"),
        (27, "0027_dlp_policies", "applied"),
        (28, "0028_task_feedback", "applied"),
        (29, "0029_eval_suites", "applied"),
        (30, "0030_response_cache", "applied"),
        (31, "0031_custom_http_tools", "applied"),
        (32, "0032_event_triggers", "applied"),
        (33, "0033_background_jobs", "applied"),
    ]
    names = _names(db)
    for required in (
        "tenants",
        "tenant_api_key_audit",
        "kb_chunk_embeddings",
        "recommendation_audit",
        "schema_migrations",
        "idx_recommendation_audit_rec",
        "idx_tasks_tenant_created",
        "idx_kb_chunks_tenant",
        "idx_recommendations_tenant_status",
        "usage_events",
        "idx_usage_events_tenant_kind",
        "tenant_role_overrides",
        "hitl_execute_receipts",
        "idx_hitl_execute_receipts_fingerprint",
        "idx_hitl_execute_receipts_task",
        "tenant_approval_policies",
        "hitl_run_leases",
        "task_audit_events",
        "idx_task_audit_events_tenant_created",
        "idx_task_audit_events_task_created",
        "tenant_context_policies",
        "tenant_mcp_servers",
        "idx_tenant_mcp_servers_tenant",
        "session_tool_grants",
        "idx_session_tool_grants_tenant_session",
        "idx_tasks_tenant_session",
        "tenant_webhooks",
        "idx_tenant_webhooks_tenant",
        "webhook_deliveries",
        "idx_webhook_deliveries_webhook",
        "idx_webhook_deliveries_tenant",
        "task_idempotency_keys",
        "idx_task_idempotency_keys_expires_at",
        "task_cancellations",
        "idx_task_cancellations_task",
        "tenant_quotas",
        "tenant_usage_ledger",
        "idx_tenant_usage_ledger_tenant_created",
        "idx_tenant_usage_ledger_task",
        "agent_memories",
        "idx_agent_memories_tenant_scope",
        "idx_agent_memories_tenant_updated",
        "idx_agent_memories_expires",
        "idx_agent_memories_upsert_key",
        "cached_input_tokens",
        "kb_chunks_fts",
        "tenant_api_keys",
        "idx_tenant_api_keys_hash",
        "idx_tenant_api_keys_tenant",
        "task_schedules",
        "idx_task_schedules_tenant_enabled_next",
        "idx_tasks_parent_task",
        "idx_tasks_root_task",
        "prompt_versions",
        "prompt_deployments",
        "idx_prompt_versions_tenant_name",
        "dlp_policies",
        "task_feedback",
        "idx_task_feedback_tenant_task_created",
        "idx_task_feedback_tenant_created",
        "idx_task_feedback_tenant_label",
        "tenant_cache_policies",
        "response_cache_entries",
        "response_cache_stats",
        "idx_response_cache_entries_exact",
        "idx_response_cache_entries_scope",
        "tenant_http_tools",
        "idx_tenant_http_tools_tenant",
        "background_jobs",
        "idx_background_jobs_status",
        "idx_background_jobs_tenant",
    ):
        if required == "cached_input_tokens":
            ledger_cols = {row["name"] for row in db.fetchall("PRAGMA table_info(tenant_usage_ledger)")}
            assert "cached_input_tokens" in ledger_cols
            assert "cache_write_tokens" in ledger_cols
            continue
        assert required in names
    assert "kb_vec_index" not in names
    assert "sqlite_vec" not in Path(sys.modules["proagent_os.migrations"].__file__).read_text()
    cols = {row["name"] for row in db.fetchall("PRAGMA table_info(tenants)")}
    assert "key_status" in cols
    task_cols = {row["name"] for row in db.fetchall("PRAGMA table_info(tasks)")}
    assert "hitl_checkpoint_json" in task_cols
    assert "pause_reason" in task_cols
    lease_cols = {row["name"] for row in db.fetchall("PRAGMA table_info(hitl_run_leases)")}
    assert lease_cols == {"task_id", "owner_id", "fence_token", "acquired_at", "expires_at"}
    audit_cols = {row["name"] for row in db.fetchall("PRAGMA table_info(task_audit_events)")}
    assert audit_cols == {
        "id",
        "tenant_id",
        "task_id",
        "event_type",
        "actor",
        "role",
        "auth_method",
        "details_json",
        "created_at",
    }
    context_cols = {row["name"] for row in db.fetchall("PRAGMA table_info(tenant_context_policies)")}
    assert context_cols == {
        "tenant_id",
        "enabled",
        "max_tokens",
        "keep_recent_groups",
        "observation_max_chars",
        "tokenizer",
        "updated_at",
        "updated_by",
    }
    task_session_cols = {row["name"] for row in db.fetchall("PRAGMA table_info(tasks)")}
    assert "session_id" in task_session_cols
    assert "output_schema_json" in task_session_cols
    assert "structured_output_json" in task_session_cols
    assert "structured_output_valid" in task_session_cols
    assert "structured_output_error" in task_session_cols
    assert "parent_task_id" in task_session_cols
    assert "root_task_id" in task_session_cols
    assert "delegation_depth" in task_session_cols
    grant_cols = {row["name"] for row in db.fetchall("PRAGMA table_info(session_tool_grants)")}
    assert grant_cols == {
        "id",
        "tenant_id",
        "session_id",
        "tool_name",
        "granted_by",
        "source_task_id",
        "created_at",
        "expires_at",
        "revoked_at",
    }
    mcp_cols = {row["name"] for row in db.fetchall("PRAGMA table_info(tenant_mcp_servers)")}
    assert mcp_cols == {
        "tenant_id",
        "name",
        "url",
        "enabled",
        "tool_prefix",
        "require_approval",
        "approval_tools_json",
        "timeout_s",
        "auth_env_var",
        "headers_json",
        "updated_at",
        "updated_by",
    }
    scoped_key_cols = {row["name"] for row in db.fetchall("PRAGMA table_info(tenant_api_keys)")}
    assert scoped_key_cols == {
        "id",
        "tenant_id",
        "name",
        "key_prefix",
        "key_hash",
        "scopes_json",
        "created_at",
        "expires_at",
        "revoked_at",
        "last_used_at",
        "rotated_from_key_id",
    }

    db.insert(
        "tenants",
        {
            "id": "ten_fresh",
            "name": "Fresh Co",
            "api_key": "pk_fresh_secret_value",
            "goals": "",
            "constraints": "",
            "tone": "professional",
            "created_at": utcnow(),
            "key_status": "active",
        },
    )
    row = db.fetchone("SELECT name FROM tenants WHERE id=?", ("ten_fresh",))
    assert row["name"] == "Fresh Co"

    # A second open must not import sqlite-vec. Pop first so an earlier test
    # that loaded the optional module cannot hide a new import.
    sys.modules.pop("sqlite_vec", None)
    again = reset_db(db.path)
    assert again.migration_changes == []
    assert "sqlite_vec" not in sys.modules
    assert "kb_vec_index" not in _names(again)


def test_already_initialized_database_is_stamped_then_additive(monkeypatch):
    """A file built by today's CREATE IF NOT EXISTS path is stamped, not rebuilt."""
    import proagent_os.migrations as migrations

    calls = {"baseline": 0}
    real = migrations.apply_baseline_sql

    def wrapped(conn):
        calls["baseline"] += 1
        real(conn)

    monkeypatch.setattr(migrations, "apply_baseline_sql", wrapped)

    path = get_db().path.parent / "already.db"
    conn = sqlite3.connect(path)
    conn.executescript(SCHEMA)
    conn.execute("ALTER TABLE tenants ADD COLUMN note TEXT DEFAULT ''")
    conn.execute(
        """
        INSERT INTO tenants (
            id, name, api_key, goals, constraints, tone, created_at, key_status, note
        ) VALUES (?, ?, ?, '', '', 'professional', ?, 'active', 'keep-me')
        """,
        ("ten_keep", "Kept Co", "pk_keep_secret_value", utcnow()),
    )
    conn.commit()
    assert (
        conn.execute(
            "SELECT 1 FROM sqlite_master WHERE name='idx_tasks_tenant_created'"
        ).fetchone()
        is None
    )
    conn.close()

    sys.modules.pop("sqlite_vec", None)
    db = reset_db(path)
    assert calls["baseline"] == 0
    assert [(c.version, c.name, c.action) for c in db.migration_changes] == [
        (1, "0001_baseline", "stamped"),
        (2, "0002_tenant_list_indexes", "applied"),
        (3, "0003_usage_events", "applied"),
        (4, "0004_tenant_role_overrides", "applied"),
        (5, "0005_task_hitl_pause", "applied"),
        (6, "0006_hitl_checkpoint", "applied"),
        (7, "0007_hitl_execute_receipts", "applied"),
        (8, "0008_tenant_hitl_roles", "applied"),
        (9, "0009_tenant_approval_policies", "applied"),
        (10, "0010_hitl_run_leases", "applied"),
        (11, "0011_task_audit_log", "applied"),
        (12, "0012_tenant_context_policies", "applied"),
        (13, "0013_tenant_mcp_servers", "applied"),
        (14, "0014_session_tool_grants", "applied"),
        (15, "0015_task_structured_output", "applied"),
        (16, "0016_tenant_webhooks", "applied"),
        (17, "0017_task_idempotency", "applied"),
        (18, "0018_task_cancellation", "applied"),
        (19, "0019_tenant_quotas", "applied"),
        (20, "0020_agent_memories", "applied"),
        (21, "0021_usage_ledger_cache_tokens", "applied"),
        (22, "0022_kb_fts5", "applied"),
        (23, "0023_tenant_api_keys", "applied"),
        (24, "0024_task_schedules", "applied"),
        (25, "0025_subagent_delegation", "applied"),
        (26, "0026_prompt_registry", "applied"),
        (27, "0027_dlp_policies", "applied"),
        (28, "0028_task_feedback", "applied"),
        (29, "0029_eval_suites", "applied"),
        (30, "0030_response_cache", "applied"),
        (31, "0031_custom_http_tools", "applied"),
        (32, "0032_event_triggers", "applied"),
        (33, "0033_background_jobs", "applied"),
    ]
    row = db.fetchone("SELECT api_key, note, key_status FROM tenants WHERE id=?", ("ten_keep",))
    assert row["api_key"] == "pk_keep_secret_value"
    assert row["note"] == "keep-me"
    assert row["key_status"] == "active"
    assert "idx_tasks_tenant_created" in _names(db)
    assert "idx_kb_chunks_tenant" in _names(db)
    assert "idx_recommendations_tenant_status" in _names(db)
    assert "usage_events" in _names(db)
    assert "tenant_role_overrides" in _names(db)
    assert "hitl_run_leases" in _names(db)
    assert "task_audit_events" in _names(db)
    assert "tenant_context_policies" in _names(db)
    assert "tenant_mcp_servers" in _names(db)
    assert "session_tool_grants" in _names(db)
    assert "tenant_webhooks" in _names(db)
    assert "webhook_deliveries" in _names(db)
    assert "tenant_api_keys" in _names(db)
    lease_cols = {row["name"] for row in db.fetchall("PRAGMA table_info(hitl_run_leases)")}
    assert lease_cols == {"task_id", "owner_id", "fence_token", "acquired_at", "expires_at"}
    assert "sqlite_vec" not in sys.modules
    assert "kb_vec_index" not in _names(db)


def test_partial_legacy_database_runs_baseline_instead_of_stamp(monkeypatch):
    import proagent_os.migrations as migrations

    calls = {"baseline": 0}
    real = migrations.apply_baseline_sql

    def wrapped(conn):
        calls["baseline"] += 1
        real(conn)

    monkeypatch.setattr(migrations, "apply_baseline_sql", wrapped)

    path = get_db().path.parent / "legacy.db"
    conn = sqlite3.connect(path)
    conn.execute(
        """
        CREATE TABLE tenants (
            id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            api_key TEXT NOT NULL UNIQUE,
            goals TEXT DEFAULT '',
            constraints TEXT DEFAULT '',
            tone TEXT DEFAULT 'professional',
            created_at TEXT NOT NULL
        )
        """
    )
    conn.execute(
        """
        INSERT INTO tenants (id, name, api_key, goals, constraints, tone, created_at)
        VALUES (?, ?, ?, '', '', 'professional', ?)
        """,
        ("ten_legacy", "Legacy Co", "pk_legacy_secret_value", utcnow()),
    )
    conn.commit()
    conn.close()

    db = reset_db(path)
    assert calls["baseline"] == 1
    assert [(c.version, c.action) for c in db.migration_changes] == [
        (1, "applied"),
        (2, "applied"),
        (3, "applied"),
        (4, "applied"),
        (5, "applied"),
        (6, "applied"),
        (7, "applied"),
        (8, "applied"),
        (9, "applied"),
        (10, "applied"),
        (11, "applied"),
        (12, "applied"),
        (13, "applied"),
        (14, "applied"),
        (15, "applied"),
        (16, "applied"),
        (17, "applied"),
        (18, "applied"),
        (19, "applied"),
        (20, "applied"),
        (21, "applied"),
        (22, "applied"),
        (23, "applied"),
        (24, "applied"),
        (25, "applied"),
        (26, "applied"),
        (27, "applied"),
        (28, "applied"),
        (29, "applied"),
        (30, "applied"),
        (31, "applied"),
        (32, "applied"),
        (33, "applied"),
    ]
    row = db.fetchone("SELECT key_status, api_key FROM tenants WHERE id=?", ("ten_legacy",))
    assert row["key_status"] == "active"
    assert row["api_key"] == "pk_legacy_secret_value"
    assert "kb_chunk_embeddings" in _names(db)
    assert "idx_tasks_tenant_created" in _names(db)


def test_repeat_startup_applies_nothing():
    before = _migration_rows(get_db())
    assert [row["version"] for row in before] == [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33]
    db = reset_db(get_db().path)
    assert db.migration_changes == []
    assert _migration_rows(db) == before


def test_future_schema_version_is_refused():
    path = get_db().path.parent / "future.db"
    conn = sqlite3.connect(path)
    conn.executescript(SCHEMA)
    conn.execute(
        """
        CREATE TABLE schema_migrations (
            version INTEGER PRIMARY KEY,
            name TEXT NOT NULL,
            applied_at TEXT NOT NULL
        )
        """
    )
    now = utcnow()
    conn.execute(
        "INSERT INTO schema_migrations (version, name, applied_at) VALUES (1, '0001_baseline', ?)",
        (now,),
    )
    conn.execute(
        "INSERT INTO schema_migrations (version, name, applied_at) VALUES (2, '0002_tenant_list_indexes', ?)",
        (now,),
    )
    conn.execute(
        "INSERT INTO schema_migrations (version, name, applied_at) VALUES (99, 'from-the-future', ?)",
        (now,),
    )
    conn.commit()
    conn.close()

    with pytest.raises(SchemaMigrationError, match="newer than this build"):
        reset_db(path)


def test_gapped_schema_migrations_are_refused():
    path = get_db().path.parent / "gapped.db"
    conn = sqlite3.connect(path)
    conn.executescript(SCHEMA)
    conn.execute(
        """
        CREATE TABLE schema_migrations (
            version INTEGER PRIMARY KEY,
            name TEXT NOT NULL,
            applied_at TEXT NOT NULL
        )
        """
    )
    now = utcnow()
    conn.execute(
        "INSERT INTO schema_migrations (version, name, applied_at) VALUES (2, '0002_tenant_list_indexes', ?)",
        (now,),
    )
    conn.commit()
    conn.close()

    with pytest.raises(SchemaMigrationError, match="not contiguous"):
        reset_db(path)


def test_version_2_database_applies_later_migrations():
    """A database that already recorded #22's migrations gains versions 3+."""
    path = get_db().path.parent / "v2.db"
    conn = sqlite3.connect(path)
    conn.executescript(SCHEMA)
    conn.executescript(_TENANT_LIST_INDEXES_SQL)
    conn.execute(
        """
        CREATE TABLE schema_migrations (
            version INTEGER PRIMARY KEY,
            name TEXT NOT NULL,
            applied_at TEXT NOT NULL
        )
        """
    )
    now = utcnow()
    conn.execute(
        "INSERT INTO schema_migrations (version, name, applied_at) VALUES (1, '0001_baseline', ?)",
        (now,),
    )
    conn.execute(
        "INSERT INTO schema_migrations (version, name, applied_at) VALUES (2, '0002_tenant_list_indexes', ?)",
        (now,),
    )
    conn.commit()
    assert (
        conn.execute("SELECT 1 FROM sqlite_master WHERE name='usage_events'").fetchone()
        is None
    )
    conn.close()

    db = reset_db(path)
    assert [(c.version, c.name, c.action) for c in db.migration_changes] == [
        (3, "0003_usage_events", "applied"),
        (4, "0004_tenant_role_overrides", "applied"),
        (5, "0005_task_hitl_pause", "applied"),
        (6, "0006_hitl_checkpoint", "applied"),
        (7, "0007_hitl_execute_receipts", "applied"),
        (8, "0008_tenant_hitl_roles", "applied"),
        (9, "0009_tenant_approval_policies", "applied"),
        (10, "0010_hitl_run_leases", "applied"),
        (11, "0011_task_audit_log", "applied"),
        (12, "0012_tenant_context_policies", "applied"),
        (13, "0013_tenant_mcp_servers", "applied"),
        (14, "0014_session_tool_grants", "applied"),
        (15, "0015_task_structured_output", "applied"),
        (16, "0016_tenant_webhooks", "applied"),
        (17, "0017_task_idempotency", "applied"),
        (18, "0018_task_cancellation", "applied"),
        (19, "0019_tenant_quotas", "applied"),
        (20, "0020_agent_memories", "applied"),
        (21, "0021_usage_ledger_cache_tokens", "applied"),
        (22, "0022_kb_fts5", "applied"),
        (23, "0023_tenant_api_keys", "applied"),
        (24, "0024_task_schedules", "applied"),
        (25, "0025_subagent_delegation", "applied"),
        (26, "0026_prompt_registry", "applied"),
        (27, "0027_dlp_policies", "applied"),
        (28, "0028_task_feedback", "applied"),
        (29, "0029_eval_suites", "applied"),
        (30, "0030_response_cache", "applied"),
        (31, "0031_custom_http_tools", "applied"),
        (32, "0032_event_triggers", "applied"),
        (33, "0033_background_jobs", "applied"),
    ]
    assert "usage_events" in _names(db)
    assert "tenant_approval_policies" in _names(db)
    assert "hitl_run_leases" in _names(db)
    assert "task_audit_events" in _names(db)
    assert "tenant_context_policies" in _names(db)
    assert "tenant_mcp_servers" in _names(db)
    assert "session_tool_grants" in _names(db)
    assert "tenant_webhooks" in _names(db)
    assert "webhook_deliveries" in _names(db)
    assert "task_idempotency_keys" in _names(db)
    assert "idx_task_idempotency_keys_expires_at" in _names(db)
    assert "task_cancellations" in _names(db)
    assert "idx_task_cancellations_task" in _names(db)
    assert "tenant_quotas" in _names(db)
    assert "tenant_usage_ledger" in _names(db)
    assert "idx_tenant_usage_ledger_tenant_created" in _names(db)
    assert "idx_tenant_usage_ledger_task" in _names(db)
    assert "agent_memories" in _names(db)
    assert "idx_agent_memories_tenant_scope" in _names(db)
    assert "idx_agent_memories_expires" in _names(db)
    assert "tenant_api_keys" in _names(db)
    assert "idx_tenant_api_keys_hash" in _names(db)
    assert "idx_usage_events_tenant_kind" in _names(db)
    assert "tenant_role_overrides" in _names(db)
    assert "idx_tasks_tenant_status" in _names(db)
    text = Path(sys.modules["proagent_os.migrations"].__file__).read_text()
    assert "import opentelemetry" not in text


def test_migrate_cli_prints_recorded_versions(capsys: pytest.CaptureFixture[str]):
    main()
    out = capsys.readouterr().out
    assert "already current" in out
    assert "0001_baseline" in out
    assert "0002_tenant_list_indexes" in out
    assert "0003_usage_events" in out
    assert "0004_tenant_role_overrides" in out
    assert "0005_task_hitl_pause" in out
    assert "0006_hitl_checkpoint" in out
    assert "0007_hitl_execute_receipts" in out
    assert "0008_tenant_hitl_roles" in out
    assert "0009_tenant_approval_policies" in out
    assert "0010_hitl_run_leases" in out
    assert "0011_task_audit_log" in out
    assert "0012_tenant_context_policies" in out
    assert "0013_tenant_mcp_servers" in out
    assert "0014_session_tool_grants" in out
    assert "0015_task_structured_output" in out
    assert "0016_tenant_webhooks" in out
    assert "0017_task_idempotency" in out
    assert "0018_task_cancellation" in out
    assert "0019_tenant_quotas" in out
    assert "0020_agent_memories" in out
    assert "0021_usage_ledger_cache_tokens" in out
    assert "0022_kb_fts5" in out
    assert "0023_tenant_api_keys" in out
    assert "0024_task_schedules" in out
    assert "0025_subagent_delegation" in out
    assert "0026_prompt_registry" in out
    assert "0027_dlp_policies" in out
    assert "0028_task_feedback" in out
    assert "0029_eval_suites" in out
    assert "0030_response_cache" in out
    assert "0031_custom_http_tools" in out
    assert "0032_event_triggers" in out
    assert "0033_background_jobs" in out
    assert str(get_db().path) in out
