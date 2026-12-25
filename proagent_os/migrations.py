"""Versioned SQLite schema migrations.

Startup applies these steps when :class:`proagent_os.db.Database` opens the
file. The same entry point is available before boot::

    python -m proagent_os.migrations

``schema_migrations`` records each version. A version already recorded is
skipped. Version 1 is the historical ``CREATE TABLE IF NOT EXISTS`` schema.
A database that already has that schema, and has no migration rows yet, is
stamped at version 1 without re-running the baseline script. Later versions
still run.

sqlite-vec virtual tables are created by the vector store on demand. This
module does not import that package and does not create those tables.

Add a change by appending the next integer version. Do not edit a version
that has already been released: databases that recorded it will not run the
script again.
"""

from __future__ import annotations

import logging
import sqlite3
import sys
from dataclasses import dataclass
from typing import Callable, List, Sequence

from proagent_os.db import SCHEMA, utcnow

logger = logging.getLogger(__name__)

# Tables and indexes created by SCHEMA. Used only to recognize a database
# that already went through the pre-migration startup path.
_BASELINE_TABLES: Sequence[str] = (
    "tenants",
    "tenant_api_key_audit",
    "conversations",
    "messages",
    "tasks",
    "kb_documents",
    "kb_chunks",
    "kb_chunk_embeddings",
    "monitors",
    "recommendations",
    "recommendation_audit",
    "outcomes",
    "skill_weights",
    "tenant_memory",
)

_BASELINE_INDEXES: Sequence[str] = (
    "idx_tenant_api_key_audit",
    "idx_kb_chunk_embeddings_tenant",
    "idx_recommendation_audit_rec",
)

# Forward step after the stamp point. These indexes are not in SCHEMA, so a
# database created before migrations still receives them after version 1 is stamped.
_TENANT_LIST_INDEXES_SQL = """
CREATE INDEX IF NOT EXISTS idx_tasks_tenant_created
    ON tasks(tenant_id, created_at);

CREATE INDEX IF NOT EXISTS idx_kb_chunks_tenant
    ON kb_chunks(tenant_id);

CREATE INDEX IF NOT EXISTS idx_recommendations_tenant_status
    ON recommendations(tenant_id, status, created_at);
"""


class SchemaMigrationError(RuntimeError):
    """This build cannot apply the database's schema_migrations history."""


@dataclass(frozen=True)
class Migration:
    version: int
    name: str
    apply: Callable[[sqlite3.Connection], None]


@dataclass(frozen=True)
class MigrationChange:
    version: int
    name: str
    action: str  # "applied" or "stamped"


def apply_baseline_sql(conn: sqlite3.Connection) -> None:
    """Create the baseline tables. Idempotent, for empty or partial files."""
    _exec_script(conn, SCHEMA)


def ensure_tenant_key_status(conn: sqlite3.Connection) -> None:
    """Add ``tenants.key_status`` when the table predates that column.

    ``CREATE TABLE IF NOT EXISTS`` does not alter a table that already exists.
    """
    cols = {row[1] for row in conn.execute("PRAGMA table_info(tenants)")}
    if "key_status" not in cols:
        conn.execute(
            "ALTER TABLE tenants ADD COLUMN key_status TEXT NOT NULL DEFAULT 'active'"
        )


def _migration_0001_baseline(conn: sqlite3.Connection) -> None:
    apply_baseline_sql(conn)
    ensure_tenant_key_status(conn)


def _migration_0002_tenant_list_indexes(conn: sqlite3.Connection) -> None:
    _exec_script(conn, _TENANT_LIST_INDEXES_SQL)


# Usage metering stub. Not a payment ledger. OpenTelemetry is not imported here.
_USAGE_EVENTS_SQL = """
CREATE TABLE IF NOT EXISTS usage_events (
    id TEXT PRIMARY KEY,
    tenant_id TEXT NOT NULL,
    kind TEXT NOT NULL,
    quantity INTEGER NOT NULL,
    created_at TEXT NOT NULL,
    FOREIGN KEY (tenant_id) REFERENCES tenants(id)
);

CREATE INDEX IF NOT EXISTS idx_usage_events_tenant_kind
    ON usage_events(tenant_id, kind, created_at);
"""


def _migration_0003_usage_events(conn: sqlite3.Connection) -> None:
    _exec_script(conn, _USAGE_EVENTS_SQL)


# API-key role overrides. Not an IdP directory. ``admin`` is not a stored value;
# the application rejects it as well as the CHECK below.
_TENANT_ROLE_OVERRIDES_SQL = """
CREATE TABLE IF NOT EXISTS tenant_role_overrides (
    tenant_id TEXT PRIMARY KEY,
    role TEXT NOT NULL CHECK (role IN ('tenant_operator', 'tenant_readonly')),
    updated_at TEXT NOT NULL,
    FOREIGN KEY (tenant_id) REFERENCES tenants(id)
);
"""


def _migration_0004_tenant_role_overrides(conn: sqlite3.Connection) -> None:
    _exec_script(conn, _TENANT_ROLE_OVERRIDES_SQL)


# Task-run HITL pause fields. pending_action_json is opaque JSON, never a shell/URL.


def _migration_0005_task_hitl_pause(conn: sqlite3.Connection) -> None:
    cols = {row[1] for row in conn.execute("PRAGMA table_info(tasks)")}
    # Additive ALTERs; skip columns already present (idempotent for partial retries).
    if "pause_reason" not in cols:
        conn.execute("ALTER TABLE tasks ADD COLUMN pause_reason TEXT NOT NULL DEFAULT ''")
    if "pending_action_json" not in cols:
        conn.execute(
            "ALTER TABLE tasks ADD COLUMN pending_action_json TEXT NOT NULL DEFAULT '{}'"
        )
    if "hitl_decision" not in cols:
        conn.execute("ALTER TABLE tasks ADD COLUMN hitl_decision TEXT NOT NULL DEFAULT ''")
    if "hitl_decided_at" not in cols:
        conn.execute("ALTER TABLE tasks ADD COLUMN hitl_decided_at TEXT NOT NULL DEFAULT ''")
    conn.execute(
        """
        CREATE INDEX IF NOT EXISTS idx_tasks_tenant_status
            ON tasks(tenant_id, status, updated_at)
        """
    )


def _migration_0006_hitl_checkpoint(conn: sqlite3.Connection) -> None:
    """Durable HITL resume checkpoint (plan + completed steps + pause locus).

    Opaque JSON for the orchestrator; never treated as URL/shell. Distinct from
    ``pending_action_json`` (human-facing proposed action).
    """
    cols = {row[1] for row in conn.execute("PRAGMA table_info(tasks)")}
    if "hitl_checkpoint_json" not in cols:
        conn.execute(
            "ALTER TABLE tasks ADD COLUMN hitl_checkpoint_json TEXT NOT NULL DEFAULT '{}'"
        )


# Crash-safe exactly-once guard for HITL execute-on-approve.
# A row is inserted as ``started`` before ToolRegistry.invoke and updated to
# ``succeeded`` or ``failed`` with an observation snippet before the task is
# treated as done. ``fingerprint`` is sha256(task_id, tool, args hash).
# Arguments themselves are not a column. The observation is opaque JSON, never
# a URL or shell command.
_HITL_EXECUTE_RECEIPTS_SQL = """
CREATE TABLE IF NOT EXISTS hitl_execute_receipts (
    id TEXT PRIMARY KEY,
    tenant_id TEXT NOT NULL,
    task_id TEXT NOT NULL,
    tool_call_id TEXT NOT NULL DEFAULT '',
    tool_name TEXT NOT NULL,
    args_hash TEXT NOT NULL,
    fingerprint TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('started', 'succeeded', 'failed')),
    observation_json TEXT NOT NULL DEFAULT '{}',
    error TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    FOREIGN KEY (tenant_id) REFERENCES tenants(id),
    FOREIGN KEY (task_id) REFERENCES tasks(id)
);

CREATE UNIQUE INDEX IF NOT EXISTS idx_hitl_execute_receipts_fingerprint
    ON hitl_execute_receipts(fingerprint);

CREATE INDEX IF NOT EXISTS idx_hitl_execute_receipts_task
    ON hitl_execute_receipts(tenant_id, task_id, created_at);
"""


def _migration_0007_hitl_execute_receipts(conn: sqlite3.Connection) -> None:
    _exec_script(conn, _HITL_EXECUTE_RECEIPTS_SQL)


# Expand the tenant-key role CHECK so runner and approver can be stored.
# SQLite cannot ALTER a CHECK in place. Existing operator/readonly rows copy over.
_TENANT_ROLE_OVERRIDES_V2_SQL = """
CREATE TABLE IF NOT EXISTS tenant_role_overrides_v2 (
    tenant_id TEXT PRIMARY KEY,
    role TEXT NOT NULL CHECK (
        role IN (
            'tenant_operator',
            'tenant_runner',
            'tenant_approver',
            'tenant_readonly'
        )
    ),
    updated_at TEXT NOT NULL,
    FOREIGN KEY (tenant_id) REFERENCES tenants(id)
);
"""


def _migration_0008_tenant_hitl_roles(conn: sqlite3.Connection) -> None:
    tables = {
        row[0]
        for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")
    }
    if "tenant_role_overrides" not in tables:
        _exec_script(conn, _TENANT_ROLE_OVERRIDES_SQL)
    _exec_script(conn, _TENANT_ROLE_OVERRIDES_V2_SQL)
    conn.execute(
        """
        INSERT OR IGNORE INTO tenant_role_overrides_v2 (tenant_id, role, updated_at)
        SELECT tenant_id, role, updated_at FROM tenant_role_overrides
        """
    )
    conn.execute("DROP TABLE tenant_role_overrides")
    conn.execute("ALTER TABLE tenant_role_overrides_v2 RENAME TO tenant_role_overrides")


# Per-tenant HITL tool approval overrides. Empty table means every tenant
# uses the process-wide PROAGENT_TOOL_APPROVAL_REQUIRED policy.
# ``merge`` unions tenant patterns with that global list (safe default).
# ``replace`` uses tenant patterns only, including [] to drop the global list.
_TENANT_APPROVAL_POLICIES_SQL = """
CREATE TABLE IF NOT EXISTS tenant_approval_policies (
    tenant_id TEXT PRIMARY KEY,
    mode TEXT NOT NULL CHECK (mode IN ('merge', 'replace')) DEFAULT 'merge',
    patterns_json TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    updated_by TEXT NOT NULL DEFAULT '',
    FOREIGN KEY (tenant_id) REFERENCES tenants(id)
);
"""


def _migration_0009_tenant_approval_policies(conn: sqlite3.Connection) -> None:
    _exec_script(conn, _TENANT_APPROVAL_POLICIES_SQL)


# Cross-process HITL run lease. One row per task while a worker is continuing
# or deciding a pause. ``fence_token`` increments on every successful acquire
# or takeover so a stalled worker cannot renew, release, or finalize after
# another worker has taken the lease. ``expires_at`` is ISO-8601 UTC.
_HITL_RUN_LEASES_SQL = """
CREATE TABLE IF NOT EXISTS hitl_run_leases (
    task_id TEXT PRIMARY KEY,
    owner_id TEXT NOT NULL,
    fence_token INTEGER NOT NULL DEFAULT 1,
    acquired_at TEXT NOT NULL,
    expires_at TEXT NOT NULL,
    FOREIGN KEY (task_id) REFERENCES tasks(id)
);
"""


def _migration_0010_hitl_run_leases(conn: sqlite3.Connection) -> None:
    _exec_script(conn, _HITL_RUN_LEASES_SQL)


# Durable HITL and tenant-policy audit log. ``task_id`` is empty for
# tenant-level events such as approval-policy writes. ``details_json`` is
# redacted opaque JSON; raw tool arguments, API keys, and OIDC tokens are
# never stored. No foreign key on ``task_id`` because tenant-level rows use
# the empty string.
_TASK_AUDIT_EVENTS_SQL = """
CREATE TABLE IF NOT EXISTS task_audit_events (
    id TEXT PRIMARY KEY,
    tenant_id TEXT NOT NULL,
    task_id TEXT NOT NULL DEFAULT '',
    event_type TEXT NOT NULL,
    actor TEXT NOT NULL DEFAULT '',
    role TEXT NOT NULL DEFAULT '',
    auth_method TEXT NOT NULL DEFAULT '',
    details_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_task_audit_events_tenant_created
    ON task_audit_events(tenant_id, created_at DESC);

CREATE INDEX IF NOT EXISTS idx_task_audit_events_task_created
    ON task_audit_events(task_id, created_at ASC);
"""


def _migration_0011_task_audit_log(conn: sqlite3.Connection) -> None:
    _exec_script(conn, _TASK_AUDIT_EVENTS_SQL)


# Per-tenant specialist-loop context compaction overrides. Empty table means
# every tenant uses the process-wide PROAGENT_CONTEXT_COMPACT_* defaults.
# NULL on a column means inherit that global value. ``enabled`` 0 disables
# compaction for the tenant even when the process-wide budget is on.
_TENANT_CONTEXT_POLICIES_SQL = """
CREATE TABLE IF NOT EXISTS tenant_context_policies (
    tenant_id TEXT PRIMARY KEY,
    enabled INTEGER CHECK (enabled IS NULL OR enabled IN (0, 1)),
    max_tokens INTEGER CHECK (
        max_tokens IS NULL OR (max_tokens >= 256 AND max_tokens <= 2000000)
    ),
    keep_recent_groups INTEGER CHECK (
        keep_recent_groups IS NULL
        OR (keep_recent_groups >= 1 AND keep_recent_groups <= 50)
    ),
    observation_max_chars INTEGER CHECK (
        observation_max_chars IS NULL
        OR (observation_max_chars >= 64 AND observation_max_chars <= 200000)
    ),
    tokenizer TEXT NOT NULL DEFAULT 'auto' CHECK (
        tokenizer IN ('auto', 'heuristic', 'tiktoken')
    ),
    updated_at TEXT NOT NULL,
    updated_by TEXT NOT NULL DEFAULT '',
    FOREIGN KEY (tenant_id) REFERENCES tenants(id)
);
"""


def _migration_0012_tenant_context_policies(conn: sqlite3.Connection) -> None:
    _exec_script(conn, _TENANT_CONTEXT_POLICIES_SQL)


# Per-tenant Streamable HTTP MCP servers. Empty table means a tenant has no
# extra MCP tools. ``stdio`` is not a column: tenant rows are HTTP-only so a
# tenant cannot spawn a host subprocess. ``auth_env_var`` stores an environment
# variable name, never a bearer token. ``headers_json`` is extra non-secret
# headers; secret-like values are redacted on read and in audit logs.
_TENANT_MCP_SERVERS_SQL = """
CREATE TABLE IF NOT EXISTS tenant_mcp_servers (
    tenant_id TEXT NOT NULL,
    name TEXT NOT NULL,
    url TEXT NOT NULL,
    enabled INTEGER NOT NULL DEFAULT 1 CHECK (enabled IN (0, 1)),
    tool_prefix TEXT NOT NULL DEFAULT '',
    require_approval INTEGER NOT NULL DEFAULT 0 CHECK (require_approval IN (0, 1)),
    approval_tools_json TEXT NOT NULL DEFAULT '[]',
    timeout_s REAL NOT NULL DEFAULT 15.0 CHECK (timeout_s >= 1.0 AND timeout_s <= 120.0),
    auth_env_var TEXT NOT NULL DEFAULT '',
    headers_json TEXT NOT NULL DEFAULT '{}',
    updated_at TEXT NOT NULL,
    updated_by TEXT NOT NULL DEFAULT '',
    PRIMARY KEY (tenant_id, name),
    FOREIGN KEY (tenant_id) REFERENCES tenants(id)
);

CREATE INDEX IF NOT EXISTS idx_tenant_mcp_servers_tenant
    ON tenant_mcp_servers(tenant_id, name);
"""


def _migration_0013_tenant_mcp_servers(conn: sqlite3.Connection) -> None:
    _exec_script(conn, _TENANT_MCP_SERVERS_SQL)


# Session-wide HITL tool grants. One active row per (tenant, session, tool).
# ``expires_at`` / ``revoked_at`` are ISO-8601 UTC. A grant never matches
# another tenant, another session, or a task with an empty ``session_id``.
_SESSION_TOOL_GRANTS_SQL = """
CREATE TABLE IF NOT EXISTS session_tool_grants (
    id TEXT PRIMARY KEY,
    tenant_id TEXT NOT NULL,
    session_id TEXT NOT NULL,
    tool_name TEXT NOT NULL,
    granted_by TEXT NOT NULL DEFAULT '',
    source_task_id TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    expires_at TEXT NOT NULL,
    revoked_at TEXT,
    UNIQUE (tenant_id, session_id, tool_name),
    FOREIGN KEY (tenant_id) REFERENCES tenants(id)
);

CREATE INDEX IF NOT EXISTS idx_session_tool_grants_tenant_session
    ON session_tool_grants(tenant_id, session_id);
"""


def _migration_0014_session_tool_grants(conn: sqlite3.Connection) -> None:
    cols = {row[1] for row in conn.execute("PRAGMA table_info(tasks)")}
    if "session_id" not in cols:
        conn.execute(
            "ALTER TABLE tasks ADD COLUMN session_id TEXT NOT NULL DEFAULT ''"
        )
    conn.execute(
        """
        CREATE INDEX IF NOT EXISTS idx_tasks_tenant_session
            ON tasks(tenant_id, session_id)
        """
    )
    _exec_script(conn, _SESSION_TOOL_GRANTS_SQL)


# Per-tenant signed outbound lifecycle webhooks. Empty table means a tenant
# has no outbound webhook I/O. ``secret`` is the HMAC signing key: it is
# returned once on create and never listed. Delivery rows record the
# attempt outcome without storing the secret or the raw request body.
_TENANT_WEBHOOKS_SQL = """
CREATE TABLE IF NOT EXISTS tenant_webhooks (
    id TEXT PRIMARY KEY,
    tenant_id TEXT NOT NULL,
    url TEXT NOT NULL,
    events_json TEXT NOT NULL,
    secret TEXT NOT NULL,
    enabled INTEGER NOT NULL DEFAULT 1 CHECK (enabled IN (0, 1)),
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    FOREIGN KEY (tenant_id) REFERENCES tenants(id)
);

CREATE INDEX IF NOT EXISTS idx_tenant_webhooks_tenant
    ON tenant_webhooks(tenant_id, enabled);

CREATE TABLE IF NOT EXISTS webhook_deliveries (
    id TEXT PRIMARY KEY,
    webhook_id TEXT NOT NULL,
    tenant_id TEXT NOT NULL,
    task_id TEXT NOT NULL DEFAULT '',
    event_type TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('delivered', 'failed', 'skipped_ssrf')),
    attempts INTEGER NOT NULL DEFAULT 0,
    http_status INTEGER,
    error TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    delivered_at TEXT NOT NULL DEFAULT '',
    FOREIGN KEY (webhook_id) REFERENCES tenant_webhooks(id),
    FOREIGN KEY (tenant_id) REFERENCES tenants(id)
);

CREATE INDEX IF NOT EXISTS idx_webhook_deliveries_webhook
    ON webhook_deliveries(webhook_id, created_at);

CREATE INDEX IF NOT EXISTS idx_webhook_deliveries_tenant
    ON webhook_deliveries(tenant_id, created_at);
"""


def _migration_0015_task_structured_output(conn: sqlite3.Connection) -> None:
    """Persist opt-in JSON Schema output on the task row.

    Empty defaults keep historical tasks unchanged. ``structured_output_valid``
    stays NULL until a run that requested ``output_schema`` finishes.
    """
    cols = {row[1] for row in conn.execute("PRAGMA table_info(tasks)")}
    if "output_schema_json" not in cols:
        conn.execute(
            "ALTER TABLE tasks ADD COLUMN output_schema_json TEXT NOT NULL DEFAULT ''"
        )
    if "output_schema_name" not in cols:
        conn.execute(
            "ALTER TABLE tasks ADD COLUMN output_schema_name TEXT NOT NULL DEFAULT ''"
        )
    if "structured_output_json" not in cols:
        conn.execute(
            "ALTER TABLE tasks ADD COLUMN structured_output_json TEXT NOT NULL DEFAULT ''"
        )
    if "structured_output_valid" not in cols:
        conn.execute("ALTER TABLE tasks ADD COLUMN structured_output_valid INTEGER")
    if "structured_output_error" not in cols:
        conn.execute(
            "ALTER TABLE tasks ADD COLUMN structured_output_error TEXT NOT NULL DEFAULT ''"
        )


def _migration_0016_tenant_webhooks(conn: sqlite3.Connection) -> None:
    _exec_script(conn, _TENANT_WEBHOOKS_SQL)


# Stripe-style request deduplication for POST /api/v1/tasks. A row is claimed
# as ``in_progress`` before the orchestrator runs and updated to ``completed``
# with the public JSON response. ``request_hash`` is the SHA-256 of the
# canonical normalized create payload. ``expires_at`` is ISO-8601 UTC.
# Expired rows are deleted opportunistically on the next claim for that key.
_TASK_IDEMPOTENCY_SQL = """
CREATE TABLE IF NOT EXISTS task_idempotency_keys (
    tenant_id TEXT NOT NULL,
    idempotency_key TEXT NOT NULL,
    request_hash TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('in_progress', 'completed')),
    task_id TEXT NOT NULL DEFAULT '',
    http_status INTEGER NOT NULL DEFAULT 200,
    response_json TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    expires_at TEXT NOT NULL,
    PRIMARY KEY (tenant_id, idempotency_key)
);

CREATE INDEX IF NOT EXISTS idx_task_idempotency_keys_expires_at
    ON task_idempotency_keys(expires_at);
"""


def _migration_0017_task_idempotency(conn: sqlite3.Connection) -> None:
    _exec_script(conn, _TASK_IDEMPOTENCY_SQL)


# Durable cooperative task cancellation. One row per (tenant, task) once a
# cancel is requested. ``canceled_at`` stays empty until the run (or an
# ``awaiting_human`` cancel) persists ``tasks.status='canceled'``. Lookups
# are by primary key so a boundary check is a single indexed read.
_TASK_CANCELLATIONS_SQL = """
CREATE TABLE IF NOT EXISTS task_cancellations (
    tenant_id TEXT NOT NULL,
    task_id TEXT NOT NULL,
    requested_at TEXT NOT NULL,
    canceled_at TEXT NOT NULL DEFAULT '',
    reason TEXT NOT NULL DEFAULT '',
    requested_by TEXT NOT NULL DEFAULT '',
    PRIMARY KEY (tenant_id, task_id),
    FOREIGN KEY (tenant_id) REFERENCES tenants(id),
    FOREIGN KEY (task_id) REFERENCES tasks(id)
);

CREATE INDEX IF NOT EXISTS idx_task_cancellations_task
    ON task_cancellations(task_id);
"""


def _migration_0018_task_cancellation(conn: sqlite3.Connection) -> None:
    _exec_script(conn, _TASK_CANCELLATIONS_SQL)


# Opt-in per-tenant daily/monthly spend quotas and a usage ledger.
# Empty ``tenant_quotas`` (or a row whose limit columns are all NULL) means
# the tenant is unlimited. ``tenant_usage_ledger`` stores one row per
# finished execution so HITL resume can append a delta without rewriting
# prior tokens. Timestamps are ISO-8601 UTC matching ``utcnow()``.
_TENANT_QUOTAS_SQL = """
CREATE TABLE IF NOT EXISTS tenant_quotas (
    tenant_id TEXT PRIMARY KEY,
    daily_max_tokens INTEGER,
    monthly_max_tokens INTEGER,
    daily_max_cost_usd REAL,
    monthly_max_cost_usd REAL,
    daily_max_tasks INTEGER,
    monthly_max_tasks INTEGER,
    updated_at TEXT NOT NULL,
    FOREIGN KEY (tenant_id) REFERENCES tenants(id)
);

CREATE TABLE IF NOT EXISTS tenant_usage_ledger (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    tenant_id TEXT NOT NULL,
    task_id TEXT NOT NULL,
    prompt_tokens INTEGER NOT NULL DEFAULT 0,
    completion_tokens INTEGER NOT NULL DEFAULT 0,
    total_tokens INTEGER NOT NULL DEFAULT 0,
    cost_usd REAL NOT NULL DEFAULT 0.0,
    status TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    FOREIGN KEY (tenant_id) REFERENCES tenants(id)
);

CREATE INDEX IF NOT EXISTS idx_tenant_usage_ledger_tenant_created
    ON tenant_usage_ledger(tenant_id, created_at);

CREATE INDEX IF NOT EXISTS idx_tenant_usage_ledger_task
    ON tenant_usage_ledger(tenant_id, task_id);
"""


def _migration_0019_tenant_quotas(conn: sqlite3.Connection) -> None:
    _exec_script(conn, _TENANT_QUOTAS_SQL)


# Persistent long-term agent memories (Mem0 / Letta shaped). Distinct from
# conversation ``tenant_memory`` notes. ``scope`` is ``tenant`` or ``session``.
# Session rows require ``session_id``; tenant rows keep it NULL. Optional
# ``memory_key`` upserts a named fact per (tenant, scope, session, key).
# ``expires_at`` is ISO-8601 UTC; expired rows are excluded from reads.
_AGENT_MEMORIES_SQL = """
CREATE TABLE IF NOT EXISTS agent_memories (
    id TEXT PRIMARY KEY,
    tenant_id TEXT NOT NULL,
    scope TEXT NOT NULL DEFAULT 'tenant' CHECK (scope IN ('tenant', 'session')),
    session_id TEXT,
    memory_key TEXT,
    content TEXT NOT NULL,
    tags_json TEXT NOT NULL DEFAULT '[]',
    importance REAL NOT NULL DEFAULT 0.5 CHECK (importance >= 0.0 AND importance <= 1.0),
    source TEXT NOT NULL DEFAULT 'api' CHECK (source IN ('api', 'tool', 'system')),
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    expires_at TEXT,
    FOREIGN KEY (tenant_id) REFERENCES tenants(id),
    CHECK (
        (scope = 'tenant' AND session_id IS NULL)
        OR (scope = 'session' AND session_id IS NOT NULL AND session_id != '')
    )
);

CREATE INDEX IF NOT EXISTS idx_agent_memories_tenant_scope
    ON agent_memories(tenant_id, scope, session_id);

CREATE INDEX IF NOT EXISTS idx_agent_memories_tenant_updated
    ON agent_memories(tenant_id, updated_at);

CREATE INDEX IF NOT EXISTS idx_agent_memories_expires
    ON agent_memories(expires_at);

CREATE UNIQUE INDEX IF NOT EXISTS idx_agent_memories_upsert_key
    ON agent_memories(tenant_id, scope, coalesce(session_id, ''), memory_key)
    WHERE memory_key IS NOT NULL AND memory_key != '';
"""


def _migration_0020_agent_memories(conn: sqlite3.Connection) -> None:
    _exec_script(conn, _AGENT_MEMORIES_SQL)


def _migration_0021_usage_ledger_cache_tokens(conn: sqlite3.Connection) -> None:
    """Add cached-token columns to the tenant usage ledger.

    Additive ALTERs; skip columns already present so a partial retry is safe.
    Existing rows default to 0, which keeps historical cost totals unchanged.
    """
    tables = {
        row[0]
        for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")
    }
    if "tenant_usage_ledger" not in tables:
        _exec_script(conn, _TENANT_QUOTAS_SQL)
    cols = {row[1] for row in conn.execute("PRAGMA table_info(tenant_usage_ledger)")}
    if "cached_input_tokens" not in cols:
        conn.execute(
            "ALTER TABLE tenant_usage_ledger ADD COLUMN cached_input_tokens INTEGER NOT NULL DEFAULT 0"
        )
    if "cache_write_tokens" not in cols:
        conn.execute(
            "ALTER TABLE tenant_usage_ledger ADD COLUMN cache_write_tokens INTEGER NOT NULL DEFAULT 0"
        )


def _migration_0022_kb_fts5(conn: sqlite3.Connection) -> None:
    """Tenant-aware FTS5 index over KB chunks, plus document metadata.

    Additive ALTERs skip columns that already exist. FTS5 table creation is
    skipped when this SQLite build has no FTS5; search then falls back to
    in-process BM25. Existing chunks are backfilled into the index.
    """
    cols = {row[1] for row in conn.execute("PRAGMA table_info(kb_documents)")}
    if "metadata_json" not in cols:
        conn.execute(
            "ALTER TABLE kb_documents ADD COLUMN metadata_json TEXT NOT NULL DEFAULT '{}'"
        )
    if "tags_json" not in cols:
        conn.execute(
            "ALTER TABLE kb_documents ADD COLUMN tags_json TEXT NOT NULL DEFAULT '[]'"
        )
    from proagent_os.professional.kb.fts import backfill_chunks, ensure_fts_schema

    if ensure_fts_schema(conn):
        backfill_chunks(conn)


# Named scoped tenant API keys. The raw secret is never stored: ``key_hash``
# is the SHA-256 hex digest, and ``key_prefix`` is a short display prefix.
# ``scopes_json`` is a JSON list of ``Permission`` values. Optional timestamps
# are ISO-8601 UTC. ``rotated_from_key_id`` links a replacement key to the
# key it replaced. Primary ``tenants.api_key`` rows are unchanged.
_TENANT_API_KEYS_SQL = """
CREATE TABLE IF NOT EXISTS tenant_api_keys (
    id TEXT PRIMARY KEY,
    tenant_id TEXT NOT NULL,
    name TEXT NOT NULL,
    key_prefix TEXT NOT NULL,
    key_hash TEXT NOT NULL,
    scopes_json TEXT NOT NULL,
    created_at TEXT NOT NULL,
    expires_at TEXT,
    revoked_at TEXT,
    last_used_at TEXT,
    rotated_from_key_id TEXT,
    FOREIGN KEY (tenant_id) REFERENCES tenants(id)
);

CREATE UNIQUE INDEX IF NOT EXISTS idx_tenant_api_keys_hash
    ON tenant_api_keys(key_hash);

CREATE INDEX IF NOT EXISTS idx_tenant_api_keys_tenant
    ON tenant_api_keys(tenant_id, created_at);
"""


def _migration_0023_tenant_api_keys(conn: sqlite3.Connection) -> None:
    _exec_script(conn, _TENANT_API_KEYS_SQL)


# Per-tenant recurring task schedules. Exactly one of ``cron_expr`` or
# ``interval_seconds`` is set. ``next_run_at`` / ``last_run_at`` are ISO-8601
# UTC. ``overlap_policy`` is ``skip`` (default) or ``allow``. When
# ``run_count >= max_runs`` the row is auto-disabled.
_TASK_SCHEDULES_SQL = """
CREATE TABLE IF NOT EXISTS task_schedules (
    id TEXT PRIMARY KEY,
    tenant_id TEXT NOT NULL,
    name TEXT NOT NULL,
    goal TEXT NOT NULL,
    context_json TEXT NOT NULL DEFAULT '{}',
    session_id TEXT,
    cron_expr TEXT,
    interval_seconds INTEGER,
    timezone TEXT NOT NULL DEFAULT 'UTC',
    enabled INTEGER NOT NULL DEFAULT 1 CHECK (enabled IN (0, 1)),
    overlap_policy TEXT NOT NULL DEFAULT 'skip' CHECK (overlap_policy IN ('skip', 'allow')),
    max_runs INTEGER,
    run_count INTEGER NOT NULL DEFAULT 0,
    next_run_at TEXT,
    last_run_at TEXT,
    last_task_id TEXT,
    last_status TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    FOREIGN KEY (tenant_id) REFERENCES tenants(id),
    CHECK (
        (cron_expr IS NOT NULL AND interval_seconds IS NULL)
        OR (cron_expr IS NULL AND interval_seconds IS NOT NULL AND interval_seconds >= 60)
    )
);

CREATE INDEX IF NOT EXISTS idx_task_schedules_tenant_enabled_next
    ON task_schedules(tenant_id, enabled, next_run_at);
"""


def _migration_0024_task_schedules(conn: sqlite3.Connection) -> None:
    _exec_script(conn, _TASK_SCHEDULES_SQL)


def _migration_0025_subagent_delegation(conn: sqlite3.Connection) -> None:
    """Add parent/root/depth columns for opt-in sub-agent delegation.

    Additive ALTERs skip columns that already exist so a partial retry is
    safe. Existing rows stay top-level: ``parent_task_id`` / ``root_task_id``
    NULL and ``delegation_depth`` 0.
    """
    cols = {row[1] for row in conn.execute("PRAGMA table_info(tasks)")}
    if "parent_task_id" not in cols:
        conn.execute("ALTER TABLE tasks ADD COLUMN parent_task_id TEXT")
    if "root_task_id" not in cols:
        conn.execute("ALTER TABLE tasks ADD COLUMN root_task_id TEXT")
    if "delegation_depth" not in cols:
        conn.execute(
            "ALTER TABLE tasks ADD COLUMN delegation_depth INTEGER NOT NULL DEFAULT 0"
        )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_tasks_parent_task "
        "ON tasks(tenant_id, parent_task_id)"
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_tasks_root_task "
        "ON tasks(tenant_id, root_task_id)"
    )


_PROMPT_REGISTRY_SQL = """
CREATE TABLE IF NOT EXISTS prompt_versions (
    id TEXT PRIMARY KEY,
    tenant_id TEXT NOT NULL,
    name TEXT NOT NULL,
    version INTEGER NOT NULL,
    template TEXT NOT NULL,
    variables_json TEXT NOT NULL DEFAULT '[]',
    metadata_json TEXT NOT NULL DEFAULT '{}',
    created_by TEXT,
    created_at TEXT NOT NULL,
    UNIQUE(tenant_id, name, version),
    FOREIGN KEY (tenant_id) REFERENCES tenants(id)
);

CREATE TABLE IF NOT EXISTS prompt_deployments (
    tenant_id TEXT NOT NULL,
    name TEXT NOT NULL,
    active_version INTEGER,
    canary_version INTEGER,
    canary_percent INTEGER NOT NULL DEFAULT 0,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (tenant_id, name),
    FOREIGN KEY (tenant_id) REFERENCES tenants(id),
    CHECK (canary_percent >= 0 AND canary_percent <= 100)
);

CREATE INDEX IF NOT EXISTS idx_prompt_versions_tenant_name
    ON prompt_versions(tenant_id, name, version);
"""


def _migration_0026_prompt_registry(conn: sqlite3.Connection) -> None:
    """Per-tenant immutable prompt versions and active/canary deployments."""
    _exec_script(conn, _PROMPT_REGISTRY_SQL)


# Opt-in per-tenant DLP / PII redaction policy. Empty table (or enabled=0)
# means the tenant keeps historical harness behavior with no scanning.
# ``detectors_json`` lists built-in detector ids; ``[]`` means the default set.
# ``custom_rules_json`` is a list of {name, pattern, replacement?} objects.
# ``scopes_json`` is a subset of llm_input / tool_output / audit_log / webhook.
_DLP_POLICIES_SQL = """
CREATE TABLE IF NOT EXISTS dlp_policies (
    tenant_id TEXT PRIMARY KEY,
    enabled INTEGER NOT NULL DEFAULT 0 CHECK (enabled IN (0, 1)),
    mode TEXT NOT NULL DEFAULT 'redact' CHECK (
        mode IN ('redact', 'pseudonymize', 'warn', 'block')
    ),
    detectors_json TEXT NOT NULL DEFAULT '[]',
    custom_rules_json TEXT NOT NULL DEFAULT '[]',
    scopes_json TEXT NOT NULL DEFAULT '["llm_input","tool_output","audit_log","webhook"]',
    updated_at TEXT NOT NULL,
    FOREIGN KEY (tenant_id) REFERENCES tenants(id)
);
"""


def _migration_0027_dlp_policies(conn: sqlite3.Connection) -> None:
    """Per-tenant opt-in PII redaction and sensitive-data scrubbing policy."""
    _exec_script(conn, _DLP_POLICIES_SQL)


# Per-tenant task feedback for quality analytics and eval/SFT export.
# ``prompt_versions_json`` snapshots resolved ``{name, version, channel}``
# from ``task_audit_events`` ``prompt.resolved`` rows so later prompt
# promotions or deletions cannot rewrite historical attribution.
_TASK_FEEDBACK_SQL = """
CREATE TABLE IF NOT EXISTS task_feedback (
    id TEXT PRIMARY KEY,
    tenant_id TEXT NOT NULL,
    task_id TEXT NOT NULL,
    rating INTEGER,
    thumbs INTEGER,
    label TEXT NOT NULL DEFAULT '',
    comment TEXT NOT NULL DEFAULT '',
    expected_output TEXT,
    source TEXT NOT NULL DEFAULT 'human',
    actor TEXT NOT NULL DEFAULT '',
    metadata_json TEXT NOT NULL DEFAULT '{}',
    prompt_versions_json TEXT NOT NULL DEFAULT '[]',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    FOREIGN KEY (tenant_id) REFERENCES tenants(id),
    CHECK (rating IS NULL OR (rating >= 1 AND rating <= 5)),
    CHECK (thumbs IS NULL OR thumbs IN (-1, 1)),
    CHECK (source IN ('human', 'auto', 'llm_judge'))
);

CREATE INDEX IF NOT EXISTS idx_task_feedback_tenant_task_created
    ON task_feedback(tenant_id, task_id, created_at);
CREATE INDEX IF NOT EXISTS idx_task_feedback_tenant_created
    ON task_feedback(tenant_id, created_at);
CREATE INDEX IF NOT EXISTS idx_task_feedback_tenant_label
    ON task_feedback(tenant_id, label);
"""


def _migration_0028_task_feedback(conn: sqlite3.Connection) -> None:
    """Per-tenant task feedback, prompt-version snapshots, and eval export."""
    _exec_script(conn, _TASK_FEEDBACK_SQL)


# Automated eval suites, cases, runs, and per-case grader results.
# Suites pin an optional prompt_key. Runs may override prompt_version
# without mutating live canary weights. Thresholds drive the regression gate.
_EVAL_SUITES_SQL = """
CREATE TABLE IF NOT EXISTS eval_suites (
    id TEXT PRIMARY KEY,
    tenant_id TEXT NOT NULL,
    name TEXT NOT NULL,
    description TEXT NOT NULL DEFAULT '',
    prompt_key TEXT NOT NULL DEFAULT '',
    graders_json TEXT NOT NULL DEFAULT '[]',
    thresholds_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    FOREIGN KEY (tenant_id) REFERENCES tenants(id)
);

CREATE INDEX IF NOT EXISTS idx_eval_suites_tenant_created
    ON eval_suites(tenant_id, created_at);

CREATE TABLE IF NOT EXISTS eval_cases (
    id TEXT PRIMARY KEY,
    suite_id TEXT NOT NULL,
    tenant_id TEXT NOT NULL,
    goal TEXT NOT NULL,
    expected_output TEXT,
    expected_tools_json TEXT NOT NULL DEFAULT '[]',
    assertions_json TEXT NOT NULL DEFAULT '[]',
    metadata_json TEXT NOT NULL DEFAULT '{}',
    source_task_id TEXT,
    created_at TEXT NOT NULL,
    FOREIGN KEY (suite_id) REFERENCES eval_suites(id) ON DELETE CASCADE,
    FOREIGN KEY (tenant_id) REFERENCES tenants(id)
);

CREATE INDEX IF NOT EXISTS idx_eval_cases_suite_created
    ON eval_cases(suite_id, created_at);
CREATE INDEX IF NOT EXISTS idx_eval_cases_tenant_source
    ON eval_cases(tenant_id, source_task_id);

CREATE TABLE IF NOT EXISTS eval_runs (
    id TEXT PRIMARY KEY,
    suite_id TEXT NOT NULL,
    tenant_id TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'running',
    prompt_key TEXT NOT NULL DEFAULT '',
    prompt_version INTEGER,
    baseline_run_id TEXT,
    total_cases INTEGER NOT NULL DEFAULT 0,
    passed_cases INTEGER NOT NULL DEFAULT 0,
    failed_cases INTEGER NOT NULL DEFAULT 0,
    pass_rate REAL NOT NULL DEFAULT 0,
    avg_score REAL NOT NULL DEFAULT 0,
    avg_latency_ms REAL NOT NULL DEFAULT 0,
    total_tokens INTEGER NOT NULL DEFAULT 0,
    total_cost_usd REAL NOT NULL DEFAULT 0,
    regression_gate_passed INTEGER,
    regression_summary_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL,
    completed_at TEXT,
    FOREIGN KEY (suite_id) REFERENCES eval_suites(id) ON DELETE CASCADE,
    FOREIGN KEY (tenant_id) REFERENCES tenants(id)
);

CREATE INDEX IF NOT EXISTS idx_eval_runs_suite_created
    ON eval_runs(suite_id, created_at);
CREATE INDEX IF NOT EXISTS idx_eval_runs_tenant_created
    ON eval_runs(tenant_id, created_at);

CREATE TABLE IF NOT EXISTS eval_case_results (
    id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL,
    case_id TEXT NOT NULL,
    tenant_id TEXT NOT NULL,
    task_id TEXT,
    passed INTEGER NOT NULL DEFAULT 0,
    score REAL NOT NULL DEFAULT 0,
    grader_results_json TEXT NOT NULL DEFAULT '[]',
    output_preview TEXT NOT NULL DEFAULT '',
    latency_ms INTEGER NOT NULL DEFAULT 0,
    tokens INTEGER NOT NULL DEFAULT 0,
    cost_usd REAL NOT NULL DEFAULT 0,
    error TEXT,
    created_at TEXT NOT NULL,
    FOREIGN KEY (run_id) REFERENCES eval_runs(id) ON DELETE CASCADE,
    FOREIGN KEY (case_id) REFERENCES eval_cases(id) ON DELETE CASCADE,
    FOREIGN KEY (tenant_id) REFERENCES tenants(id)
);

CREATE INDEX IF NOT EXISTS idx_eval_case_results_run
    ON eval_case_results(run_id, created_at);
"""


def _migration_0029_eval_suites(conn: sqlite3.Connection) -> None:
    """Automated eval suites, cases, runs, and prompt-regression gate results."""
    _exec_script(conn, _EVAL_SUITES_SQL)


# Per-tenant opt-in exact and semantic response / tool-result cache.
# ``enabled`` defaults to 0 so existing tenants keep historical harness I/O.
# Empty ``cacheable_tools_json`` means every read-only, non-HITL tool except
# the built-in denylist. Stats are per tenant and namespace (``llm`` / ``tool``).
_RESPONSE_CACHE_SQL = """
CREATE TABLE IF NOT EXISTS tenant_cache_policies (
    tenant_id TEXT PRIMARY KEY,
    enabled INTEGER NOT NULL DEFAULT 0,
    llm_cache_enabled INTEGER NOT NULL DEFAULT 1,
    tool_cache_enabled INTEGER NOT NULL DEFAULT 1,
    semantic_enabled INTEGER NOT NULL DEFAULT 0,
    similarity_threshold REAL NOT NULL DEFAULT 0.92,
    default_ttl_seconds INTEGER NOT NULL DEFAULT 3600,
    max_entries INTEGER NOT NULL DEFAULT 1000,
    cacheable_tools_json TEXT NOT NULL DEFAULT '[]',
    excluded_tools_json TEXT NOT NULL DEFAULT '[]',
    updated_at TEXT NOT NULL,
    FOREIGN KEY (tenant_id) REFERENCES tenants(id)
);

CREATE TABLE IF NOT EXISTS response_cache_entries (
    id TEXT PRIMARY KEY,
    tenant_id TEXT NOT NULL,
    namespace TEXT NOT NULL,
    exact_key TEXT NOT NULL,
    scope_key TEXT NOT NULL,
    query_text TEXT NOT NULL DEFAULT '',
    token_weights_json TEXT NOT NULL DEFAULT '{}',
    payload_json TEXT NOT NULL,
    estimated_cost_usd REAL NOT NULL DEFAULT 0.0,
    hit_count INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    last_hit_at TEXT NOT NULL,
    expires_at TEXT NOT NULL,
    FOREIGN KEY (tenant_id) REFERENCES tenants(id),
    CHECK (namespace IN ('llm', 'tool'))
);

CREATE UNIQUE INDEX IF NOT EXISTS idx_response_cache_entries_exact
    ON response_cache_entries(tenant_id, namespace, exact_key);
CREATE INDEX IF NOT EXISTS idx_response_cache_entries_scope
    ON response_cache_entries(tenant_id, namespace, scope_key, expires_at);

CREATE TABLE IF NOT EXISTS response_cache_stats (
    tenant_id TEXT NOT NULL,
    namespace TEXT NOT NULL,
    hits INTEGER NOT NULL DEFAULT 0,
    misses INTEGER NOT NULL DEFAULT 0,
    semantic_hits INTEGER NOT NULL DEFAULT 0,
    evictions INTEGER NOT NULL DEFAULT 0,
    estimated_cost_saved_usd REAL NOT NULL DEFAULT 0.0,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (tenant_id, namespace),
    FOREIGN KEY (tenant_id) REFERENCES tenants(id),
    CHECK (namespace IN ('llm', 'tool'))
);
"""


def _migration_0030_response_cache(conn: sqlite3.Connection) -> None:
    """Per-tenant exact and semantic LLM / tool-result cache."""
    _exec_script(conn, _RESPONSE_CACHE_SQL)


# Per-tenant custom HTTP / OpenAPI 3.x tools. ``secret_headers_json`` is stored
# separately from non-secret ``headers_json`` and is never returned by list/get.
# Registry names are ``http_<name>`` so they cannot collide with builtins.
_CUSTOM_HTTP_TOOLS_SQL = """
CREATE TABLE IF NOT EXISTS tenant_http_tools (
    id TEXT PRIMARY KEY,
    tenant_id TEXT NOT NULL,
    name TEXT NOT NULL,
    description TEXT NOT NULL DEFAULT '',
    method TEXT NOT NULL,
    url_template TEXT NOT NULL,
    headers_json TEXT NOT NULL DEFAULT '{}',
    secret_headers_json TEXT NOT NULL DEFAULT '{}',
    parameters_schema_json TEXT NOT NULL DEFAULT '{}',
    param_locations_json TEXT NOT NULL DEFAULT '{}',
    timeout_seconds REAL NOT NULL DEFAULT 15.0,
    requires_approval INTEGER NOT NULL DEFAULT 0,
    enabled INTEGER NOT NULL DEFAULT 1,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    FOREIGN KEY (tenant_id) REFERENCES tenants(id),
    UNIQUE (tenant_id, name),
    CHECK (method IN ('GET', 'POST', 'PUT', 'PATCH', 'DELETE'))
);

CREATE INDEX IF NOT EXISTS idx_tenant_http_tools_tenant
    ON tenant_http_tools(tenant_id, name);
"""


def _migration_0031_custom_http_tools(conn: sqlite3.Connection) -> None:
    """Per-tenant custom HTTP and OpenAPI 3.x tool plugins."""
    _exec_script(conn, _CUSTOM_HTTP_TOOLS_SQL)


_EVENT_TRIGGERS_SQL = """
CREATE TABLE IF NOT EXISTS tenant_event_triggers (
    id TEXT PRIMARY KEY,
    tenant_id TEXT NOT NULL,
    name TEXT NOT NULL,
    description TEXT NOT NULL DEFAULT '',
    enabled INTEGER NOT NULL DEFAULT 1,
    signing_secret TEXT NOT NULL,
    signature_header TEXT NOT NULL DEFAULT 'X-ProAgent-Signature-256',
    delivery_id_header TEXT NOT NULL DEFAULT 'X-Delivery-Id',
    event_filters_json TEXT NOT NULL DEFAULT '{}',
    prompt_template TEXT NOT NULL,
    session_id_template TEXT NOT NULL DEFAULT '',
    execution_mode TEXT NOT NULL DEFAULT 'background',
    cooldown_seconds INTEGER NOT NULL DEFAULT 0,
    last_triggered_at TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    FOREIGN KEY (tenant_id) REFERENCES tenants(id),
    UNIQUE (tenant_id, name),
    CHECK (execution_mode IN ('sync', 'background')),
    CHECK (enabled IN (0, 1)),
    CHECK (cooldown_seconds >= 0)
);

CREATE INDEX IF NOT EXISTS idx_tenant_event_triggers_tenant
    ON tenant_event_triggers(tenant_id, name);

CREATE TABLE IF NOT EXISTS event_trigger_deliveries (
    id TEXT PRIMARY KEY,
    trigger_id TEXT NOT NULL,
    tenant_id TEXT NOT NULL,
    delivery_key TEXT NOT NULL,
    status TEXT NOT NULL,
    task_id TEXT,
    http_status INTEGER,
    error_message TEXT,
    payload_sha256 TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    FOREIGN KEY (trigger_id) REFERENCES tenant_event_triggers(id),
    FOREIGN KEY (tenant_id) REFERENCES tenants(id),
    UNIQUE (trigger_id, delivery_key),
    CHECK (status IN ('dispatched', 'filtered', 'deduplicated', 'rate_limited', 'failed'))
);

CREATE INDEX IF NOT EXISTS idx_event_trigger_deliveries_trigger
    ON event_trigger_deliveries(trigger_id, created_at DESC);

CREATE INDEX IF NOT EXISTS idx_event_trigger_deliveries_tenant
    ON event_trigger_deliveries(tenant_id, created_at DESC);
"""


def _migration_0032_event_triggers(conn: sqlite3.Connection) -> None:
    """Per-tenant inbound webhook event triggers and delivery log."""
    _exec_script(conn, _EVENT_TRIGGERS_SQL)


_BACKGROUND_JOBS_SQL = """
CREATE TABLE IF NOT EXISTS background_jobs (
    task_id TEXT PRIMARY KEY,
    tenant_id TEXT NOT NULL,
    conversation_id TEXT NOT NULL DEFAULT '',
    input_text TEXT NOT NULL DEFAULT '',
    session_id TEXT NOT NULL DEFAULT '',
    output_schema_json TEXT NOT NULL DEFAULT '',
    output_schema_name TEXT NOT NULL DEFAULT '',
    bypass_cache INTEGER NOT NULL DEFAULT 0,
    status TEXT NOT NULL DEFAULT 'queued',
    owner_id TEXT NOT NULL DEFAULT '',
    fence_token INTEGER NOT NULL DEFAULT 0,
    lease_expires_at TEXT NOT NULL DEFAULT '',
    recovery_action TEXT NOT NULL DEFAULT '',
    recovery_reason TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    FOREIGN KEY (task_id) REFERENCES tasks(id),
    FOREIGN KEY (tenant_id) REFERENCES tenants(id),
    CHECK (status IN (
        'queued', 'running', 'done', 'failed_closed',
        'skipped_hitl', 'skipped_live_lease', 'canceled'
    )),
    CHECK (bypass_cache IN (0, 1)),
    CHECK (fence_token >= 0)
);

CREATE INDEX IF NOT EXISTS idx_background_jobs_status
    ON background_jobs(status, updated_at);

CREATE INDEX IF NOT EXISTS idx_background_jobs_tenant
    ON background_jobs(tenant_id, status);
"""


def _migration_0033_background_jobs(conn: sqlite3.Connection) -> None:
    """Durable background-queue rows for opt-in restart recovery."""
    _exec_script(conn, _BACKGROUND_JOBS_SQL)


MIGRATIONS: List[Migration] = [
    Migration(1, "0001_baseline", _migration_0001_baseline),
    Migration(2, "0002_tenant_list_indexes", _migration_0002_tenant_list_indexes),
    Migration(3, "0003_usage_events", _migration_0003_usage_events),
    Migration(4, "0004_tenant_role_overrides", _migration_0004_tenant_role_overrides),
    Migration(5, "0005_task_hitl_pause", _migration_0005_task_hitl_pause),
    Migration(6, "0006_hitl_checkpoint", _migration_0006_hitl_checkpoint),
    Migration(7, "0007_hitl_execute_receipts", _migration_0007_hitl_execute_receipts),
    Migration(8, "0008_tenant_hitl_roles", _migration_0008_tenant_hitl_roles),
    Migration(9, "0009_tenant_approval_policies", _migration_0009_tenant_approval_policies),
    Migration(10, "0010_hitl_run_leases", _migration_0010_hitl_run_leases),
    Migration(11, "0011_task_audit_log", _migration_0011_task_audit_log),
    Migration(12, "0012_tenant_context_policies", _migration_0012_tenant_context_policies),
    Migration(13, "0013_tenant_mcp_servers", _migration_0013_tenant_mcp_servers),
    Migration(14, "0014_session_tool_grants", _migration_0014_session_tool_grants),
    Migration(15, "0015_task_structured_output", _migration_0015_task_structured_output),
    Migration(16, "0016_tenant_webhooks", _migration_0016_tenant_webhooks),
    Migration(17, "0017_task_idempotency", _migration_0017_task_idempotency),
    Migration(18, "0018_task_cancellation", _migration_0018_task_cancellation),
    Migration(19, "0019_tenant_quotas", _migration_0019_tenant_quotas),
    Migration(20, "0020_agent_memories", _migration_0020_agent_memories),
    Migration(21, "0021_usage_ledger_cache_tokens", _migration_0021_usage_ledger_cache_tokens),
    Migration(22, "0022_kb_fts5", _migration_0022_kb_fts5),
    Migration(23, "0023_tenant_api_keys", _migration_0023_tenant_api_keys),
    Migration(24, "0024_task_schedules", _migration_0024_task_schedules),
    Migration(25, "0025_subagent_delegation", _migration_0025_subagent_delegation),
    Migration(26, "0026_prompt_registry", _migration_0026_prompt_registry),
    Migration(27, "0027_dlp_policies", _migration_0027_dlp_policies),
    Migration(28, "0028_task_feedback", _migration_0028_task_feedback),
    Migration(29, "0029_eval_suites", _migration_0029_eval_suites),
    Migration(30, "0030_response_cache", _migration_0030_response_cache),
    Migration(31, "0031_custom_http_tools", _migration_0031_custom_http_tools),
    Migration(32, "0032_event_triggers", _migration_0032_event_triggers),
    Migration(33, "0033_background_jobs", _migration_0033_background_jobs),
]


def apply_migrations(conn: sqlite3.Connection) -> List[MigrationChange]:
    """Apply pending migrations. Caller commits.

    Expects ``PRAGMA foreign_keys`` to already be set, and expects no open
    transaction. Takes ``BEGIN IMMEDIATE`` so two processes opening the same
    file serialize on the write lock and the second sees the first's rows.
    """
    _check_registry()
    conn.execute("BEGIN IMMEDIATE")
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS schema_migrations (
            version INTEGER PRIMARY KEY,
            name TEXT NOT NULL,
            applied_at TEXT NOT NULL
        )
        """
    )
    applied = _read_applied(conn)
    changes: List[MigrationChange] = []

    if not applied and _has_baseline_schema(conn):
        baseline = MIGRATIONS[0]
        _record(conn, baseline)
        changes.append(MigrationChange(baseline.version, baseline.name, "stamped"))
        applied = [baseline.version]
        logger.info("schema migration stamped %s %s", baseline.version, baseline.name)

    for migration in MIGRATIONS:
        if migration.version in applied:
            continue
        if applied and migration.version != applied[-1] + 1:
            raise SchemaMigrationError(
                f"refusing to skip from schema version {applied[-1]} to {migration.version}"
            )
        migration.apply(conn)
        _record(conn, migration)
        changes.append(MigrationChange(migration.version, migration.name, "applied"))
        applied.append(migration.version)
        logger.info("schema migration applied %s %s", migration.version, migration.name)

    return changes


def _check_registry() -> None:
    versions = [migration.version for migration in MIGRATIONS]
    expected = list(range(1, len(versions) + 1))
    if versions != expected:
        raise SchemaMigrationError(
            f"migration registry versions {versions} are not 1..{len(versions)}"
        )


def _read_applied(conn: sqlite3.Connection) -> List[int]:
    rows = [
        int(row[0])
        for row in conn.execute("SELECT version FROM schema_migrations ORDER BY version")
    ]
    if not rows:
        return []
    known = len(MIGRATIONS)
    if rows[-1] > known:
        raise SchemaMigrationError(
            f"database schema version {rows[-1]} is newer than this build ({known}). "
            "Refusing to open it. Restore a backup written by this version, "
            "or upgrade ProAgent OS."
        )
    expected = list(range(1, rows[-1] + 1))
    if rows != expected:
        raise SchemaMigrationError(
            f"schema_migrations versions {rows} are not contiguous from 1. "
            "Refusing to guess which steps ran."
        )
    return rows


def _has_baseline_schema(conn: sqlite3.Connection) -> bool:
    """True when today's CREATE IF NOT EXISTS path already built this file."""
    present = {
        row[0]
        for row in conn.execute("SELECT name FROM sqlite_master WHERE type IN ('table', 'index')")
    }
    if not set(_BASELINE_TABLES).issubset(present):
        return False
    if not set(_BASELINE_INDEXES).issubset(present):
        return False
    cols = {row[1] for row in conn.execute("PRAGMA table_info(tenants)")}
    return "key_status" in cols


def _record(conn: sqlite3.Connection, migration: Migration) -> None:
    conn.execute(
        "INSERT INTO schema_migrations (version, name, applied_at) VALUES (?, ?, ?)",
        (migration.version, migration.name, utcnow()),
    )


def _exec_script(conn: sqlite3.Connection, script: str) -> None:
    """Run SQL statements inside the caller's transaction.

    ``Connection.executescript`` commits before it runs, which would split a
    migration from the ``schema_migrations`` row that records it.
    """
    for statement in _split_sql(script):
        conn.execute(statement)


def _split_sql(script: str) -> List[str]:
    parts: List[str] = []
    buf: List[str] = []
    for line in script.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("--"):
            continue
        buf.append(line)
        if stripped.endswith(";"):
            statement = "\n".join(buf).strip()
            if statement and statement != ";":
                parts.append(statement)
            buf = []
    tail = "\n".join(buf).strip()
    if tail:
        parts.append(tail)
    return parts


def main() -> None:
    """Apply migrations to ``PROAGENT_DB_PATH`` and print the recorded versions."""
    from proagent_os.db import Database

    try:
        db = Database()
    except SchemaMigrationError as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc

    print(f"database: {db.path}")
    if db.migration_changes:
        print("applied now:")
        for change in db.migration_changes:
            print(f"  {change.version} {change.name} ({change.action})")
    else:
        print("applied now: none (already current)")
    print("schema_migrations:")
    for row in db.fetchall(
        "SELECT version, name, applied_at FROM schema_migrations ORDER BY version"
    ):
        print(f"  {row['version']} {row['name']} {row['applied_at']}")


if __name__ == "__main__":
    main()
