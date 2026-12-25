# Database

ProAgent OS keeps each deployment's tenant data in one SQLite file. `PROAGENT_DB_PATH` sets the path (default `./data/proagent.db`). The API and the worker share that file. SQLite allows one writer at a time, so a second process waits on the write lock instead of running its own copy of the data.

Do not commit the database, a backup of it, or the `-wal` and `-shm` sidecars. `.gitignore` already ignores `data/*.db`.

## Migrations

Opening the database applies pending migrations. That happens when the API starts, when the worker starts, and when you run:

```bash
python -m proagent_os.migrations
```

The command prints the file path and the rows in `schema_migrations` (`version`, `name`, `applied_at`). It reads `PROAGENT_DB_PATH` from the environment. A second run against a current file prints `applied now: none (already current)`.

Versions are the ordered steps in `proagent_os/migrations.py`. Each step is SQL, Python, or both. A version already recorded is skipped. The runner takes a write lock for the duration of the pending steps, so the API and the worker can start together and only one of them applies a given version.

`0001_baseline` is the schema this repository used to create with `CREATE TABLE IF NOT EXISTS`, including `tenants.key_status`. An empty file runs that script, then every later version. A file that already has those tables and indexes, and has no `schema_migrations` rows, is stamped: version 1 is recorded and the baseline script is not executed. Rows already in the file stay where they are. Versions after 1 still run.

`0002_tenant_list_indexes` is the first forward step. It adds `idx_tasks_tenant_created`, `idx_kb_chunks_tenant`, and `idx_recommendations_tenant_status`. It does not rewrite existing rows.

`0003_usage_events` adds the usage-metering stub table `usage_events` (`tenant_id`, `kind`, `quantity`, `created_at`) and `idx_usage_events_tenant_kind`. Kinds are `llm_tokens`, `kb_search`, `recommendation_execute`, and `eval_run`. `eval_run` is appended when a golden eval finishes; `quantity` is the number of cases in that call (`run_golden_task` stores 1). The usage aggregate sums that quantity per tenant. The table is a local counter. It is not a payment ledger, and this migration does not import OpenTelemetry. See [EVAL.md](EVAL.md).

`0005_task_hitl_pause` adds task-run HITL columns on `tasks`: `pause_reason`, `pending_action_json` (opaque JSON, never treated as a URL or shell command), `hitl_decision`, `hitl_decided_at`, plus `idx_tasks_tenant_status`. A gated-tool pause stores a snapshot in that column (`kind` `gated_tool`, tool name, validated `arguments`, opaque `proposed`, and a redacted `preview` for reviewers). Approve may re-invoke only that snapshot through the tool registry. The preview is not part of the execute fingerprint. Older rows without `preview` stay valid. Status values include `running`, `awaiting_human`, `completed`, `cancelled`, and `canceled`. `0006_hitl_checkpoint` adds `hitl_checkpoint_json` (orchestrator resume state: plan, completed steps, pause locus, and the argument snapshot — also opaque, never URL/shell).

`0007_hitl_execute_receipts` adds `hitl_execute_receipts`, the crash-safe exactly-once guard for execute-on-approve. Columns: `id`, `tenant_id`, `task_id`, `tool_call_id`, `tool_name`, `args_hash`, `fingerprint` (unique), `status` (`started`, `succeeded`, or `failed`), `observation_json` (snippet, opaque JSON, not a URL or shell command), `error`, `created_at`, `updated_at`. `fingerprint` is the SHA-256 of canonical `{task_id, tool, args_hash}`; the raw arguments are not stored as their own column. Indexes: `idx_hitl_execute_receipts_fingerprint` (unique) and `idx_hitl_execute_receipts_task` on `(tenant_id, task_id, created_at)`. A row is inserted as `started` before the gated tool runs and updated with the observation before the task leaves `awaiting_human`. A `succeeded` or `failed` row is reused on a later resume and is not invoked again. That includes a task left in `running` after the receipt was stored and before `completed`: `POST /api/v1/tasks/{id}/resume` re-injects `observation_json` and finishes the open `hitl_checkpoint_json`. It does not insert another row and does not run the tool. A `started` row is not run again unless the task is still `awaiting_human` and the resume body sets `reexecute` true. A `running` task with a `started` row fails closed (HTTP 409), including when `reexecute` is true. `POST .../reject` cancels `awaiting_human`, and also `running` when `hitl_checkpoint_json` is still an open checkpoint, and does not execute. `GET /api/v1/tasks/{id}` and each `GET /api/v1/tasks` item include `hitl_execute_receipts`, a summary of these rows (tool name, fingerprint prefix, args hash, status, timestamps, capped observation and error). That JSON omits the raw argument object and the full fingerprint, and it replaces secret-like values with `[redacted]`. The read uses the same tenant scope as the task itself. See [ARCHITECTURE.md](ARCHITECTURE.md).

`0004_tenant_role_overrides` adds `tenant_role_overrides` (`tenant_id`, `role`, `updated_at`). `role` was `tenant_operator` or `tenant_readonly`. It records an API-key role for one tenant. An empty table means every tenant key is `tenant_operator`. The admin key is not a row in this table. `0008_tenant_hitl_roles` rebuilds that table so `role` may also be `tenant_runner` or `tenant_approver`. Existing operator and readonly rows are copied. See [AUTH.md](AUTH.md).

`0009_tenant_approval_policies` adds `tenant_approval_policies` (`tenant_id`, `mode` `merge` or `replace`, `patterns_json`, `updated_at`, `updated_by`). An empty table means every tenant uses `PROAGENT_TOOL_APPROVAL_REQUIRED`. `merge` unions the stored patterns with that global list. `replace` uses the stored list only. The foreign key matches the other tenant tables. See [TOOLS.md](TOOLS.md).

`0010_hitl_run_leases` adds `hitl_run_leases` (`task_id` primary key `REFERENCES tasks(id)`, `owner_id`, `fence_token` default 1, `acquired_at`, `expires_at`). One row means a worker currently holds the HITL continue or decide path for that task. Acquire uses `BEGIN IMMEDIATE`. A missing row inserts `fence_token = 1`. An expired row (`expires_at <= now`) is taken over with `fence_token + 1`. An unexpired row makes `POST /api/v1/tasks/{id}/resume` and `POST .../reject` return HTTP 409. Renew and release match `(task_id, owner_id, fence_token)`. TTL is `PROAGENT_HITL_LEASE_TTL_S` (default 60 seconds, minimum 1). The continue path renews while it is alive and always releases the matching token in `finally`. `GET /api/v1/tasks` and `GET /api/v1/tasks/{id}` include `hitl_lease_active`. See [ARCHITECTURE.md](ARCHITECTURE.md).

`0011_task_audit_log` adds `task_audit_events` (`id`, `tenant_id`, `task_id` default `''`, `event_type`, `actor`, `role`, `auth_method`, `details_json` default `'{}'`, `created_at`). `task_id` is empty for tenant-level events such as approval-policy writes, so the table has no foreign key on `task_id`. Indexes: `idx_task_audit_events_tenant_created` on `(tenant_id, created_at DESC)` and `idx_task_audit_events_task_created` on `(task_id, created_at ASC)`. `details_json` is redacted opaque JSON; raw tool arguments, API keys, and OIDC tokens are not stored. `GET /api/v1/tasks/{id}/audit` lists one task's events oldest-first. `GET /api/v1/tenants/{id}/audit` lists a tenant's events newest-first. See [ARCHITECTURE.md](ARCHITECTURE.md).

`0012_tenant_context_policies` adds `tenant_context_policies` (`tenant_id`, `enabled`, `max_tokens`, `keep_recent_groups`, `observation_max_chars`, `tokenizer` default `auto`, `updated_at`, `updated_by`). An empty table means every tenant uses the process-wide `PROAGENT_CONTEXT_COMPACT_*` defaults. `NULL` on `enabled`, `max_tokens`, `keep_recent_groups`, or `observation_max_chars` inherits that global. `enabled=0` disables compaction for the tenant. `tokenizer` is `auto`, `heuristic`, or `tiktoken`. The foreign key matches the other tenant tables. PUT/DELETE write `tenant.context_policy.updated` / `tenant.context_policy.deleted` to `task_audit_events`. See [ARCHITECTURE.md](ARCHITECTURE.md).

`0013_tenant_mcp_servers` adds `tenant_mcp_servers` (`tenant_id`, `name`, `url`, `enabled` default 1, `tool_prefix` default `''`, `require_approval` default 0, `approval_tools_json` default `'[]'`, `timeout_s` default 15.0, `auth_env_var` default `''`, `headers_json` default `'{}'`, `updated_at`, `updated_by`, primary key `(tenant_id, name)`). An empty table means a tenant has no extra MCP tools. Rows are Streamable HTTP only. `auth_env_var` stores an environment variable name, not a bearer token. PUT/DELETE write `tenant.mcp_server.updated` / `tenant.mcp_server.deleted` to `task_audit_events` with secret-like header values redacted. See [TOOLS.md](TOOLS.md).

`0014_session_tool_grants` adds `tasks.session_id` (default `''`) and `session_tool_grants` (`id`, `tenant_id`, `session_id`, `tool_name`, `granted_by`, `source_task_id`, `created_at`, `expires_at`, `revoked_at`, unique `(tenant_id, session_id, tool_name)`). Index `idx_session_tool_grants_tenant_session` covers active-grant lookup. A grant matches only the same tenant and non-empty session. `expires_at` and `revoked_at` are ISO-8601 UTC. See [ARCHITECTURE.md](ARCHITECTURE.md).

`0015_task_structured_output` adds `tasks.output_schema_json` (default `''`), `output_schema_name` (default `''`), `structured_output_json` (default `''`), `structured_output_valid` (NULL until a schema run finishes; `1` / `0` after), and `structured_output_error` (default `''`). Historical rows stay valid. See [ARCHITECTURE.md](ARCHITECTURE.md).

`0016_tenant_webhooks` adds `tenant_webhooks` (`id`, `tenant_id`, `url`, `events_json`, `secret`, `enabled` default 1, `created_at`, `updated_at`) and `webhook_deliveries` (`id`, `webhook_id`, `tenant_id`, `task_id` default `''`, `event_type`, `status` `delivered` \| `failed` \| `skipped_ssrf`, `attempts`, `http_status`, `error`, `created_at`, `delivered_at`). An empty `tenant_webhooks` table means a tenant has no outbound webhook I/O. `secret` is the HMAC signing key: it is returned once on create and never listed. Delivery `error` is sanitized and secret-redacted. Indexes: `idx_tenant_webhooks_tenant`, `idx_webhook_deliveries_webhook`, `idx_webhook_deliveries_tenant`. See [ARCHITECTURE.md](ARCHITECTURE.md).

`0017_task_idempotency` adds `task_idempotency_keys` (`tenant_id`, `idempotency_key`, `request_hash`, `status` `in_progress` \| `completed`, `task_id` default `''`, `http_status` default 200, `response_json` default `''`, `created_at`, `updated_at`, `expires_at`, primary key `(tenant_id, idempotency_key)`). `request_hash` is the SHA-256 hex digest of canonical JSON for the normalized create payload (`input`, `conversation_id`, `session_id`, `output_schema`, `output_schema_name`). Index `idx_task_idempotency_keys_expires_at` covers opportunistic cleanup of expired rows. A claim is inserted as `in_progress` before the orchestrator runs. A completed row stores the secret-redacted public create response. An unhandled exception before a response deletes the in-progress claim so the same key can be retried. Keys are tenant-scoped. TTL is `PROAGENT_IDEMPOTENCY_TTL_S` (default 86400, clamped to `[60, 604800]`). Omitting `Idempotency-Key` does not read or write this table. See [ARCHITECTURE.md](ARCHITECTURE.md).

`0018_task_cancellation` adds `task_cancellations` (`tenant_id`, `task_id`, `requested_at`, `canceled_at` default `''`, `reason` default `''`, `requested_by` default `''`, primary key `(tenant_id, task_id)`). Index `idx_task_cancellations_task` covers task-id lookup. A row is inserted when `POST /api/v1/tasks/{id}/cancel` is accepted. `canceled_at` is stamped when the task row moves to `canceled`. Status values now also include `canceled` (cooperative cancel). HITL reject still writes `cancelled`. See [ARCHITECTURE.md](ARCHITECTURE.md).

`0019_tenant_quotas` adds `tenant_quotas` (`tenant_id` primary key, nullable `daily_max_tokens`, `monthly_max_tokens`, `daily_max_cost_usd`, `monthly_max_cost_usd`, `daily_max_tasks`, `monthly_max_tasks`, `updated_at`) and `tenant_usage_ledger` (`id` AUTOINCREMENT, `tenant_id`, `task_id`, `prompt_tokens`, `completion_tokens`, `total_tokens`, `cost_usd`, `status`, `created_at`). Indexes: `idx_tenant_usage_ledger_tenant_created` on `(tenant_id, created_at)` and `idx_tenant_usage_ledger_task` on `(tenant_id, task_id)`. An empty `tenant_quotas` table, or a row whose limits are all NULL, means the tenant is unlimited. Ledger rows are per finished execution so a HITL resume appends a delta. See [ARCHITECTURE.md](ARCHITECTURE.md).

`0021_usage_ledger_cache_tokens` adds `tenant_usage_ledger.cached_input_tokens` and `tenant_usage_ledger.cache_write_tokens` (`INTEGER NOT NULL DEFAULT 0`). The ALTERs skip columns that already exist. Historical rows stay `0`, so earlier cost totals are unchanged. `GET /api/v1/tenants/me/usage` sums those columns and reports `cache_hit_rate`. See [ARCHITECTURE.md](ARCHITECTURE.md).

`0022_kb_fts5` adds `kb_documents.metadata_json` (default `{}`) and `kb_documents.tags_json` (default `[]`), then creates the tenant-aware FTS5 virtual table `kb_chunks_fts` (`chunk_id`, `tenant_id`, `document_id` unindexed; `body` indexed with `unicode61`). Existing chunks are backfilled. Ingest, update, and delete keep the index in sync. If this SQLite build has no FTS5, the virtual table is skipped and search falls back to in-process BM25. The ALTERs and `CREATE VIRTUAL TABLE IF NOT EXISTS` are idempotent.

`0023_tenant_api_keys` adds `tenant_api_keys` (`id`, `tenant_id`, `name`, `key_prefix`, `key_hash`, `scopes_json`, `created_at`, nullable `expires_at`, `revoked_at`, `last_used_at`, `rotated_from_key_id`). `key_hash` is the SHA-256 hex digest of the raw secret; the plaintext key is never stored. `key_prefix` is the first 12 characters, for display only. `scopes_json` is a JSON list of `Permission` values. Unique index `idx_tenant_api_keys_hash` covers hash lookup. Index `idx_tenant_api_keys_tenant` covers `(tenant_id, created_at)`. The primary `tenants.api_key` secret is unchanged. See [AUTH.md](AUTH.md).

`0024_task_schedules` adds `task_schedules` (`id`, `tenant_id`, `name`, `goal`, `context_json` default `{}`, nullable `session_id`, nullable `cron_expr`, nullable `interval_seconds`, `timezone` default `UTC`, `enabled` default 1, `overlap_policy` `skip`|`allow` default `skip`, nullable `max_runs`, `run_count` default 0, nullable `next_run_at` / `last_run_at` / `last_task_id` / `last_status`, `created_at`, `updated_at`). Exactly one of `cron_expr` or `interval_seconds` is set; interval minimum is 60 seconds. Index `idx_task_schedules_tenant_enabled_next` covers `(tenant_id, enabled, next_run_at)`. Timestamps are ISO-8601 UTC. See [RECIPES.md](RECIPES.md).

`0025_subagent_delegation` adds nullable `tasks.parent_task_id` and `tasks.root_task_id`, plus `tasks.delegation_depth INTEGER NOT NULL DEFAULT 0`. Top-level tasks keep NULL parent/root and depth 0. Indexes `idx_tasks_parent_task` and `idx_tasks_root_task` cover `(tenant_id, parent_task_id)` and `(tenant_id, root_task_id)`. The ALTERs skip columns that already exist. See [ARCHITECTURE.md](ARCHITECTURE.md).

`0026_prompt_registry` adds `prompt_versions` (`id`, `tenant_id`, `name`, `version`, `template`, `variables_json` default `[]`, `metadata_json` default `{}`, `created_by`, `created_at`, unique `(tenant_id, name, version)`) and `prompt_deployments` (`tenant_id`, `name`, nullable `active_version`, nullable `canary_version`, `canary_percent` default 0, `updated_at`, primary key `(tenant_id, name)`). Index `idx_prompt_versions_tenant_name` covers `(tenant_id, name, version)`. Versions are immutable. A tenant with no active deployment keeps the built-in harness prompts. See [ARCHITECTURE.md](ARCHITECTURE.md).

`0027_dlp_policies` adds `dlp_policies` (`tenant_id` primary key, `enabled` default 0, `mode` `redact`|`pseudonymize`|`warn`|`block`, `detectors_json` default `[]`, `custom_rules_json` default `[]`, `scopes_json` default `["llm_input","tool_output","audit_log","webhook"]`, `updated_at`). An empty table or `enabled=0` leaves harness, audit, and webhook payloads unchanged. Empty `detectors_json` means the default detector set (`email`, `phone`, `credit_card`, `ssn`, `api_key`); `ip_address` stays off unless selected. See [ARCHITECTURE.md](ARCHITECTURE.md).

`0028_task_feedback` adds `task_feedback` (`id`, `tenant_id`, `task_id`, nullable `rating` 1..5, nullable `thumbs` `-1` or `1`, `label` default `''`, `comment` default `''`, nullable `expected_output`, `source` default `human`, `actor` default `''`, `metadata_json` default `'{}'`, `prompt_versions_json` default `'[]'`, `created_at`, `updated_at`). Indexes: `idx_task_feedback_tenant_task_created` on `(tenant_id, task_id, created_at)`, `idx_task_feedback_tenant_created` on `(tenant_id, created_at)`, and `idx_task_feedback_tenant_label` on `(tenant_id, label)`. `prompt_versions_json` stores the `{name, version, channel}` snapshot from that task's `prompt.resolved` audit events. See [ARCHITECTURE.md](ARCHITECTURE.md).

`0029_eval_suites` adds `eval_suites` (`id`, `tenant_id`, `name`, `description`, `prompt_key`, `graders_json`, `thresholds_json`, `created_at`, `updated_at`), `eval_cases` (`id`, `suite_id`, `tenant_id`, `goal`, nullable `expected_output`, `expected_tools_json`, `assertions_json`, `metadata_json`, nullable `source_task_id`, `created_at`), `eval_runs` (`id`, `suite_id`, `tenant_id`, `status`, `prompt_key`, nullable `prompt_version`, nullable `baseline_run_id`, `total_cases`, `passed_cases`, `failed_cases`, `pass_rate`, `avg_score`, `avg_latency_ms`, `total_tokens`, `total_cost_usd`, nullable `regression_gate_passed`, `regression_summary_json`, `created_at`, nullable `completed_at`), and `eval_case_results` (`id`, `run_id`, `case_id`, `tenant_id`, nullable `task_id`, `passed`, `score`, `grader_results_json`, `output_preview`, `latency_ms`, `tokens`, `cost_usd`, nullable `error`, `created_at`). Indexes cover tenant/suite listing and per-run results. See [ARCHITECTURE.md](ARCHITECTURE.md).

`0020_agent_memories` adds `agent_memories` (`id`, `tenant_id`, `scope` `tenant`|`session`, nullable `session_id`, nullable `memory_key`, `content`, `tags_json`, `importance`, `source` `api`|`tool`|`system`, `created_at`, `updated_at`, nullable `expires_at`). Session rows require `session_id`; tenant rows keep it NULL. Optional `memory_key` is unique per `(tenant_id, scope, coalesce(session_id, ''), memory_key)`. Indexes: `idx_agent_memories_tenant_scope` on `(tenant_id, scope, session_id)`, `idx_agent_memories_tenant_updated` on `(tenant_id, updated_at)`, `idx_agent_memories_expires` on `(expires_at)`. Expired rows are excluded from reads and pruned lazily. Distinct from baseline `tenant_memory` compaction notes. See [MEMORY.md](MEMORY.md).

A partial file (for example a `tenants` table from before `key_status` existed, without the rest of the baseline tables) is not stamped. Version 1 creates the missing tables and adds `key_status` when that column is absent.

sqlite-vec virtual tables (`kb_vec_index`, `kb_vec_d*`) are not part of these migrations. The vector store creates them when `PROAGENT_KB_VECTOR_STORE=sqlite_vec` and the `vec` extra is installed. Migrating does not import `sqlite_vec`.

To add a schema change, append the next integer version in `proagent_os/migrations.py`. Leave a released version as it was written. Databases that have recorded it will not run an edited script. Prefer additive SQL (`CREATE TABLE IF NOT EXISTS`, `ALTER TABLE ... ADD COLUMN`, `CREATE INDEX IF NOT EXISTS`). A backup whose `schema_migrations` version is newer than this build, or whose version numbers skip, is refused at startup so the process does not guess.

## Backup

Stop the API and the worker, then copy the file:

```bash
cp data/proagent.db data/proagent-backup.db
```

The default journal mode is DELETE, so a stopped process usually has only that one file. If `data/proagent.db-wal` or `data/proagent.db-shm` is present, copy those next to the backup as well, or checkpoint first while the process is still the one holding the file (`PRAGMA wal_checkpoint(TRUNCATE)`) and then copy the main file alone. A copy taken while a writer is mid-transaction can land on a torn page. Stop the processes, or use the online backup below.

Docker Compose stores the file in the `proagent-data` volume at `/app/data/proagent.db`. Stop the stack before copying it out of the volume.

## Online backup

SQLite's backup API copies a consistent snapshot while the process is running, including when WAL mode is on. The snapshot includes committed pages only. The Python standard library is enough; the Docker image does not install the `sqlite3` shell.

```bash
python - <<'PY'
import sqlite3
src = sqlite3.connect("data/proagent.db")
dst = sqlite3.connect("data/proagent-backup.db")
with dst:
    src.backup(dst)
dst.close()
src.close()
PY
```

When the `sqlite3` shell is installed, the same API is `sqlite3 data/proagent.db ".backup data/proagent-backup.db"`. Inside Compose, run the Python snippet with paths under `/app/data`. The result is a standalone database file. Keep it outside the git worktree.

## Restore

Stop the API and the worker. Replace the live file with the backup. Delete a leftover `proagent.db-wal` or `proagent.db-shm` beside the live path so SQLite does not replay an old journal over the restored pages. Start the API or the worker again, or run `python -m proagent_os.migrations` first.

Startup applies any migration versions newer than the ones recorded in the backup. Restoring an older file moves the schema forward to this build. This project does not downgrade a file. A backup written by a newer build, with a schema version this process does not know, is refused until you upgrade.
