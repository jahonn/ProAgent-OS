# Production recipes

Copy-pasteable operator snippets for the harness capabilities on `main`.
Every env var, route, and CLI flag below is read by `proagent_os/config.py`,
`proagent_os/api/`, or `proagent_os/harness/`. Defaults stay conservative:
mock LLM, sequential DAG steps, empty guardrails, and OpenTelemetry export
`none`. Package version stays `0.1.1`.

These snippets target a local `uvicorn` process. `docker-compose.yml`
currently forwards a subset of environment variables (admin key, auth,
SQLite path, LLM, executor, and the optional OpenTelemetry SDK knobs). If
you run Compose, add the extra keys to the `api` and `worker` service
`environment` blocks before you rely on them.

`GuardrailEngine.from_env()` reads `os.environ`. Export the guardrail
variables in the process environment. A `.env` file loaded only into
Pydantic settings is not enough for those four knobs.

Replace `TENANT_ID`, `TENANT_KEY`, and `TASK_ID` with values from your
deployment. Create a tenant with the admin key:

```bash
curl -s -X POST http://localhost:8080/api/v1/tenants \
  -H "Authorization: Bearer ${PROAGENT_ADMIN_KEY:-dev-admin-key}" \
  -H "Content-Type: application/json" \
  -d '{"name":"Acme","goals":"Grow conversion","tone":"concise"}'
```

The response includes `id` (`TENANT_ID`) and `api_key` (`TENANT_KEY`).
Tenant routes need that tenant bearer. The admin key cannot create tasks.

## 1. Guardrails and 3-tier HITL (`once` | `run` | `session`)

Turn on secret redaction, gate selected tools, and keep session grants
enabled (default TTL 3600s). Then approve a pause with one of the three
scopes.

```bash
export PROAGENT_LLM_PROVIDER=mock
export PROAGENT_TOOL_REDACT_SECRETS=true
export PROAGENT_TOOL_DENY_PATTERNS=
export PROAGENT_TOOL_ARG_DENY_REGEX=
export PROAGENT_TOOL_OUTPUT_REDACT_PATTERNS=
# Mock researcher calls clock on its second tool round. Gate that name so
# the offline path pauses without a live model. Builtin
# request_run_approval always pauses and is never grantable.
export PROAGENT_TOOL_APPROVAL_REQUIRED=clock
export PROAGENT_HITL_SESSION_GRANT_TTL_S=3600
export PROAGENT_HITL_SESSION_GRANT_MAX_TTL_S=86400
export PROAGENT_HITL_RESUME_CONTINUE=true
export PROAGENT_HITL_EXECUTE_ON_APPROVE=true

uvicorn proagent_os.main:app --host 0.0.0.0 --port 8080
```

Optional tenant override (`merge` unions with `PROAGENT_TOOL_APPROVAL_REQUIRED`;
`replace` is admin-only):

```bash
curl -s -X PUT "http://localhost:8080/api/v1/tenants/${TENANT_ID}/approval-policy" \
  -H "Authorization: Bearer ${TENANT_KEY}" \
  -H "Content-Type: application/json" \
  -d '{"mode":"merge","patterns":["mcp_*"]}'
```

Start a task that can later receive a session grant. `session_id` must be
non-empty for `scope=session`. With `PROAGENT_TOOL_APPROVAL_REQUIRED=clock`,
the mock researcher pauses on `clock`:

```bash
curl -s -X POST http://localhost:8080/api/v1/tasks \
  -H "Authorization: Bearer ${TENANT_KEY}" \
  -H "Content-Type: application/json" \
  -d '{"input":"Summarize conversion risks from the private KB","session_id":"sess_acme_1"}'
```

`POST /api/v1/tasks` returns `task_id` and `status`. Read the pause with
`GET /api/v1/tasks/{id}`: that body includes `session_id` and
`hitl_action_preview` (`ActionPreview`: `summary`, `risk_level`,
`reversible`, redacted `fields`, `source`) while the task is
`awaiting_human`.

```bash
curl -s "http://localhost:8080/api/v1/tasks/${TASK_ID}" \
  -H "Authorization: Bearer ${TENANT_KEY}"

# Approve this invocation only (default).
curl -s -X POST "http://localhost:8080/api/v1/tasks/${TASK_ID}/resume" \
  -H "Authorization: Bearer ${TENANT_KEY}" \
  -H "Content-Type: application/json" \
  -d '{"scope":"once"}'

# Grant the same gated tool for later calls in this task.
curl -s -X POST "http://localhost:8080/api/v1/tasks/${TASK_ID}/resume" \
  -H "Authorization: Bearer ${TENANT_KEY}" \
  -H "Content-Type: application/json" \
  -d '{"scope":"run"}'

# Grant the tool for later tasks that share this tenant and session_id.
# grant_ttl_s is clamped to [60, PROAGENT_HITL_SESSION_GRANT_MAX_TTL_S].
# Builtin request_run_approval is never granted and always pauses again.
curl -s -X POST "http://localhost:8080/api/v1/tasks/${TASK_ID}/resume" \
  -H "Authorization: Bearer ${TENANT_KEY}" \
  -H "Content-Type: application/json" \
  -d '{"scope":"session","grant_ttl_s":3600}'
```

The console **Run mock approval** prompt (`proagent-hitl-demo`) still pauses
on `request_run_approval`. Use `scope=once` for that builtin.

List or revoke session grants (`task.decide`; a runner or readonly key gets 403):

```bash
curl -s "http://localhost:8080/api/v1/sessions/sess_acme_1/approval-grants" \
  -H "Authorization: Bearer ${TENANT_KEY}"

curl -s -X DELETE "http://localhost:8080/api/v1/sessions/sess_acme_1/approval-grants?tool_name=clock" \
  -H "Authorization: Bearer ${TENANT_KEY}"
```

Resume and reject also take a cross-process lease (`hitl_run_leases`,
`PROAGENT_HITL_LEASE_TTL_S`, default 60s). A live lease on another worker
returns HTTP 409. Pause, resume, reject, grant bypass, and policy writes
append redacted rows to `task_audit_events`:

```bash
curl -s "http://localhost:8080/api/v1/tasks/${TASK_ID}/audit" \
  -H "Authorization: Bearer ${TENANT_KEY}"
```

Details: [ARCHITECTURE.md](ARCHITECTURE.md), [TOOLS.md](TOOLS.md), [AUTH.md](AUTH.md).

## 2. Parallel DAG waves and per-run cost budgets

`PROAGENT_DAG_MAX_CONCURRENCY` defaults to `1` (strictly sequential). A
value `> 1` runs ready steps in the same valid Kahn wave concurrently,
bounded by that cap. Flat plans without `depends_on`, and invalid DAGs
(cycles, duplicate ids, unknown deps), stay sequential.

The default planner prompt in `config/agents.yaml` emits `{agent, goal, tools}`.
Parallel waves run only when plan steps also carry `id` and `depends_on`.
Budgets apply to every run, DAG or sequential.

```bash
export PROAGENT_LLM_PROVIDER=mock
export PROAGENT_DAG_MAX_CONCURRENCY=4
export PROAGENT_REPLAN_ENABLED=true
export PROAGENT_REPLAN_MAX=1
export PROAGENT_REPLAN_JUDGE=llm
export PROAGENT_RUN_MAX_TOKENS=50000
export PROAGENT_RUN_MAX_COST_USD=1.00

uvicorn proagent_os.main:app --host 0.0.0.0 --port 8080
```

- `PROAGENT_REPLAN_JUDGE=heuristic` (default) uses empty/failed-step triggers
  and makes no extra LLM call. `llm` asks the configured chat client whether
  observations are sufficient. Invalid output falls back to the heuristic.
- `PROAGENT_RUN_MAX_TOKENS=0` and `PROAGENT_RUN_MAX_COST_USD=0.0` are
  unlimited. A positive cap stops extra specialist tool rounds and outer
  replans, writes a `budget` trace row, and still completes the task.
- On replan, unchanged succeeded steps are reused (`reused: true`) so the
  specialist LLM and tools are not called again.

```bash
curl -s -X POST http://localhost:8080/api/v1/tasks \
  -H "Authorization: Bearer ${TENANT_KEY}" \
  -H "Content-Type: application/json" \
  -d '{"input":"Summarize conversion risks from the private KB"}'
```

Details: [ARCHITECTURE.md](ARCHITECTURE.md).

## 3. OTLP/HTTP JSON collector (zero extra dependencies)

Set `PROAGENT_OTEL_EXPORTER=otlp_http`. The stdlib tracer in
`proagent_os/observability/otel.py` POSTs OTLP/HTTP JSON (`resourceSpans`,
`Content-Type: application/json`) to the exact URL you set. It does not
import the OpenTelemetry SDK and does not need `pip install 'proagent-os[otel]'`.
Default `PROAGENT_OTEL_EXPORTER=none` does no export I/O.

`PROAGENT_OTEL_ENDPOINT` must be the full traces URL, including the path.
An empty value falls back to `PROAGENT_OTEL_EXPORTER_OTLP_ENDPOINT`. Only
`http`/`https` URLs without embedded credentials are accepted. Export
failures are logged and never fail a task run. Prompts and tool payloads
stay off spans unless `PROAGENT_OTEL_CAPTURE_CONTENT=true`.

Jaeger all-in-one and Grafana Tempo accept OTLP/HTTP JSON at
`http://localhost:4318/v1/traces`:

```bash
export PROAGENT_OTEL_EXPORTER=otlp_http
export PROAGENT_OTEL_ENDPOINT=http://localhost:4318/v1/traces
export PROAGENT_OTEL_SERVICE_NAME=proagent-os
# export PROAGENT_OTEL_HEADERS=

uvicorn proagent_os.main:app --host 0.0.0.0 --port 8080
```

Langfuse accepts OTLP/HTTP JSON at `/api/public/otel/v1/traces`. Use your
region host and project credentials. Header values are never logged:

```bash
export PROAGENT_OTEL_EXPORTER=otlp_http
export PROAGENT_OTEL_ENDPOINT=https://cloud.langfuse.com/api/public/otel/v1/traces
export PROAGENT_OTEL_HEADERS='Authorization=Bearer sk-lf-...,langfuse-project-id=YOUR_PROJECT_ID,x-langfuse-ingestion-version=4'
export PROAGENT_OTEL_SERVICE_NAME=proagent-os
```

Arize Phoenix documents `/v1/traces` as OTLP protobuf
(`application/x-protobuf`). This exporter sends JSON, so point
`PROAGENT_OTEL_ENDPOINT` at an OpenTelemetry Collector that accepts
OTLP/HTTP JSON and forwards protobuf to Phoenix
(`http://localhost:6006/v1/traces`). The same collector pattern works for
Datadog or any other backend that does not accept JSON.

Spans follow GenAI semantic conventions: `invoke_agent`, `chat`, and
`execute_tool`, plus W3C `traceparent`. Incoming HTTP `traceparent` is
parsed; responses echo the current header.

The optional SDK path is separate: `PROAGENT_OTEL_ENABLED=true` plus
`pip install 'proagent-os[otel]'`, with `PROAGENT_OTEL_EXPORTER=console` or
`otlp`. Leave that flag false when you only want the zero-dependency
`otlp_http` exporter.

Details: [ARCHITECTURE.md](ARCHITECTURE.md).

## 4. Export a replay bundle and run offline tool-stub eval

`GET /api/v1/tasks/{id}/replay` returns a redacted bundle
(`schema_version` `1.0`) under `task.read`. Readonly tenant keys may read
it. The route does not invoke tools.

Export a completed ungated run. Offline replay re-executes the recorded
goal with `MockLLM` and tool stubs; it does not inject the original human
resume. A task that reached `completed` only after HITL approve therefore
pauses again at `awaiting_human` and the CLI exits `1`. Run this recipe
with `PROAGENT_TOOL_APPROVAL_REQUIRED` empty (the default).

```bash
TASK_JSON=$(curl -s -X POST http://localhost:8080/api/v1/tasks \
  -H "Authorization: Bearer ${TENANT_KEY}" \
  -H "Content-Type: application/json" \
  -d '{"input":"Summarize conversion risks from the private KB"}')
TASK_ID=$(python3 -c 'import json,sys; print(json.loads(sys.argv[1])["task_id"])' "$TASK_JSON")

curl -s "http://localhost:8080/api/v1/tasks/${TASK_ID}/replay" \
  -H "Authorization: Bearer ${TENANT_KEY}" \
  -o bundle.json

python -m proagent_os.harness.replay bundle.json
```

Exit `0` means the offline evaluation passed. Exit `1` means a check
failed or the bundle could not be read. Replay uses `MockLLM` and
`StubToolRegistry` (recorded outputs). Live tool handlers and network
calls stay off.

Useful flags:

```bash
python -m proagent_os.harness.replay bundle.json --no-match-tool-sequence
python -m proagent_os.harness.replay bundle.json --no-strict
```

`--no-strict` lets an unstubbed call continue with a placeholder
observation. Default matching requires the replay tool sequence to match
the bundle.

Details: [ARCHITECTURE.md](ARCHITECTURE.md), [EVAL.md](EVAL.md).

## 6. Structured JSON Schema task output

Ask the aggregator for a JSON value that matches a schema. Omit
`output_schema` to keep the historical free-text answer. Invalid schemas
return HTTP 422. Repair attempts are bounded by
`PROAGENT_STRUCTURED_OUTPUT_MAX_RETRIES` (default 2).

```bash
export PROAGENT_LLM_PROVIDER=mock
export PROAGENT_STRUCTURED_OUTPUT_MAX_RETRIES=2

curl -s -X POST http://localhost:8080/api/v1/tasks \
  -H "Authorization: Bearer ${TENANT_KEY}" \
  -H "Content-Type: application/json" \
  -d '{
    "input": "Summarize conversion risks from the private KB",
    "output_schema_name": "risk_summary",
    "output_schema": {
      "type": "object",
      "properties": {
        "summary": {"type": "string"},
        "risk": {"type": "string", "enum": ["low", "medium", "high"]}
      },
      "required": ["summary", "risk"],
      "additionalProperties": false
    }
  }'
```

The create response and `GET /api/v1/tasks/{id}` include
`structured_output`, `structured_output_valid`, and
`structured_output_error`. The same body works on
`POST /api/v1/tasks/stream`; `task.completed` carries the redacted
structured fields. A HITL pause keeps the schema on the checkpoint so
resume still validates the final answer.

Details: [ARCHITECTURE.md](ARCHITECTURE.md).

## 7. Signed tenant lifecycle webhooks

Register an HTTPS receiver, store the `whsec_…` secret from the create
response, and verify `X-ProAgent-Signature`. A tenant with no webhook
rows does no outbound webhook I/O. Private URLs stay blocked unless
`PROAGENT_WEBHOOK_ALLOW_PRIVATE_URLS=true`.

```bash
export PROAGENT_LLM_PROVIDER=mock
export PROAGENT_WEBHOOK_TIMEOUT_S=5
export PROAGENT_WEBHOOK_MAX_RETRIES=2
export PROAGENT_WEBHOOK_ALLOW_PRIVATE_URLS=false

curl -s -X POST "http://localhost:8080/api/v1/tenants/${TENANT_ID}/webhooks" \
  -H "Authorization: Bearer ${TENANT_KEY}" \
  -H "Content-Type: application/json" \
  -d '{"url":"https://hooks.example.com/proagent","events":["task.completed","task.failed","task.canceled","hitl.paused","hitl.resumed","hitl.rejected"]}'
```

The create response includes `secret` once. Later `GET` list/detail
omit it. Verify a delivery with
`proagent_os.harness.webhooks.verify_webhook_signature`. Inspect
attempts at
`GET /api/v1/tenants/{id}/webhooks/{webhook_id}/deliveries`.

Details: [ARCHITECTURE.md](ARCHITECTURE.md).

## 8. Retry-safe task create (`Idempotency-Key`)

Send a stable `Idempotency-Key` when creating a task. A retry with the
same key and the same body returns the original JSON and does not start
a second run. The same key with a different `input` or `output_schema`
returns HTTP 409. A still-running first attempt also returns 409.
Omitting the header keeps the historical non-deduplicated create.

```bash
export PROAGENT_LLM_PROVIDER=mock
export PROAGENT_IDEMPOTENCY_TTL_S=86400

curl -s -D - -X POST http://localhost:8080/api/v1/tasks \
  -H "Authorization: Bearer ${TENANT_KEY}" \
  -H "Content-Type: application/json" \
  -H "Idempotency-Key: acme-create-2026-001" \
  -d '{"input":"Summarize conversion risks from the private KB"}'
```

The first response includes `X-Idempotency-Replayed: false`. Repeat the
same curl: the body matches, `task_id` is unchanged, and
`X-Idempotency-Replayed` is `true`. Keys are 1..255 printable ASCII
characters after trimming. TTL defaults to 24 hours and is clamped to
`[60, 604800]`.

Details: [ARCHITECTURE.md](ARCHITECTURE.md).

## 9. Cancel a running or paused task

`POST /api/v1/tasks/{id}/cancel` requires `task.write`. An optional
`reason` is stripped and capped at 500 characters. An `awaiting_human`
task becomes `canceled` immediately; a later resume or reject returns
HTTP 409. A `running` task records the request and stops at the next
planner, step, LLM, or tool boundary. Repeating cancel on an already
`canceled` task is HTTP 200 with `idempotent: true`. Canceling a
`completed` or `failed` task is HTTP 409.

```bash
export PROAGENT_LLM_PROVIDER=mock

curl -s -X POST "http://localhost:8080/api/v1/tasks/${TASK_ID}/cancel" \
  -H "Authorization: Bearer ${TENANT_KEY}" \
  -H "Content-Type: application/json" \
  -d '{"reason":"operator requested stop"}'
```

Subscribe a webhook to `task.canceled` (or `["*"]`) to receive the
terminal cancel event. SSE `POST /api/v1/tasks/stream` ends with
`task.canceled` when a cooperative cancel finishes the run.

Details: [ARCHITECTURE.md](ARCHITECTURE.md).

## 10. Run a task in the background (`background: true`)

Leave `background` omitted or `false` to keep the historical synchronous
HTTP 200 create. Set `"background": true` to accept the task immediately
with HTTP 202, then poll `GET /api/v1/tasks/{task_id}` until
`completed`, `awaiting_human`, `canceled`, or `failed`. The create
response includes `poll_url`. Concurrent runs are capped by
`PROAGENT_BG_MAX_CONCURRENCY` (default 4). A full queue
(`PROAGENT_BG_MAX_QUEUE`, default 64) returns HTTP 429. The same
`Idempotency-Key` with `background` flipped returns HTTP 409.
`POST /api/v1/tasks/stream` rejects `background: true` with HTTP 422.

```bash
export PROAGENT_LLM_PROVIDER=mock
export PROAGENT_BG_MAX_CONCURRENCY=4
export PROAGENT_BG_MAX_QUEUE=64

curl -s -D - -X POST http://localhost:8080/api/v1/tasks \
  -H "Authorization: Bearer ${TENANT_KEY}" \
  -H "Content-Type: application/json" \
  -d '{"input":"Summarize conversion risks from the private KB","background":true}'
```

The 202 body includes `task_id`, `status: "queued"`, `background: true`,
and `poll_url`. Poll that URL with the same tenant bearer. Cancel a
`queued` or `running` background task with
`POST /api/v1/tasks/{id}/cancel`.

The in-process queue does not survive a restart. Leave
`PROAGENT_BG_RECOVERY_ENABLED` unset or `false` to keep that historical
behavior. Set it to `true` before accepting background work if a crash
must not leave `queued` / `running` tasks stuck: startup requeues work
that never started, leaves `awaiting_human` alone, and fails closed when
re-running could duplicate tool side effects or a HITL execute receipt.
Migration `0033_background_jobs` stores the durable job rows.

```bash
export PROAGENT_BG_RECOVERY_ENABLED=true
```

Details: [ARCHITECTURE.md](ARCHITECTURE.md).

## 11. LLM provider fallback chain and circuit breaker

Leave `PROAGENT_LLM_FALLBACKS_JSON` empty (the default) to keep the
primary client unwrapped. To fail over on timeouts, connection errors,
and HTTP 408 / 429 / 5xx, set an ordered JSON array. Put backup keys
in the process environment and name them with `api_key_env`. Do not
commit keys.

```bash
export PROAGENT_LLM_PROVIDER=openai
export PROAGENT_LLM_BASE_URL=https://api.openai.com/v1
export PROAGENT_LLM_API_KEY=sk-...
export PROAGENT_LLM_MODEL=gpt-4o-mini
export BACKUP_LLM_API_KEY=sk-...
export PROAGENT_LLM_FALLBACKS_JSON='[{"name":"backup-openai","provider":"openai_compat","base_url":"https://backup.example/v1","model":"gpt-4o-mini","api_key_env":"BACKUP_LLM_API_KEY","timeout_s":30}]'
export PROAGENT_LLM_CB_FAILURE_THRESHOLD=3
export PROAGENT_LLM_CB_COOLDOWN_S=30

uvicorn proagent_os.main:app --host 0.0.0.0 --port 8080
```

Auth and schema errors (HTTP 400 / 401 / 403 / 404 / 422) and task
cancellation do not fail over. After three consecutive retryable
failures a target opens for 30 seconds, then allows one half-open
probe. If every circuit is open, the router probes the target whose
cooldown expires first. `GET /health` includes `llm_fallback` with
target name, model, and breaker state only when the chain is
configured. Snapshots never include API keys.

A mock fallback is valid for local drills:

```bash
export PROAGENT_LLM_PROVIDER=mock
export PROAGENT_LLM_FALLBACKS_JSON='[{"name":"local-mock","provider":"mock"}]'
```

Details: [ARCHITECTURE.md](ARCHITECTURE.md).

## 12. Role-based LLM routing

Leave `PROAGENT_LLM_ROLE_MODELS_JSON` empty (the default) to keep
planner, specialist, judge, and synthesizer on the primary client.
To send planning and judging to a cheaper or stronger model, set a
JSON object. A string value clones the primary provider settings.
An object can point a role at another OpenAI-compatible endpoint.
Put keys in the process environment and name them with `api_key_env`.
Do not commit keys.

```bash
export PROAGENT_LLM_PROVIDER=openai
export PROAGENT_LLM_BASE_URL=https://api.openai.com/v1
export PROAGENT_LLM_API_KEY=sk-...
export PROAGENT_LLM_MODEL=gpt-4o-mini
export PROAGENT_LLM_ROLE_MODELS_JSON='{"planner":"gpt-4.1-mini","specialist":"gpt-4.1-mini","judge":{"model":"gpt-4.1-nano","timeout_s":30},"synthesizer":"gpt-4.1"}'

uvicorn proagent_os.main:app --host 0.0.0.0 --port 8080
```

Unconfigured roles use the default client. Invalid JSON, an unknown
role, or a missing `model` raises `ValueError`. `GET /health`
includes `llm_role_routing` with provider and model per role only
when routing is configured. Snapshots never include API keys.

Role routing composes with the fallback chain: when both are set, a
retryable role-target failure fails over to the default client.

A mock map is valid for local drills:

```bash
export PROAGENT_LLM_PROVIDER=mock
export PROAGENT_LLM_ROLE_MODELS_JSON='{"planner":"mock-planner","judge":"mock-judge"}'
```

Details: [ARCHITECTURE.md](ARCHITECTURE.md).

## 13. Per-tenant daily/monthly spend quotas

Quotas are opt-in. A tenant with no quota row stays unlimited, and
`GET /api/v1/tenants/me/usage` still meters finished runs. Set only the
limits you want; omit a field or send `null` to leave that window
unlimited. A non-null limit must be greater than zero.

```bash
curl -s -X PUT http://localhost:8080/api/v1/tenants/me/quota \
  -H "Authorization: Bearer ${TENANT_KEY}" \
  -H "Content-Type: application/json" \
  -d '{"daily_max_tasks":50,"daily_max_tokens":200000,"daily_max_cost_usd":5.0,"monthly_max_tasks":1000,"monthly_max_tokens":4000000,"monthly_max_cost_usd":80.0}'

curl -s http://localhost:8080/api/v1/tenants/me/usage \
  -H "Authorization: Bearer ${TENANT_KEY}"
```

`POST /api/v1/tasks` (sync or `"background": true`) and
`POST /api/v1/tasks/stream` return HTTP 429 with `Retry-After` when a
configured daily or monthly limit is already reached. Raise or delete
the quota, or wait for the UTC window to roll over, then retry. An
`Idempotency-Key` claimed on a 429 create is released so the same key
can succeed later. `tenant_readonly`, `tenant_runner`, and
`tenant_approver` can read usage and quota; only `tenant_operator` can
PUT or DELETE the quota.

```bash
curl -s -X DELETE http://localhost:8080/api/v1/tenants/me/quota \
  -H "Authorization: Bearer ${TENANT_KEY}"
```

Details: [ARCHITECTURE.md](ARCHITECTURE.md).

## 14. Long-term agent memories

Store a named preference, search it, and optionally inject top-K hits into later task prompts. Auto-inject stays off unless you set the flag.

```bash
curl -s -X POST http://localhost:8080/api/v1/memories \
  -H "Authorization: Bearer ${TENANT_KEY}" \
  -H "Content-Type: application/json" \
  -d '{"content":"Prefers concise weekly summaries.","memory_key":"preferred_tone","tags":["tone"],"importance":0.9}'

curl -s "http://localhost:8080/api/v1/memories/search?q=weekly%20summaries&limit=5" \
  -H "Authorization: Bearer ${TENANT_KEY}"
```

```bash
export PROAGENT_MEMORY_AUTO_INJECT=true
export PROAGENT_MEMORY_INJECT_LIMIT=5
export PROAGENT_MEMORY_INJECT_MAX_CHARS=1500
```

`tenant_readonly` can list and search. Create and delete require `task.write`. Session-scoped rows (`"scope":"session"`) need a `session_id` and are visible only to runs that share that session. Builtin tools `memory_save` and `memory_search` use the current tenant and session from the run context.

Details: [MEMORY.md](MEMORY.md).

## 15. Prompt caching and cached-token cost

Caching stays off unless you opt in. Leave `PROAGENT_PROMPT_CACHE_MODE=off`
for strict OpenAI-compatible endpoints that reject unknown fields.

OpenAI automatic prefix caching:

```bash
export PROAGENT_LLM_PROVIDER=openai
export PROAGENT_PROMPT_CACHE_MODE=openai_key
export PROAGENT_PROMPT_CACHE_KEY_PREFIX=prod-
export PROAGENT_LLM_CACHE_READ_MULTIPLIER=0.5
export PROAGENT_LLM_CACHE_WRITE_MULTIPLIER=1.0
```

Anthropic-compatible / LiteLLM / OpenRouter proxies:

```bash
export PROAGENT_LLM_PROVIDER=openai
export PROAGENT_PROMPT_CACHE_MODE=anthropic_ephemeral
export PROAGENT_LLM_CACHE_READ_MULTIPLIER=0.1
export PROAGENT_LLM_CACHE_WRITE_MULTIPLIER=1.25
```

`GET /health` includes non-sensitive `prompt_cache` only when the mode is
not `off`. `GET /api/v1/tenants/me/usage` reports `cached_input_tokens`,
`cache_write_tokens`, and `cache_hit_rate` for the UTC day and month.

```bash
curl -s http://localhost:8080/health
curl -s http://localhost:8080/api/v1/tenants/me/usage \
  -H "Authorization: Bearer ${TENANT_KEY}"
```

Details: [ARCHITECTURE.md](ARCHITECTURE.md).

## 16. Knowledge base FTS5 BM25 and hybrid RRF

Leave `PROAGENT_KB_RETRIEVAL_MODE` unset to keep the historical
`PROAGENT_KB_RETRIEVAL=bm25` path. Set the new variable to rank with the
SQLite FTS5 index and, in `hybrid`, Reciprocal Rank Fusion.

```bash
export PROAGENT_KB_RETRIEVAL_MODE=hybrid
export PROAGENT_KB_RRF_K=60
export PROAGENT_KB_EMBED_BACKEND=stub
```

```bash
curl -s http://localhost:8080/api/v1/kb/search \
  -H "Authorization: Bearer ${TENANT_KEY}" \
  -H "Content-Type: application/json" \
  -d '{"query":"conversion rate","top_k":5,"mode":"hybrid","filters":{"source":"manual","tags":["ops"]}}'
```

Each hit includes the historical fields plus `doc_id`, `snippet`, and
`retrieval_methods` (for example `["bm25","vector"]`). `kb_search` accepts
the same optional `mode` and `filters`. Details: [ARCHITECTURE.md](ARCHITECTURE.md)
and [DATABASE.md](DATABASE.md).

## 17. Named scoped API keys and zero-downtime rotation

The tenant primary key is unchanged. Mint an extra named key with a
least-privilege scope list. The create response includes `api_key` once.
List, rotate, and revoke never return the secret or the hash.

```bash
curl -s -X POST http://localhost:8080/api/v1/tenants/me/keys \
  -H "Authorization: Bearer ${TENANT_KEY}" \
  -H "Content-Type: application/json" \
  -d '{"name":"readonly-ci","scopes":["task.read"],"ttl_s":86400}'
```

Call tenant APIs with that secret as `Authorization: Bearer` or `X-API-Key`.
A key scoped to `["task.read"]` can list tasks, memories, and KB documents,
and receives HTTP 403 on `task.write`, `task.decide`, or key management.

Rotate with a grace window so both keys work until the old `expires_at`:

```bash
curl -s -X POST http://localhost:8080/api/v1/tenants/me/keys/${KEY_ID}/rotate \
  -H "Authorization: Bearer ${TENANT_KEY}" \
  -H "Content-Type: application/json" \
  -d '{"grace_period_s":3600}'
```

`grace_period_s` defaults to `0` (immediate revoke of the old key) and is
clamped to 7 days. `DELETE /api/v1/tenants/me/keys/${KEY_ID}` revokes
immediately. Cross-tenant or missing ids return 404. Details:
[AUTH.md](AUTH.md) and [DATABASE.md](DATABASE.md).

## 18. Per-tenant recurring cron / interval task schedules

Create a tenant-scoped schedule with either a 5-field cron expression or
an interval of at least 60 seconds. Cron is evaluated in the schedule's
IANA timezone (`UTC` by default) and stored as the next UTC `next_run_at`.
The background poller stays off unless you opt in.

```bash
export PROAGENT_SCHEDULER_ENABLED=true
export PROAGENT_SCHEDULER_POLL_SECONDS=15
```

```bash
curl -s -X POST http://localhost:8080/api/v1/schedules \
  -H "Authorization: Bearer ${TENANT_KEY}" \
  -H "Content-Type: application/json" \
  -d '{"name":"weekday-digest","goal":"Summarize overnight tickets","cron_expr":"0 9 * * 1-5","timezone":"Asia/Shanghai","overlap_policy":"skip","max_runs":30}'
```

```bash
curl -s -X POST http://localhost:8080/api/v1/schedules \
  -H "Authorization: Bearer ${TENANT_KEY}" \
  -H "Content-Type: application/json" \
  -d '{"name":"hourly-scan","goal":"Scan KB for stale pages","interval_seconds":3600}'
```

`GET /api/v1/schedules` lists this tenant's rows (`?enabled=true|false`).
`PATCH /api/v1/schedules/{id}` updates cadence fields and recomputes
`next_run_at`. `POST .../pause` and `POST .../resume` disable or re-enable
the row; resume recomputes `next_run_at` from now. `POST .../trigger`
runs immediately (`{"force":true}` ignores overlap skip). Reads require
`task.read`. Writes require `task.write`. Trigger requires `task.run`.
A scoped key with only `task.read` receives HTTP 403 on mutations.
Default `overlap_policy=skip` records `last_status=skipped_overlap` when
`last_task_id` is still active. When `run_count` reaches `max_runs`, the
row is disabled. Fired tasks include `_schedule_id` and `_schedule_name`
in the schedule context. Details: [DATABASE.md](DATABASE.md).

## 19. Opt-in context-isolated sub-agent delegation

Leave `PROAGENT_SUBAGENT_ENABLED=false` (default) to keep the historical specialist tool list. When enabled, specialists may call `delegate_subagent`. The child does not inherit the parent message history.

```bash
export PROAGENT_SUBAGENT_ENABLED=true
export PROAGENT_SUBAGENT_MAX_DEPTH=2
export PROAGENT_SUBAGENT_MAX_CHILDREN_PER_TASK=8
```

The parent tool call looks like:

```json
{"goal": "Extract the refund window from the KB", "context": {"sku": "A-19"}, "role": "researcher"}
```

The parent observation is compact JSON: `child_task_id`, `status`, `summary`/`result`, `usage.total_tokens`, `usage.cost_usd`, `delegation_depth`. Depth or fan-out refusals return `subagent_max_depth_exceeded` or `subagent_max_children_exceeded` without failing the parent run.

```bash
curl -s http://localhost:8080/api/v1/tasks/${TASK_ID}/children \
  -H "Authorization: Bearer ${TENANT_KEY}"

curl -s "http://localhost:8080/api/v1/tasks?top_level_only=true" \
  -H "Authorization: Bearer ${TENANT_KEY}"
```

Reads require `task.read`. Cross-tenant parent ids return 404. Details: [ARCHITECTURE.md](ARCHITECTURE.md) and [DATABASE.md](DATABASE.md).

## 20. Per-tenant versioned prompt registry

Create an immutable version, promote it, preview canary routing, then delete the override to restore the built-in prompt. Names match `[a-zA-Z0-9._-]{1,64}`. Reads require `prompt.read`; writes require `prompt.write`.

```bash
curl -s -X POST http://localhost:8080/api/v1/prompts/planner/versions \
  -H "Authorization: Bearer ${TENANT_KEY}" \
  -H "Content-Type: application/json" \
  -d '{"template":"You are the Planner agent. Prefer short plans.","activate":true}'

curl -s http://localhost:8080/api/v1/prompts \
  -H "Authorization: Bearer ${TENANT_KEY}"

curl -s -X POST http://localhost:8080/api/v1/prompts/planner/versions \
  -H "Authorization: Bearer ${TENANT_KEY}" \
  -H "Content-Type: application/json" \
  -d '{"template":"You are the Planner agent. Canary plan. Keep steps short."}'

curl -s -X PUT http://localhost:8080/api/v1/prompts/planner/canary \
  -H "Authorization: Bearer ${TENANT_KEY}" \
  -H "Content-Type: application/json" \
  -d '{"version":2,"percent":10}'

curl -s -X POST http://localhost:8080/api/v1/prompts/planner/resolve \
  -H "Authorization: Bearer ${TENANT_KEY}" \
  -H "Content-Type: application/json" \
  -d '{"seed":"tsk_preview"}'

curl -s -X POST http://localhost:8080/api/v1/prompts/planner/rollback \
  -H "Authorization: Bearer ${TENANT_KEY}" \
  -H "Content-Type: application/json" \
  -d '{}'

curl -s -X DELETE http://localhost:8080/api/v1/prompts/planner \
  -H "Authorization: Bearer ${TENANT_KEY}"
```

Harness roles that resolve overrides: `planner`, `specialist`, `replan_judge`, `synthesizer`. A task run uses `task_id` as the canary seed. `{{var}}` placeholders are substituted; JSON `{...}` in the template is left unchanged. Details: [ARCHITECTURE.md](ARCHITECTURE.md) and [DATABASE.md](DATABASE.md).

## 21. Per-tenant PII redaction (DLP)

Leave the policy disabled (the default) for historical behavior. Enable it, dry-run a sample, then reset. Reads require `dlp.read`; writes require `dlp.write`. `ip_address` is off unless listed in `detectors`.

```bash
curl -s http://localhost:8080/api/v1/dlp/policy \
  -H "Authorization: Bearer ${TENANT_KEY}"

curl -s -X PUT http://localhost:8080/api/v1/dlp/policy \
  -H "Authorization: Bearer ${TENANT_KEY}" \
  -H "Content-Type: application/json" \
  -d '{"enabled":true,"mode":"redact","detectors":["email","phone","credit_card","ssn","api_key"],"scopes":["llm_input","tool_output","audit_log","webhook"]}'

curl -s -X POST http://localhost:8080/api/v1/dlp/test \
  -H "Authorization: Bearer ${TENANT_KEY}" \
  -H "Content-Type: application/json" \
  -d '{"text":"Contact alice@example.com or 4111111111111111"}'

curl -s -X DELETE http://localhost:8080/api/v1/dlp/policy \
  -H "Authorization: Bearer ${TENANT_KEY}"
```

Modes: `redact`, `pseudonymize`, `warn`, `block`. Audit and webhook surfaces always persist or send irreversible redaction. Details: [ARCHITECTURE.md](ARCHITECTURE.md) and [DATABASE.md](DATABASE.md).

## 22. Per-tenant task feedback and eval export

Record a rating on a finished task, compare active vs canary prompt quality, then export a DLP-safe JSONL dataset. Reads require `feedback.read`; writes require `feedback.write`. Export defaults to `apply_dlp=true`.

```bash
curl -s -X POST http://localhost:8080/api/v1/tasks/${TASK_ID}/feedback \
  -H "Authorization: Bearer ${TENANT_KEY}" \
  -H "Content-Type: application/json" \
  -d '{"rating":5,"thumbs":1,"label":"accurate","comment":"Matches the runbook.","expected_output":"Page on-call with the API 5xx runbook."}'

curl -s http://localhost:8080/api/v1/feedback/summary \
  -H "Authorization: Bearer ${TENANT_KEY}"

curl -s "http://localhost:8080/api/v1/feedback/export?format=eval_jsonl&min_rating=4" \
  -H "Authorization: Bearer ${TENANT_KEY}"

curl -s "http://localhost:8080/api/v1/feedback/export?format=openai_sft&only_with_expected_output=true" \
  -H "Authorization: Bearer ${TENANT_KEY}"

curl -s "http://localhost:8080/api/v1/feedback/export?format=dpo" \
  -H "Authorization: Bearer ${TENANT_KEY}"
```

`eval_jsonl` rows include `task_id`, `goal`/`input`, `actual_output`, `expected_output`, scores, and the prompt-version snapshot. `openai_sft` uses `expected_output` when present, otherwise the task result. `dpo` keeps only rows that have both a golden answer and an actual output. Details: [ARCHITECTURE.md](ARCHITECTURE.md) and [DATABASE.md](DATABASE.md).

## 23. Automated eval runner and prompt regression gate

Create a suite, add or import cases, run it against a pinned prompt version, then compare with a baseline. Reads require `eval.read`; writes require `eval.write`. Mock LLM needs no API key.

```bash
curl -s -X POST http://localhost:8080/api/v1/evals/suites \
  -H "Authorization: Bearer ${TENANT_KEY}" \
  -H "Content-Type: application/json" \
  -d '{"name":"planner regression","prompt_key":"planner","graders":[{"type":"contains","value":"MockLLM"},{"type":"tool_called","tool":"kb_search"}],"thresholds":{"min_pass_rate":0.8,"max_pass_rate_drop":0.05,"max_score_drop":0.05,"max_cost_increase_ratio":1.25}}'

curl -s -X POST http://localhost:8080/api/v1/evals/suites/${SUITE_ID}/cases \
  -H "Authorization: Bearer ${TENANT_KEY}" \
  -H "Content-Type: application/json" \
  -d '{"goal":"Summarize conversion","expected_output":"MockLLM","expected_tools":["kb_search"]}'

curl -s -X POST http://localhost:8080/api/v1/evals/suites/${SUITE_ID}/cases/import-from-feedback \
  -H "Authorization: Bearer ${TENANT_KEY}" \
  -H "Content-Type: application/json" \
  -d '{"min_rating":4,"only_with_expected_output":true}'

curl -s -X POST http://localhost:8080/api/v1/evals/suites/${SUITE_ID}/runs \
  -H "Authorization: Bearer ${TENANT_KEY}" \
  -H "Content-Type: application/json" \
  -d '{"prompt_version":2}'

curl -s -X POST http://localhost:8080/api/v1/evals/suites/${SUITE_ID}/runs \
  -H "Authorization: Bearer ${TENANT_KEY}" \
  -H "Content-Type: application/json" \
  -d '{"prompt_version":3,"baseline_run_id":"'${BASELINE_RUN_ID}'"}'

curl -s http://localhost:8080/api/v1/evals/runs/${RUN_ID}/compare/${BASELINE_RUN_ID} \
  -H "Authorization: Bearer ${TENANT_KEY}"
```

`prompt_version` pins `suite.prompt_key` for that run only and does not change live canary weights. Import applies outbound DLP scrubbing when the tenant policy is enabled. `regression_gate_passed` is false when pass rate, score, or cost miss the suite thresholds versus the baseline. Details: [ARCHITECTURE.md](ARCHITECTURE.md) and [DATABASE.md](DATABASE.md).

## 24. Opt-in exact and semantic response cache

Leave the policy disabled (the default) for historical behavior. Enable exact caching, optionally turn on semantic matching, inspect stats, then invalidate. Reads require `cache.read`; writes require `cache.write`. Pass `X-Bypass-Cache: true` or `"bypass_cache": true` to skip lookup and store for one task.

```bash
curl -s http://localhost:8080/api/v1/cache/policy \
  -H "Authorization: Bearer ${TENANT_KEY}"

curl -s -X PUT http://localhost:8080/api/v1/cache/policy \
  -H "Authorization: Bearer ${TENANT_KEY}" \
  -H "Content-Type: application/json" \
  -d '{"enabled":true,"llm_cache_enabled":true,"tool_cache_enabled":true,"semantic_enabled":false,"similarity_threshold":0.92,"default_ttl_seconds":3600,"max_entries":1000}'

curl -s -X POST http://localhost:8080/api/v1/tasks \
  -H "Authorization: Bearer ${TENANT_KEY}" \
  -H "Content-Type: application/json" \
  -d '{"input":"Summarize conversion"}'

curl -s http://localhost:8080/api/v1/cache/stats \
  -H "Authorization: Bearer ${TENANT_KEY}"

curl -s "http://localhost:8080/api/v1/cache/entries?namespace=llm&limit=20" \
  -H "Authorization: Bearer ${TENANT_KEY}"

curl -s -X POST http://localhost:8080/api/v1/tasks \
  -H "Authorization: Bearer ${TENANT_KEY}" \
  -H "X-Bypass-Cache: true" \
  -H "Content-Type: application/json" \
  -d '{"input":"Summarize conversion"}'

curl -s -X DELETE "http://localhost:8080/api/v1/cache/entries?namespace=llm" \
  -H "Authorization: Bearer ${TENANT_KEY}"
```

HITL-gated, mutating, excluded, and `clock` tools are never served from cache. When tenant DLP is enabled, stored query and payload text are redacted; `block` skips persistence. Enabled task responses include `cache` metadata and `X-Cache: HIT|MISS|SEMANTIC_HIT|BYPASS`. Details: [ARCHITECTURE.md](ARCHITECTURE.md) and [DATABASE.md](DATABASE.md).

## 25. Opt-in A2A protocol server

Leave `PROAGENT_A2A_ENABLED=false` (default) to keep discovery and `/api/v1/a2a` at HTTP 404. When enabled, any A2A client can fetch the public Agent Card and send JSON-RPC with a tenant key.

```bash
export PROAGENT_A2A_ENABLED=true
# optional: export PROAGENT_A2A_PUBLIC_URL=https://agents.example.com
uvicorn proagent_os.main:app --host 0.0.0.0 --port 8080
```

```bash
curl -s http://localhost:8080/.well-known/agent.json

curl -s -X POST http://localhost:8080/api/v1/a2a \
  -H "Authorization: Bearer ${TENANT_KEY}" \
  -H "Content-Type: application/json" \
  -d '{"jsonrpc":"2.0","id":1,"method":"message/send","params":{"message":{"role":"user","messageId":"m1","parts":[{"kind":"text","text":"Summarize conversion risks"}]}}}'
```

`message/send` blocks until the task completes, pauses for HITL (`status.state` `input-required`), or fails. Set `"configuration":{"blocking":false}` to return immediately and poll with `tasks/get`. `message/stream` returns `text/event-stream` JSON-RPC events. Details: [ARCHITECTURE.md](ARCHITECTURE.md) and [AUTH.md](AUTH.md).

## 26. Opt-in MCP Streamable HTTP server

Leave `PROAGENT_MCP_SERVER_ENABLED=false` (default) to keep `POST /api/v1/mcp` at HTTP 404. When enabled, Cursor, Claude Desktop, Claude Code, Windsurf, or a custom orchestrator can attach with a tenant key.

```bash
export PROAGENT_MCP_SERVER_ENABLED=true
uvicorn proagent_os.main:app --host 0.0.0.0 --port 8080
```

Cursor / Claude Desktop `mcp.json` (replace `TENANT_KEY`):

```json
{
  "mcpServers": {
    "proagent-os": {
      "url": "http://localhost:8080/api/v1/mcp",
      "headers": { "Authorization": "Bearer TENANT_KEY" }
    }
  }
}
```

The same endpoint accepts `X-API-Key`. `tools/list` hides tools the key cannot call. A `task.read`-only scoped key can fetch tasks, search the KB, list skills, and recall memories; `proagent_run_task` and `proagent_save_memory` stay unavailable. Details: [ARCHITECTURE.md](ARCHITECTURE.md) and [AUTH.md](AUTH.md).

## 27. Python SDK and `proagent` CLI

Use the typed client or the stdlib CLI against a running server. No extra dependency: both sit on `httpx`. Set `PROAGENT_BASE_URL` and `PROAGENT_API_KEY`, or pass `--base-url` / `--api-key`. The API key is sent as `Authorization: Bearer …` and is omitted from client `repr()` and error text.

```python
from proagent_os import AsyncProAgentClient, ProAgentClient

with ProAgentClient(base_url="http://localhost:8080", api_key=TENANT_KEY) as client:
    client.health()
    task = client.tasks.create(
        "Summarize conversion",
        session_id="sess_acme_1",
        idempotency_key="retry-1",
        bypass_cache=False,
    )
    client.tasks.get(task["task_id"])
    for event in client.tasks.stream("Summarize conversion"):
        print(event.event, event.data)

async with AsyncProAgentClient(api_key=TENANT_KEY) as client:
    await client.evals.run_suite(SUITE_ID, baseline_run_id=BASELINE_RUN_ID)
```

```bash
export PROAGENT_BASE_URL=http://localhost:8080
export PROAGENT_API_KEY="${TENANT_KEY}"

proagent version
proagent health --json
proagent tasks run "Summarize conversion" --session sess_acme_1 --json
proagent tasks decide "$TASK_ID" --approve --reason "ok"
proagent kb search "refund policy" --mode hybrid --top-k 5
proagent cache stats
proagent usage
```

CI eval regression gate (exit `1` when the gate fails):

```bash
proagent evals suites create "planner regression"
# add cases with the SDK or POST /api/v1/evals/suites/{id}/cases
BASELINE=$(proagent --json evals run "$SUITE_ID" | python -c "import json,sys; print(json.load(sys.stdin)['id'])")
proagent evals run "$SUITE_ID" --prompt-version 2 --baseline-run-id "$BASELINE" --fail-on-regression
proagent evals compare "$RUN_ID" "$BASELINE" --fail-on-regression
```

`--fail-on-regression` exits `1` when `regression_gate_passed` is false. With no baseline, a run whose pass rate is below the suite threshold also exits `1`. Missing `PROAGENT_API_KEY` exits `2`. API and network errors exit `1`.

## 28. Opt-in OpenAI-compatible gateway

Leave `PROAGENT_OPENAI_COMPAT_ENABLED=false` (default) to keep `GET /v1/models` and `POST /v1/chat/completions` at HTTP 404. When enabled, any OpenAI SDK, Open WebUI, Cursor custom model, or LiteLLM router can set `base_url` to this process and send a tenant key.

```bash
export PROAGENT_OPENAI_COMPAT_ENABLED=true
uvicorn proagent_os.main:app --host 0.0.0.0 --port 8080
```

```bash
curl -s http://localhost:8080/v1/models \
  -H "Authorization: Bearer ${TENANT_KEY}"

curl -s -X POST http://localhost:8080/v1/chat/completions \
  -H "Authorization: Bearer ${TENANT_KEY}" \
  -H "Content-Type: application/json" \
  -d '{"model":"proagent-default","messages":[{"role":"user","content":"Summarize conversion risks"}]}'
```

Python `openai` SDK drop-in (`pip install openai` is only needed on the client; the server adds no dependency):

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8080/v1", api_key="TENANT_KEY")
print(client.models.list())
completion = client.chat.completions.create(
    model="proagent-default",
    messages=[{"role": "user", "content": "Summarize conversion risks"}],
)
print(completion.choices[0].message.content)
```

`GET /v1/models` requires `task.read`. `POST /v1/chat/completions` requires `task.write` and runs the existing task pipeline, including HITL, DLP, usage metering, and the response cache. Pass `X-ProAgent-Session-Id`, `session_id`, or `user` to keep a session. `X-ProAgent-Bypass-Cache: true` or `"bypass_cache": true` skips the cache. A HITL pause returns an assistant message with `task_id` and `X-ProAgent-Task-Status: awaiting_approval` instead of HTTP 500. Streaming uses standard `chat.completion.chunk` SSE events and ends with `data: [DONE]`.

## 29. Opt-in per-tenant custom HTTP and OpenAPI tools

Default is off: `/api/v1/tools/http` returns HTTP 404. Enable the process flag, then register a GET tool or import an OpenAPI 3.x spec. HTTPS and public addresses are required unless the operator opts into HTTP or private nets.

```bash
export PROAGENT_CUSTOM_HTTP_TOOLS_ENABLED=true
# optional operator gates, both default false:
# export PROAGENT_CUSTOM_HTTP_TOOLS_ALLOW_HTTP=true
# export PROAGENT_CUSTOM_HTTP_TOOLS_ALLOW_PRIVATE_NETS=true

curl -s -X POST http://localhost:8080/api/v1/tools/http \
  -H "Authorization: Bearer TENANT_KEY" \
  -H "Content-Type: application/json" \
  -d '{"name":"weather","method":"GET","url_template":"https://api.example.com/weather/{city}","parameters_schema":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]},"param_locations":{"city":"path"},"secret_headers":{"Authorization":"Bearer REPLACE_ME"}}'

curl -s -X POST http://localhost:8080/api/v1/tools/http/import-openapi \
  -H "Authorization: Bearer TENANT_KEY" \
  -H "Content-Type: application/json" \
  -d '{"spec":{"openapi":"3.0.3","servers":[{"url":"https://api.example.com"}],"paths":{"/status":{"get":{"operationId":"getStatus"}}}},"dry_run":true}'
```

The stored name `weather` is invoked as `http_weather`. List/get responses include `secret_header_names` and omit secret values. POST/PUT/PATCH/DELETE tools default to HITL approval.

## 30. Opt-in inbound webhook event triggers

Default is off: `/api/v1/triggers` and `POST /api/v1/hooks/{trigger_id}` return HTTP 404. Enable the process flag, create a trigger, store the signing secret from the create response, and point GitHub, Stripe, Zendesk, Linear, Alertmanager, Shopify, or a custom app at the hook URL.

```bash
export PROAGENT_EVENT_TRIGGERS_ENABLED=true
export PROAGENT_EVENT_TRIGGERS_MAX_BODY_BYTES=262144
export PROAGENT_EVENT_TRIGGERS_TIMESTAMP_TOLERANCE_SECONDS=300

curl -s -X POST http://localhost:8080/api/v1/triggers \
  -H "Authorization: Bearer ${TENANT_KEY}" \
  -H "Content-Type: application/json" \
  -d '{"name":"github-issues","prompt_template":"Triage issue {{issue.title}} by {{sender.login}}","event_filters":{"action":"opened","issue.state":["open","reopened"]},"session_id_template":"gh-{{repository.name}}-{{issue.number}}","execution_mode":"background"}'
```

The create response includes `signing_secret` and `hook_url` once. Later GET/list omit the secret. Sign the raw body with HMAC-SHA256 and send `X-ProAgent-Signature-256: sha256=<hex>` (or `X-Hub-Signature-256`). Optional `X-Delivery-Id` deduplicates retries. Optional `X-ProAgent-Timestamp` is checked against the replay window. Rotate with `POST /api/v1/triggers/{id}/rotate-secret`. Inspect `GET /api/v1/triggers/{id}/deliveries`. Details: [ARCHITECTURE.md](ARCHITECTURE.md) and [AUTH.md](AUTH.md).

## 31. Prometheus scrape, Kubernetes probes, and SQLite hot backup

Leave `PROAGENT_PROMETHEUS_METRICS_ENABLED=false` and `PROAGENT_ADMIN_OPS_ENABLED=false` (defaults) to keep `/metrics` and `/api/v1/admin/ops/*` at HTTP 404. `GET /health` stays the historical check. Orchestrators should use `/healthz` and `/readyz`.

```bash
export PROAGENT_PROMETHEUS_METRICS_ENABLED=true
# optional scrape token:
# export PROAGENT_PROMETHEUS_METRICS_TOKEN=replace-me
export PROAGENT_ADMIN_OPS_ENABLED=true
# optional: export PROAGENT_BACKUP_DIR=/var/lib/proagent/backups
uvicorn proagent_os.main:app --host 0.0.0.0 --port 8080
```

```bash
curl -s http://localhost:8080/healthz
curl -s http://localhost:8080/readyz
curl -s http://localhost:8080/metrics
# with a token:
# curl -s http://localhost:8080/metrics -H "Authorization: Bearer replace-me"

curl -s -X POST http://localhost:8080/api/v1/admin/ops/db/backup \
  -H "Authorization: Bearer ${PROAGENT_ADMIN_KEY:-dev-admin-key}" \
  -H "Content-Type: application/json" \
  -d '{"filename":"nightly.db"}'

curl -s http://localhost:8080/api/v1/admin/ops/db/backups \
  -H "Authorization: Bearer ${PROAGENT_ADMIN_KEY:-dev-admin-key}"

curl -s -X POST http://localhost:8080/api/v1/admin/ops/db/checkpoint \
  -H "Authorization: Bearer ${PROAGENT_ADMIN_KEY:-dev-admin-key}" \
  -H "Content-Type: application/json" \
  -d '{"mode":"PASSIVE"}'
```

Prometheus scrape config:

```yaml
scrape_configs:
  - job_name: proagent-os
    metrics_path: /metrics
    static_configs:
      - targets: ["proagent-os:8080"]
    # authorization:
    #   credentials: replace-me
```

Kubernetes probes:

```yaml
livenessProbe:
  httpGet:
    path: /healthz
    port: 8080
  periodSeconds: 10
readinessProbe:
  httpGet:
    path: /readyz
    port: 8080
  periodSeconds: 5
```

`/healthz` returns HTTP 503 while the process is draining. `/readyz` also fails when SQLite `SELECT 1` fails or applied migrations do not match this build. Backup filenames must match `^[a-zA-Z0-9._-]{1,120}$` and stay inside the resolved backup directory. `:memory:` databases reject hot backup with HTTP 400.




