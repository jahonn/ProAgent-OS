# ProAgent OS

[![Release v0.1.1](https://img.shields.io/badge/release-v0.1.1-2ea44f)](https://github.com/jahonn/ProAgent-OS/releases/tag/v0.1.1)
[![CI](https://github.com/jahonn/ProAgent-OS/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/jahonn/ProAgent-OS/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/)
[![GitHub issues](https://img.shields.io/github/issues/jahonn/ProAgent-OS)](https://github.com/jahonn/ProAgent-OS/issues)

**Self-hosted, multi-tenant, commercial-ready Agent Harness** in Python, FastAPI, and SQLite. Planner–specialist execution, enterprise HITL, tool guardrails, MCP, and OpenTelemetry-shaped tracing ship in one service. There is no mandatory vendor lock-in: the default `PROAGENT_LLM_PROVIDER=mock` runs offline with no API key, then the same HTTP API talks to any OpenAI-compatible `/v1/chat/completions` endpoint.

**Latest release: [v0.1.1](https://github.com/jahonn/ProAgent-OS/releases/tag/v0.1.1).** [Release notes](docs/RELEASE_NOTES_v0.1.1.md) · [GitHub Releases](https://github.com/jahonn/ProAgent-OS/releases) · [CHANGELOG](CHANGELOG.md) `[Unreleased]` on `main` · `[0.1.1]`.

Ready-to-paste announcement: [docs/ANNOUNCE_v0.1.1.md](docs/ANNOUNCE_v0.1.1.md). Production env/API snippets: [docs/RECIPES.md](docs/RECIPES.md).

**Two offline demos** after the [quick start](#quick-start-mock-llm) install (mock LLM, no API key):

```bash
python scripts/demo.py               # product loop — or: python scripts/demo_support_desk.py
python scripts/demo_ops_incident.py  # on-call runbooks
```

Product name: **ProAgent OS** (`proagent-os`). Original design and code. It is an independent project and is not affiliated with any third-party agent product.

> Status: **early open source**, package `0.1.1`. `main` includes the production harness capabilities below. Remaining gaps (SQLite single-writer, OIDC sketch, no payment provider) are listed under [Roadmap](#roadmap). Read [issue #2](https://github.com/jahonn/ProAgent-OS/issues/2) before a multi-node SaaS deploy.

**Scan:** [Who it is for](#who-it-is-for) · [Production capabilities](#production-harness-capabilities) · [Quick start](#quick-start-mock-llm) · [Python SDK and CLI](#python-sdk-and-cli) · [Recipes](#copy-pasteable-production-snippets) · [Positioning](#positioning) · [Architecture](#architecture) · [Retrieval](#retrieval-modes) · [Roadmap](#roadmap)

## Who it is for

- Product teams packaging a vertical agent (support, sales, ops research) who want tenants, a private KB, and an approval inbox in one service.
- Engineers who want an offline mock run first, then the same HTTP API against any OpenAI-compatible `/v1/chat/completions` endpoint.
- Builders who will add a vertical pack (`verticals/<name>/` agents and skills) without editing the harness.
- Early adopters who can live with one SQLite file, stub embeddings, and an executor that is off, a local noop, or one configured webhook.

## Production Harness Capabilities

These capabilities are on current `main`. Defaults stay conservative so mock demos and CI remain offline. Copy-pasteable env and API snippets: [docs/RECIPES.md](docs/RECIPES.md). Loop and module map: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

| Pillar | Shipped on `main` |
|--------|-------------------|
| **1. Execution & Planning** | Per-tenant versioned prompt registry (`/api/v1/prompts`): immutable versions, promote/rollback, and deterministic canary rollout. Undeployed tenants keep the built-in planner/specialist/judge/synthesizer prompts. Opt-in context-isolated sub-agent delegation: `PROAGENT_SUBAGENT_ENABLED` (default `false`) registers `delegate_subagent`. Children get a fresh conversation; parents receive a compact result. Depth and fan-out caps: `PROAGENT_SUBAGENT_MAX_DEPTH` (default 2) and `PROAGENT_SUBAGENT_MAX_CHILDREN_PER_TASK` (default 8). DAG topological execution in `proagent_os/harness/dag.py` (optional plan `id` / `depends_on`). Opt-in Kahn parallel waves: `PROAGENT_DAG_MAX_CONCURRENCY` (default `1` = sequential). Selective replan step reuse. Optional LLM sufficiency judge: `PROAGENT_REPLAN_JUDGE=llm` (default `heuristic`). Per-run token/cost budgets: `PROAGENT_RUN_MAX_TOKENS` / `PROAGENT_RUN_MAX_COST_USD` (default `0` / `0.0` = unlimited). Opt-in structured JSON Schema task output: `output_schema` on `POST /api/v1/tasks` and `POST /api/v1/tasks/stream`, with bounded repair (`PROAGENT_STRUCTURED_OUTPUT_MAX_RETRIES`, default 2). Stripe-style `Idempotency-Key` on `POST /api/v1/tasks` so a retry after timeout or 502 replays the original create response (`PROAGENT_IDEMPOTENCY_TTL_S`, default 86400). Opt-in background execution: `"background": true` returns HTTP 202 and runs on a bounded queue (`PROAGENT_BG_MAX_CONCURRENCY`, default 4; `PROAGENT_BG_MAX_QUEUE`, default 64). Opt-in LLM fallback chain with a per-target circuit breaker (`PROAGENT_LLM_FALLBACKS_JSON`, `PROAGENT_LLM_CB_FAILURE_THRESHOLD`, `PROAGENT_LLM_CB_COOLDOWN_S`; empty JSON leaves the primary client unwrapped). Opt-in role-based LLM routing (`PROAGENT_LLM_ROLE_MODELS_JSON`) for `planner` / `specialist` / `judge` / `synthesizer`; empty JSON leaves every stage on the default client. Opt-in prompt caching (`PROAGENT_PROMPT_CACHE_MODE=off|openai_key|anthropic_ephemeral`, default `off`) plus cached-token usage and discounted cost (`PROAGENT_LLM_CACHE_READ_MULTIPLIER`, default `0.5`; `PROAGENT_LLM_CACHE_WRITE_MULTIPLIER`, default `1.0`). Boundary-aware per-tenant context compaction: `PROAGENT_CONTEXT_COMPACT_*` and `PUT /api/v1/tenants/{id}/context-policy`. Optional `tiktoken` counting falls back to the character heuristic. |
| **2. Enterprise HITL & Multi-Tenancy** | Per-tool and per-tenant approval policies: `PROAGENT_TOOL_APPROVAL_REQUIRED` and `tenant_approval_policies` via `GET`/`PUT`/`DELETE /api/v1/tenants/{id}/approval-policy`. Typed action dry-run previews (`ActionPreview`, `hitl_action_preview`). 3-tier approval grants on `POST /api/v1/tasks/{id}/resume`: `scope` `once` \| `run` \| `session`, with bounded TTL (`PROAGENT_HITL_SESSION_GRANT_TTL_S`) and revocation (`GET`/`DELETE /api/v1/sessions/{session_id}/approval-grants`). Full specialist message-history checkpoint/replay on resume (`specialist_messages` in `hitl_checkpoint_json`). Cross-process run leases and monotonic fencing tokens (`hitl_run_leases`, `PROAGENT_HITL_LEASE_TTL_S`). `task.decide` RBAC. Durable task and policy audit log (`task_audit_events`, `GET /api/v1/tasks/{id}/audit`, `GET /api/v1/tenants/{id}/audit`). Opt-in per-tenant signed outbound lifecycle webhooks (`tenant_webhooks`, `GET`/`POST`/`DELETE /api/v1/tenants/{id}/webhooks`) for `task.completed`, `task.failed`, `hitl.paused`, `hitl.resumed`, and `hitl.rejected`. Opt-in inbound webhook event triggers (`PROAGENT_EVENT_TRIGGERS_ENABLED`, default `false`): `POST /api/v1/hooks/{trigger_id}` verifies HMAC-SHA256, filters, deduplicates, DLP-scrubs, and dispatches a ProAgent task. |
| **3. Tool Safety & Guardrails** | OpenAI `strict: true` tool schemas (`PROAGENT_LLM_STRICT_TOOLS`) and pre-invocation argument validation (`PROAGENT_TOOL_VALIDATE_ARGS`, also on when strict tools are enabled). Per-tool execution timeouts (`PROAGENT_TOOL_TIMEOUT_S`, `PROAGENT_TOOL_TIMEOUTS`). Per-tool/per-tenant rate limits (`PROAGENT_TOOL_RATE_LIMITS`). Pluggable pre/post tool guardrail hooks (`GuardrailEngine` in `proagent_os/harness/guardrails.py`): `PROAGENT_TOOL_DENY_PATTERNS`, `PROAGENT_TOOL_ARG_DENY_REGEX`, `PROAGENT_TOOL_OUTPUT_REDACT_PATTERNS`, `PROAGENT_TOOL_REDACT_SECRETS`. Mid-batch `deny` / `require_approval` interrupts reuse the HITL pause path. Opt-in per-tenant DLP (`GET`/`PUT`/`DELETE /api/v1/dlp/policy`, `POST /api/v1/dlp/test`): stdlib PII/secret detectors, `redact` / `pseudonymize` / `warn` / `block`, and scrubbing of LLM input, tool output, audit logs, and webhooks. Disabled by default. Opt-in per-tenant custom HTTP / OpenAPI 3.x tools (`PROAGENT_CUSTOM_HTTP_TOOLS_ENABLED`, default `false`): `/api/v1/tools/http` CRUD plus OpenAPI import, SSRF / HTTPS defaults, secret-header redaction, and HITL on mutating methods. |
| **4. MCP Integration** | Opt-in stdio and Streamable HTTP MCP client (`PROAGENT_MCP_ENABLED`, `PROAGENT_MCP_SERVERS`) with SSRF / DNS-rebinding defense. Per-tenant isolated Streamable HTTP MCP servers (`tenant_mcp_servers`, `GET /api/v1/tenants/{id}/mcp-servers`, `PUT`/`DELETE /api/v1/tenants/{id}/mcp-servers/{server_name}`). Private hosts stay blocked unless `PROAGENT_MCP_HTTP_ALLOW_PRIVATE_HOSTS=true`. Opt-in MCP Streamable HTTP server (`PROAGENT_MCP_SERVER_ENABLED`, default `false`): `POST /api/v1/mcp` so Cursor, Claude Desktop, Claude Code, Windsurf, or a custom orchestrator can call tenant-scoped tools and resources. Opt-in A2A protocol server (`PROAGENT_A2A_ENABLED`, default `false`): public Agent Card at `/.well-known/agent.json` and JSON-RPC `POST /api/v1/a2a` so other agents can discover and invoke ProAgent OS tasks. Opt-in OpenAI-compatible gateway (`PROAGENT_OPENAI_COMPAT_ENABLED`, default `false`): `GET /v1/models` and `POST /v1/chat/completions` so an OpenAI SDK, Open WebUI, Cursor, or LiteLLM router can point `base_url` at ProAgent OS. |
| **5. Observability & Evaluation** | Opt-in Prometheus `/metrics` (`PROAGENT_PROMETHEUS_METRICS_ENABLED`, default `false`), Kubernetes `/healthz` and `/readyz` probes, and opt-in SQLite hot backup / WAL checkpoint (`PROAGENT_ADMIN_OPS_ENABLED`). Structured run replay bundle export (`GET /api/v1/tasks/{id}/replay`) and offline tool-stub eval (`python -m proagent_os.harness.replay`, `proagent_os/harness/replay.py`). Per-tenant task feedback (`POST/GET /api/v1/tasks/{id}/feedback`, `GET /api/v1/feedback/summary`, `GET /api/v1/feedback/export`) records ratings, thumbs, labels, and golden corrections, snapshots the prompt version/channel that ran, and exports DLP-safe `eval_jsonl` / `openai_sft` / `dpo` JSONL. Automated eval suites (`/api/v1/evals`) run stored cases through the orchestrator, score them with deterministic graders plus optional `llm_judge`, pin a prompt version without changing canary weights, import DLP-scrubbed cases from feedback, and apply a baseline regression gate. Opt-in per-tenant exact and semantic response / tool-result cache (`/api/v1/cache`, `PROAGENT_RESPONSE_CACHE_ENABLED`, default `false`): SHA-256 exact keys, stdlib cosine semantic lookup, DLP-safe persistence, TTL/LRU eviction, and `X-Cache` metadata. Real-time SSE task execution stream (`POST /api/v1/tasks/stream`, `text/event-stream`) with typed lifecycle events. Zero-dependency OpenTelemetry GenAI semantic-convention tracing (`invoke_agent`, `chat`, `execute_tool`, W3C `traceparent`) and OTLP/HTTP JSON export (`PROAGENT_OTEL_EXPORTER=otlp_http`, `PROAGENT_OTEL_ENDPOINT`) to collectors that accept JSON, including Jaeger, Grafana Tempo, and Langfuse. Phoenix's documented HTTP intake is protobuf; put an OpenTelemetry Collector in front. Optional SDK extra remains available. Opt-in per-tenant daily/monthly token, USD, and task quotas (`GET /api/v1/tenants/me/usage`, `GET`/`PUT`/`DELETE /api/v1/tenants/me/quota`); a reached limit returns HTTP 429 with `Retry-After` on task create and stream. Cached-token usage (`cached_input_tokens`, `cache_write_tokens`, `cache_hit_rate`) is included in run budgets, tenant usage, OTel GenAI spans, and replay export. |

CI on `main`: `pytest -q` with `PROAGENT_LLM_PROVIDER=mock` reports **827 passed, 2 skipped** on Python 3.11 and 3.12.

## Quick start (mock LLM)

Mock LLM, no API keys. Either offline script below is a one-minute path to a green run. Step-by-step output is in [docs/DEMO.md](docs/DEMO.md).

[![ProAgent OS mock demo](docs/demo.svg)](docs/DEMO.md)

Recorded with `PROAGENT_LLM_PROVIDER=mock` (no API key): `python scripts/demo.py`, a short `python scripts/demo_support_desk.py` beat, then `python scripts/demo_ops_incident.py`. Same session: [`docs/demo.cast`](docs/demo.cast) (`asciinema play docs/demo.cast`). Re-record with `python scripts/record_demo.py`.

```bash
git clone https://github.com/jahonn/ProAgent-OS.git
cd ProAgent-OS
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e .

python scripts/demo.py                 # product loop → data/demo.db (gitignored)
python scripts/demo_ops_incident.py    # on-call runbooks → data/demo_ops_incident.db
# support policies, same mock provider: python scripts/demo_support_desk.py
```

`python scripts/demo.py` should show a completed task, a recommendation titled `Conversion below 2.5% target` that the default noop executor marks executed, and a dashboard snapshot. Ids change every run. The demo tenant key is `pk_demo_acme_analytics`.

`python scripts/demo_ops_incident.py` ingests the Harborline runbooks, cites **API 5xx Runbook**, and approves **Page on-call: API 5xx runbook matches** through the noop executor. Nobody is paged. Tenant key `pk_demo_harborline_oncall`. Details: [verticals/ops_incident/README.md](verticals/ops_incident/README.md).

Serve that same database (the demo key lives in `data/demo.db`, not in a fresh file):

```bash
export PROAGENT_ADMIN_KEY=dev-admin-key
export PROAGENT_LLM_PROVIDER=mock
export PROAGENT_DB_PATH=./data/demo.db
uvicorn proagent_os.main:app --host 0.0.0.0 --port 8080

# optional proactive worker (separate process, same DB)
python -m proagent_os.worker
```

Open http://localhost:8080 and paste `pk_demo_acme_analytics`. On the task console, **Run mock approval** pauses a mock run at `awaiting_human` (no network). Resume and Reject show for that tenant operator key, and execute receipts list tool name and status only. See [docs/DEMO.md](docs/DEMO.md). API docs: http://localhost:8080/docs. OpenAPI `info.version` is `proagent_os.__version__`, the same value as `GET /health`.

To start from an empty database instead, set `PROAGENT_DB_PATH=./data/proagent.db` and create a tenant:

```bash
curl -s -X POST http://localhost:8080/api/v1/tenants \
  -H "Authorization: Bearer dev-admin-key" \
  -H "Content-Type: application/json" \
  -d '{"name":"Acme","goals":"Grow conversion","tone":"concise"}'
```

Use the returned `api_key` as `Authorization: Bearer …` for tenant APIs.

## Python SDK and CLI

The package ships a typed client and a `proagent` CLI. Both use the existing `httpx` dependency and send `Authorization: Bearer <api_key>`. Defaults: `PROAGENT_BASE_URL` or `http://127.0.0.1:8000`, `PROAGENT_API_KEY`, timeout `30` seconds.

```python
from proagent_os import ProAgentClient

with ProAgentClient(api_key="TENANT_KEY") as client:
    print(client.health())
    task = client.tasks.create("Summarize conversion risks from the private KB")
    print(task.get("task_id") or task.get("id"), task.get("status"))
    for event in client.tasks.stream("Summarize conversion risks from the private KB"):
        print(event.event, event.data)
```

```python
from proagent_os import AsyncProAgentClient

async with AsyncProAgentClient(api_key="TENANT_KEY") as client:
    suites = await client.evals.list_suites()
```

```bash
export PROAGENT_BASE_URL=http://127.0.0.1:8080
export PROAGENT_API_KEY=TENANT_KEY

proagent health
proagent tasks run "Summarize conversion" --json
proagent evals run "$SUITE_ID" --baseline-run-id "$BASELINE_RUN_ID" --fail-on-regression
```

CI regression gate: create a suite, record a baseline run, then fail the job when the gate misses.

```bash
# After `proagent evals suites create` and adding cases:
BASELINE=$(proagent --json evals run "$SUITE_ID" | python -c "import json,sys; print(json.load(sys.stdin)['id'])")
proagent evals run "$SUITE_ID" --baseline-run-id "$BASELINE" --fail-on-regression
# exit 0 when regression_gate_passed is true; exit 1 on regression or API error; exit 2 on missing config
```

`proagent evals compare "$RUN_ID" "$BASELINE_RUN_ID" --fail-on-regression` uses the same exit codes. Full operator notes: [docs/RECIPES.md](docs/RECIPES.md).

## Copy-pasteable Production Snippets

Ten operator recipes, verified against `proagent_os/config.py` and the FastAPI routes. Full copy-paste blocks: [docs/RECIPES.md](docs/RECIPES.md).

1. **Guardrails + 3-tier HITL** — `PROAGENT_TOOL_REDACT_SECRETS=true`, `PROAGENT_TOOL_APPROVAL_REQUIRED=clock` (mock-verifiable), then `POST /api/v1/tasks/{id}/resume` with `scope` `once` \| `run` \| `session`. Builtin `request_run_approval` is never granted.
2. **Parallel DAG waves + per-run cost budgets** — `PROAGENT_DAG_MAX_CONCURRENCY`, `PROAGENT_RUN_MAX_TOKENS`, `PROAGENT_RUN_MAX_COST_USD`, optional `PROAGENT_REPLAN_JUDGE=llm`. Parallel waves need plan `id` / `depends_on`.
3. **OTLP/HTTP JSON collector** — `PROAGENT_OTEL_EXPORTER=otlp_http` and `PROAGENT_OTEL_ENDPOINT` (full traces URL). No `otel` extra required.
4. **Replay bundle + offline tool-stub eval** — `GET /api/v1/tasks/{id}/replay` then `python -m proagent_os.harness.replay bundle.json`. Use a completed ungated run; offline replay does not inject the original HITL resume.
5. **Retry-safe task create** — send `Idempotency-Key` on `POST /api/v1/tasks`. A retry with the same key and body replays the original JSON (`X-Idempotency-Replayed: true`) and does not start a second run. TTL is `PROAGENT_IDEMPOTENCY_TTL_S` (default 86400).
6. **LLM fallback chain** — set `PROAGENT_LLM_FALLBACKS_JSON` to an ordered array of backup targets. Retryable errors fail over; a per-target circuit breaker opens after `PROAGENT_LLM_CB_FAILURE_THRESHOLD` consecutive failures. Empty JSON keeps the primary client unwrapped.
7. **Background task create** — `POST /api/v1/tasks` with `"background": true` returns HTTP 202, `status: "queued"`, and `poll_url`. Poll `GET /api/v1/tasks/{id}` until the run finishes. Defaults stay synchronous HTTP 200. Queue bounds: `PROAGENT_BG_MAX_CONCURRENCY` / `PROAGENT_BG_MAX_QUEUE`. Opt-in restart recovery: `PROAGENT_BG_RECOVERY_ENABLED` (default `false`).
8. **Per-tenant spend quotas** — `PUT /api/v1/tenants/me/quota` sets optional daily/monthly token, USD, and task limits. `GET /api/v1/tenants/me/usage` meters finished runs even when no quota is configured. A reached limit returns HTTP 429 with `Retry-After` on `POST /api/v1/tasks` and `POST /api/v1/tasks/stream`.
9. **Role-based LLM routing** — set `PROAGENT_LLM_ROLE_MODELS_JSON` to send `planner`, `specialist`, `judge`, and `synthesizer` to different models. Empty JSON keeps every stage on the default client. Combines with `PROAGENT_LLM_FALLBACKS_JSON`.
10. **Prometheus scrape + Kubernetes probes** — `PROAGENT_PROMETHEUS_METRICS_ENABLED=true` exposes `GET /metrics`. Point liveness at `/healthz` and readiness at `/readyz`. Optional `PROAGENT_ADMIN_OPS_ENABLED=true` adds SQLite hot backup and WAL checkpoint under `/api/v1/admin/ops/db/*`.

## Positioning

ProAgent OS is a runnable product harness: private KB, proactive human-in-the-loop, an outcome log, and FastAPI tenants. LangChain-style libraries and CrewAI-style crews are toolkits for assembling agent behavior; you bring the product shell. Pick the toolkit when you want that composability.

| | ProAgent OS | LangChain-style libraries | CrewAI-style crews |
|---|---|---|---|
| What you run | A harness: API, worker, console, SQLite | A library of chains, tools, retrievers, and graphs | A library of role-based agents, tasks, and crews |
| Agent shape | Planner → specialists (native tool calls) → aggregator | The graph or chain you compose | The crew and tasks you define |
| Knowledge | Per-tenant KB. BM25 by default; optional offline hybrid stub | Retrievers and stores you connect | Knowledge sources you attach |
| Proactive HITL | Interval monitors file recommendations; approve can run a noop or one configured webhook | Human-input steps you add to your graph | Human-input steps you add to your crew or flow |
| Task-run HITL | Pause to `awaiting_human`; approve runs the gated tool once, then continues mid-loop when checkpointed; resume `scope` is `once` (default), `run`, or `session` (TTL-bounded, revocable); reject cancels without running it | Interrupt / human-in-the-loop nodes you wire | Human-input / approval steps you add |
| Session compaction | Stub: summarize older turns, keep last N raw (`PROAGENT_COMPACTION_*`). Specialist-loop compaction is a separate opt-in pass (`PROAGENT_CONTEXT_COMPACT_*`). Long-term tenant/session memories (`agent_memories`, `/api/v1/memories`, `memory_search` / `memory_save`); opt-in prompt recall via `PROAGENT_MEMORY_AUTO_INJECT` | Session / thread memory you configure | Memory / context window tools you add |
| Plan-and-replan | Optional outer replan after specialists (`PROAGENT_REPLAN_*`, default off); DAG `id` / `depends_on` execution; opt-in parallel waves; optional LLM sufficiency judge; per-run token/cost budgets | Plan-and-execute / replan nodes you wire | Crew replanning you add |
| Outcome loop | `record_outcome` stores a metric and nudges a skill weight | Evaluation in the tools you place around the library | Evaluation in the tools you place around the library |
| Run replay | `GET /api/v1/tasks/{id}/replay` exports a redacted bundle; `python -m proagent_os.harness.replay` re-runs it offline with recorded tool stubs | Trace export and fixture replay you add around the library | Trace export and fixture replay you add around the crew |
| Tenancy | FastAPI `/api/v1` and one Bearer API key per tenant | Your service owns auth and tenancy | Your service owns auth and tenancy |
| This tree | Package `0.1.1`. `main` ships the harness capabilities above. Approve can run a noop or a configured webhook. It does not run action code. SQLite remains a single-writer file | Large ecosystem; production shape is yours | Large ecosystem; production shape is yours |

## Architecture

Harness loop phases, industry mapping, DAG waves, task-run HITL mid-loop resume, session grants, guardrails, session/context compaction, tool schema hardening, opt-in OpenAI `strict: true` tool schemas, plan-and-replan, structured run replay export, offline tool-stub eval, and stub vs planned hooks: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) (`LoopPhase` / `tool_trajectory` / `hitl` / `compaction` / `replan` / `replay` / `dag` / `guardrails` in `proagent_os/harness/`). Golden-task / ordered-subset trajectory CI stub: [docs/EVAL.md](docs/EVAL.md). Conversation compaction knobs and long-term agent memories: [docs/MEMORY.md](docs/MEMORY.md). Tool JSON-schema validation, opt-in strict tool schemas (`PROAGENT_LLM_STRICT_TOOLS`, default off), and the opt-in MCP client (`PROAGENT_MCP_ENABLED`, default off; stdio and Streamable HTTP): [docs/TOOLS.md](docs/TOOLS.md). Operator snippets: [docs/RECIPES.md](docs/RECIPES.md).

Planner and aggregator stay text-only. Specialists call tools natively, for up to `PROAGENT_MAX_TOOL_ROUNDS` rounds (JSON-in-content is still accepted). Opt-in boundary-aware context compaction (`PROAGENT_CONTEXT_COMPACT_MAX_CHARS`, default `0` = off) can prune old bulky tool results and fold older tool-call groups while keeping `assistant`/`tool` pairing intact. A tenant may override the budget with `PUT /api/v1/tenants/{id}/context-policy`. Optional `tiktoken` counting falls back to the character heuristic.

```mermaid
flowchart TB
  client["Client: API key or web console"] --> api["FastAPI /api/v1"]

  subgraph harness ["Agent harness"]
    planner["Planner"] --> specialists["Specialists: researcher, analyst, vertical"]
    specialists -->|"optional REPLAN"| planner
    specialists --> aggregator["Aggregator"]
  end

  api --> planner
  brand["Tenant brand context"] --> planner
  brand --> specialists
  specialists --> tools["Tools: kb_search, http_fetch, file_read, clock, emit_recommendation"]
  tools --> kb[("Private KB")]
  aggregator --> traces[("SQLite tasks and traces")]

  subgraph hitl ["Proactive loop"]
    worker["APScheduler worker"] --> monitors["Monitors: kb_change, metric_stub, data_source"]
    monitors --> inbox["Recommendation inbox"]
    inbox --> human["Human approve or reject"]
    human --> executor["Executor: off, noop, or webhook"]
  end

  kb --> monitors
  executor --> metrics["record_outcome"]
  metrics --> learning["Skill-weight nudge and tenant memory"]
```

**Built-in tools:** `http_fetch` · `file_read` · `kb_search` · `memory_search` · `memory_save` · `clock` · `emit_recommendation` · `request_run_approval`

MCP tools stay off unless `PROAGENT_MCP_ENABLED=true`. Discovered tools join the same registry as `mcp_{server}_{tool}` and run only when a specialist lists that name. The default mock path does not start a server or open an HTTP session. Per-tenant Streamable HTTP servers (`tenant_mcp_servers`) overlay isolated sessions on a run without mutating the global registry. Per-tenant custom HTTP / OpenAPI tools stay off unless `PROAGENT_CUSTOM_HTTP_TOOLS_ENABLED=true`; stored names run as `http_<name>`. See [docs/TOOLS.md](docs/TOOLS.md).

A2A stays off unless `PROAGENT_A2A_ENABLED=true`. Discovery cards never include tenant secrets. JSON-RPC calls reuse tenant auth, `task.write` / `task.read` RBAC, quotas, DLP, and the prompt registry. See [docs/RECIPES.md](docs/RECIPES.md).

The MCP Streamable HTTP server stays off unless `PROAGENT_MCP_SERVER_ENABLED=true`. When enabled, `POST /api/v1/mcp` accepts tenant Bearer or `X-API-Key` auth and exposes `proagent_run_task`, `proagent_get_task`, `proagent_search_kb`, `proagent_list_skills`, `proagent_recall_memory`, and `proagent_save_memory`, plus `proagent://skills` and `proagent://kb/documents` resources. `tools/list` advertises only tools the caller may invoke. See [docs/RECIPES.md](docs/RECIPES.md).

The OpenAI-compatible gateway stays off unless `PROAGENT_OPENAI_COMPAT_ENABLED=true`. When enabled, `GET /v1/models` and `POST /v1/chat/completions` accept a tenant Bearer or `X-API-Key` and run the same task pipeline (auth, RBAC, scoped keys, RAG/KB, tools, HITL, DLP, prompt registry, usage metering, response cache). See [docs/RECIPES.md](docs/RECIPES.md).

**Core agents:** `planner` · `researcher` · `analyst` · `aggregator` (plus agents merged from `verticals/*/agents/`)

## Features

| Layer | On `main` |
|-------|-------------|
| **Agent harness** | Planner → specialists → aggregator. YAML registry. Native OpenAI-style tool calls (multi-round). DAG execution and opt-in parallel waves. SQLite tasks and traces. Structured replay export and an offline tool-stub eval harness. |
| **Professional** | Ingest URL/HTML and md/txt/html/pdf (PDF is best-effort). BM25, plus an optional offline hybrid stub. Brand context and skill packs. Opt-in MCP client and per-tenant Streamable HTTP MCP servers. |
| **Proactive** | Interval monitors (`kb_change`, `metric_stub`, `data_source`). Recommendation inbox. Approve/reject API. APScheduler worker. Approve can run a noop or webhook executor and writes `recommendation_audit`. |
| **HITL / safety** | 3-tier approval grants, action previews, specialist checkpoints, run leases, `task.decide` RBAC, durable audit log, tool timeouts, rate limits, and `GuardrailEngine` hooks. |
| **Profitable** | `record_outcome`. Skill-weight nudges and tenant-memory feedback (a score nudge, not a trained policy). Dashboard API. |
| **Commercial surface** | FastAPI `/api/v1`, one Bearer API key per tenant (rotate and revoke), in-process rate-limit stub, web console, Docker Compose. Zero-dependency GenAI tracing is opt-in. |

## Real LLM (OpenAI-compatible)

Any OpenAI-compatible `/v1/chat/completions` endpoint works (OpenAI, Xiaomi Mimo Token Plan, DeepSeek, vLLM, and others).

```bash
cp .env.example .env
# edit .env — never commit it

export PROAGENT_LLM_PROVIDER=openai
export PROAGENT_LLM_BASE_URL=https://api.openai.com/v1   # or your /v1 endpoint
export PROAGENT_LLM_API_KEY=sk-...
export PROAGENT_LLM_MODEL=gpt-4o-mini
export PROAGENT_MAX_TOOL_ROUNDS=8

python scripts/demo_live.py   # prints multi-round tool traces
```

Optional failover: set `PROAGENT_LLM_FALLBACKS_JSON` to an ordered JSON
array of backup targets (`openai_compat` or `mock`). Retryable timeouts,
connection errors, and HTTP 408 / 429 / 5xx move to the next target.
A per-target circuit breaker (`PROAGENT_LLM_CB_FAILURE_THRESHOLD`,
`PROAGENT_LLM_CB_COOLDOWN_S`) skips a target that keeps failing. Leave
the JSON empty to keep the primary client unwrapped. Backup keys belong
in the environment (`api_key_env`); never commit them. See
[docs/RECIPES.md](docs/RECIPES.md).

Optional role routing: set `PROAGENT_LLM_ROLE_MODELS_JSON` to a JSON
object that maps `planner`, `specialist`, `judge`, and/or
`synthesizer` to a model id or a target object. Leave it empty to
keep every harness stage on the default client. See
[docs/RECIPES.md](docs/RECIPES.md).

## Docker Compose

```bash
export PROAGENT_ADMIN_KEY=dev-admin-key
docker compose up --build
```

- API/UI: http://localhost:8080
- Services: `api` + `worker` sharing a SQLite volume. Startup applies schema migrations on that file.
- This path starts a fresh database volume. Create a tenant with the curl above; it does not load `data/demo.db`.
- Backup and restore: [docs/DATABASE.md](docs/DATABASE.md).

## Environment variables

| Variable | Default | Meaning |
|----------|---------|---------|
| `PROAGENT_ADMIN_KEY` | `dev-admin-key` | Bootstrap / list tenants. Also mints a replacement key after revoke |
| `PROAGENT_AUTH_MODE` | `api_key` | `api_key` (default) or `oidc` (sketch; no identity-provider call). See [docs/AUTH.md](docs/AUTH.md) |
| `PROAGENT_OIDC_ISSUER` | empty | Issuer URL. Required only when `PROAGENT_AUTH_MODE=oidc`. Matched against JWT `iss` |
| `PROAGENT_OIDC_AUDIENCE` | empty | Expected JWT `aud`. Required only for `oidc` |
| `PROAGENT_OIDC_CLIENT_ID` | empty | Public OAuth client id for a future code flow. Required only for `oidc`. Not a secret |
| `PROAGENT_RATE_LIMIT_ENABLED` | `true` | In-process fixed window on `/api/v1`. `false` turns it off |
| `PROAGENT_RATE_LIMIT_REQUESTS` | `120` | Requests allowed per window, per bucket |
| `PROAGENT_RATE_LIMIT_WINDOW_SECONDS` | `60` | Fixed window length in seconds |
| `PROAGENT_DB_PATH` | `./data/proagent.db` | SQLite path |
| `PROAGENT_LLM_PROVIDER` | `mock` | `mock` or `openai` (OpenAI-compatible) |
| `PROAGENT_LLM_BASE_URL` | `https://api.openai.com/v1` | Compatible `/v1` base |
| `PROAGENT_LLM_API_KEY` | empty | Bearer token; empty → mock fallback |
| `PROAGENT_LLM_MODEL` | `gpt-4o-mini` | Model id |
| `PROAGENT_LLM_STRICT_TOOLS` | `false` | Opt-in OpenAI `strict: true` on compatible function tools ([TOOLS.md](docs/TOOLS.md)) |
| `PROAGENT_MAX_TOOL_ROUNDS` | `8` | Max tool rounds per specialist |
| `PROAGENT_CONTEXT_COMPACT_ENABLED` | `false` | Explicit specialist-loop compaction enable flag. A positive `MAX_CHARS` or `MAX_TOKENS` still enables the pass ([ARCHITECTURE.md](docs/ARCHITECTURE.md)) |
| `PROAGENT_CONTEXT_COMPACT_MAX_CHARS` | `0` | Opt-in specialist-loop context budget. `0` disables compaction unless a token budget or tenant override is set ([ARCHITECTURE.md](docs/ARCHITECTURE.md)) |
| `PROAGENT_CONTEXT_COMPACT_MAX_TOKENS` | `0` | Optional token budget for the specialist window. `0` leaves the character budget in charge |
| `PROAGENT_CONTEXT_COMPACT_KEEP_RECENT_GROUPS` | `4` | Recent atomic tool-call groups kept verbatim when compaction is on |
| `PROAGENT_CONTEXT_COMPACT_MAX_TOOL_RESULT_CHARS` | `2000` | Old tool results longer than this are pruned to stubs |
| `PROAGENT_CONTEXT_COMPACT_PREVIEW_CHARS` | `240` | Head/tail preview length on pruned tool-result stubs |
| `PROAGENT_CONTEXT_COMPACT_TOKENIZER` | `auto` | `auto`, `heuristic`, or `tiktoken`. Optional `tiktoken` falls back to the character heuristic |
| `PROAGENT_TOOL_SCHEMA_STRICT` | `true` | Validate tool args against JSON schema before execute ([TOOLS.md](docs/TOOLS.md)) |
| `PROAGENT_TOOL_VALIDATE_ARGS` | `false` | Opt-in pre-invocation argument check. Also on when `PROAGENT_LLM_STRICT_TOOLS=true` ([TOOLS.md](docs/TOOLS.md)) |
| `PROAGENT_TOOL_TIMEOUT_S` | `30` | Default `ToolRegistry.invoke` bound in seconds. `0` disables. Clamped to `300` ([TOOLS.md](docs/TOOLS.md)) |
| `PROAGENT_TOOL_TIMEOUTS` | empty | Optional per-tool timeout overrides (JSON object or `name=seconds`) |
| `PROAGENT_TOOL_RATE_LIMITS` | empty | Opt-in per-tool, per-tenant rate limits. JSON object or `pattern=max_calls/window_s`. Empty leaves invoke unlimited ([TOOLS.md](docs/TOOLS.md)) |
| `PROAGENT_TOOL_APPROVAL_REQUIRED` | empty | Opt-in HITL gate for registered tools. Comma-separated names, `*`, or prefix `mcp_*` ([TOOLS.md](docs/TOOLS.md)) |
| `PROAGENT_TOOL_DENY_PATTERNS` | empty | Opt-in pre-tool fnmatch deny list (`GuardrailEngine`) |
| `PROAGENT_TOOL_ARG_DENY_REGEX` | empty | Opt-in argument regex, or JSON map of tool pattern → regex / `{regex, action}` |
| `PROAGENT_TOOL_OUTPUT_REDACT_PATTERNS` | empty | Opt-in post-tool output redaction regexes |
| `PROAGENT_TOOL_REDACT_SECRETS` | `false` | Opt-in `SecretRedactionGuardrail` for common bearer / API-key shapes |
| `PROAGENT_MCP_ENABLED` | `false` | Opt-in MCP client (stdio and Streamable HTTP). `false` does not import the adapter, start a process, or open an HTTP session ([TOOLS.md](docs/TOOLS.md)) |
| `PROAGENT_MCP_SERVERS` | empty | JSON array of stdio and/or Streamable HTTP servers. Ignored when MCP is off |
| `PROAGENT_MCP_CALL_TIMEOUT_S` | `15` | Per MCP JSON-RPC read timeout in seconds |
| `PROAGENT_MCP_HTTP_ALLOW_PRIVATE_HOSTS` | `false` | Operator gate for tenant MCP URLs. Default rejects loopback, private, and metadata addresses |
| `PROAGENT_MCP_SERVER_ENABLED` | `false` | Opt-in MCP Streamable HTTP server. `false` returns HTTP 404 on `POST /api/v1/mcp` |
| `PROAGENT_A2A_ENABLED` | `false` | Opt-in A2A Agent Card and JSON-RPC server. `false` returns HTTP 404 on discovery and `/api/v1/a2a` |
| `PROAGENT_A2A_PUBLIC_URL` | empty | Optional Agent Card `url` override. Empty uses the request base URL plus `/api/v1/a2a` |
| `PROAGENT_OPENAI_COMPAT_ENABLED` | `false` | Opt-in OpenAI-compatible gateway. `false` returns HTTP 404 on `GET /v1/models` and `POST /v1/chat/completions` |
| `PROAGENT_WEBHOOKS_ENABLED` | `true` | Process gate for tenant lifecycle webhooks. A tenant with no enabled rows still does zero webhook I/O |
| `PROAGENT_WEBHOOK_ALLOW_PRIVATE_URLS` | `false` | Allow loopback / private webhook URLs (local dev). Default rejects them |
| `PROAGENT_WEBHOOK_TIMEOUT_S` | `5` | Outbound webhook POST timeout in seconds |
| `PROAGENT_WEBHOOK_MAX_RETRIES` | `2` | Extra delivery attempts on network errors, HTTP 5xx, and 429 |
| `PROAGENT_EVENT_TRIGGERS_ENABLED` | `false` | Opt-in inbound webhook event triggers. `false` returns HTTP 404 on `/api/v1/triggers` and `/api/v1/hooks/{id}` |
| `PROAGENT_EVENT_TRIGGERS_MAX_PER_TENANT` | `50` | Maximum inbound triggers stored per tenant |
| `PROAGENT_EVENT_TRIGGERS_MAX_BODY_BYTES` | `262144` | Inbound webhook body cap in bytes. Larger payloads return HTTP 413 |
| `PROAGENT_EVENT_TRIGGERS_TIMESTAMP_TOLERANCE_SECONDS` | `300` | Replay window when `X-ProAgent-Timestamp` is present |
| `PROAGENT_REPLAN_ENABLED` | `false` | Outer plan-and-replan loop; default off = zero behavior change ([ARCHITECTURE.md](docs/ARCHITECTURE.md)) |
| `PROAGENT_REPLAN_MAX` | `1` | Max replan cycles per task when enabled |
| `PROAGENT_REPLAN_FORCE` | `false` | Fixture/demo only: force replan while under max |
| `PROAGENT_REPLAN_JUDGE` | `heuristic` | `heuristic` (default, no extra LLM calls) or `llm` sufficiency judge. Invalid values fall back to `heuristic` |
| `PROAGENT_RUN_MAX_TOKENS` | `0` | Per-run prompt+completion token cap. `0` is unlimited |
| `PROAGENT_RUN_MAX_COST_USD` | `0.0` | Per-run estimated USD cap. `0.0` is unlimited |
| `PROAGENT_DAG_MAX_CONCURRENCY` | `1` | Parallel DAG wave cap. `1` keeps steps sequential. Values `< 1` clamp to `1` |
| `PROAGENT_HITL_RESUME_CONTINUE` | `true` | After approve, re-enter the specialist loop when a checkpoint exists |
| `PROAGENT_HITL_EXECUTE_ON_APPROVE` | `true` | On that continue path, run the paused gated tool once |
| `PROAGENT_HITL_LEASE_TTL_S` | `60` | Cross-process HITL run lease TTL in seconds (minimum 1) |
| `PROAGENT_HITL_SESSION_GRANT_TTL_S` | `3600` | Default session-grant TTL. `0` disables new session grants |
| `PROAGENT_HITL_SESSION_GRANT_MAX_TTL_S` | `86400` | Upper clamp for session-grant TTL and resume `grant_ttl_s` |
| `PROAGENT_MEMORY_AUTO_INJECT` | `false` | Opt-in top-K long-term memory recall into planner/specialist prompts ([MEMORY.md](docs/MEMORY.md)) |
| `PROAGENT_MEMORY_INJECT_LIMIT` | `5` | Recalled memory count when auto-inject is on. Clamped `[1, 20]` |
| `PROAGENT_MEMORY_INJECT_MAX_CHARS` | `1500` | Recalled-memory prompt block cap. Clamped `[200, 8000]` |
| `PROAGENT_EXECUTOR_MODE` | `noop` | `off`, `noop`, or `webhook` |
| `PROAGENT_EXECUTOR_ON_APPROVE` | `true` | Run the executor as part of approve when mode is not `off` |
| `PROAGENT_EXECUTOR_WEBHOOK_URL` | empty | Absolute http(s) URL. Required for `webhook`. This is the only request target |
| `PROAGENT_EXECUTOR_WEBHOOK_TIMEOUT_S` | `5` | Webhook timeout in seconds |
| `PROAGENT_EXECUTOR_WEBHOOK_TOKEN` | empty | Optional Bearer token for the webhook |
| `PROAGENT_KB_RETRIEVAL` | `bm25` | `bm25`, `hybrid`, or `vector` |
| `PROAGENT_KB_RETRIEVAL_MODE` | unset | Optional FTS5/RRF stack: `hybrid` (default when set), `bm25`, or `vector`. Unset keeps `PROAGENT_KB_RETRIEVAL` |
| `PROAGENT_KB_RRF_K` | `60` | Reciprocal Rank Fusion constant `k` in `sum(1 / (k + rank))` |
| `PROAGENT_KB_EMBED_BACKEND` | `stub` | `stub` (offline hash-bag) or `openai` (`POST /v1/embeddings`) |
| `PROAGENT_KB_EMBED_DIMS` | `64` | Vector width, 1–4096. Sent as `dimensions` for `openai` |
| `PROAGENT_KB_EMBED_MODEL` | `text-embedding-3-small` | Model id for `openai`. Ignored by `stub` |
| `PROAGENT_KB_EMBED_BASE_URL` | empty | Embeddings `/v1` root. Empty uses `PROAGENT_LLM_BASE_URL` |
| `PROAGENT_KB_EMBED_API_KEY` | empty | Bearer token. Empty uses `PROAGENT_LLM_API_KEY` |
| `PROAGENT_KB_HYBRID_ALPHA` | `0.5` | Hybrid mix: `α * norm(vector) + (1 - α) * norm(BM25)` |
| `PROAGENT_KB_VECTOR_STORE` | `blob` | `blob` (Python cosine) or `sqlite_vec` (optional `vec0` index) |
| `PROAGENT_SKILLS_DIRS` | `./skills,./verticals/example/skills,./verticals/support_desk/skills,./verticals/ops_incident/skills` | Skill pack roots |
| `PROAGENT_AGENTS_CONFIG` | `./config/agents.yaml` | Core agent registry |
| `PROAGENT_OTEL_ENABLED` | `false` | Optional OpenTelemetry SDK path. `false` does not import `opentelemetry` |
| `PROAGENT_OTEL_EXPORTER` | `none` | `none` (default, no export). `memory` / `jsonl` / `otlp_http`: zero-dependency GenAI tracer. `console` / `otlp`: optional SDK extra |
| `PROAGENT_OTEL_EXPORTER_OTLP_ENDPOINT` | empty | SDK OTLP HTTP trace URL, for example `http://localhost:4318/v1/traces`. Also the fallback for `otlp_http` when `PROAGENT_OTEL_ENDPOINT` is empty |
| `PROAGENT_OTEL_ENDPOINT` | empty | Full OTLP/HTTP JSON traces URL for `PROAGENT_OTEL_EXPORTER=otlp_http` |
| `PROAGENT_OTEL_HEADERS` | empty | Optional OTLP request headers as `Key=Value` pairs. Values are never logged |
| `PROAGENT_OTEL_JSONL_PATH` | empty | JSONL destination when `PROAGENT_OTEL_EXPORTER=jsonl` |
| `PROAGENT_OTEL_CAPTURE_CONTENT` | `false` | When false, prompts and tool payloads stay off span attributes |
| `PROAGENT_OTEL_SERVICE_NAME` | `proagent-os` | `service.name` resource attribute |
| `PROAGENT_PROMETHEUS_METRICS_ENABLED` | `false` | Opt-in Prometheus `GET /metrics`. `false` returns HTTP 404 |
| `PROAGENT_PROMETHEUS_METRICS_TOKEN` | empty | Optional static bearer token for `/metrics`. Empty leaves scrapes open when metrics are enabled |
| `PROAGENT_ADMIN_OPS_ENABLED` | `false` | Opt-in SQLite hot backup and WAL checkpoint. `false` returns HTTP 404 on `/api/v1/admin/ops/*` |
| `PROAGENT_BACKUP_DIR` | empty | Backup directory. Empty uses `<db_dir>/backups` |

## Database

Tenant data lives in one SQLite file, `PROAGENT_DB_PATH` (default `./data/proagent.db`). The API and the worker open that file on startup and apply any schema migrations that are not yet recorded in `schema_migrations`. The same step is available while the server is stopped:

```bash
python -m proagent_os.migrations
```

A file created by the older `CREATE TABLE IF NOT EXISTS` startup is stamped at version 1. Existing rows stay in place. Later migrations still run. sqlite-vec `vec0` tables are created by the vector store when that store is selected; migrations do not load the `vec` extra.

Copy the database file while the API and worker are stopped. To take a snapshot while the process is running, use SQLite's backup API (`Connection.backup`, or the `sqlite3` shell's `.backup` when that shell is installed). Details, including WAL sidecars and restore, are in [docs/DATABASE.md](docs/DATABASE.md).

## Observability and usage

Spans and usage totals are optional hooks. The default install does not import the OpenTelemetry SDK and does not contact a payment provider.

Zero-dependency GenAI tracing (no extra package):

```bash
export PROAGENT_OTEL_EXPORTER=otlp_http
export PROAGENT_OTEL_ENDPOINT=http://localhost:4318/v1/traces
export PROAGENT_OTEL_SERVICE_NAME=proagent-os
```

`PROAGENT_OTEL_EXPORTER=none` (the default) does no export I/O. `memory` keeps finished spans in process. `jsonl` writes `PROAGENT_OTEL_JSONL_PATH`. `otlp_http` POSTs OTLP/HTTP JSON to the full traces URL. Spans use `invoke_agent`, `chat`, and `execute_tool`, plus W3C `traceparent`. Prompt and tool payloads stay off attributes unless `PROAGENT_OTEL_CAPTURE_CONTENT=true`. Collector recipes, including Jaeger, Tempo, Langfuse, and the Phoenix collector note: [docs/RECIPES.md](docs/RECIPES.md).

Optional SDK path:

```bash
pip install 'proagent-os[otel]'
export PROAGENT_OTEL_ENABLED=true
export PROAGENT_OTEL_EXPORTER=console   # or otlp, or none
# export PROAGENT_OTEL_EXPORTER_OTLP_ENDPOINT=http://localhost:4318/v1/traces
```

With the SDK flag off, `span()` returns immediately and ProAgent does not import the OpenTelemetry SDK. With the flag on and the extra missing, a warning is logged and spans stay no-ops, so boot still succeeds. Current FastAPI releases import `opentelemetry-api` themselves; the SDK and the OTLP exporter stay in the `otel` extra. The SDK-traced calls are the HTTP request, KB search, recommendation approve and execute, and each LLM chat. Span attributes are the method, path, status code, tenant id, retrieval mode, model name, and token count. Prompt text, KB query text, and API keys are left off the span.

`console` prints spans and is enough for a local SDK demo. `otlp` uses the HTTP exporter. An empty `PROAGENT_OTEL_EXPORTER_OTLP_ENDPOINT` leaves endpoint selection to the standard `OTEL_EXPORTER_OTLP_*` variables. The Compose file passes the SDK variables through and currently defaults Compose `PROAGENT_OTEL_EXPORTER` to `console`; the published image does not install the `otel` extra.

Usage events are rows in `usage_events` (migration `0003_usage_events`): `tenant_id`, `kind` (`llm_tokens`, `kb_search`, `recommendation_execute`, `eval_run`), `quantity`, and `created_at`. KB search and a successful recommendation execute each store quantity `1`. A finished golden eval stores `eval_run` with `quantity` equal to the number of cases in that call (`run_golden_task` evaluates one case, so it stores `1`); the usage total is the sum of those quantities. LLM rows store `usage.total_tokens` when the provider sends it, otherwise `prompt_tokens` + `completion_tokens`. The mock provider sends no usage block, so the quantity is `len(text) // 4` (at least 1 when there is text or a tool call). That number is an offline stand-in, not a provider invoice. See [docs/EVAL.md](docs/EVAL.md).

`GET /api/v1/usage` with a tenant bearer returns that tenant's totals. The admin key returns every tenant, or one tenant when `tenant_id` is set. The body is labeled `"billing": "stub"` and `"payment": null`. It does not create a charge.

## Retrieval modes

Search defaults to offline BM25. That path does not write embeddings and does not call an embeddings API. CI runs this path with `PROAGENT_LLM_PROVIDER=mock` and `PROAGENT_KB_EMBED_BACKEND=stub`. See [Knowledge base embeddings](docs/KB_EMBEDDINGS.md) for OpenAI-compatible setup, the optional sqlite-vec index, and reindexing.

Set `PROAGENT_KB_RETRIEVAL_MODE` to use the SQLite FTS5 BM25 index and Reciprocal Rank Fusion. `hybrid` (the default for that variable) ranks with FTS5 BM25 and the existing vector retriever, then fuses the two lists with `score = sum(1 / (k + rank_i))` (`PROAGENT_KB_RRF_K`, default 60). `POST /api/v1/kb/search` and `kb.search(...)` accept optional `mode` and `filters` (`source`, `tags`, or document metadata keys). Hits keep the historical fields and add `doc_id`, `snippet`, and `retrieval_methods`. User queries are quoted before FTS5 `MATCH`, so punctuation and operators cannot raise a SQLite syntax error. If FTS5 is unavailable, search falls back to in-process BM25.

| Mode | Behavior |
|------|----------|
| `bm25` | Lexical BM25 only. Does not call the embeddings backend. With `PROAGENT_KB_RETRIEVAL_MODE=bm25`, ranking uses the FTS5 index. |
| `hybrid` | Historical path: `α * norm(cosine) + (1 - α) * norm(BM25)`. With `PROAGENT_KB_RETRIEVAL_MODE=hybrid`, FTS5 BM25 and vector ranks are fused with Reciprocal Rank Fusion. |
| `vector` | Cosine similarity on stored embeddings. |

`stub` (the default) is a pure-Python hash-bag, not a semantic model. `openai` POSTs to `{base}/embeddings` on an OpenAI-compatible `/v1` root. The base URL and API key come from `PROAGENT_KB_EMBED_BASE_URL` and `PROAGENT_KB_EMBED_API_KEY` when those are set, and otherwise from `PROAGENT_LLM_BASE_URL` and `PROAGENT_LLM_API_KEY`. The JSON body sends `model` (`PROAGENT_KB_EMBED_MODEL`) and `dimensions` (`PROAGENT_KB_EMBED_DIMS`). `text-embedding-3-*` accepts `dimensions`; set the width to a size that model allows (1536 is the native width of `text-embedding-3-small`). The call times out after 90 seconds. The error text for a failed call does not include the API key.

`hybrid` and `vector` store one vector per chunk on ingest. The stored model label is `stub`, or the configured embeddings model id. If any chunk is missing a vector, the stored width does not match `PROAGENT_KB_EMBED_DIMS`, or the stored model label does not match the active embedder, search uses BM25. `KnowledgeBase.reindex_embeddings()` rewrites the active store and is safe to repeat. Run it after changing the backend, model, dimensions, or vector store.

`PROAGENT_KB_VECTOR_STORE` chooses where those vectors live:

| Store | Behavior |
|-------|----------|
| `blob` (default) | Float32 BLOBs in `kb_chunk_embeddings`. Cosine runs in Python. No extra package, and sqlite-vec is not imported. |
| `sqlite_vec` | Optional `vec` extra. A `vec0` table per width (`kb_vec_d{dims}`), cosine distance, partitioned by `tenant_id`. Hybrid and vector search use that index. |

```bash
pip install 'proagent-os[vec]'   # sqlite-vec>=0.1.9
```

sqlite-vec 0.1 `vec0` KNN runs inside the extension (exhaustive, not HNSW) and one query returns at most 4096 neighbors. At or below that size, hybrid asks for a native cosine on every chunk and uses the same fusion formula as the blob store. Above it, vector mode returns the nearest `top_k` (capped at 4096), and hybrid fuses full-corpus BM25 with native scores for the nearest 4096 chunks; the rest contribute 0. Scores can differ from Python cosine in the last digits because the extension uses float32.

If `sqlite_vec` is selected and the package is missing or the extension fails to load, hybrid and vector ingest/search raise `VectorStoreConfigError`. The KB routes return HTTP 503. They do not fall back to the blob cosine path. BM25 does not load the extension, including when the store is set to `sqlite_vec`. Switching store or dimensions does not copy existing vectors; reindex the tenant afterward. pgvector is not wired.

A missing key, a missing base URL, or a failed embeddings call raises `EmbeddingsConfigError` or `EmbeddingsError`. The openai backend does not silently switch to the stub. `POST /api/v1/kb/ingest/*` and `POST /api/v1/kb/search` return HTTP 503 with that message. BM25 keeps working if you leave the backend on `openai` and only switch `PROAGENT_KB_RETRIEVAL` back. The mode is process-wide via the environment, not a field on `POST /api/v1/kb/search`.

```bash
# Offline default (CI and the mock demo)
export PROAGENT_KB_RETRIEVAL=bm25
export PROAGENT_KB_EMBED_BACKEND=stub

# Hybrid search against an OpenAI-compatible embeddings API
export PROAGENT_KB_RETRIEVAL=hybrid
export PROAGENT_KB_EMBED_BACKEND=openai
export PROAGENT_KB_VECTOR_STORE=blob
# Optional native index. Requires pip install 'proagent-os[vec]'.
# export PROAGENT_KB_VECTOR_STORE=sqlite_vec
export PROAGENT_KB_EMBED_MODEL=text-embedding-3-small
export PROAGENT_KB_EMBED_DIMS=1536
export PROAGENT_LLM_BASE_URL=https://api.openai.com/v1
export PROAGENT_LLM_API_KEY=sk-...
# Optional dedicated endpoint. When unset, the LLM base URL and API key are used.
# export PROAGENT_KB_EMBED_BASE_URL=https://api.openai.com/v1
# export PROAGENT_KB_EMBED_API_KEY=sk-...
export PROAGENT_KB_HYBRID_ALPHA=0.5
```

## Repository map

```
proagent-os/
├── proagent_os/
│   ├── main.py              # FastAPI app + web UI
│   ├── worker.py            # Proactive scheduler process
│   ├── harness/             # Orchestrator, DAG, guardrails, HITL, replay, prompts
│   ├── llm/                 # mock + OpenAI-compatible + tool_calls
│   ├── professional/        # KB, skills, tools, brand, MCP
│   ├── proactive/           # Monitors, recommendations, scheduler
│   ├── profitable/          # Metrics + learning stub
│   ├── api/                 # REST /api/v1/*, opt-in A2A JSON-RPC, opt-in /v1 OpenAI gateway
│   ├── observability/       # optional SDK facade + zero-dependency GenAI tracer
│   ├── metering.py          # SQLite usage stub (no payment provider)
│   └── web/                 # Console UI
├── config/agents.yaml
├── skills/
├── verticals/example/       # Minimal vertical pattern
├── verticals/support_desk/  # Support desk pack (policies, triage, demo)
├── verticals/ops_incident/  # On-call pack (runbooks, triage, demo)
├── scripts/demo.py · demo_live.py · demo_support_desk.py · demo_ops_incident.py · record_demo.py
├── docs/ARCHITECTURE.md · RECIPES.md · DATABASE.md · DEMO.md · EVAL.md · MEMORY.md · TOOLS.md · VERTICAL_SKILL.md · demo.cast · demo.svg
├── tests/
└── docker-compose.yml
```

## Add a vertical pack

1. Create `verticals/<your_vertical>/agents/agents.yaml`. Startup merges every `verticals/*/agents/agents.yaml`. Core agents stay in `PROAGENT_AGENTS_CONFIG`.
2. Add `verticals/<your_vertical>/skills/<id>/SKILL.md` (optional `run.py`).
3. Append that skills directory to `PROAGENT_SKILLS_DIRS` if it is not already listed. The default includes `verticals/example/skills`, `verticals/support_desk/skills`, and `verticals/ops_incident/skills`.
4. Restart the API and worker from the repo root. No other core code changes are required.

| Pack | Agent | Skills | Demo |
|------|--------|--------|------|
| `verticals/example/` | `market_scout` | `market_scan` | Minimal pattern. No separate script. |
| `verticals/support_desk/` | `support_triage` | `ticket_triage`, `policy_lookup` | `python scripts/demo_support_desk.py` |
| `verticals/ops_incident/` | `incident_commander` | `incident_triage`, `runbook_lookup` | `python scripts/demo_ops_incident.py` |

Startup merges every `verticals/*/agents/agents.yaml`, including `ops_incident`, in sorted path order (`example`, then `ops_incident`, then `support_desk`). `verticals/support_desk/` is a support-desk pack with sample policies. `verticals/ops_incident/` is an on-call pack with sample runbooks. Both demos use the mock LLM and need no API key. They are MVP demos, not a production helpdesk or paging system.

File-by-file steps for that layout, the startup merge, `PROAGENT_SKILLS_DIRS`, and a mock-LLM smoke test are in [docs/VERTICAL_SKILL.md](docs/VERTICAL_SKILL.md).

## Authentication

Demo and curl commands on this page stay on `PROAGENT_AUTH_MODE=api_key`: send `Authorization: Bearer` with the admin key or a tenant API key. That path is unchanged. Named scoped keys may also be sent as `X-API-Key`.

The admin key is role `admin`. A new tenant key is role `tenant_operator`. An admin can set `tenant_readonly`, `tenant_runner`, or `tenant_approver` with `PUT /api/v1/tenants/{tenant_id}/role`. Readonly can read recommendations, usage, and tasks, and cannot approve or rotate. A runner can create tasks and cannot resume or reject a HITL pause. An approver can inspect and decide without the admin key. `PROAGENT_AUTH_MODE=oidc` is a sketch: startup fails until issuer, audience, and client id are set, and the process still does not call an identity provider. Roles, the routes that check them, and what is stub versus planned are in [docs/AUTH.md](docs/AUTH.md).

## API overview

- `POST /api/v1/tenants` (admin) · `GET /api/v1/tenants/me` (includes `role`) · `GET /api/v1/tenants` (admin; includes `key_status` and `role`, not the secret)
- `PUT /api/v1/tenants/{tenant_id}/role` (admin) sets `tenant_operator`, `tenant_runner`, `tenant_approver`, or `tenant_readonly` for that tenant API key. See [docs/AUTH.md](docs/AUTH.md).
- `GET` / `PUT` / `DELETE /api/v1/tenants/{tenant_id}/approval-policy` reads or writes that tenant's HITL tool-approval override. `merge` unions patterns with `PROAGENT_TOOL_APPROVAL_REQUIRED`. `replace` (admin) uses the tenant list only. No override keeps the global policy. See [docs/TOOLS.md](docs/TOOLS.md).
- `GET` / `PUT` / `DELETE /api/v1/tenants/{tenant_id}/context-policy` reads or writes that tenant's specialist-loop compaction override. `NULL` fields inherit `PROAGENT_CONTEXT_COMPACT_*`.
- `GET` / `PUT` / `DELETE /api/v1/tenants/{tenant_id}/mcp-servers` lists or edits that tenant's Streamable HTTP MCP servers. PUT is `/mcp-servers/{server_name}`. Tenant rows cannot spawn stdio processes.
- `GET /api/v1/tenants/{tenant_id}/audit` lists tenant policy audit events (`task.read`).
- `GET /api/v1/tenants/me/usage` returns this tenant's UTC day/month task, token, and USD totals. `GET` / `PUT` / `DELETE /api/v1/tenants/me/quota` reads or writes opt-in daily/monthly spend quotas. PUT/DELETE require `tenant.policy.write`. A reached quota returns HTTP 429 with `Retry-After` on task create and stream.
- `POST /api/v1/tenants/me/api-key/rotate` and `POST /api/v1/tenants/me/api-key/revoke` (tenant bearer). Admin equivalents: `POST /api/v1/tenants/{tenant_id}/api-key/rotate` and `.../revoke`.
- Rotate is a hard cutover. The response includes the new `api_key` once, and the previous bearer returns 401 on the next call. There is no grace window. Revoke returns 401 `Invalid API key` for that bearer (same error as an unknown key). The tenant cannot undo a revoke; an admin rotate on that tenant id mints a replacement. `tenant_api_key_audit` and process logs store a short prefix and a SHA-256, not the raw key.
- Named scoped keys: `POST` / `GET /api/v1/tenants/me/keys`, `POST /api/v1/tenants/me/keys/{key_id}/rotate`, `DELETE /api/v1/tenants/me/keys/{key_id}`. The raw `sk_…` secret is returned once. List responses omit the secret and the hash. Scopes are `Permission` values such as `task.read`. A scoped key is accepted as `Authorization: Bearer` or `X-API-Key`. Rotate accepts `grace_period_s` (default 0, max 7 days) so the previous key stays valid during cutover. Managing keys requires `apikey.manage` (default `tenant_operator` primary key). See [docs/AUTH.md](docs/AUTH.md).
- `/api/v1/*` is rate limited in-process (default 120 requests / 60 seconds). Buckets are per tenant id, plus separate admin and unrecognized-bearer buckets. Over the limit the body is `{"detail":"Rate limit exceeded"}` with `Retry-After`. Counters reset when the process restarts and are not shared across workers. Redis is not used. `/health` is not limited.
- `GET /api/v1/agents` · `GET /api/v1/agents/tools`
- `POST /api/v1/tasks` · `GET /api/v1/tasks` · `GET /api/v1/tasks/{id}` · `GET /api/v1/tasks/{id}/replay` · `GET /api/v1/tasks/{id}/audit` · `POST /api/v1/tasks/{id}/pause|resume|reject|cancel` — run-level HITL (`running`→`awaiting_human`→ continue/`completed`/`cancelled`) and cooperative cancel (`POST .../cancel` → `canceled`). `POST /api/v1/tasks` accepts optional `session_id`, optional `output_schema`, optional `Idempotency-Key`, and optional `background` (`true` → HTTP 202, poll `GET /api/v1/tasks/{id}`). `GET .../replay` returns a redacted, versioned bundle (`schema_version` `1.0`) with timeline, tool stubs, and HITL receipts; replay it offline with `python -m proagent_os.harness.replay bundle.json`. A gated tool pause stores a snapshot (`tool` + validated `arguments`) in `pending_action` (never a URL or shell command) plus an orchestrator checkpoint, including `specialist_messages` and a typed `ActionPreview`. Default resume runs that tool once (`PROAGENT_HITL_EXECUTE_ON_APPROVE`) and continues the specialist loop when a checkpoint exists (`PROAGENT_HITL_RESUME_CONTINUE`). An execute receipt keeps a retry from running it again. An in-flight receipt while `awaiting_human` returns 409 unless the body sets `reexecute`. If the task is already `running` and that receipt is `succeeded` or `failed`, the same resume re-injects the stored observation and does not invoke again. A `running` task with a `started` receipt returns 409 even with `reexecute`. Reject cancels (`awaiting_human`, or `running` with an open checkpoint) and does not run the tool. Resume/reject require `task.decide` RBAC. Both routes acquire a cross-process HITL run lease (`hitl_run_leases`, `PROAGENT_HITL_LEASE_TTL_S`, default 60s) before mutating; a live lease on another worker returns HTTP 409. After expiry a later call takes over with `fence_token + 1`. `GET /api/v1/tasks` and `GET /api/v1/tasks/{id}` include `hitl_execute_receipts` (tool name, fingerprint prefix, status, timestamps, capped observation), `hitl_lease_active`, `hitl_approved_tools` (sorted tool names granted for this run), and `hitl_action_preview`. Resume accepts `scope: "once" | "run" | "session"` (default `once`). `scope="run"` lets later calls to that same gated tool in this task skip a second pause. `scope="session"` also writes a TTL-bounded grant for later tasks that share the task's non-empty `session_id`; optional `grant_ttl_s` is clamped. Builtin `request_run_approval` always pauses. The receipt summary omits raw arguments.
- `GET` / `DELETE /api/v1/sessions/{session_id}/approval-grants` lists or revokes session grants for the caller's tenant. DELETE accepts optional `?tool_name=`. Requires `task.decide`.
- `POST /api/v1/kb/ingest/url|text|file` · `POST /api/v1/kb/search`
- `POST` / `GET /api/v1/memories` · `GET /api/v1/memories/search` · `GET` / `DELETE /api/v1/memories/{id}` — tenant/session long-term memories. Reads require `task.read`; writes require `task.write`. Optional `memory_key` upserts a named fact.
- `POST` / `GET /api/v1/schedules` · `GET` / `PATCH` / `DELETE /api/v1/schedules/{id}` · `POST .../pause|resume|trigger` — per-tenant cron or interval task schedules. Reads require `task.read`; writes require `task.write`; trigger requires `task.run`. Opt-in poller: `PROAGENT_SCHEDULER_ENABLED` (default `false`).
- `GET` / `POST /api/v1/triggers` · `GET` / `PATCH` / `DELETE /api/v1/triggers/{id}` · `POST .../rotate-secret` · `GET .../deliveries` — per-tenant inbound webhook event triggers. Reads require `triggers.read`; writes require `triggers.write`. Signing secrets are returned once on create/rotate. Public ingest: `POST /api/v1/hooks/{trigger_id}` (HMAC-SHA256, no tenant API key). Opt-in: `PROAGENT_EVENT_TRIGGERS_ENABLED` (default `false`).
- `POST` / `GET /api/v1/prompts` · `GET /api/v1/prompts/{name}/versions` · `POST .../promote|rollback|resolve` · `PUT .../canary` · `DELETE /api/v1/prompts/{name}` — per-tenant versioned prompt registry. Reads require `prompt.read`; writes require `prompt.write`. No deployed override keeps the built-in harness prompts.
- `GET /api/v1/skills` · `POST /api/v1/skills/{id}/invoke`
- `POST /api/v1/monitors` · `POST /api/v1/monitors/{id}/run`
- `GET /api/v1/recommendations` · `POST .../approve|reject|decide` — strict transitions (`pending` → `approved`/`rejected`, `approved` → `executed`). Approve may include `execution: {ok, mode, error?}`. A failed webhook stays `approved` (HTTP 200) and writes `execute_failed`. Illegal transitions are HTTP 400.
- `POST /api/v1/metrics/outcomes` · `GET /api/v1/usage` (metering stub; tenant bearer, or admin for all tenants / `?tenant_id=`) · `GET /api/v1/tenants/me/usage` (includes `cached_input_tokens`, `cache_write_tokens`, and `cache_hit_rate`) · `GET /api/v1/dashboard`

## Tests

```bash
pip install -r requirements.txt
pip install -e .
pytest -q
```

CI runs `pytest -q` on Python 3.11 and 3.12 with `PROAGENT_LLM_PROVIDER=mock`. On current `main` that suite reports **827 passed, 2 skipped**. It does not install the `vec` or `otel` extras. The sqlite-vec extension test is marked `sqlite_vec` and skips when the package is missing or the extension cannot load. Blob-store and index-wiring tests still run. OpenTelemetry tests keep the SDK import off unless `PROAGENT_OTEL_ENABLED=true`.

## Contributing

1. Fork and create a feature branch
2. Keep changes focused; add or adjust tests when behavior changes
3. Do **not** commit `.env`, API keys, or tenant databases
4. Open a PR against `main`

Details: [CONTRIBUTING.md](CONTRIBUTING.md). Bug reports and feature ideas: [GitHub Issues](https://github.com/jahonn/ProAgent-OS/issues) (templates provided).

## Roadmap

Commercial-readiness work and the path toward a more discoverable project are tracked in **[issue #2](https://github.com/jahonn/ProAgent-OS/issues/2)**.

Published: first public GitHub Release **[v0.1.1](https://github.com/jahonn/ProAgent-OS/releases/tag/v0.1.1)** — [release notes](docs/RELEASE_NOTES_v0.1.1.md), [CHANGELOG](CHANGELOG.md) `[0.1.1]`.

PyPI is not published. Metadata, a manual build-and-check workflow, and the owner upload checklist are in [docs/PYPI.md](docs/PYPI.md). Roadmap [issue #2](https://github.com/jahonn/ProAgent-OS/issues/2) item P3 stays open until the owner approves an upload.

Known gaps in this tree:

- sqlite-vec is an optional `vec0` index (`PROAGENT_KB_VECTOR_STORE=sqlite_vec`, extra `vec`). It is not HNSW, and one KNN query returns at most 4096 neighbors. pgvector is not wired. Default search remains BM25. The default vector store remains the offline blob plus Python cosine. Remote embeddings are available with `PROAGENT_KB_EMBED_BACKEND=openai`.
- A production IdP. Roles and an OIDC sketch are in [docs/AUTH.md](docs/AUTH.md): the default remains the admin key and tenant API keys, and `oidc` mode does not call an identity provider. Authorization-code login, JWKS verification, and gating every write route are still open. Per-tenant daily/monthly quotas are stored in SQLite; a shared multi-node quota service is not built. Recommendation decisions write `recommendation_audit`. API key issue, rotate, and revoke write `tenant_api_key_audit`. `/api/v1` has an in-process rate-limit stub (no Redis).
- Multi-node deploy. SQLite stays a single-writer file. Schema migrations run on startup; backup and restore are in [docs/DATABASE.md](docs/DATABASE.md).
- Recommendation executors beyond noop and one operator-configured webhook (no per-action code, no URL taken from the action payload)
- A real evaluation harness (the learning loop is score nudges)
- A payment provider. `usage_events` and `GET /api/v1/usage` are a metering stub (`billing: stub`) and do not create charges. Zero-dependency GenAI tracing is opt-in (`PROAGENT_OTEL_EXPORTER=otlp_http`). The OpenTelemetry SDK extra stays off unless `PROAGENT_OTEL_ENABLED=true` and `pip install 'proagent-os[otel]'`.
- A richer product UI and i18n

## Security

- Never commit `.env` or API keys
- Rotate any key that was pasted into chat or logs. `POST /api/v1/tenants/me/api-key/rotate` invalidates the previous tenant key immediately. `POST /api/v1/tenants/me/api-key/revoke` disables it until an admin calls `POST /api/v1/tenants/{tenant_id}/api-key/rotate`. Logs and `tenant_api_key_audit` keep a prefix and SHA-256, not the raw key.
- The rate limit is a per-process stub. It is not a billing quota and it does not survive a restart. `GET /api/v1/usage` is a separate SQLite counter, also not a quota and not a charge. Opt-in tenant quotas (`tenant_quotas` / `tenant_usage_ledger`) cap daily and monthly tasks, tokens, and estimated USD; they are not a payment integration.
- OpenTelemetry span attributes include the tenant id, model name, and token count. They omit prompt text, knowledge-base query text, and API keys. Leave `PROAGENT_OTEL_ENABLED` false and `PROAGENT_OTEL_EXPORTER=none` unless you intend to export that metadata. `PROAGENT_OTEL_CAPTURE_CONTENT` stays false by default.
- Approve and execute are privileged. A tenant API key with role `tenant_operator` (the default) can trigger the configured executor and decide task-run HITL (`task.decide`). `tenant_runner` can create tasks and cannot resume or reject. `tenant_approver` can decide HITL without creating tasks. `tenant_readonly` cannot approve, reject, execute, or rotate that key. Other write routes are not role-gated yet. Treat an operator key like a write credential. See [docs/AUTH.md](docs/AUTH.md).
- `webhook` mode POSTs only to `PROAGENT_EXECUTOR_WEBHOOK_URL`. The recommendation `action` JSON is body data. It is not a URL, a shell command, or code. Redirects and environment proxies are disabled for that call.
- Webhook receivers should treat `recommendation_id` as an idempotency key. A crash after a successful POST can retry the same recommendation.
- Set `PROAGENT_EXECUTOR_MODE=off` when approve should record a decision and nothing else. Leave `PROAGENT_EXECUTOR_WEBHOOK_TOKEN` empty unless the receiver requires it. The token is not copied into the audit row or the API response.

## License

MIT — see [LICENSE](LICENSE).
