# Architecture — agent harness loop

ProAgent OS is a **product harness**, not a chain library. The runtime that
matters commercially is the explicit agent loop: plan, call specialists with
tools, observe results, then decide a final answer — with a separate proactive
path that asks a human before side effects.

This document maps that loop to public patterns from major agent platforms and
papers, and points at the thin code hooks in `proagent_os/harness/loop.py`.

## Outer loop (task run)

```mermaid
flowchart LR
  input[User task] --> plan[PLAN]
  plan --> specialist[SPECIALIST]
  specialist -->|tool_calls| tool[TOOL]
  tool -->|observe results| specialist
  specialist -->|final text| more{More plan steps?}
  more -->|yes| specialist
  more -->|no| replan{Replan trigger?}
  replan -->|yes capped| plan2[REPLAN]
  plan2 --> specialist
  replan -->|no| agg[AGGREGATE]
  agg --> out[Task result + trace]
```

| Phase | Wire value | Who | Notes |
| --- | --- | --- | --- |
| Plan | `plan` | Planner agent (text-only) | Emits JSON steps `{agent, goal, tools}`; optional `id` and `depends_on` |
| Specialist | `specialist` | Researcher / analyst / vertical | One LLM turn; may request tools |
| Tool | `tool` | Tool registry | Execute, return observation to the specialist |
| Aggregate | `aggregate` | Aggregator (text-only) | Synthesize step results |
| Replan | `replan` | Planner again (optional) | After specialists; heuristic or optional LLM sufficiency judge; capped |
| Budget | `budget` | Orchestrator | Opt-in per-run token/cost cap; halt extra rounds |

Constants: `LoopPhase` in `proagent_os/harness/loop.py`. Orchestrator writes
trace rows through `event(...)`. Helpers `tool_trajectory` / `summarize_run`
feed the golden-task eval in `proagent_os/eval/`. The default score is
ordered-subset. `PROAGENT_EVAL_JUDGE=llm` adds an optional chat judge after
that check (mock stays deterministic; failures fall back to ordered-subset).
A finished or paused task can also be exported as a versioned replay bundle
and re-run offline against recorded tool stubs; see the replay section below.

`POST /api/v1/tasks/stream` runs the same loop and returns
`text/event-stream` lifecycle events. See the SSE section below.

`POST /api/v1/tasks` stays synchronous HTTP 200 unless the body sets
`"background": true`. That opt-in path returns HTTP 202 and runs the
same loop on a bounded in-process queue. See the background section
below.

## MCP Streamable HTTP server (opt-in)

`PROAGENT_MCP_SERVER_ENABLED` defaults to **false**. `POST /api/v1/mcp`
returns HTTP 404, so existing REST clients stay unchanged. When enabled,
`proagent_os/harness/mcp_server.py` speaks MCP JSON-RPC protocol
`2025-03-26`. `initialize` returns that version, `serverInfo`
(`proagent-os` / package version), and capabilities for tools and
resources (`listChanged: false`). JSON-RPC notifications (no `id`,
including `notifications/initialized`) return HTTP 202 with an empty
body. `ping` returns `{}`.

The endpoint requires tenant auth (`Authorization: Bearer` or
`X-API-Key`). `tools/list` advertises only tools the principal or
scoped key may call. `proagent_run_task` requires `task.write` and
reuses the orchestrator path (quotas, DLP, prompt registry, HITL).
Default `blocking` is true; `blocking: false` uses the background
queue. `awaiting_human` returns a safe `hitl_action_preview` without
raw arguments or secrets. `proagent_get_task` requires `task.read`;
cross-tenant ids look missing. `proagent_search_kb` runs hybrid FTS5
BM25 + vector RRF. `proagent_list_skills`, `proagent_recall_memory`,
and `proagent_save_memory` reuse the existing skill and memory
permissions (`task.read` / `task.write`). Memory writes apply tenant
DLP scrubbing or blocking. `resources/list` and `resources/read`
expose `proagent://skills` and tenant-isolated
`proagent://kb/documents` / `proagent://kb/documents/{doc_id}`.
`DlpBlockedError` becomes a structured MCP `isError` result. Calls
write `mcp_server.rpc` and, when tracing is on, set
`proagent.mcp_server.method` / `proagent.mcp_server.tool`.

## OpenAI-compatible gateway (opt-in)

`PROAGENT_OPENAI_COMPAT_ENABLED` defaults to **false**. `GET /v1/models`
and `POST /v1/chat/completions` return HTTP 404, so existing REST clients
stay unchanged. When enabled, `proagent_os/api/openai_compat.py` accepts
OpenAI Chat Completions payloads and runs the same orchestrator path as
`POST /api/v1/tasks` (quotas, DLP, prompt registry, HITL, usage ledger,
response cache). `GET /v1/models` requires `task.read` and lists
`proagent-default` plus loaded agent ids. `POST /v1/chat/completions`
requires `task.write`. HITL `awaiting_human` returns an assistant message
with `X-ProAgent-Task-Status: awaiting_approval`. `/v1/*` errors use the
OpenAI `{"error": ...}` envelope.

## A2A protocol server (opt-in)

`PROAGENT_A2A_ENABLED` defaults to **false**. Discovery
(`GET /.well-known/agent.json`, `GET /.well-known/agent-card.json`) and
`POST /api/v1/a2a` return HTTP 404, so existing REST clients stay
unchanged. When enabled, `proagent_os/harness/a2a.py` publishes a public
Agent Card (`protocolVersion` `0.2.5`) whose `skills` come from the
loaded skill registry. The card lists Bearer and `X-API-Key` auth and
never includes tenant ids or API keys. `PROAGENT_A2A_PUBLIC_URL`
overrides the card `url`; otherwise the request base URL plus
`/api/v1/a2a` is used.

The JSON-RPC endpoint requires tenant auth. `message/send` /
`tasks/send` and `message/stream` / `tasks/sendSubscribe` require
`task.write` and run the same orchestrator path as `POST /api/v1/tasks`
(quotas, DLP, prompt registry). Default `configuration.blocking` is
true. `blocking: false` submits through the background queue and
returns `submitted` / `working`. `tasks/get` requires `task.read`.
`tasks/cancel` requires `task.write` and reuses cooperative
cancellation. ProAgent statuses map to A2A states: `queued` →
`submitted`, `running` → `working`, `awaiting_human` →
`input-required`, `completed` → `completed`, `failed` → `failed`,
`canceled` → `canceled`. Cross-tenant task ids return JSON-RPC
`-32001`. Streaming emits `status-update` and `artifact-update` events
and ends with `final: true`.

## Inner loop (specialist tool rounds)

Matches the industry agentic tool loop:

1. Call the model with tool schemas.
2. If there are tool calls → optional pre-tool guardrails → run them → optional post-tool guardrails → append observations → goto 1.
3. If there is a final text answer (no tool calls) → stop.
4. Cap with `PROAGENT_MAX_TOOL_ROUNDS` (forced final text turn).

This is the same shape as OpenAI’s Agents SDK runner loop and Anthropic’s
client-side `while stop_reason == tool_use` guidance. ProAgent already did this
in `Orchestrator._run_specialist`; the phase constants make it inspectable.

Before each specialist model call, optional boundary-aware context compaction
can prune old bulky tool observations and fold older atomic tool-call groups
so the window stays bounded. Default `PROAGENT_CONTEXT_COMPACT_MAX_CHARS=0`
and `PROAGENT_CONTEXT_COMPACT_ENABLED=false` leave the in-memory loop
unchanged. A tenant may override the budget through
`tenant_context_policies`. See the section below.

Each `ToolRegistry.invoke` is bounded by a per-tool timeout (default 30s,
`PROAGENT_TOOL_TIMEOUT_S`). A stall returns a structured `tool_timeout`
observation instead of hanging the round. Blocking builtin I/O is offloaded
with `asyncio.to_thread` so the deadline can fire. That is the same
resilience idea as LangGraph 1.2 `TimeoutPolicy` (a kill switch around a
node), applied here to one tool call. It is not a LangGraph runtime.
Opt-in per-tool / per-tenant rate limits (`PROAGENT_TOOL_RATE_LIMITS`,
default empty) run after schema validation and before that timeout
budget. A limited call returns `tool_rate_limited` and does not execute.
Opt-in OpenAI `strict: true` tool schemas (`PROAGENT_LLM_STRICT_TOOLS`,
default false) rewrite compatible function definitions so a constrained
decoder emits matching JSON. Originally optional fields become required
and nullable; `ToolRegistry.invoke` strips those nulls before the Python
handler runs. Free-form MCP or custom maps fall back to non-strict for
that tool only. `PROAGENT_TOOL_VALIDATE_ARGS` (default false; also on
when strict tools are enabled) fails malformed arguments with
`invalid_arguments` before rate-limit, timeout, or `run`. See
[TOOLS.md](TOOLS.md).

Optional `GuardrailEngine` hooks run around each call in a specialist
tool batch (OpenAI Agents SDK tool guardrails / Anthropic
`PreToolUse` and `PostToolUse`). Default env knobs are empty, so the
loop is unchanged. Pre-tool `DENY` skips invoke and appends a paired
`blocked_by_guardrail` observation. Pre-tool `REQUIRE_APPROVAL` reuses
the existing HITL pause mid-batch and does not run later sibling calls.
Post-tool `REDACT` or `DENY` rewrites the observation before it enters
`specialist_messages`. A raising hook fails closed with `DENY`. See
the guardrail section below.

## Proactive HITL loop (separate from task runs)

```mermaid
flowchart LR
  worker[APScheduler worker] --> monitors[Monitors]
  monitors --> inbox[Recommendation inbox]
  inbox --> human[Human approve / reject]
  human --> exec[Executor: off / noop / webhook]
  exec --> metrics[record_outcome + metering]
```

Approvals are **product pauses**, not a new chat turn — the same distinction
OpenAI documents for run interruptions. Executors never treat the action payload
as a URL or shell command (`proagent_os/proactive/executors.py`).

## Task-run HITL pause / resume (mid-loop continue)

Aligns with OpenAI Agents **run interruptions** + `RunState.approve` /
`Runner.run(agent, state)`, Anthropic computer-use **confirm consequential
actions**, and LangGraph **interrupt + `Command(resume=...)`** — without
replacing the recommendation inbox.

```mermaid
flowchart LR
  run[Task running] -->|requires_human_approval tool or POST pause| pause[awaiting_human]
  pause -->|POST resume + checkpoint| gate{Execute gated tool?}
  gate -->|snapshot + both flags on| receipt{Execute receipt?}
  receipt -->|none| once[claim started, invoke once, store observation]
  once --> reopen[status running, finish plan]
  receipt -->|succeeded or failed| reuse[reuse stored observation]
  reuse --> reopen
  receipt -->|started| block[409 unless reexecute, stay awaiting_human]
  gate -->|no snapshot or execute flag off| reopen
  reopen --> lease[hitl_run_leases fence]
  lease --> done[completed + hitl_decision=approved]
  reopen -->|crash, receipt already succeeded or failed| stuck[running + finished receipt]
  stuck -->|POST resume, lease free or expired| recover[re-inject observation, no second invoke]
  recover --> done
  stuck -->|live lease on another worker| busy[409 Conflict]
  pause -->|continue flag off or no checkpoint| stub[completed stub, tool not run]
  pause -->|POST reject| cancel[cancelled, tool not run]
  stuck -->|POST reject| cancel
```

| Piece | Behavior now | Still planned |
| --- | --- | --- |
| Status | `running` → `awaiting_human` → (approve) continue → `completed`, or reject → `cancelled`. `POST .../cancel` moves `awaiting_human` or a cooperative active run to `canceled` | Richer session objects beyond `session_id` |
| Trigger | Tool with `requires_human_approval` (builtin `request_run_approval`, a vertical tool that sets the flag, MCP `require_approval` / `approval_tools`) or a name matched by the tenant's effective approval policy (`PROAGENT_TOOL_APPROVAL_REQUIRED` plus optional `tenant_approval_policies`) or a pre-tool guardrail `REQUIRE_APPROVAL` decision, or `POST /api/v1/tasks/{id}/pause` | Richer policy engines beyond the built-in env hooks |
| Payload | `pending_action_json`: gated pauses store `{kind: gated_tool, tool, tool_call_id, arguments, proposed, preview}`. `arguments` is the validated snapshot re-invoked on approve. `proposed` is opaque human context (often the `action` object). `preview` is a redacted `ActionPreview` (`summary`, `risk_level`, `reversible`, `fields`, `source`) computed only at pause. Never interpreted as a URL or shell command. Manual pause payloads stay opaque objects with no tool execution and no preview. | Session-wide action schemas |
| Checkpoint | `hitl_checkpoint_json` (migration `0006`): plan, completed steps, pause locus, `gated_arguments` copied from the snapshot, optional `approved_tools` (sorted, deduplicated tool names granted with `scope="run"`), and a bounded `specialist_messages` window (role, content, name, `tool_call_id`, and `tool_calls` with `id` / `name` / `arguments`) captured at the gated pause. Session grants live in `session_tool_grants` (migration `0014`), not on the checkpoint | Per-call argument previews on the grant |
| Execute receipt | `hitl_execute_receipts` (migration `0007`): fingerprint of `(task_id, tool, args hash)`, `tool_call_id`, status `started` / `succeeded` / `failed`, observation snippet. Claimed before `invoke`; outcome stored before the task leaves `awaiting_human`. A later `running` task with a finished receipt for the open checkpoint is recovered without a second invoke. `GET /api/v1/tasks` and `GET /api/v1/tasks/{id}` include a safe summary (`hitl_execute_receipts`) | Per-call argument previews on the grant |
| Audit log | `task_audit_events` (migration `0011`): durable HITL and tenant-policy events. `GET /api/v1/tasks/{id}/audit` and `GET /api/v1/tenants/{id}/audit` | Dashboards over the audit table |
| Run lease | `hitl_run_leases` (migration `0010`): `task_id`, `owner_id`, monotonic `fence_token`, `acquired_at`, `expires_at`. `POST .../resume` and `POST .../reject` acquire the lease before mutating. A live lease returns HTTP 409. TTL is `PROAGENT_HITL_LEASE_TTL_S` (default 60s). The continue path renews while alive. After expiry another worker takes over with `fence_token + 1`. Renew, release, and final task writes match `(owner_id, fence_token)` | Per-call argument previews on the grant |
| Decide API | `POST .../resume`, `POST .../reject` require `task.decide`. `task.write` / `task.run` can create a run and cannot approve it. In-flight receipt while `awaiting_human` → HTTP 409 unless `{"reexecute": true}`. Same routes recover or fail-closed a stuck `running` task (below). Resume body `scope` is `"once"` (default), `"run"`, or `"session"`. Invalid values return HTTP 422. `scope="session"` requires a non-empty task `session_id`. `task_decide` audit logs `approval_scope` and prefers OIDC `sub` over `tenant_id`. `GET`/`DELETE /api/v1/sessions/{session_id}/approval-grants` list or revoke active grants | Per-call argument schemas on a session grant |
| Tenant policy | `GET`/`PUT`/`DELETE /api/v1/tenants/{id}/approval-policy`. `merge` unions tenant patterns with the global list. `replace` (admin only) uses the tenant list, including `[]`. No override keeps the process-wide policy. `GET`/`PUT`/`DELETE /api/v1/tenants/{id}/mcp-servers` store Streamable HTTP MCP servers per tenant | Per-tenant session grant policy |
| Orchestrator | On approve with checkpoint + `PROAGENT_HITL_RESUME_CONTINUE=true` (default): if `PROAGENT_HITL_EXECUTE_ON_APPROVE` is true (default) and the snapshot matches the checkpoint, claim a receipt, `ToolRegistry.invoke` once (schema checked again; tool must still be gated for that tenant), store the observation on the receipt, inject it, finish remaining plan steps, aggregate. When the checkpoint carries `specialist_messages`, resume restores that window, pairs the gated observation with the stored `tool_call_id`, finishes any remaining sibling calls from the same assistant turn, then continues the specialist loop so earlier observations (for example `clock` or `kb_search`) stay visible. Older checkpoints without `specialist_messages` keep the seed-observation path. A later resume with a `succeeded` or `failed` receipt reuses that observation and does not invoke. A `started` receipt while `awaiting_human` fails closed (409) until explicit `reexecute`. If the process dies after status is already `running` and the receipt is finished, `POST .../resume` re-injects that observation and finishes the checkpoint; it does not invoke, and `reexecute` does not change that. A `running` task with a `started` receipt is 409 even with `reexecute`. Execute flag false: continue with an ack and do not run the tool. Continue flag false or no checkpoint: legacy mark-completed stub, tool not run. Reject never executes. `scope="once"` (default) still pauses the next call to the same gated tool. `scope="run"` stores that exact tool name on this task's checkpoint so a later call in the same run invokes without a second pause (trace `approval_bypassed=run_grant`). `scope="session"` also writes a TTL-bounded `session_tool_grants` row for `(tenant_id, session_id, tool)` so a later task in that same session skips the pause (trace `approval_bypassed=session_grant`). A different gated tool still pauses and keeps the existing grants. Run grants survive crash recovery because they live on `hitl_checkpoint_json`. Session grants survive because they live in SQLite until `expires_at` or revoke. Pre-tool `DENY` guardrails still block a granted tool. | Per-call argument constraints on a session grant |

Toggles: `PROAGENT_HITL_RESUME_CONTINUE` (default `true`) and
`PROAGENT_HITL_EXECUTE_ON_APPROVE` (default `true`). Execute applies only on
the continue path. The exactly-once receipt is always on for that path; there
is no third flag. A tool name in the snapshot cannot select `http_fetch` or
any other tool that is not gated for that tenant. Operators may
opt in extra tools with `PROAGENT_TOOL_APPROVAL_REQUIRED` (default empty) or
MCP server `require_approval` / `approval_tools`. A tenant may store an
override in `tenant_approval_policies` (migration `0009`): `merge` unions
that tenant's patterns with the global list; `replace` uses the tenant list
only. No override keeps the global policy, so existing deployments are
unchanged. Resume still requires the tool to be gated for that tenant (or
to carry a builtin / MCP flag). Default empty leaves builtin and MCP tools
ungated except `request_run_approval`. Reject/cancel never runs the gated
tool.

### Exactly-once execute receipt

`POST .../resume` can be retried. If the process dies after `ToolRegistry.invoke`
and before the task is marked `completed`, the side effect must not run again
just because the task is still `awaiting_human`.

When execute-on-approve is on, the orchestrator does this **before** it moves
the task to `running`:

1. Schema-check the stored arguments. A failure does not `run` and does not write a receipt.
2. Insert `hitl_execute_receipts` with status `started` (unique fingerprint). The fingerprint is the SHA-256 of canonical `{task_id, tool, args_hash}`. `args_hash` is the SHA-256 of the arguments. The raw argument object is not a column. `tool_call_id` is stored beside the fingerprint. A later pause in the same task with the same tool and the same arguments is the same fingerprint and does not run again. Different arguments are a different fingerprint.
3. `ToolRegistry.invoke` once.
4. Update that same row to `succeeded` (ok result) or `failed` (tool error) and store an observation snippet (capped, opaque JSON). That update is the durable "this call is done" write. The task trace is filled in when the run finishes; the receipt is what a retry reads. A `tool_timeout` is indeterminate: the receipt stays `started`, the task stays `awaiting_human`, and resume returns HTTP 409. A plain retry does not invoke again. `reexecute: true` is the explicit second attempt. A `tool_rate_limited` result is definite: `tool.run` never started, so the receipt becomes `failed` with that observation and the run continues. A later resume reuses the failed receipt and does not invoke again.

A second resume for the same fingerprint:

| Receipt status | Task still `awaiting_human` | Task already `running` (open checkpoint) |
| --- | --- | --- |
| `succeeded` | Do not invoke. Re-inject the stored observation and continue the plan. `reexecute: true` does **not** run it again. | Same recover path: `POST .../resume` re-injects the stored observation and finishes remaining plan steps. No second invoke. `reexecute` is ignored. |
| `failed` | Do not invoke. Re-inject the stored error observation and continue, same as a tool error on the first attempt. | Same recover path. The stored error is re-injected. No second invoke. |
| `started` | Fail closed. Do not invoke. Leave the task at `awaiting_human`. HTTP 409. The side effect may already have happened, and the outcome was not stored. | Fail closed. HTTP 409. Leave the task `running`. `reexecute` is **not** accepted here: the original continue may still be in flight, and a second invoke could duplicate the side effect. |
| none | First attempt: claim `started`, then invoke. | Not a recovery. HTTP 400. The tool is not invoked. |

Explicit re-approve for `started` only while the task is still `awaiting_human`: `POST .../resume` with `{"reexecute": true}`. That runs the tool again and may duplicate the side effect. It updates the same row.

### Recover a task stuck in `running`

The receipt is finished **before** `resume` moves the task to `running`. If the process dies after that status change and before `completed`, a second resume used to be refused because the status was no longer `awaiting_human`, even though the receipt already blocked another invoke.

`POST /api/v1/tasks/{id}/resume` now recovers that case when all of these hold:

1. Status is `running`.
2. `hitl_checkpoint_json` is still the open checkpoint (not cleared; that happens on `completed` or `cancelled`).
3. The pending gated snapshot matches the checkpoint (`tool_name` and `gated_arguments`).
4. `hitl_execute_receipts` has `succeeded` or `failed` for that fingerprint, with an observation object.

The orchestrator re-injects that observation, runs the remaining plan steps, and marks the task `completed`. It does not call `ToolRegistry.invoke`. `{"reexecute": true}` does not change that. Trace phase `hitl` uses `action=recover` and the tool row is `hitl_receipt=reused`.

A live continue holds a row in `hitl_run_leases`. `POST .../resume` and `POST .../reject` acquire that lease first (`BEGIN IMMEDIATE`). If another worker still holds an unexpired lease, the call returns HTTP 409 and does not invoke or change status. The continue renews `expires_at` on a heartbeat. If the original process dies, the lease expires (`PROAGENT_HITL_LEASE_TTL_S`, default 60s) and a later resume or reject takes over with `fence_token + 1`. The stalled worker's renew and release then fail, and it does not write `completed`, `cancelled`, or `awaiting_human` over the newer worker. The gated tool still does not run a second time: recovery reuses the finished receipt.

If status is `running` and the receipt is `started`, resume returns HTTP 409 and does not invoke, including when `reexecute` is true. `reexecute` stays the explicit re-approve only for `awaiting_human`. Cancel that run with `POST .../reject`.

`POST .../reject` still never executes. It cancels `awaiting_human`, and it also cancels `running` when an open HITL checkpoint is still stored (force-cancel for a stuck continue). A `running` task with no checkpoint is refused and left running. Both routes require `task.decide`. A runner key with `task.write` / `task.run` receives 403 and the task stays `awaiting_human`.

A `running` task with an open checkpoint but no finished receipt (no row, or the snapshot does not match) is not recovered and the tool is not invoked (HTTP 400). Use reject to cancel it when a checkpoint is open. A `started` receipt in that state is the 409 above, not a 400.

### Cross-process HITL run lease

`hitl_run_leases` stores one row per task while a worker is deciding or continuing:

| Column | Meaning |
| --- | --- |
| `task_id` | Primary key, `REFERENCES tasks(id)` |
| `owner_id` | Worker identifier (`hostname:pid:uuid`) |
| `fence_token` | Starts at 1; increments on every successful acquire or takeover |
| `acquired_at` | ISO-8601 UTC |
| `expires_at` | ISO-8601 UTC. `expires_at <= now` may be taken over |

Acquire is atomic. Two concurrent workers racing on the same `task_id` cannot both succeed. Renew extends `expires_at` only when `task_id`, `owner_id`, and `fence_token` still match. Release deletes the row only on that same triple, so a stale worker cannot drop a newer lease. Before the continue writes `completed` or pauses again, and before reject writes `cancelled`, the holder checks that the fence is still active. A lost lease raises and leaves the newer worker's row alone. The lease is always released in `finally` with the matching token, including after pause-again or an exception. Default single-worker runs acquire and release on the same request, so mock demos stay unchanged.

`GET /api/v1/tasks` and `GET /api/v1/tasks/{id}` add `hitl_lease_active` (boolean) and `hitl_approved_tools` (sorted tool names granted for this run, `[]` by default). The summary lists names only. Raw arguments and secrets stay off that field.

### Run-scoped approval grants

`POST /api/v1/tasks/{id}/resume` accepts `scope: "once" | "run" | "session"`. Omitting the field keeps `"once"`, so existing clients are unchanged.

* `"once"` approves this single gated invocation. A later call to the same tool in the same run pauses again at `awaiting_human`.
* `"run"` approves this invocation and records the exact `pending_action.tool` name on this `task_id` only. Later calls to that same tool in this run skip the pause, still go through schema validation, rate limits, timeouts, and trace logging, and write `approval_bypassed: "run_grant"` on the tool trace row.
* A grant never leaks across tasks or tenants. Approving `clock` on task 1 does not cover `clock` on task 2.
* A later pause on a *different* gated tool still stops at `awaiting_human` and keeps the existing `approved_tools` list on the new checkpoint.
* Manual `POST /api/v1/tasks/{id}/pause` has no gated tool. `scope="run"` on that resume adds nothing.
* Builtin `request_run_approval` is an explicit human checkpoint. It is never added to `approved_tools`. Resuming that pause with `scope="run"` still executes this call, and any later `request_run_approval` in the same run pauses again.

After the run completes, `hitl_checkpoint_json` keeps only `approved_tools` when a run grant was stored, so `GET` can still list the names. Default `"once"` still clears the checkpoint to `{}`.

### Session-wide approval grants

`scope="session"` completes the 3-tier HITL hierarchy (`once` | `run` | `session`).

* The task must have a non-empty `session_id` (`POST /api/v1/tasks` optional field, stored on `tasks.session_id`). Missing `session_id` returns HTTP 422. The grant never falls back to a tenant-wide or global approval.
* Resume records the exact gated tool on `session_tool_grants` for `(tenant_id, session_id)` with `granted_by` preferring OIDC `sub`, `source_task_id`, `created_at`, and `expires_at`. The same tool is also added to this run's `approved_tools`.
* TTL defaults to `PROAGENT_HITL_SESSION_GRANT_TTL_S=3600`. Optional resume `grant_ttl_s` is clamped to `[60, PROAGENT_HITL_SESSION_GRANT_MAX_TTL_S]` (default max 86400). `PROAGENT_HITL_SESSION_GRANT_TTL_S=0` disables new session grants.
* A later task with the same `(tenant_id, session_id)` loads active grants and skips the pause for that tool. A different session, a different tenant, an empty `session_id`, an expired grant, or a revoked grant still pauses.
* `GET /api/v1/sessions/{session_id}/approval-grants` lists active grants. `DELETE` revokes all grants for that session, or one tool with `?tool_name=`. Both require `task.decide`. Revoke writes `session_grant.revoked`.
* Pre-tool `DENY` guardrails still block the tool. Manual `POST /api/v1/tasks/{id}/pause` is unchanged. Builtin `request_run_approval` is never session-granted.
* `task.resumed` audit details include `approval_scope="session"` and `grant_expires_at`.

Code: `proagent_os/harness/hitl.py`, `proagent_os/harness/hitl_leases.py`, `proagent_os/harness/session_grants.py`, `Orchestrator.resume_after_hitl`, migrations
`0005_task_hitl_pause` + `0006_hitl_checkpoint` + `0007_hitl_execute_receipts` + `0010_hitl_run_leases` + `0011_task_audit_log` + `0014_session_tool_grants`.
Trace phase `hitl` (`LoopPhase.HITL`). A reused or recorded execute adds
`hitl_receipt` (`reused` or `recorded`) on the tool trace row. Proactive
`emit_recommendation` is unchanged.

`GET /api/v1/tasks/{id}` and each item from `GET /api/v1/tasks` include `hitl_execute_receipts`, a summary of that task's execute receipts. The read uses the same scope as the task itself: the owning tenant (operator or readonly) or the admin key. Another tenant gets 404 on the detail route and does not see the task in the list. Each summary has the receipt id, tool name, tool call id, the first 12 hex characters of the fingerprint, `args_hash`, status (`started`, `succeeded`, or `failed`), `created_at`, `updated_at`, and a capped observation plus error. The argument object and the full fingerprint are omitted. Keys and values that look like secrets are replaced with `[redacted]`. At most the latest 50 receipts are returned. The list loads them with one indexed query for the page. This read does not claim a receipt, call `invoke`, or change resume.

The same task GETs also include `hitl_action_preview`: the stored redacted dry-run of a gated tool that is currently `awaiting_human`, or `null` for a manual pause, a completed/cancelled task, or an older paused row that has no `preview` field. Reviewers see `summary`, `risk_level` (`low` / `medium` / `high` / `critical`), optional `reversible`, bounded `fields`, and `source` (`tool` or `schema`). Raw secrets are not included.

### Typed action dry-run previews

When a gated tool pauses the run, the orchestrator builds an `ActionPreview` **before** writing `awaiting_human`. Resume re-invokes the original `arguments` snapshot and does not rebuild the preview, so the execute-receipt fingerprint `(task_id, tool, args_hash)` stays unchanged.

`Tool.preview(args, ctx)` is optional and must stay read-only. Builtin `request_run_approval` summarizes `reason` / `action` and defaults `risk_level` to `high` (`source="tool"`). MCP proxy tools name the remote server and tool, set `risk_level="high"` and `reversible=None` (`source="tool"`), and do not call `tools/call`. If `preview()` returns `None`, `build_action_preview` builds a schema fallback from the tool name, description, and validated arguments (`source="schema"`, default `risk_level="medium"`). If `preview()` raises, the pause logs a warning and uses that same fallback. A broken preview never blocks `awaiting_human`.

Preview `fields` drop or mask secret-like keys (`api_key`, `password`, `authorization`, tokens) and always pass through `redact_secrets()`. Strings and the summary are capped (summary 240 characters). The preview lives inside existing `pending_action_json`; no migration is required. `build_replay_bundle` copies the same object to `hitl.action_preview` and `task.hitl_action_preview` and keeps `schema_version: "1.0"`.

### Specialist message-history checkpoint

When a specialist pauses on a gated tool, the orchestrator stores the current
ReAct window on `hitl_checkpoint_json["specialist_messages"]`. The list
includes the system prompt, the user goal, earlier assistant tool-call turns,
their paired tool observations, and the triggering assistant turn. The gated
call itself has no observation yet; resume injects that observation against
the stored `tool_call_id`. If the assistant emitted several tool calls in one
turn, completed siblings keep their observations and any remaining calls run
after the approved gated observation so the next `llm.chat` sees fully paired
`tool_call_id`s.

The stored window is bounded (message count, per-message content, and total
size). Oversized tool outputs are clipped or pruned with the same
boundary-aware helpers used by specialist-loop compaction, and assistant
tool-call groups stay intact. No migration is required: the field lives
inside the existing checkpoint JSON. Older checkpoints without
`specialist_messages` resume through the previous seed path. The execute
receipt fingerprint stays `(task_id, tool, args_hash)`.

`build_replay_bundle` copies the window to `hitl.specialist_messages`
(`null` when absent) and always runs `redact_secrets()`. `schema_version`
stays `"1.0"`.

### Dedicated task audit table

HITL lifecycle actions and tenant approval-policy changes are written to
`task_audit_events` (migration `0011`) in addition to the existing structured
logger lines. Columns: `id`, `tenant_id`, `task_id` (empty string for
tenant-level events), `event_type`, `actor`, `role`, `auth_method`,
`details_json`, `created_at`. Indexes: `(tenant_id, created_at DESC)` and
`(task_id, created_at ASC)`.

`details_json` always passes through `redact_secrets` before storage. Raw
tool arguments, API keys, and OIDC tokens are not stored. Actor prefers
OIDC `sub`, then the tenant id.

Recorded event types:

* `task.paused` — manual `POST /api/v1/tasks/{id}/pause` (`reason`, `manual: true`) and orchestrator gated-tool pause (`tool`, `reason`, plus redacted `preview_risk_level`, `preview_source`, and `preview_summary` when a preview was stored)
* `task.resumed` — `POST .../resume` (`approval_scope`, `reexecute`, `has_note`, and `grant_expires_at` when `scope="session"`)
* `task.rejected` — `POST .../reject` (`has_note`)
* `task.approval_bypassed` — a run-scoped or session-scoped grant skipped a pause (`tool`, `grant_scope: "run"` or `"session"`)
* `session_grant.revoked` — `DELETE /api/v1/sessions/{session_id}/approval-grants` (`session_id`, `tool_name`, `revoked`)
* `tenant.approval_policy.updated` / `tenant.approval_policy.deleted` — successful `PUT` / `DELETE` of `/api/v1/tenants/{id}/approval-policy` (`mode`, `patterns`)

`GET /api/v1/tasks/{task_id}/audit?limit=100` requires `task.read` and uses
the same tenant isolation as `GET /api/v1/tasks/{task_id}` (missing or
cross-tenant non-admin → 404). Events are chronological
(`created_at ASC, id ASC`). The body is
`{"task_id", "tenant_id", "events"}`.

`GET /api/v1/tenants/{tenant_id}/audit?limit=100&event_type=...` requires
`task.read`. Cross-tenant access matches
`GET /api/v1/tenants/{tenant_id}/approval-policy` (404). Events are
newest-first (`created_at DESC, id DESC`). `limit` is clamped to
`1..500` (default 100). The body is `{"tenant_id", "events"}`.

`build_replay_bundle` includes a redacted `audit_events` list. `schema_version`
stays `"1.0"`.

## Industry references (prefer official)

| Theme | Source | URL |
| --- | --- | --- |
| Explicit agent / runner loop | OpenAI — Running agents | https://developers.openai.com/api/docs/guides/agents/running-agents |
| Agents SDK primitives + tracing | OpenAI Agents SDK | https://openai.github.io/openai-agents-python/ |
| Client tool-use agentic loop | Anthropic — How tool use works | https://platform.claude.com/docs/en/agents-and-tools/tool-use/how-tool-use-works |
| Computer-use + human confirm for consequential actions | Anthropic — Computer use tool | https://platform.claude.com/docs/en/agents-and-tools/tool-use/computer-use-tool |
| HITL interrupt / resume | OpenAI Agents — Human-in-the-loop | https://openai.github.io/openai-agents-python/human_in_the_loop/ |
| Graph interrupt + resume value | LangGraph — Interrupts | https://docs.langchain.com/oss/python/langgraph/interrupts |
| Plan-and-execute vs ReAct | LangChain blog — Plan-and-Execute Agents | https://www.langchain.com/blog/planning-agents |
| Trajectory / tool-path evaluation | LangSmith — Evaluate a complex agent | https://docs.langchain.com/langsmith/evaluate-complex-agent |
| Multi-agent runtime + eval criteria | Google ADK | https://docs.cloud.google.com/gemini-enterprise-agent-platform/build/adk |
| ADK trajectory criteria | Google ADK — Evaluation criteria | https://adk.dev/evaluate/criteria/ |
| ReAct (reason + act interleaved) | Yao et al., 2022 | https://arxiv.org/abs/2210.03629 |
| Toolformer (self-supervised tool APIs) | Schick et al., 2023 | https://arxiv.org/abs/2302.04761 |
| Plan-and-Solve prompting | Wang et al., 2023 | https://arxiv.org/abs/2305.04091 |
| Session / context compaction | OpenAI sessions + Anthropic long-context practice | See MEMORY.md |

ProAgent’s planner → specialists → aggregator is closest to **plan-and-execute**;
each specialist’s tool rounds are a **ReAct-style** inner loop; optional
`LoopPhase.REPLAN` is the outer revise ring (Plan-and-Solve shaped). We do not
vendor LangGraph/CrewAI; we keep a small FastAPI + SQLite product shell.


## Session / context compaction (stub)

Long chats are compacted before planner/specialist prompts so the model window
stays bounded — aligned with OpenAI session/conversation management and
Anthropic’s “keep recent tool results, compress older history” practice.
`PROAGENT_COMPACTION_SUMMARIZER` defaults to `extractive` (no model call).
`llm` summarizes the folded turns with the configured chat client and falls
back to extractive on failure, recorded on summary meta and the compaction trace.

```mermaid
flowchart LR
  hist[Conversation messages] --> thresh{Over max messages or chars?}
  thresh -->|no| raw[Use raw window]
  thresh -->|yes| fold[Fold older into summary]
  fold --> keep[Keep system + last N raw]
  keep --> llm[Planner / specialist context]
```

| Piece | Now (stub) | Planned |
| --- | --- | --- |
| Trigger | `PROAGENT_COMPACTION_MAX_MESSAGES` / `MAX_CHARS` | Per-tenant token budgets |
| Strategy | Keep system + last N; extractive summary of older. Optional `PROAGENT_COMPACTION_SUMMARIZER=llm` (chat provider, extractive fallback) | Dedicated compaction model; structured memory objects |
| Tokens | `approx_chars` | Optional tiktoken / provider usage |
| Audit | `summary` message meta + `tenant_memory` kind=`compaction`; trace phase `compaction` | Compaction event table / dashboards |
| Wire-up | `ConversationMemory.compact_if_needed` + prior-context block in orchestrator | Full session object shared across runner turns |

Details and env knobs: [MEMORY.md](MEMORY.md).

## Long-term agent memories (opt-in recall)

Durable facts live in `agent_memories` (migration `0020_agent_memories`), separate from conversation compaction. Callers write through `POST /api/v1/memories` or the builtin `memory_save` tool; specialists can call `memory_search`. Search is a zero-dependency hybrid rank (keyword overlap including CJK bigrams, tag bonus, importance, recency). `PROAGENT_MEMORY_AUTO_INJECT` defaults to `false`, so existing runs issue zero `agent_memories` queries. When true, the orchestrator recalls up to `PROAGENT_MEMORY_INJECT_LIMIT` memories for `(tenant_id, user_input, session_id)` and injects an untrusted-data block into planner and specialist context, capped by `PROAGENT_MEMORY_INJECT_MAX_CHARS`. Tools always use the execution context tenant and session; they never trust a model-supplied tenant id. See [MEMORY.md](MEMORY.md).

## Boundary-aware context compaction (specialist tool loop)

Session compaction above folds **conversation** turns stored in SQLite. This
pass is the inner ReAct loop: before each specialist `llm.chat`, the harness
may compact the in-memory tool-calling window. It follows the same two
defenses as Anthropic tool-result clearing and OpenAI Agents session
management: drop bulky old observations first, then fold older middle steps
if the character budget is still exceeded.

The pass is **opt-in**. `PROAGENT_CONTEXT_COMPACT_MAX_CHARS` defaults to `0`
and `PROAGENT_CONTEXT_COMPACT_ENABLED` defaults to `false`, so mock demos
and CI keep the full specialist history. A positive
`PROAGENT_CONTEXT_COMPACT_MAX_CHARS` still enables the historical character
budget even when `ENABLED` is unset. A tenant row in
`tenant_context_policies` (migration `0012`) can override `enabled`,
`max_tokens`, `keep_recent_groups`, `observation_max_chars`, and
`tokenizer`. `NULL` inherits the process-wide value. `enabled=0` turns
compaction off for that tenant.

```mermaid
flowchart LR
  hist[Specialist messages] --> resolve[Resolve tenant policy]
  resolve --> off{enabled and budget > 0?}
  off -->|no| raw[Send full window]
  off -->|yes| t1[Tier 1: prune old bulky tool results]
  t1 --> budget{Still over budget?}
  budget -->|no| send[Send compacted window]
  budget -->|yes| t2[Tier 2: fold middle atomic groups]
  t2 --> send
```

| Piece | Behavior |
| --- | --- |
| Trigger | Process-wide `PROAGENT_CONTEXT_COMPACT_MAX_CHARS` / `MAX_TOKENS` / `ENABLED`, plus optional `tenant_context_policies`. Tier 1 also runs when an old tool result exceeds `observation_max_chars` (`PROAGENT_CONTEXT_COMPACT_MAX_TOOL_RESULT_CHARS`) |
| Token budget | When `max_tokens > 0`, the window is measured with `estimate_messages_tokens`. `tokenizer=heuristic` uses the character estimator. `auto` / `tiktoken` lazy-import optional `tiktoken` (`encoding_for_model`, else `cl100k_base`) and fall back to the heuristic if the package is missing or encoding fails |
| Atomic groups | An `assistant` message with `tool_calls` stays with every immediately following matching `role=tool` row. Compaction never splits that pair |
| Pinned | Leading `system` prompt(s), the first `user` task/goal, and the last `keep_recent_groups` groups (default 4) |
| Tier 1 stub | JSON with `pruned: true`, `tool_call_id`, `name`, `original_chars`, `ok` / `error` when detectable, and a short head/tail `preview` |
| Tier 2 summary | One `role=user` message starting with `[Compacted earlier steps]` plus a bullet digest of tools and outcomes. `user` is accepted by the OpenAI-compatible client without a mid-thread `system` insert |
| Safety | Pure / deterministic; does not mutate the loop's stored messages. A second pass does not re-wrap stubs or summaries. Remaining `tool_call_id`s stay paired |
| Tenant API | `GET`/`PUT`/`DELETE /api/v1/tenants/{id}/context-policy` return `{tenant_id, override, effective}`. Read requires `tenant.policy.read`; write requires `tenant.policy.write`. Cross-tenant access is 404. PUT/DELETE write `tenant.context_policy.updated` / `tenant.context_policy.deleted` to `task_audit_events` |
| Audit | Structured log `context_compacted pruned_tool_results=... compacted_groups=... chars_saved=... tokenizer_backend=...` and trace phase `compaction` with `kind=context` plus `tokenizer_backend` |

Code: `proagent_os/harness/context_compaction.py`, tenant store in
`proagent_os/harness/context_policy.py`, wired in `Orchestrator._run_specialist`.
`tiktoken` is optional and is not a package dependency.

| Env | Default | Meaning |
| --- | --- | --- |
| `PROAGENT_CONTEXT_COMPACT_ENABLED` | `false` | Explicit enable flag. A positive `MAX_CHARS` or `MAX_TOKENS` still enables the pass |
| `PROAGENT_CONTEXT_COMPACT_MAX_CHARS` | `0` | Character budget for the specialist window. `0` disables unless a token budget or tenant override is set |
| `PROAGENT_CONTEXT_COMPACT_MAX_TOKENS` | `0` | Token budget. `0` leaves the historical character budget in charge |
| `PROAGENT_CONTEXT_COMPACT_KEEP_RECENT_GROUPS` | `4` | Recent atomic groups kept verbatim (min 1) |
| `PROAGENT_CONTEXT_COMPACT_MAX_TOOL_RESULT_CHARS` | `2000` | Old tool results longer than this are pruned |
| `PROAGENT_CONTEXT_COMPACT_PREVIEW_CHARS` | `240` | Head/tail preview length on pruned stubs |
| `PROAGENT_CONTEXT_COMPACT_TOKENIZER` | `auto` | `auto`, `heuristic`, or `tiktoken`. Missing `tiktoken` falls back to `heuristic` |

## Plan-and-replan outer loop

Aligns with **LangGraph plan-and-execute** (execute then optionally replan) and
**Plan-and-Solve** (arxiv 2305.04091: revise the plan). The specialist
ReAct-style tool loop is unchanged; this is the OUTER planner ring.

```mermaid
flowchart LR
  steps[Specialist steps done] --> budget{Run budget exceeded?}
  budget -->|yes| agg[AGGREGATE]
  budget -->|no| trig{Trigger?}
  trig -->|heuristic empty/failed or LLM insufficient / force| cap{attempt < max?}
  trig -->|sufficient or disabled| agg
  cap -->|yes| replan[REPLAN: planner + prior plan + observations]
  cap -->|no| agg
  replan --> steps
```

| Piece | Behavior |
| --- | --- |
| Knob | `PROAGENT_REPLAN_ENABLED` default **false** (zero behavior change); `PROAGENT_REPLAN_MAX` default 1; `PROAGENT_REPLAN_FORCE` fixtures/demos only |
| Judge | `PROAGENT_REPLAN_JUDGE=heuristic` (default): empty plan, empty step results, empty aggregate inputs, all steps failed, or force. Zero extra LLM calls. `llm`: one low-temperature chat call after specialists; JSON `{sufficient, reason, follow_up_hint}`. Invalid judge env values fall back to `heuristic`. LLM transport/parse failure (including mock non-JSON) logs a warning and uses the heuristic (`judge=heuristic_fallback`) |
| Planner input | Prior plan JSON + observations summary; LLM `follow_up_hint` is appended when the judge says insufficient |
| Trace | `LoopPhase.REPLAN` decision event + planner output (`replan: true`). LLM path records `judge` (`llm` or `heuristic_fallback`) and `reason` |
| Budgets | `PROAGENT_RUN_MAX_TOKENS` / `PROAGENT_RUN_MAX_COST_USD` default `0` (unlimited). A positive cap stops extra specialist tool rounds and outer replans, writes `LoopPhase.BUDGET` with `status=budget_exceeded`, and still aggregates the best partial answer |
| DAG order | Optional step `id` and `depends_on`. `order_plan_steps` runs a deterministic topological sort (original index ties). Cycles, duplicate ids, or unknown deps fall back to sequential order |
| DAG waves | `group_plan_waves` splits a valid DAG into Kahn levels. Wave 0 is every step with no unsatisfied deps; wave k is every step whose deps all landed earlier. Independent steps in a wave keep original plan index order. Flat plans without `depends_on`, and invalid DAGs, stay sequential single-step waves |
| Parallel waves | `PROAGENT_DAG_MAX_CONCURRENCY` default **1** (sequential, zero extra tasks). A value `> 1` runs ready non-reused steps in a multi-step wave concurrently via `asyncio.gather`, bounded by `asyncio.Semaphore`. Sibling steps see a read-only snapshot of upstream `completed_steps`. After the wave, outputs and trace rows merge in deterministic wave order. Reused replan siblings inject cached results without taking a semaphore slot or calling a specialist. If the run budget is already exhausted before a wave, the harness writes `LoopPhase.BUDGET` and stops further specialist work. A HITL pause waits for sibling tasks to settle, keeps completed siblings on the checkpoint, and resume skips those finished steps |
| Reuse | On replan, unchanged succeeded steps are skipped (`reused: true` on the specialist trace). Named steps match by `id`; unnamed steps match by normalized `(agent, goal)`. Dependents re-run if any upstream step is new, edited, failed, or re-executed. Reused steps spend no extra `RunBudget` tokens or cost |
| Scope | Whole-plan re-call, then DAG-ordered execution with selective reuse of succeeded steps. Parallel specialist execution of independent DAG nodes is opt-in |

Code: `proagent_os/harness/replan.py`, `proagent_os/harness/budget.py`,
`proagent_os/harness/dag.py`, hooks in `orchestrator.py`. HITL pause still
short-circuits the replan ring (human decides next). Token totals reuse
`llm_usage_breakdown` so they match `usage_events` `llm_tokens` quantities.
Cost prefers a provider `usage.cost_usd` when present, otherwise a shared
per-million estimate.

A revised plan may keep an unchanged succeeded step with the same `id` or
the same `(agent, goal)`. The harness injects the cached result for later
steps and writes a specialist trace row with `reused: true`, `step_id`, and
`replan_round`. Flat plans without `id` / `depends_on` still run in the
original sequential order; on replan, unchanged succeeded steps can be
skipped while newly added or edited steps run. Replay bundles keep
`schema_version: "1.0"` and copy `reused` / `step_id` / `replan_round`.
When a valid DAG wave runs with `parallel_wave_size > 1`, specialist
trace rows also carry `wave_index` and `parallel_wave_size`; replay
copies those fields and still keeps `schema_version: "1.0"`.

## Tool schema hardening

Arguments from the model are checked against each tool's `parameters` JSON schema
before `Tool.run` (OpenAI FunctionTool / Anthropic tool_use). Failures become
specialist observations with `schema_validation_failed`; the tool does not execute.
Knob: `PROAGENT_TOOL_SCHEMA_STRICT` (default on).

OpenAI structured tool schemas are implemented as an opt-in. Default
`PROAGENT_LLM_STRICT_TOOLS=false` leaves the historical function-tool wire
format unchanged for mock and third-party OpenAI-compatible endpoints. When
the flag is true, `ToolRegistry.openai_tools` runs compatible tools through
`to_strict_openai_tool`: every object with `properties` sets
`additionalProperties: false`, every property is listed in `required`, and
originally optional properties accept `null`. Incompatible schemas (free-form
objects, `additionalProperties: true`, `patternProperties`) stay non-strict
for that tool only. Before `run`, optional `null` values are stripped so
handlers keep their default arguments. The extra check
(`PROAGENT_TOOL_VALIDATE_ARGS`, or automatically when strict tools are on)
returns `invalid_arguments: ...` and does not execute. Details: [TOOLS.md](TOOLS.md).

## MCP client (opt-in)

`PROAGENT_MCP_ENABLED` defaults to **false**. The adapter module is not imported
and no MCP process starts and no HTTP session opens, so the mock path is
unchanged. When the flag is on, configured stdio servers are started and
Streamable HTTP endpoints are initialized at registry build; their tools are
registered on the same `ToolRegistry` as `mcp_{server}_{tool}`. The specialist
loop calls them through `ToolRegistry.invoke` (schema check, then `tools/call`).
A specialist sees a remote tool only if its YAML `tools:` list names it.
Global sessions are process-wide. Streamable HTTP uses one MCP
endpoint, JSON or request-scoped SSE responses, and SSRF checks that block
private URLs unless `allow_private_url` is set. HTTP `tools/call` uses
`httpx.AsyncClient` so a registry timeout cancels the in-flight POST.
Remote tools stay ungated unless the server entry sets `require_approval` or
`approval_tools`, or `PROAGENT_TOOL_APPROVAL_REQUIRED` matches the registry
name. A gated MCP tool pauses on the same HITL path as `request_run_approval`.
Invalid approval fields skip that server. Details: [TOOLS.md](TOOLS.md).

## Per-tenant MCP sessions

Tenants may store their own Streamable HTTP MCP servers in
`tenant_mcp_servers` (migration `0013`). `stdio` is rejected: a tenant cannot
spawn a host subprocess. URLs are checked with the same SSRF / private-IP /
DNS-rebinding rules as the global client, both on save and at connect /
request time. Private and metadata addresses are refused unless the operator
sets `PROAGENT_MCP_HTTP_ALLOW_PRIVATE_HOSTS=true`. Bearer tokens are not
stored: `auth_env_var` names an environment variable whose value is sent as
`Authorization: Bearer <val>` at runtime. Extra header values that look like
secrets are redacted on read and in `task_audit_events`.

A run builds a lightweight tool view for that `tenant_id` and overlays the
tenant's enabled MCP tools on the shared `ToolRegistry` without mutating it.
Tenant A's tools are not listed or invocable for Tenant B. Specialists may
call those discovered names even when the agent YAML omits them. HITL
`require_approval` / `approval_tools`, tenant approval-policy overrides,
`Tool.preview()`, timeouts, rate limits, and `resume_after_hitl` all use
that overlay. No configured servers means zero network calls. An unreachable
server is logged and skipped; the rest of the run continues.
`GET`/`PUT`/`DELETE /api/v1/tenants/{id}/mcp-servers` reuse
`tenant.policy.read` / `tenant.policy.write` and the approval-policy
cross-tenant 404. PUT/DELETE write `tenant.mcp_server.updated` /
`tenant.mcp_server.deleted`. Details: [TOOLS.md](TOOLS.md).

## Per-tenant custom HTTP tools

`PROAGENT_CUSTOM_HTTP_TOOLS_ENABLED` defaults to **false**. Management
routes under `/api/v1/tools/http` return HTTP 404 and runs do not overlay
tenant HTTP tools. When enabled, tenants register REST tools or import an
OpenAPI 3.x spec without writing Python. Migration `0031_custom_http_tools`
stores `tenant_http_tools`. The registry name is `http_<name>`. Secret
headers stay in `secret_headers_json` and are omitted from API responses.
HTTPS is required unless `PROAGENT_CUSTOM_HTTP_TOOLS_ALLOW_HTTP=true`.
Private and metadata addresses stay blocked unless
`PROAGENT_CUSTOM_HTTP_TOOLS_ALLOW_PRIVATE_NETS=true`. Redirects are not
followed. Mutating methods default to HITL approval. GET tools may use the
response cache when it is enabled. Details: [TOOLS.md](TOOLS.md).

## Per-tenant inbound webhook event triggers (opt-in)

`PROAGENT_EVENT_TRIGGERS_ENABLED` defaults to **false**. Management routes
under `/api/v1/triggers` and the public ingest route
`POST /api/v1/hooks/{trigger_id}` return HTTP 404 until an operator opts in.
When enabled, a tenant stores rows in `tenant_event_triggers` (migration
`0032_event_triggers`). Names match `^[a-zA-Z0-9._-]{1,80}$` and are unique
per tenant. The signing secret is minted when omitted, returned once on
create or rotate, and never listed.

Ingest streams the body and returns HTTP 413 when it exceeds
`PROAGENT_EVENT_TRIGGERS_MAX_BODY_BYTES` (default 262144). HMAC-SHA256 is
verified over the raw bytes with `hmac.compare_digest`. The configured
`signature_header` accepts `sha256=<hex>` or raw hex. When
`X-ProAgent-Timestamp` is present, the request must fall inside
`PROAGENT_EVENT_TRIGGERS_TIMESTAMP_TOLERANCE_SECONDS` (default 300).
Optional `event_filters` match dot-paths against the parsed JSON.
`delivery_id_header` (default `X-Delivery-Id`) deduplicates
`(trigger_id, delivery_key)` and concurrent duplicates return HTTP 200
`deduplicated`. Per-trigger `cooldown_seconds` returns HTTP 429
`rate_limited`. Tenant spend quotas still apply.

`prompt_template` uses `{{dot.path}}` substitution over dicts and lists
only. Missing keys render as `[missing]`. The rendered prompt is DLP-scrubbed
when the tenant policy is enabled, and the payload is wrapped as untrusted
data before the existing orchestrator path (HITL, guardrails, quotas, audit
log). `execution_mode=background` (default) returns HTTP 202;
`sync` returns HTTP 200 with `task_id`, `task_status`, and `answer`.
Deliveries land in `event_trigger_deliveries`. Reads require `triggers.read`;
writes require `triggers.write`. Named scoped keys must carry the matching
permission.

## Per-tenant lifecycle webhooks (opt-in)

Tenants may register signed outbound webhooks in `tenant_webhooks`
(migration `0016`). Supported events are `task.completed`, `task.failed`, `task.canceled`,
`hitl.paused`, `hitl.resumed`, and `hitl.rejected`. `events_json` is a
JSON list of those names or `["*"]`. A tenant with no enabled rows does
no webhook network I/O and does not add task latency.

Each delivery POSTs a secret-redacted JSON body and signs
`{timestamp}.{raw_json_body}` with HMAC-SHA256. Headers are
`X-ProAgent-Event`, `X-ProAgent-Delivery`, `X-ProAgent-Timestamp`, and
`X-ProAgent-Signature: t=<unix_ts>,v1=<hex>`. The signing secret is
minted as `whsec_…` when the caller omits one, returned only on create,
and never listed. `verify_webhook_signature` checks the header with
`hmac.compare_digest` and a default 300s timestamp window.

URLs reuse the MCP client's SSRF / private-IP / DNS-rebinding checks on
save and again at delivery. Private and metadata addresses are refused
unless `PROAGENT_WEBHOOK_ALLOW_PRIVATE_URLS=true`. Delivery uses a
bounded timeout (`PROAGENT_WEBHOOK_TIMEOUT_S`, default 5s) and retries
network errors, HTTP 5xx, and 429 up to `PROAGENT_WEBHOOK_MAX_RETRIES`
(default 2). Other 4xx responses are not retried. Attempts land in
`webhook_deliveries`. A slow or failing receiver never fails the task:
dispatch is fire-and-forget on a bounded thread pool.
`GET`/`POST`/`DELETE /api/v1/tenants/{id}/webhooks` and
`GET .../webhooks/{webhook_id}/deliveries` reuse `tenant.policy.read` /
`tenant.policy.write` and the approval-policy cross-tenant 404.

## Real-time task execution stream (SSE)

`POST /api/v1/tasks/stream` accepts the same JSON body as
`POST /api/v1/tasks` (`input`, optional `conversation_id`, optional
`session_id`, optional `output_schema` / `output_schema_name`) and the same tenant bearer, `task.write` RBAC, and
`/api/v1` rate limit. Admin keys still receive HTTP 400. The response
is `text/event-stream` with `Cache-Control: no-cache` and
`X-Accel-Buffering: no`. When GenAI tracing is on, the existing HTTP
middleware still writes the W3C `traceparent` response header.

The default create route is unchanged. `Orchestrator.run_task` takes an
optional `event_sink`. `None` (the default) allocates no queue and
formats no SSE frames.

Each event is a standard SSE frame:

```
id: <seq>
event: <event_name>
data: <compact JSON>

```

`id` starts at 1 and increases by one. `data` always includes `task_id`
and `timestamp`. Secret-like keys and inline `sk-` / `Bearer` / `ghp_`
tokens are redacted with the same helpers as replay export.

| Event | When | Main `data` fields |
| --- | --- | --- |
| `task.started` | Task row inserted | `task_id`, `tenant_id`, `session_id` if present |
| `plan.created` | Planner (or replan) returns | `step_count`, `replan_round`, `waves` |
| `step.started` / `step.completed` | Specialist step begins / finishes | `step_index`, `step_id`, `agent`, `reused`, `wave_index`, `parallel_wave_size` |
| `tool.called` | Tool invoke, deny, or HITL gate | `tool`, `ok`, `guardrail_action`, `hitl_paused` |
| `guardrail.triggered` | Pre-tool or post-tool `deny` / `require_approval` | `tool`, `action`, `rule`, `reason` |
| `hitl.paused` | Run pauses for a human | `task_id`, `tool`, `preview` |
| `budget.exceeded` | Per-run token/cost cap hits | `reason`, `tokens`, `cost_usd` |
| `task.completed` | Aggregator finished | `task_id`, `status`, `answer`, `summary`, plus the create-task result fields (`structured_output*` when `output_schema` was set) |
| `task.failed` | Unhandled run error | `task_id`, `error` (sanitized; no traceback) |
| `task.canceled` | Cooperative cancel finished | `task_id`, `status`, `cancel_reason`, `canceled_at` |

The stream always ends with one terminal event: `task.completed`,
`hitl.paused`, `task.canceled`, or `task.failed`. Parallel DAG waves
(`PROAGENT_DAG_MAX_CONCURRENCY > 1`) may interleave step events, but
each SSE frame is written atomically. Idle periods longer than
`PROAGENT_SSE_HEARTBEAT_S` (default 15; `0` disables) emit a comment
keepalive `: keepalive`. `PROAGENT_SSE_QUEUE_MAXSIZE` (default 256)
bounds the in-memory event queue. Client disconnect cancels the
background run task. No migration and no new dependency.

## Structured task output (`output_schema`)

`POST /api/v1/tasks` and `POST /api/v1/tasks/stream` accept optional
`output_schema` (a JSON Schema object) and optional `output_schema_name`.
Omitting the schema keeps the historical free-text aggregator answer.
Ingress rejects a non-object schema, unknown `type` values, `$ref`,
tuple-form `items`, depth over 12, more than 400 nodes, or a payload
over 32 KiB with HTTP 422.

When a schema is present, the aggregator prompt includes the schema and
asks for JSON only. OpenAI-compatible providers also receive
`response_format` `json_schema` on that final call (not on tool rounds).
The mock provider synthesizes a deterministic instance so offline demos
stay green. The harness extracts JSON from raw text or a fenced
```` ```json ```` block, then validates with the same stdlib subset used
for tool arguments, extended with `const`, bounds, and `anyOf` / `oneOf`.

Invalid output is not treated as success. The orchestrator feeds the
exact validation errors back to the model for up to
`PROAGENT_STRUCTURED_OUTPUT_MAX_RETRIES` repair passes (default 2,
clamped `>= 0`). Repair stops early when `RunBudget` is exhausted.
A valid value is stored in `tasks.structured_output_json`. After the
retry bound, the task still completes with the raw `result`,
`structured_output_valid=false`, and a sanitized error. HITL pause
stores the schema on `hitl_checkpoint_json` so resume still enforces it.

`GET /api/v1/tasks/{id}`, create responses, and SSE `task.completed`
include secret-redacted `structured_output`, `structured_output_valid`,
and `structured_output_error` when a schema was requested. Replay export
records `output_schema_present` and `structured_output_valid`. GenAI
`invoke_agent` spans record schema presence and validity; raw structured
content stays off spans unless `PROAGENT_OTEL_CAPTURE_CONTENT=true`.
Migration `0015_task_structured_output` adds the task columns. No new
dependency.

## Cooperative task cancellation

`POST /api/v1/tasks/{task_id}/cancel` accepts an optional JSON body
`{"reason":"..."}`. The reason is stripped; empty is allowed; more than
500 characters after strip returns HTTP 422. The route requires a tenant
API key and `task.write` (same writer guard as `POST /api/v1/tasks`).
A missing task and a non-admin cross-tenant id both return 404.

Durable state lives in `task_cancellations` (migration `0018`), keyed by
`(tenant_id, task_id)`, with `requested_at`, `canceled_at`, `reason`, and
`requested_by`. An in-process registry of `asyncio.Event` wakeups lets a
running loop notice immediately; a cancel issued in another process is
visible on the next planner / step / LLM / tool boundary via one indexed
lookup. When no cancel has been requested, that lookup is the only extra
DB work, and only at those boundaries.

State transitions:

* Already `canceled`: HTTP 200 with the canceled task payload,
  `canceled: true`, and `idempotent: true`. No second audit row and no
  second `task.canceled` webhook.
* Already terminal (`completed`, `failed`, HITL `cancelled`, `rejected`):
  HTTP 409.
* `awaiting_human`: the task moves to `canceled` immediately. Pending
  HITL checkpoint and `pending_action` are cleared so a later
  `POST /api/v1/tasks/{id}/resume` or `POST .../reject` returns HTTP 409. The
  route writes `task.canceled` to the audit log and dispatches the
  `task.canceled` webhook when the tenant has one enabled.
* Active (`running` / `pending` / `in_progress` / `queued`): the request is
  persisted, the in-process event is set, `task.cancel_requested` is
  audited, and the response is HTTP 200 with the current status and
  `cancel_requested: true`. The orchestrator then stops at the next
  safe boundary, persists `status="canceled"` (not `failed`), emits
  SSE `task.canceled`, records the OTel span attribute, writes
  `task.canceled` to the audit log, and dispatches the webhook. A
  background task canceled while still `queued` never acquires a
  runner slot and never calls the LLM or tools.

`POST /api/v1/tasks/{id}/resume` and `POST /api/v1/tasks/{id}/reject`
refuse a `canceled` task with HTTP 409.

## LLM provider fallback and circuit breaker

`PROAGENT_LLM_FALLBACKS_JSON` is empty by default. The factory then
returns the primary mock or OpenAI-compatible client unwrapped, so mock
CI and demos pay no extra hop. When the value is a JSON array with at
least one valid target, `build_llm_client()` wraps
`[primary, *fallbacks]` in `FallbackLLMClient`
(`proagent_os/llm/fallback.py`).

Each target object may set `name`, `provider` (`openai_compat` or
`mock`), `base_url`, `model`, `timeout_s`, and either `api_key` or
`api_key_env`. `api_key_env` is resolved from the process environment
at build time. Keys are never logged, never written to
`snapshot()`, and never attached to health or span attributes.
Invalid JSON or a non-array value logs a warning and stays
primary-only. Malformed entries are skipped.

Retryable failures fail over to the next target: HTTP `408`, `429`,
`500`, `502`, `503`, `504`, timeouts, and connection / transport
errors. `TaskCanceledError`, `asyncio.CancelledError`, and HTTP
`400` / `401` / `403` / `404` / `422` propagate immediately and do
not trip a breaker. The router calls `raise_if_current_canceled()`
before each fallback target.

Each target has its own circuit breaker
(`PROAGENT_LLM_CB_FAILURE_THRESHOLD`, default 3, clamped `[1, 100]`;
`PROAGENT_LLM_CB_COOLDOWN_S`, default 30s, clamped `[1.0, 3600.0]`).
After that many consecutive retryable failures the circuit opens and
later calls skip the target. When the cooldown elapses the circuit
becomes half-open and allows one probe: success resets to closed with
zero consecutive failures; a retryable probe failure re-opens
immediately.

If every circuit is open, the router does not give up without a
call. It probes the target whose cooldown is closest to expiring
(chain order breaks ties). A successful probe resets that target.
If the probe fails, the last error is raised.

When a GenAI span is active, the router records
`proagent.llm.target`, `proagent.llm.circuit_open`,
`proagent.llm.fallback_from`, and `proagent.llm.fallback_to`.
Tracing off means zero extra span work. The winning target's
`LLMResponse` (model and usage) is returned unchanged so token and
cost budgets still account for the model that actually answered.
`GET /health` adds a non-sensitive `llm_fallback` object only when
the chain is configured.

## Role-based LLM routing

`PROAGENT_LLM_ROLE_MODELS_JSON` is empty by default. The factory then
does not build a router, and planner, specialist, judge, and
synthesizer calls all use the single default client (primary, or the
fallback chain when that is configured). Mock CI and demos pay no
extra hop.

When the value is a JSON object with at least one role,
`build_llm_router()` returns a `RoleLLMRouter`
(`proagent_os/llm/router.py`). Supported roles:

| Role | Harness stage |
| --- | --- |
| `planner` | Planning and replanning |
| `specialist` | Specialist tool-calling loop, including the forced final turn |
| `judge` | Optional LLM replan sufficiency judge (`PROAGENT_REPLAN_JUDGE=llm`) |
| `synthesizer` | Aggregator final answer, structured-output repair, and optional session LLM compaction (`PROAGENT_COMPACTION_SUMMARIZER=llm`) |

Specialist-loop context compaction (`PROAGENT_CONTEXT_COMPACT_*`) is a
local prune/fold pass and does not call a model. The golden-task eval
judge (`PROAGENT_EVAL_JUDGE=llm`) stays on the default client.

Each role value is either a model-id string (`"gpt-4.1-mini"`), which
clones the primary provider, `base_url`, and API key, or an object
`{"model", "provider", "base_url", "api_key_env", "timeout_s"}`.
Unspecified object fields inherit from the primary settings.
`provider` is `openai_compat` or `mock`. A mock primary (or openai
without a key) builds `MockLLMProvider(model=...)` so tests and local
dev stay offline. Unconfigured roles use `default`.

Invalid JSON, a non-object value, an unknown role name, or a missing
`model` raises `ValueError`. `api_key_env` is resolved from the
process environment at parse/build time. Inline keys, if present, are
used only to construct the client. Keys are never logged, never
written to `snapshot()`, and never returned by `GET /health`.

When `PROAGENT_LLM_FALLBACKS_JSON` is also set, each role override is
wrapped as `FallbackLLMClient([role_target, default])`. A retryable
role failure fails over to the existing default chain. Circuit
breaker logic stays in `FallbackLLMClient`. Unconfigured roles keep
using `default` directly.

`RoleLLMRouter.for_role(role)` returns the override or `default`.
`snapshot()` returns `{role: {"provider", "model"}}` for all four
roles. `close()` tears down any underlying client that holds
resources. `GET /health` adds non-sensitive `llm_role_routing` only
when role routing is configured.

`Orchestrator(llm=custom_llm)` without a router still uses
`custom_llm` for every role.

## Task create idempotency (`Idempotency-Key`)

`POST /api/v1/tasks` accepts an optional Stripe-style `Idempotency-Key`
header so a client retry after a network timeout or a gateway 502 does
not start a second LLM run or re-invoke side-effecting tools. The header
is read after tenant auth, `task.write` RBAC, and request validation, so
unauthorized or invalid creates never write a row. Omitting the header
keeps the historical create path and does zero extra database reads or
writes.

The key is stripped, then must be 1..255 printable ASCII characters with
no control characters or newlines. An invalid key returns HTTP 422.
`request_hash` is the SHA-256 hex digest of canonical JSON for the
normalized payload (`input`, `conversation_id`, `session_id`,
`output_schema`, `output_schema_name`, `background`). Claims live in
`task_idempotency_keys` (migration `0017_task_idempotency`), keyed by
`(tenant_id, idempotency_key)`.

Atomic claim flow:

1. Delete an expired row for that tenant and key (`expires_at <= now`),
   and opportunistically delete other expired rows.
2. `INSERT OR IGNORE` a row with `status='in_progress'`.
3. If this caller inserted the row, run the orchestrator once. On a
   normal return, including `completed` and `awaiting_human`, persist
   `status='completed'`, `task_id`, `http_status=200`, and the
   secret-redacted public create payload. The fresh response includes
   `Idempotency-Key: <key>` and `X-Idempotency-Replayed: false`.
4. If the insert did not take: a different `request_hash` returns HTTP
   409 (`Idempotency-Key already used with a different request payload`);
   `in_progress` returns HTTP 409 (`A request with this Idempotency-Key
   is already in progress`); `completed` returns the stored JSON with
   `X-Idempotency-Replayed: true` and does not call the orchestrator,
   LLM, or tools.
5. An unhandled exception before a response is produced deletes the
   `in_progress` claim so the client can retry the same key.

The request hash also includes `background` (`true` / `false`). Reusing
the same key with `"background": true` after a synchronous create, or
the reverse, returns HTTP 409. A background create stores the HTTP 202
payload (`http_status=202`) once the task is accepted, so a retry
replays that 202 body and the same `task_id` without starting a second
run.

TTL is `PROAGENT_IDEMPOTENCY_TTL_S` (default 86400 seconds, clamped to
`[60, 604800]`; invalid or empty values fall back to 86400). After
expiry the same key may start a fresh task. Tenant B using the same key
as tenant A runs independently. `POST /api/v1/tasks/stream` is unchanged.
Code: `proagent_os/harness/idempotency.py`. No new dependency.

## Background task execution (`background: true`)

`POST /api/v1/tasks` accepts optional `"background": true`. The default
(`false`, or omitted) keeps the historical synchronous path: the handler
awaits `orchestrator.run_task` and returns HTTP 200 with the finished or
paused payload. That path does not allocate a background queue.

When `background` is true, the same auth, `task.write` RBAC,
`session_id` normalization, and `output_schema` validation run first.
The runner then inserts a `tasks` row with `status="queued"` and a
stable `task_id` **before** the HTTP response, so an immediate
`GET /api/v1/tasks/{task_id}` or `POST .../cancel` finds the task. The
response is HTTP 202:

```json
{
  "task_id": "<task_id>",
  "id": "<task_id>",
  "status": "queued",
  "background": true,
  "conversation_id": "...",
  "poll_url": "/api/v1/tasks/<task_id>"
}
```

`BackgroundTaskRunner` (`proagent_os/harness/background.py`) bounds
active orchestrator runs with `asyncio.Semaphore(PROAGENT_BG_MAX_CONCURRENCY)`
(default 4, clamped `[1, 64]`). Queued plus active submissions are
capped by `PROAGENT_BG_MAX_QUEUE` (default 64, clamped `[1, 1000]`).
Invalid or empty env values fall back to those defaults. A full queue
returns HTTP 429 with detail `background task queue is full` and, when
an `Idempotency-Key` was claimed, releases that claim so the client can
retry.

The worker checks `raise_if_canceled` before waiting for a slot and
again after acquiring it. A task canceled while `queued` moves to
`canceled` without calling the LLM or tools. The orchestrator is then
invoked with `precreated_task_id`, which updates the existing row
`queued` → `running` → `completed` / `awaiting_human` / `canceled` /
`failed` instead of inserting a duplicate. Background exceptions are
logged; if the row is not already finalized the runner sets
`status="failed"`. FastAPI lifespan shutdown calls
`await runner.shutdown(...)` so in-flight work is cooperatively
canceled and drained.

`POST /api/v1/tasks/stream` rejects `"background": true` with HTTP 422
(`background=true is not supported on /tasks/stream`). HITL resume,
webhooks, and cooperative cancel work on the polled task the same way
as a synchronous run. No new dependency.

### Restart recovery (`PROAGENT_BG_RECOVERY_ENABLED`)

The background queue lives in process memory. After a crash or restart,
`queued` or `running` background tasks stay stuck unless recovery is
opted in. `PROAGENT_BG_RECOVERY_ENABLED` defaults to **false**: startup
does not scan leftover rows, `background_jobs` is unused, and the mock
demo plus default sync create path stay unchanged.

When the flag is true, migration `0033_background_jobs` records each
background submission (`POST /api/v1/tasks` with `"background": true`
and inbound event-trigger `execution_mode=background`). FastAPI
lifespan then reclaims leftover job rows:

* `awaiting_human` is left unchanged. HITL pause state is already durable.
* `queued` tasks that never entered the orchestrator are requeued on the
  same `task_id`.
* `running` tasks with no durable progress (empty plan and trace, no
  HITL execute receipts, no usage-ledger row, no assistant message) are
  reset to `queued` and requeued. Recovery skips a second user-message
  insert only when a user row already carries this task's `meta.task_id`.
  Matching historical text is not enough, so a later task that repeats an
  earlier request still stores its own turn.
* `running` tasks with a `succeeded` or `failed` execute receipt and an
  open `hitl_checkpoint_json` stay `running`. `POST .../resume` still
  re-injects the stored observation and does not invoke the gated tool
  again.
* A `started` execute receipt, a persisted plan or trace, or any other
  durable side-effect evidence fails closed: the task becomes `failed`
  with an auditable reason (`task.background_failed_closed`) rather than
  silently re-running mutating work.
* A durable cancel request is honored and the task moves to `canceled`.
* A live background or HITL lease whose owner process is still alive is
  skipped so another worker is not interrupted.
* A refused lease claim does not run the orchestrator and does not
  release the other owner's lease.
* Lifespan starts a recovery retry loop so jobs skipped for an unexpired
  remote lease, or a reused local pid, are reclaimed after that lease
  expires. Live owners stay protected.

`PROAGENT_BG_RECOVERY_LEASE_TTL_S` defaults to 60 seconds. A crashed
owner on the same host is stolen immediately because the pid is gone.
Jobs submitted while the flag was off have no `background_jobs` row and
are not recovered. Schedule-fired tasks do not use this runner.
No new dependency.

## Per-tenant spend quotas and usage metering (opt-in)

A tenant with no `tenant_quotas` row, or a row whose limit columns are all
`NULL`, stays unlimited. `check_tenant_quota` returns immediately in that
case and does not aggregate `tenant_usage_ledger`. Defaults therefore keep
mock demos and CI unchanged.

Migration `0019_tenant_quotas` adds `tenant_quotas` (`tenant_id` primary
key, nullable `daily_max_tokens`, `monthly_max_tokens`,
`daily_max_cost_usd`, `monthly_max_cost_usd`, `daily_max_tasks`,
`monthly_max_tasks`, `updated_at`) and `tenant_usage_ledger` (`id`,
`tenant_id`, `task_id`, `prompt_tokens`, `completion_tokens`,
`total_tokens`, `cost_usd`, `status`, `created_at`) with indexes
`idx_tenant_usage_ledger_tenant_created` and
`idx_tenant_usage_ledger_task`. Timestamps use the same UTC ISO-8601 form
as the rest of the database so day and month window comparisons stay
exact.

`POST /api/v1/tasks` (synchronous and `"background": true`) and
`POST /api/v1/tasks/stream` call `check_tenant_quota` before the
orchestrator or background queue. When a configured limit is reached
(`used >= limit`), the API returns HTTP 429 with `Retry-After` (seconds
until the next UTC day or month boundary, at least 1) and a structured
detail (`window`, `metric`, `limit`, `used`). An `Idempotency-Key` claimed
for that create is released so a retry after the window rolls over, or
after the quota is raised or deleted, can succeed. The audit log records
`quota.exceeded` with the non-sensitive window, metric, limit, and used
values.

The orchestrator writes one ledger row when a run finishes as
`completed`, `awaiting_human`, `canceled`, or `failed`, including a HITL
resume that finishes again. Each `run_task` / resume binds a fresh
`RunBudget`, so the row is that execution's token and cost delta and
prior tokens are not counted twice. Daily and monthly task counts use
`COUNT(DISTINCT task_id)`. Metering errors are logged and never fail the
task.

`GET /api/v1/tenants/me/usage` returns the UTC day and month totals,
the active quota, and remaining headroom (`null` for unlimited fields,
floored at 0 otherwise). `GET` / `PUT` / `DELETE /api/v1/tenants/me/quota`
read or replace the opt-in limits. GET reuses `tenant.policy.read`. PUT
and DELETE require `tenant.policy.write` (`tenant_operator` or admin) and
write `quota.updated` / `quota.deleted`. A non-null limit must be `> 0`
(HTTP 422 otherwise). Code: `proagent_os/harness/quotas.py`. No new
dependency.

## Prompt caching and cached-token cost

Prompt caching is opt-in. Default `PROAGENT_PROMPT_CACHE_MODE=off` leaves
OpenAI-compatible chat payloads unchanged so strict third-party endpoints
keep working. `openai_key` attaches a deterministic `prompt_cache_key`
scoped to tenant + role/agent, with optional
`PROAGENT_PROMPT_CACHE_KEY_PREFIX`. `anthropic_ephemeral` formats the
stable system prefix (and the last tool definition when tools are
present) with `cache_control: {"type": "ephemeral"}` for
Anthropic-compatible / LiteLLM / OpenRouter proxies. Enabled modes sort
serialized tool schemas and keep system-prefix bytes stable across turns.

The OpenAI-compatible client records `cached_input_tokens` and
`cache_write_tokens` on `LLMResponse`. Parsing accepts OpenAI
`usage.prompt_tokens_details.cached_tokens` and Anthropic
`usage.cache_read_input_tokens` / `usage.cache_creation_input_tokens`.
Missing or malformed fields become `0`. Uncached input is
`max(0, input_tokens - cached_input_tokens)`. Cached reads use
`PROAGENT_LLM_CACHE_READ_MULTIPLIER` (default `0.5`, the OpenAI 50%
discount; Anthropic users can set `0.1`). Cache writes use
`PROAGENT_LLM_CACHE_WRITE_MULTIPLIER` (default `1.0`; Anthropic users
can set `1.25`). When both cache counts are `0`, estimated USD matches
the historical per-million formula. A provider `usage.cost_usd` still
wins when present.

Run budget snapshots, `GET /api/v1/tenants/me/usage`, OTel chat spans
(`gen_ai.usage.cache_read.input_tokens`,
`gen_ai.usage.cache_creation.input_tokens`), and replay `summary.usage`
include `cached_input_tokens`, `cache_write_tokens`, and
`cache_hit_rate` (`0.0` when input tokens are `0`). Migration
`0021_usage_ledger_cache_tokens` adds the ledger columns. `GET /health`
adds non-sensitive `prompt_cache` only when caching is enabled. Code:
`proagent_os/llm/prompt_cache.py`, `proagent_os/metering.py`. No new
dependency.

## Structured run replay and offline tool-stub eval

A persisted task already has the plan, phase trace, HITL checkpoint /
decision, and execute receipts. `build_replay_bundle` in
`proagent_os/harness/replay.py` turns that row into a self-contained JSON
bundle (`schema_version: "1.0"`) with the task goal and result, a normalized
timeline (`plan`, `specialist`, `tool_call`, `compaction`, `hitl_pause`,
`hitl_resume` / `hitl_reject`, `execute_receipt`, …), a redacted
`audit_events` list from `task_audit_events`, ordered `tool_stubs`
(`tool_name`, `arguments`, `output`, `ok`, `error`), and a short summary.
`GET /api/v1/tasks/{id}/replay` returns that bundle under the same
`task.read` scope as `GET /api/v1/tasks/{id}` (readonly allowed; missing or
cross-tenant non-admin → 404). The HTTP route always redacts secrets.

`redact_secrets` walks the bundle and replaces values under sensitive keys
(`authorization`, `api_key`, `token`, `password`, `x-admin-key`, …) and
inline `Bearer …` / `sk-…` / `ghp_…` patterns with `[redacted]`, so a
bundle can be committed as a golden CI fixture. A paused gated task also
exports the redacted dry-run as `hitl.action_preview` and
`task.hitl_action_preview`. A gated pause also exports the redacted
specialist window as `hitl.specialist_messages` (`null` on older rows).

Offline replay does not call live tool handlers. `StubToolRegistry` clones
the process `ToolRegistry` and returns recorded stub outputs. Matching
prefers `(tool_name, canonical_arguments)`, then a FIFO queue per tool
name. With `strict=True` (default), an unstubbed call returns a stub-miss
failure and is listed on the report. `replay_task_bundle` re-runs the
recorded goal through `Orchestrator` with `MockLLM` (or an injected LLM)
and those stubs, then `evaluate_replay` compares status, tool path, and
optional assertions (`required_tools`, `forbidden_tools`,
`output_contains`, `max_tool_calls`, `match_tool_sequence`).

```bash
python -m proagent_os.harness.replay path/to/bundle.json
```

Exit 0 means the evaluation passed; exit 1 means a check failed. Default
task-run behavior is unchanged: export and replay are read / offline paths.

## Tool guardrails (pre-tool / post-tool)

`proagent_os/harness/guardrails.py` is a stdlib-only hook layer around
`Orchestrator._apply_specialist_tool_calls`. It matches OpenAI Agents SDK
tool guardrails and Anthropic Claude Agent SDK `PreToolUse` /
`PostToolUse` hooks. `Orchestrator(..., guardrails=)` defaults to
`GuardrailEngine.from_env()`. With no knobs set the engine is a no-op.

| Piece | Behavior |
| --- | --- |
| Protocol | `GuardrailAction` (`allow` / `deny` / `require_approval` / `redact`), `GuardrailDecision`, read-only `ToolGuardrailContext` (`tenant_id`, `task_id`, `agent_id`, `tool_name`, `tool_call_id`, `arguments`, `batch_index`, `batch_size`) |
| Pre-tool | Ordered hooks. First non-`allow` wins. A raising hook fails closed with `deny` and a safe reason; the run does not crash and the observation does not include a traceback |
| `deny` | Tool is not invoked. Trace records `guardrail_action=deny`, `guardrail_rule`, `guardrail_reason`, `tool_name`. The specialist sees a paired `tool` observation `{error: blocked_by_guardrail, rule, reason}` and the batch continues |
| `require_approval` | Reuses the existing HITL gated-tool pause (`ActionPreview`, `pending_action_json`, `hitl_checkpoint_json` with `specialist_messages`, `task.paused` audit). Later sibling calls in the same batch are not executed. A run-scoped `approved_tools` grant or an active session grant skips the pause, matching existing HITL gating. Pre-tool `DENY` still blocks even when a session grant exists. Resume execute-on-approve runs the paused tool even when it is not otherwise `requires_human_approval` |
| Post-tool | `redact` transforms apply in order and replace the observation before `specialist_messages`, trace, and replay. `deny` replaces the output with `{error: output_blocked_by_guardrail, rule, reason}` |
| Env (opt-in, default off) | `PROAGENT_TOOL_DENY_PATTERNS` (comma-separated fnmatch names), `PROAGENT_TOOL_ARG_DENY_REGEX` (regex or JSON map of tool pattern → regex / `{regex, action}`), `PROAGENT_TOOL_OUTPUT_REDACT_PATTERNS`, `PROAGENT_TOOL_REDACT_SECRETS=true` (`SecretRedactionGuardrail` for common bearer / API-key shapes) |
| Replay | `build_replay_bundle` copies guardrail trace fields and keeps `schema_version` `1.0`. Pre-tool deny rows are not turned into tool stubs |

No migration and no new dependency. Package version stays `0.1.1`.

## Golden-task judge (optional)

LangSmith and ADK can score a trajectory with an LLM judge. ProAgent’s default
stays the offline ordered-subset matcher so CI does not call a model.
`PROAGENT_EVAL_JUDGE=llm` runs one chat completion **after** that check, over
the expected tools, actual tools, and final answer, and stores
`passed` + `judge_rationale` on `EvalResult`. A raised call or unparseable
completion keeps the matcher result and sets `judge_mode=ordered_subset_fallback`.
The mock provider returns deterministic JSON. A finished golden case appends
one `usage_events` row, `kind=eval_run`, with `quantity` equal to the number of
cases in that call (`run_golden_task` passes 1). `GET /api/v1/usage` sums that
quantity per tenant. The response stays `billing: stub`. Details: [EVAL.md](EVAL.md).

## Stub vs planned

| Shipped now | Planned (not in this cut) |
| --- | --- |
| Typed `LoopPhase` + `event()` trace hooks | Richer phase dashboards / live traces |
| `tool_trajectory` / `summarize_run` helpers | Exact-match / ADK numeric trajectory scores |
| Golden-task runner: ordered-subset default, optional `PROAGENT_EVAL_JUDGE=llm` with ordered-subset fallback | Live LangSmith datasets; multi-criterion numeric judges |
| Structured run replay export (`GET /api/v1/tasks/{id}/replay`) and offline deterministic tool-stub replay / eval (`proagent_os/harness/replay.py`), including redacted `hitl.specialist_messages` | Hosted trajectory dashboards |
| Real-time SSE task execution stream (`POST /api/v1/tasks/stream`) with typed lifecycle events, secret redaction, HITL / guardrail / budget frames, and keepalive comments | Resume / replay of an in-flight SSE cursor (`Last-Event-ID`) |
| Opt-in structured JSON Schema task output (`output_schema`) with bounded validation-repair, HITL checkpoint preservation, and `PROAGENT_STRUCTURED_OUTPUT_MAX_RETRIES` | Full JSON Schema Draft-07 (`$ref`, `allOf`, `if`/`then`) |
| Stripe-style `Idempotency-Key` request deduplication on `POST /api/v1/tasks` (`task_idempotency_keys`, `PROAGENT_IDEMPOTENCY_TTL_S`) so a retry after timeout or 502 does not double-run the orchestrator | Idempotency for `POST /api/v1/tasks/stream` and other mutating routes |
| Cooperative task cancellation (`POST /api/v1/tasks/{id}/cancel`, `task_cancellations`, SSE / webhook / audit `task.canceled`) | Hard-kill of an in-flight LLM or tool call before the next safe boundary |
| Opt-in background task execution (`"background": true` on `POST /api/v1/tasks` → HTTP 202, bounded queue, `PROAGENT_BG_MAX_CONCURRENCY` / `PROAGENT_BG_MAX_QUEUE`) and opt-in restart recovery (`PROAGENT_BG_RECOVERY_ENABLED`, `background_jobs`) | Distributed worker pools / multi-process background execution |
| Opt-in per-tenant daily/monthly token, USD, and task quotas (`tenant_quotas`, `tenant_usage_ledger`, `GET /api/v1/tenants/me/usage`, `GET`/`PUT`/`DELETE /api/v1/tenants/me/quota`) with HTTP 429 + `Retry-After` on create/stream | Shared multi-process quota service / payment-provider billing |
| Opt-in LLM fallback chain (`PROAGENT_LLM_FALLBACKS_JSON`) with a per-target circuit breaker (`PROAGENT_LLM_CB_FAILURE_THRESHOLD`, `PROAGENT_LLM_CB_COOLDOWN_S`). Empty JSON leaves the primary client unwrapped | Cross-process / Redis shared breaker state |
| Opt-in role-based LLM routing (`PROAGENT_LLM_ROLE_MODELS_JSON`) for `planner` / `specialist` / `judge` / `synthesizer`. Empty JSON leaves every stage on the default client | Per-tenant role maps / hosted model catalogs |
| Docs mapping to platform patterns | Richer live policy dashboards |
| Pre-tool / post-tool guardrails (`GuardrailEngine`, opt-in `PROAGENT_TOOL_DENY_PATTERNS` / `PROAGENT_TOOL_ARG_DENY_REGEX` / `PROAGENT_TOOL_OUTPUT_REDACT_PATTERNS` / `PROAGENT_TOOL_REDACT_SECRETS`) with mid-batch `DENY` and `REQUIRE_APPROVAL` interrupts on the existing HITL pause path | Richer policy engines beyond the built-in env hooks |
| Task-run HITL mid-loop resume, execute-on-approve, recover of `running` + a finished execute receipt (no second invoke), a safe receipt summary on `GET /api/v1/tasks` and `GET /api/v1/tasks/{id}`, dedicated `task.decide` RBAC on resume/reject, a cross-process HITL run lease with monotonic fencing tokens (`hitl_run_leases`, `PROAGENT_HITL_LEASE_TTL_S`), run-scoped approval grants (`scope` once or run) that last across later calls to the same gated tool in the same task, session-wide approval grants (`scope="session"`, `session_tool_grants`, bounded TTL, `GET`/`DELETE /api/v1/sessions/{session_id}/approval-grants`) that last across later tasks sharing `(tenant_id, session_id)`, a dedicated task audit table (`task_audit_events`) with `GET /api/v1/tasks/{id}/audit` and `GET /api/v1/tenants/{id}/audit`, typed HITL action dry-run previews (`Tool.preview()`, schema fallback, `hitl_action_preview`), and specialist message-history checkpoint / restore on HITL resume (`specialist_messages` inside `hitl_checkpoint_json`) | Per-call argument constraints on a session grant |
| Session / conversation compaction stub (`summary` + keep last N; optional LLM summarizer flag, default extractive) | Dedicated compaction model, tiktoken budgets, per-tenant limits |
| Boundary-aware specialist-loop context compaction (`PROAGENT_CONTEXT_COMPACT_*`, default off): prune old bulky tool results, fold middle atomic groups, keep `tool_call_id` pairing; per-tenant overrides in `tenant_context_policies` with optional `tiktoken` counting and heuristic fallback | Dedicated compaction model |
| Tool JSON-schema validation before execute (`PROAGENT_TOOL_SCHEMA_STRICT`); opt-in OpenAI `strict: true` tool schemas (`PROAGENT_LLM_STRICT_TOOLS`, default false) with optional-null stripping and `PROAGENT_TOOL_VALIDATE_ARGS`; opt-in process-wide tool approval (`PROAGENT_TOOL_APPROVAL_REQUIRED`, default empty) plus per-tenant approval policy overrides (`tenant_approval_policies`); per-tool execution timeout (`PROAGENT_TOOL_TIMEOUT_S`, default 30s; `PROAGENT_TOOL_TIMEOUTS` overrides); opt-in per-tool / per-tenant rate limits (`PROAGENT_TOOL_RATE_LIMITS`, default empty) | Generated Pydantic models per tool |
| Opt-in MCP client (`PROAGENT_MCP_ENABLED` default off) registers remote tools on `ToolRegistry` over stdio or Streamable HTTP; optional per-server `require_approval` / `approval_tools`; HTTP SSRF defaults block private URLs. Per-tenant Streamable HTTP MCP servers (`tenant_mcp_servers`) overlay isolated sessions on a run without mutating the global registry | Legacy HTTP+SSE, resources/prompts/sampling, OAuth, `tools/listChanged` |
| Opt-in per-tenant custom HTTP / OpenAPI 3.x tools (`PROAGENT_CUSTOM_HTTP_TOOLS_ENABLED` default off): `/api/v1/tools/http` CRUD and import, `http_<name>` registry overlay, SSRF / HTTPS defaults, secret-header redaction, HITL on mutating methods | Arbitrary scripting, redirect following, private-network calls by default |
| Opt-in MCP Streamable HTTP server (`PROAGENT_MCP_SERVER_ENABLED` default off): JSON-RPC tools and resources on `POST /api/v1/mcp` for Cursor / Claude Desktop / custom clients | MCP prompts, sampling, `tools/listChanged`, SSE GET stream |
| Opt-in A2A protocol server (`PROAGENT_A2A_ENABLED` default off): public Agent Card, JSON-RPC `message/send` / `tasks/get` / `tasks/cancel` / `message/stream`, HITL `input-required` mapping | Push notifications, gRPC, authenticated extended card |
| Opt-in per-tenant signed outbound lifecycle webhooks (`tenant_webhooks`, HMAC-SHA256, SSRF checks, bounded retries, durable `webhook_deliveries`) | Hosted webhook dashboards / long-term delivery replay |
| Opt-in per-tenant inbound webhook event triggers (`PROAGENT_EVENT_TRIGGERS_ENABLED` default off): HMAC-SHA256 ingest on `POST /api/v1/hooks/{id}`, filters, delivery dedupe, cooldown, DLP-scrubbed prompt dispatch | Hosted inbound webhook dashboards / provider-specific app installs |
| Named scoped tenant API keys (`tenant_api_keys`, SHA-256 at rest, `apikey.manage`, grace-period rotation) | Per-key IP allowlists / hosted key dashboards |
| Plan-and-replan outer loop (`PROAGENT_REPLAN_*`, default off) with optional LLM sufficiency judge (`PROAGENT_REPLAN_JUDGE=llm`) and opt-in per-run token/cost budgets (`PROAGENT_RUN_MAX_*`, default unlimited). Plan steps may carry optional `id` / `depends_on`; execution is DAG-ordered, and a replan reuses unchanged succeeded steps. Opt-in parallel DAG waves (`PROAGENT_DAG_MAX_CONCURRENCY`, default 1) run independent ready steps concurrently with bounded concurrency | Distributed worker pools / multi-process specialist execution |
| W3C TraceContext plus OpenTelemetry GenAI semantic-convention spans (`invoke_agent`, `chat`, `execute_tool`) and OTLP/HTTP JSON export (`PROAGENT_OTEL_EXPORTER=memory|jsonl|otlp_http`, default `none`), plus usage metering including golden `eval_run` (quantity = cases evaluated). Zero new dependency; optional SDK extra remains available | Hosted LangSmith/ADK eval runs and dashboards |
| Opt-in Prometheus `/metrics` (text 0.0.4), Kubernetes `/healthz` and `/readyz`, and admin SQLite hot backup / WAL checkpoint (`PROAGENT_ADMIN_OPS_ENABLED`) | Hosted metrics backends / multi-node shared metric stores |

Default `PROAGENT_LLM_PROVIDER=mock` stays offline and green. See [EVAL.md](EVAL.md)
for fixture layout and matching rules.

## Named scoped tenant API keys

The tenant primary key (`tenants.api_key`) is unchanged: it still authenticates with the tenant role and keeps the previous permissions. Extra named keys live in `tenant_api_keys` (migration `0023_tenant_api_keys`). The raw secret is returned once on create or rotate. SQLite stores a SHA-256 hex digest and a 12-character display prefix. Request authentication accepts `Authorization: Bearer` or `X-API-Key`, then checks the admin key, the tenant primary key, and an active scoped-key hash (`hmac.compare_digest`). Revoked or expired scoped keys return HTTP 401 `Invalid API key`. `enforce` requires both the tenant role and, for a scoped key, that the permission is in the key's `scopes`. Managing keys requires `apikey.manage`. A scoped key cannot mint or rotate a key with permissions it does not hold, and it cannot rotate or revoke the tenant primary key. `POST /api/v1/tenants/me/keys/{key_id}/rotate` accepts `grace_period_s` (default 0, clamped to 7 days) so the previous key stays valid until `expires_at`. Create, rotate, and revoke write `api_key.created`, `api_key.rotated`, and `api_key.revoked` to `task_audit_events` without the raw secret or hash.

## Knowledge base hybrid retrieval

Default search stays on `PROAGENT_KB_RETRIEVAL=bm25` (in-process BM25, no embeddings). Set `PROAGENT_KB_RETRIEVAL_MODE` to `hybrid`, `bm25`, or `vector` to use the FTS5 stack. When that variable is set, the default is `hybrid`.

Migration `0022_kb_fts5` adds document `metadata_json` / `tags_json` and a tenant-aware FTS5 table over chunk text. Queries are tokenized (English words plus CJK unigrams and bigrams) and each token is quoted before `MATCH`, so `AND` / `OR` / `NOT` / `-` / `:` / `"` / `*` cannot raise `sqlite3.OperationalError`. BM25, vector, and hybrid branches all filter by `tenant_id`. Optional `filters` restrict `source`, `tags`, and metadata keys before ranking.

In `hybrid` mode the FTS5 BM25 list and the existing vector/semantic list are fused with Reciprocal Rank Fusion: `score = sum(1 / (k + rank_i))` with `k = PROAGENT_KB_RRF_K` (default 60). Each hit keeps `chunk_id`, `document_id`, `title`, `source`, `chunk_index`, `score`, and `content`, and adds `doc_id`, `snippet`, and `retrieval_methods`.

## Per-tenant recurring task schedules

Migration `0024_task_schedules` stores per-tenant cron or interval schedules. `proagent_os/proactive/scheduler.py` parses 5-field cron with the stdlib, evaluates the next run in the schedule timezone, and claims due rows with a conditional update. `POST /api/v1/schedules` creates a row; pause/resume/trigger manage it. The FastAPI lifespan starts the poller only when `PROAGENT_SCHEDULER_ENABLED=true`.

## Context-isolated sub-agent delegation

Opt-in `PROAGENT_SUBAGENT_ENABLED=true` registers builtin tool `delegate_subagent`. Default false leaves specialist tool lists unchanged. The parent passes a required `goal` and optional structured `context`, `role`, `max_tokens`, and `max_cost_usd`. The child starts a fresh conversation: it does not inherit the parent's message history. The parent receives a compact JSON observation (`child_task_id`, `status`, `summary`/`result`, `usage`, `delegation_depth`), not the child's scratchpad.

`PROAGENT_SUBAGENT_MAX_DEPTH` (default 2, clamped `[1, 5]`) refuses a spawn when `parent.delegation_depth >= max_depth` with structured error `subagent_max_depth_exceeded`. `PROAGENT_SUBAGENT_MAX_CHILDREN_PER_TASK` (default 8, clamped `[1, 50]`) refuses with `subagent_max_children_exceeded`. Neither error crashes the parent run. The child inherits `tenant_id` and a `RunBudget` bounded by the parent's remaining tokens/cost; child usage rolls into the parent budget. Canceling the parent cooperatively cancels running children. HITL approval policies and guardrails apply to `delegate_subagent` and to the child's own tool calls. Audit events `subagent.delegated` / `subagent.completed` / `subagent.failed` / `subagent.rejected` record `parent_task_id`, `child_task_id`, `root_task_id`, and `delegation_depth`. `GET /api/v1/tasks/{id}/children` lists direct children (`task.read`). `GET /api/v1/tasks` accepts `parent_task_id` or `top_level_only=true`. Migration `0025_subagent_delegation` stores the parent/root/depth columns.

## Per-tenant versioned prompt registry

Migration `0026_prompt_registry` stores immutable prompt versions and a per-name deployment row. `proagent_os/harness/prompts.py` allocates `MAX(version)+1` under `BEGIN IMMEDIATE`, promotes or rolls back `active_version`, and can split traffic with a deterministic canary: `sha256("{tenant_id}:{name}:{seed}") mod 100 < canary_percent`. Task runs use `task_id` as the seed so one run keeps a stable channel. `{{var}}` substitution leaves literal JSON `{...}` braces unchanged.

`POST/GET /api/v1/prompts` and the nested version, promote, rollback, canary, resolve, and delete routes are tenant-scoped. Reads require `prompt.read`; writes require `prompt.write`. Named scoped keys must carry the matching permission. When no tenant override is active, planner, specialist, replan judge, and synthesizer keep the built-in system prompts. A resolved registry version writes `prompt.resolved` on the task audit log and, when GenAI tracing is on, sets `proagent.prompt.name`, `proagent.prompt.version`, and `proagent.prompt.channel` on the active span.

## Per-tenant PII redaction (DLP)

Migration `0027_dlp_policies` stores one opt-in policy per tenant. Default `enabled=0` means zero scanning. Policy rows are re-read from SQLite so API and worker processes observe later writes. `proagent_os/harness/dlp.py` ships stdlib detectors for email, phone, Luhn-checked payment cards, US SSN, common API keys / PEM blocks, and optional IPv4. Custom regex rules are length-bounded; unbounded quantified groups, backreferences, and adjacent unbounded quantifiers are rejected. Large payloads are scanned in overlapping windows, and a match overflow fails closed. Modes are `redact`, `pseudonymize` (run-scoped placeholders), `warn`, and `block`.

When enabled, the orchestrator scrubs LLM inputs and tool observations. Audit rows and webhook payloads always use irreversible redact, including when the tenant mode is `pseudonymize`. Scan results, `dlp.detected` / `dlp.blocked` audit details, and OTel attributes (`proagent.dlp.mode`, `surface`, `match_count`, `detectors`) never store the matched secret. `GET/PUT/DELETE /api/v1/dlp/policy` and `POST /api/v1/dlp/test` require `dlp.read` / `dlp.write`.

## Per-tenant task feedback and eval export

Migration `0028_task_feedback` stores ratings, thumbs, labels, comments, and optional golden `expected_output` per tenant task. `proagent_os/harness/feedback.py` verifies the task belongs to the tenant, requires at least one signal, and snapshots `{name, version, channel}` from that task's `prompt.resolved` audit events so later prompt promotions or deletions cannot rewrite attribution. `GET /api/v1/feedback/summary` returns rating/thumbs aggregates plus `by_prompt` for active-vs-canary comparison. `GET /api/v1/feedback/export` streams `eval_jsonl`, `openai_sft`, or `dpo` JSONL. When the tenant DLP policy is enabled, export defaults to irreversible redaction of input, outputs, comments, and golden answers. Reads require `feedback.read`; writes require `feedback.write`. Named scoped keys must carry the matching permission. Recording writes `task.feedback.recorded` without raw comment or expected output and, when tracing is on, sets `proagent.feedback.rating`, `thumbs`, `label`, and `source`.

## Automated eval runner and prompt regression gate

Migration `0029_eval_suites` stores per-tenant eval suites, cases, runs, and case results. `proagent_os/harness/evals.py` runs each case through the existing orchestrator, then scores the output with stdlib graders: `contains`, `not_contains`, `regex`, `exact_match`, `json_schema` (reusing `structured_output.py`), `tool_called`, `tool_not_called`, `max_latency_ms`, and `max_cost_usd`. Optional `llm_judge` uses the configured LLM and the `judge` role when role routing is set; `PROAGENT_LLM_PROVIDER=mock` returns a deterministic `{score, passed, reason}` verdict.

A run may pass `prompt_version` for `suite.prompt_key`. That pin is request-scoped and does not change live canary weights. `POST /api/v1/evals/suites/{id}/cases/import-from-feedback` copies tenant tasks plus feedback rows and applies outbound DLP scrubbing before the case is stored. Suite `thresholds` (`min_pass_rate`, `max_pass_rate_drop`, `max_score_drop`, `max_cost_increase_ratio`) plus an optional `baseline_run_id` produce `regression_gate_passed` and a structured diff (`pass_rate_delta`, `avg_score_delta`, `regressed_case_ids`, `improved_case_ids`, `reasons`). Reads require `eval.read`; writes require `eval.write`. Named scoped keys must carry the matching permission. Returned previews pass through outbound DLP scrubbing. Suite, case, import, and run mutations write `eval.*` audit events. Eval runs pass `bypass_cache=True` so cached LLM or tool results cannot hide a prompt regression.

## Per-tenant exact and semantic response / tool-result cache

Migration `0030_response_cache` stores `tenant_cache_policies`, `response_cache_entries`, and `response_cache_stats`. Caching is opt-in: `PROAGENT_RESPONSE_CACHE_ENABLED` defaults to `false`, and a tenant without `enabled=1` keeps historical LLM and tool I/O. A tenant may still opt in through `PUT /api/v1/cache/policy`. Exact keys are SHA-256 over canonical JSON. LLM keys include tenant, model/provider, role, messages, tool schemas, temperature, response format, and the active prompt version. Requests with `temperature` above `PROAGENT_RESPONSE_CACHE_MAX_TEMPERATURE` (default `0.2`) skip the LLM cache. `bypass_cache=true`, `X-Bypass-Cache: true`, and the `bypass_response_cache()` ContextVar skip lookup and store.

Optional semantic lookup (`semantic_enabled=true`) uses stdlib word + character 3-gram cosine similarity for LLM entries only, scoped to `(tenant_id, namespace, scope_key)`, and scans at most `PROAGENT_RESPONSE_CACHE_SEMANTIC_CANDIDATES` recent unexpired rows (default 200). The LLM semantic scope includes model, provider, role, tools, temperature, response format, and prompt versions so a structured-output or prompt-version change cannot reuse an incompatible completion. A hit requires `similarity >= similarity_threshold` (validated to `[0.5, 1.0]`). Tool caching is exact-match only and stores successful read-only, non-HITL tools. `memory_search` keys include the effective session id. Mutating tools, `clock`, MCP tools (unless explicitly listed), excluded names, and any tool that requires human approval are never served from cache. `bypass_cache` is inherited by delegated sub-agent runs and forwarded to background task execution.

When tenant DLP is enabled, cache rows persist redacted `query_text` and `payload_json`. `block` skips persistence. Entries expire lazily by TTL and are evicted oldest-by-`last_hit_at` when the tenant exceeds `max_entries` (clamped `1..10000`). Hits record `estimated_cost_saved_usd` from the original LLM cost estimate. Enabled runs attach `cache` metadata and `X-Cache: HIT|MISS|SEMANTIC_HIT|BYPASS`. `GET/PUT /api/v1/cache/policy`, `GET /api/v1/cache/stats`, `GET/DELETE /api/v1/cache/entries`, and `DELETE /api/v1/cache/entries/{id}` require `cache.read` / `cache.write`. Named scoped keys must carry the matching permission. Policy and invalidation writes emit `cache.*` audit events.

## Related code

- `proagent_os/harness/orchestrator.py` — outer + inner loops
- `proagent_os/harness/structured_output.py` — output schema ingress checks, JSON extraction, validation, and repair prompts
- `proagent_os/harness/idempotency.py` — Stripe-style `Idempotency-Key` claim, replay, and TTL for `POST /api/v1/tasks`
- `proagent_os/harness/cancellation.py` — cooperative cancel registry, durable `task_cancellations` helpers, `TaskCanceledError`
- `proagent_os/harness/background.py` — bounded-concurrency background runner for `POST /api/v1/tasks` with `background: true`
- `proagent_os/harness/background_recovery.py` — opt-in restart recovery for interrupted background jobs (`PROAGENT_BG_RECOVERY_ENABLED`)
- `proagent_os/proactive/scheduler.py` — monitor poller plus per-tenant cron / interval task schedules
- `proagent_os/harness/subagent.py` — opt-in `delegate_subagent` tool, depth/fan-out guards, budget rollup
- `proagent_os/harness/prompts.py` — per-tenant immutable prompt versions, promote/rollback, and canary resolve
- `proagent_os/api/prompts.py` — tenant-scoped `/api/v1/prompts` registry routes
- `proagent_os/harness/dlp.py` — opt-in per-tenant PII detectors, modes, and recursive scrubber
- `proagent_os/api/dlp.py` — tenant-scoped `/api/v1/dlp` policy and dry-run routes
- `proagent_os/harness/feedback.py` — task feedback store, prompt-quality summary, and DLP-safe dataset export
- `proagent_os/api/feedback.py` — tenant-scoped `/api/v1/feedback` and `/api/v1/tasks/{id}/feedback` routes
- `proagent_os/harness/evals.py` — eval suites, deterministic graders, prompt pinning, and regression gates
- `proagent_os/api/evals.py` — tenant-scoped `/api/v1/evals` suite, case, run, and compare routes
- `proagent_os/harness/cache.py` — opt-in per-tenant exact and semantic LLM / tool-result cache
- `proagent_os/api/cache.py` — tenant-scoped `/api/v1/cache` policy, stats, and invalidation routes
- `proagent_os/harness/a2a.py` — A2A Agent Card, Task mapping, and JSON-RPC helpers
- `proagent_os/api/a2a.py` — opt-in A2A discovery and `POST /api/v1/a2a`
- `proagent_os/llm/fallback.py` — opt-in fallback router, per-target circuit breaker, secret-safe snapshots
- `proagent_os/llm/router.py` — opt-in role-based LLM routing (`planner` / `specialist` / `judge` / `synthesizer`)
- `proagent_os/harness/events.py` — typed task events, bounded queue sink, SSE framing
- `proagent_os/harness/loop.py` — phases and trajectory helpers
- `proagent_os/harness/replan.py` — heuristic replan triggers and optional LLM sufficiency judge
- `proagent_os/harness/dag.py` — DAG step ordering, wave decomposition, fingerprints, and selective replan reuse
- `proagent_os/harness/budget.py` — per-run token and cost budget helper
- `proagent_os/llm/prompt_cache.py` — opt-in prompt cache request hints and prefix stabilization
- `proagent_os/harness/quotas.py` — opt-in per-tenant daily/monthly token, cost, and task quotas plus the usage ledger
- `proagent_os/eval/` — golden-task loader, ordered-subset compare, optional LLM judge
- `proagent_os/harness/replay.py` — versioned replay bundle export, secret redaction, stub registry, offline eval CLI
- `proagent_os/professional/kb/` — ingest, chunking, embeddings, FTS5 BM25 (`fts.py`), Reciprocal Rank Fusion, and vector stores
- `proagent_os/professional/tools/` — JSON-schema tools / OpenAI function wire format + arg validation; opt-in `strict: true` schemas in `strict_schema.py`; opt-in MCP stdio and Streamable HTTP client in `mcp_client.py`; per-tenant MCP store and isolated sessions in `tenant_mcp.py`; per-tenant custom HTTP / OpenAPI tools in `http_tools.py`; approval policy and per-tenant overrides in `approval.py`; timeouts in `timeout.py`; rate limits in `rate_limit.py`
- `proagent_os/api/http_tools.py` — tenant-scoped `/api/v1/tools/http` management and OpenAPI import routes
- `proagent_os/observability/prometheus.py` — zero-dependency Prometheus registry and `/metrics` exposition
- `proagent_os/observability/probes.py` — `/healthz` liveness, `/readyz` readiness, and drain state
- `proagent_os/ops/sqlite_ops.py` — SQLite `Connection.backup()` hot backup and `PRAGMA wal_checkpoint`
- `proagent_os/api/ops.py` — opt-in `/api/v1/admin/ops/db/*` admin routes
- `proagent_os/harness/guardrails.py` — pre-tool / post-tool guardrail protocol, engine, and opt-in env builtins
- `proagent_os/harness/hitl.py` — task-run pause / resume (mid-loop continue) / reject
- `proagent_os/harness/webhooks.py` — per-tenant signed lifecycle webhooks, SSRF checks, retries, delivery log
- `proagent_os/harness/session_grants.py` — session-wide HITL tool grants (`session_tool_grants`, TTL, revoke)
- `proagent_os/harness/audit.py` — durable HITL and tenant-policy audit log (`task_audit_events`)
- `proagent_os/tenant_api_keys.py` — named scoped tenant API keys, SHA-256 lookup, and grace-period rotation
- `proagent_os/harness/hitl_leases.py` — cross-process HITL run leases and fencing tokens
- `proagent_os/harness/memory.py` / `compaction.py` — conversation store + session compaction stub
- `proagent_os/harness/context_compaction.py` — specialist-loop observation pruning + boundary-aware folding; optional tiktoken estimator
- `proagent_os/harness/context_policy.py` — per-tenant context compaction policy store and runtime resolution
- `proagent_os/proactive/` — monitors, recommendations, executors
- `proagent_os/proactive/event_triggers.py` — inbound webhook HMAC verification, filters, dedupe, and task dispatch
- `proagent_os/api/event_triggers.py` — `/api/v1/triggers` management and public `/api/v1/hooks/{trigger_id}` ingest
- `docs/AUTH.md`, `docs/DATABASE.md`, `docs/DEMO.md`, `docs/EVAL.md`, `docs/MEMORY.md`, `docs/TOOLS.md`, `docs/VERTICAL_SKILL.md`

## Production probes and Prometheus metrics

`GET /health` is unchanged. `GET /healthz` is the Kubernetes liveness probe and returns HTTP 503 while the FastAPI lifespan is draining. `GET /readyz` is the readiness probe: it requires a non-draining process, SQLite `SELECT 1`, and applied `schema_migrations` matching this build's latest version.

`PROAGENT_PROMETHEUS_METRICS_ENABLED` defaults to false, so `GET /metrics` returns HTTP 404. When enabled, `proagent_os/observability/prometheus.py` renders Prometheus text format 0.0.4 from a process-local, lock-guarded registry. HTTP labels use the matched route template, or `unmatched` when no route matched. Optional `PROAGENT_PROMETHEUS_METRICS_TOKEN` requires `Authorization: Bearer` and compares with `hmac.compare_digest`.

`PROAGENT_ADMIN_OPS_ENABLED` defaults to false. When true, the admin role (`ops.write`) can `POST /api/v1/admin/ops/db/backup`, list backups, and `POST /api/v1/admin/ops/db/checkpoint`. Hot backup uses stdlib `sqlite3.Connection.backup()` into `PROAGENT_BACKUP_DIR` (default `<db_dir>/backups`). Filenames are allowlisted and resolved paths cannot escape that directory.
