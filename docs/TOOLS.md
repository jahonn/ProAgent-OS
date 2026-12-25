# Tool schemas, timeouts, rate limits, and argument validation

Specialists call tools through OpenAI-style function schemas (`Tool.openai_tool()` /
`Tool.parameters`). Before a tool runs, ProAgent OS validates the model-supplied
arguments against that JSON schema — the same idea as **OpenAI Agents FunctionTool**
(JSON schema for args, validate before execution) and **Anthropic tool_use**
(reject bad inputs into the observation channel). After validation,
`ToolRegistry.invoke` bounds `tool.run` so a stalled tool cannot hang a task
run, and optional per-tool / per-tenant rate limits refuse extra calls
without executing. This is not a new tool DSL; it hardens the existing
registry and builtins.

## What is shipped (stub)

| Piece | Behavior |
| --- | --- |
| Hook | `ToolRegistry.invoke` / `ToolRegistry.validate` in `proagent_os/professional/tools/base.py` |
| Validator | Stdlib subset in `validation.py` (no `jsonschema` dependency) |
| Types | `string`, `number`, `integer`, `boolean`, `object`, `array` (+ `null`); bool is not an integer |
| Required | Missing keys → failure |
| `additionalProperties` | JSON Schema default: **allow** when omitted; reject extras only when `false` |
| Failure | Tool **does not** `run` (no HTTP, no file read, no shell). Specialist gets `{ok:false, output:{error, issues, executed:false}, error}` |
| Trace | Tool phase may set `schema_validation_failed: true` |
| HITL | `requires_human_approval` tools validate **before** pause; bad args become an observation, not `awaiting_human`. On approve, the same snapshot is validated **again** inside `ToolRegistry.invoke` before `run` |
| Knob | `PROAGENT_TOOL_SCHEMA_STRICT` (default `true`) |
| Timeout | `ToolRegistry.invoke` wraps `tool.run` in `asyncio.wait_for` when the effective timeout is `> 0`. A timeout returns `{ok:false, output:{tool, error:tool_timeout, timeout_s}, error}` and does not crash the specialist loop. Outer `CancelledError` is re-raised. Custom `Tool.run` implementations should be non-blocking (`async` I/O or `asyncio.to_thread`) so the deadline can fire |
| Rate limit | After schema validation and before the timeout budget, `invoke` may refuse a call with `{ok:false, output:{tool, error:tool_rate_limited, limit, window_s, retry_after_s}, error}`. Invalid arguments do not consume quota. Keys are `(tenant_id, tool_name)`. Default is unlimited |
| Strict tools | Opt-in `PROAGENT_LLM_STRICT_TOOLS` (default `false`). Compatible tools export `strict: true` with a closed required/nullable schema. Incompatible free-form maps stay non-strict. Optional `null`s are stripped before `run`. Extra check: `PROAGENT_TOOL_VALIDATE_ARGS` (default `false`, also on when strict tools are enabled) |

## OpenAI strict tool schemas (opt-in)

OpenAI `strict: true` lets a constrained decoder emit arguments that match the
schema. Default is off so mock CI and third-party OpenAI-compatible endpoints
keep the historical wire format.

When `PROAGENT_LLM_STRICT_TOOLS=true`, `ToolRegistry.openai_tools(..., strict=)`
runs each exported function through `to_strict_openai_tool` in
`strict_schema.py`:

1. Every object schema with `properties` gets `additionalProperties: false`.
2. Every property is listed in `required`.
3. Originally optional properties accept `null` (`type: [T, "null"]`, or
   `anyOf` with `{"type": "null"}`) so the model can omit them. `description`,
   `enum`, `items`, and nested objects are preserved. A nullable enum also
   lists `null`.

`to_strict_parameters_schema` is pure and does not mutate the tool's stored
`parameters`. Schemas that OpenAI strict mode cannot represent — `type:
object` with no `properties` and `additionalProperties` not `false`,
`additionalProperties: true`, dict-valued `additionalProperties`, or
`patternProperties` — return incompatible. That tool is exported without
`strict: true`. One free-form MCP map does not fail the rest of the request.

`ToolRegistry.invoke` (and `validate`, used by the HITL pause path) then
calls `prepare_tool_arguments` when `PROAGENT_TOOL_VALIDATE_ARGS` is true or
when strict tools are enabled. Optional `null` values whose original schema
did not allow null are stripped so handlers with default arguments do not
receive `None`. The check requires a JSON object, originally required keys
(non-null unless the schema is nullable), primitive types (`bool` is not
`integer` or `number`), and `enum` membership. In strict mode, unknown keys
are rejected. Failure is `ok=false`, `error="invalid_arguments: ..."`, and
the handler does not run. Rate-limit quota is not consumed.

Built-in `kb_search`, `file_read`, `http_fetch`, and `clock` normalize
cleanly. `emit_recommendation` and `request_run_approval` keep a free-form
`action` object and stay non-strict.

## Per-tool execution timeout

Production harnesses bound tool work so one hung call cannot stall the run:
LangGraph 1.2 `TimeoutPolicy` is a per-node kill switch, and OpenAI Agents /
Anthropic client loops likewise expect a tool result or a failure observation
instead of an unbounded wait. ProAgent applies that idea at
`ToolRegistry.invoke`. It is a per-invocation deadline, not a LangGraph
runtime, not a per-tool rate limit, and not OpenAI `strict: true` mode.

| Knob | Default | Meaning |
| --- | --- | --- |
| `PROAGENT_TOOL_TIMEOUT_S` | `30` | Registry default, in seconds. Fast mock tools finish well under 30s, so offline demos and CI stay unchanged. `0` or any value `<= 0` disables the default timeout. A positive value is clamped to `300`. |
| `PROAGENT_TOOL_TIMEOUTS` | empty | Optional per-name overrides. JSON object (`{"http_fetch": 10}`) or `name=seconds,name2=seconds`. Invalid entries are logged and skipped. Startup does not fail. |
| `Tool.timeout_s` | `None` | Optional attribute on a `Tool` subclass. `None` falls back to the registry default. |

Resolution order (first match wins):

1. Operator override for that registered name in `PROAGENT_TOOL_TIMEOUTS`.
2. `tool.timeout_s` when it is not `None`.
3. Registry default `PROAGENT_TOOL_TIMEOUT_S`.

Exact numeric rule at the winning level: a finite value `<= 0` disables the
timeout for that invocation; a finite value `> 0` is used as seconds and
clamped to `300` when larger. An invalid operator entry is skipped, so the
next level applies. An invalid `Tool.timeout_s` is skipped, so the registry
default applies.

On timeout, `invoke` returns
`ToolResult(ok=False, output={"tool": name, "error": "tool_timeout", "timeout_s": <effective>}, error="Tool '<name>' timed out after <effective>s")`.
The specialist sees that observation and can continue or finish. Builtin
`file_read`, `kb_search`, `http_fetch` fixture reads, and
`emit_recommendation` run their blocking disk/SQLite work in
`asyncio.to_thread` so the event loop stays free and the deadline can fire.
Custom tools should do the same: a synchronous `run` that never yields can
overrun the bound.

On HITL execute-on-approve, a timed-out gated tool is **indeterminate**:
the waiter was cancelled, but a worker may still finish. The orchestrator
leaves `hitl_execute_receipts` at `started`, leaves the task
`awaiting_human`, and raises the existing in-flight conflict (HTTP 409).
A plain retry does not invoke again. `POST .../reject` cancels without
executing. `{"reexecute": true}` is the explicit second attempt and may
duplicate a side effect. MCP `tools/call` takes a cancel flag and a
monotonic deadline; after acquiring the session I/O lock it aborts before
writing stdin if the call was cancelled or the deadline has passed, so a
timed-out waiter cannot send a late JSON-RPC request. Streamable HTTP
`tools/call` uses `httpx.AsyncClient` and the remaining
`_invoke_deadline_monotonic` budget, so `wait_for` cancels the in-flight
POST. MCP still has its own `PROAGENT_MCP_CALL_TIMEOUT_S` read timeout; the
registry bound wraps the whole `invoke`, including that call.

## Per-tool, per-tenant rate limits (opt-in)

Default is off. `PROAGENT_TOOL_RATE_LIMITS` is empty and builtin tools leave
`Tool.rate_limit` as `None`, so mock demos and CI stay unlimited. When a rule
applies, `ToolRegistry.invoke` uses an in-process sliding window keyed by
`(tenant_id, tool_name)`. One noisy tenant cannot starve another tenant.
Counters live in this process only: a restart or a second worker does not
share them. This is not the HTTP `/api/v1` request limiter and not a Redis
quota.

| Knob | Default | Meaning |
| --- | --- | --- |
| `PROAGENT_TOOL_RATE_LIMITS` | empty | Operator overrides. JSON object or comma-separated `pattern=max_calls/window_s`. Empty means no operator policy. |
| `Tool.rate_limit` | `None` | Optional `RateLimitRule(max_calls, window_s)` on a `Tool` subclass. `None` is unlimited unless an operator override matches. |

Accepted values:

* Compact list: `web_fetch=10/60,mcp_*=30/60`
* JSON object: `{"web_fetch": "10/60", "mcp_*": {"max_calls": 30, "window_s": 60}}`
* `0` or `"off"` (also `"none"` / `"disabled"`) explicitly disables that pattern, including a tool's built-in `rate_limit`
* Patterns: exact registered name, prefix glob ending in `*` (`mcp_*`), or `*` as the fallback
* Invalid entries are logged and skipped. Startup does not fail.

Resolution order (first match wins):

1. Exact operator override for that registered name.
2. Longest matching prefix glob operator override.
3. `*` operator override.
4. `Tool.rate_limit` when it is a usable `RateLimitRule`.

`invoke` order is: unknown tool, schema validation, rate limit, timeout
budget, then `tool.run`. A schema failure returns `schema_validation_failed`
and does **not** consume quota. A denied call does not record a timestamp
and does not start `tool.run`. The specialist sees the structured
observation and can continue or finish; the loop does not raise.

On HITL, a gated tool that pauses at `awaiting_human` does not call
`ToolRegistry.invoke`, so the pause does not consume quota. Quota is
consumed only when approve later invokes the tool. If that invoke returns
`tool_rate_limited`, `tool.run` never started and the side effect did not
happen. Unlike `tool_timeout` (indeterminate, receipt stays `started`,
HTTP 409), the orchestrator stores `hitl_execute_receipts` as `failed`
with the structured observation, sets `hitl_executed` false, and continues
the run. A later resume reuses that failed receipt and does not invoke
again. `POST .../reject` still never invokes.

Stale timestamps are pruned, and the limiter caps tracked keys
(`max_tracked_keys`, default 4096) so a long-running multi-tenant process
cannot grow memory without bound. Evicting a live key under that cap
resets that tenant/tool window.

## Approve, then execute the gated tool

A tool with `requires_human_approval = True` does not `run` when the model calls
it. The orchestrator stores a snapshot and pauses the task at `awaiting_human`:

| Field | Role |
| --- | --- |
| `kind` | `gated_tool` |
| `tool` | Registered tool name (`^[A-Za-z_][A-Za-z0-9_]{0,63}$`) |
| `tool_call_id` | Model call id |
| `arguments` | Object that already passed schema validation. This is the only payload `invoke` receives |
| `proposed` | Opaque human context (for `request_run_approval`, the `action` object). Not executed |
| `preview` | Redacted `ActionPreview` for the reviewer (`summary`, `risk_level`, `fields`, `source`). Computed only at pause. Not executed and not part of the receipt fingerprint |

`POST /api/v1/tasks/{id}/resume` (continue flag on) then:

1. Parses that snapshot. Opaque JSON, URLs, and shell-like names are not calls.
2. Requires the checkpoint `tool_name` and `gated_arguments` to match.
3. Refuses tools that are missing, not allowed for the specialist, or not marked `requires_human_approval` (so a pending payload cannot select an ungated `http_fetch`).
4. Calls `ToolRegistry.invoke` **once** when `PROAGENT_HITL_EXECUTE_ON_APPROVE` is true (default). Schema is checked again before the call; a failure does not `run` and does not write a receipt.
5. Before `invoke`, inserts an `hitl_execute_receipts` row (`started`) keyed by a fingerprint of task id, tool name, and args hash. After `invoke`, that row becomes `succeeded` or `failed` and stores an observation snippet. A `tool_timeout` is not treated as a finished failure: the receipt stays `started`, the task stays `awaiting_human`, and resume returns HTTP 409. A `tool_rate_limited` result is a finished failure: `tool.run` never started, the receipt becomes `failed` with that observation, and the run continues. A later resume reuses a finished receipt and does not call `invoke` again. A `started` row while the task is still `awaiting_human` is fail-closed: HTTP 409, no automatic re-run. `{"reexecute": true}` is the explicit re-approve for that in-flight row only and may duplicate the side effect. A `succeeded` or `failed` row is never run again. If the task is already `running` and the receipt for the open checkpoint is finished, the same `POST .../resume` re-injects the stored observation and finishes the plan without a second `invoke`. A `running` task with a `started` receipt is HTTP 409 even with `reexecute`. See [ARCHITECTURE.md](ARCHITECTURE.md).
6. Appends the observation and finishes remaining plan steps.
7. Optional resume body `scope` is `"once"` (default), `"run"`, or `"session"`. `"once"` keeps the historical single-invocation approve. `"run"` records that exact gated tool name on this task so a later call to the same tool in the same run invokes without pausing again. `"session"` also writes a TTL-bounded grant for later tasks that share the task's non-empty `session_id`. Schema validation, rate limits, timeouts, and trace logging still apply; the tool row records `approval_bypassed: "run_grant"` or `"session_grant"`. A different gated tool still pauses. Manual pauses ignore `"run"` and `"session"`. Builtin `request_run_approval` is never granted and always pauses on a later call. `GET /api/v1/tasks` and `GET /api/v1/tasks/{id}` list `hitl_approved_tools` (names only).

`POST .../reject` cancels the task and does not call `invoke`. It also cancels a `running` task that still has an open HITL checkpoint, still without calling `invoke`.
`PROAGENT_HITL_RESUME_CONTINUE=false` is the legacy stub: approve marks
`completed` and does not run the tool. `PROAGENT_HITL_EXECUTE_ON_APPROVE=false`
still continues the loop, with an acknowledgement instead of a tool run.

`request_run_approval.run` records the gate (`side_effect=approval_recorded`)
and echoes `action` as data. It does not perform HTTP or shell. A vertical
tool that sets `requires_human_approval` uses the same pause → approve → one
`invoke` path; its own `run` is the side effect, and only after both checks.

## Operator approval policy (opt-in)

Default is off. Builtin `request_run_approval` still pauses. Other registered
tools, including MCP tools, run as soon as the specialist is allowed to call
them. Operators can mark extra tools so they reuse the same HITL path
(OpenAI Agents `needsApproval` / Anthropic tool confirmation): schema check,
pause at `awaiting_human` without `run`, approve, execute once with a receipt,
or reject with no invoke.

The env knob is the process-wide baseline. A tenant may store an override
(`GET`/`PUT`/`DELETE /api/v1/tenants/{id}/approval-policy`, table
`tenant_approval_policies`). No override uses the global list unchanged.
`merge` (default) unions tenant patterns with the global list and cannot
drop that baseline. `replace` uses the tenant list only, including `[]` to
disable global gating for that tenant, and requires the admin key because
it can weaken the baseline. Builtin `request_run_approval` and MCP
`require_approval` / `approval_tools` flags still pause after a replace.
`tenant_operator` may write `merge` and delete the override. `tenant_runner`,
`tenant_approver`, and `tenant_readonly` can read and receive 403 on write.

| Knob | Default | Meaning |
| --- | --- | --- |
| `PROAGENT_TOOL_APPROVAL_REQUIRED` | empty | Comma-separated **registered** tool names. Empty changes nothing. `*` gates every registered tool. A token ending in `*` is a prefix (`mcp_*` matches `mcp_notes_search`). Invalid tokens are skipped and logged. Unknown names are kept and match nothing until that tool is registered. Matching tools get `requires_human_approval`; the flag is never cleared, so `request_run_approval` stays gated. |
| MCP `require_approval` | omitted / false | JSON boolean on a `PROAGENT_MCP_SERVERS` entry. `true` gates every tool from that server. Any other type skips that server and does not stop startup. |
| MCP `approval_tools` | omitted / empty | JSON array of **remote** tool names from that server (`ping`, not `mcp_fake_ping`). Listed tools pause. Combined with `require_approval` as a union. A non-list, a non-string, or an empty name skips that server. |

A specialist still sees an MCP tool only when its YAML `tools:` list names the
registry name. Gating does not add the tool to the always-allowed set.

On resume, the orchestrator still refuses a snapshot whose tool is missing,
not allowed for that specialist, or not gated for that tenant. A tool is
gated when it carries a builtin / MCP `requires_human_approval` flag or when
the tenant's effective policy matches the name. A tenant-only gate on
`clock` can run once after approve; an ungated `http_fetch` still cannot be
selected by rewriting `pending_action`.

## Settings

| Env | Default | Meaning |
| --- | --- | --- |
| `PROAGENT_TOOL_SCHEMA_STRICT` | `true` | Validate before execute. Set `false` only for deliberate legacy / fixture looseness |
| `PROAGENT_LLM_STRICT_TOOLS` | `false` | Opt-in OpenAI `strict: true` on compatible function tools. Default leaves mock and third-party wire format unchanged. See below |
| `PROAGENT_TOOL_VALIDATE_ARGS` | `false` | Opt-in pre-invocation argument check and optional-null stripping. Also enabled when `PROAGENT_LLM_STRICT_TOOLS=true`. Failures return `invalid_arguments: ...` and do not execute |
| `PROAGENT_TOOL_TIMEOUT_S` | `30` | Default `invoke` bound in seconds. `0` or `<= 0` disables. Positive values clamp to `300`. See above |
| `PROAGENT_TOOL_TIMEOUTS` | empty | Optional per-name overrides. JSON object or `name=seconds`. Invalid entries skipped |
| `PROAGENT_TOOL_RATE_LIMITS` | empty | Opt-in per-tool rate limits. JSON object or `pattern=max_calls/window_s`. Empty leaves invoke unlimited unless `Tool.rate_limit` is set. See above |
| `PROAGENT_TOOL_APPROVAL_REQUIRED` | empty | Opt-in HITL gate for registered tools. Empty leaves default behavior unchanged. See above |
| `PROAGENT_HITL_EXECUTE_ON_APPROVE` | `true` | On resume, run the paused gated tool once after a second schema check, with an execute receipt so a retry does not run it again. `false` continues without `run`. The receipt guard is always on when this is true; there is no separate switch. See [ARCHITECTURE.md](ARCHITECTURE.md) |

## Stub vs planned

| Stub now | Planned |
| --- | --- |
| Practical JSON Schema subset (stdlib) | Optional full Draft engine / generated **Pydantic** models per tool |
| Global strict flag; opt-in process-wide approval policy (`PROAGENT_TOOL_APPROVAL_REQUIRED`) with per-tenant `merge` / `replace` overrides; per-tool execution timeout (`PROAGENT_TOOL_TIMEOUT_S` / `PROAGENT_TOOL_TIMEOUTS`); opt-in per-tool / per-tenant rate limits (`PROAGENT_TOOL_RATE_LIMITS`); per-tenant Streamable HTTP MCP servers and isolated sessions | Generated Pydantic models per tool |
| Opt-in OpenAI **strict** structured-outputs mode (`PROAGENT_LLM_STRICT_TOOLS`) with schema normalize, incompatible-tool fallback, optional-null strip, and `PROAGENT_TOOL_VALIDATE_ARGS` | Generated Pydantic models per tool |
| Observation on failure | Richer repair prompts / automatic re-ask with schema hints |
| One gated `invoke` per fingerprint, with a durable execute receipt; run-scoped approval (`scope: "once" \| "run"`) for later calls to the same gated tool in the same task; session-wide grants (`scope: "session"`) for later tasks sharing `(tenant_id, session_id)` | Per-call argument constraints on a session grant |
| Builtins keep hand-written `parameters` dicts | Codegen from typed tool definitions |

Default `PROAGENT_LLM_PROVIDER=mock` stays offline. Validation never calls a network.

## MCP client (stdio and Streamable HTTP, opt-in)

A thin client for [Model Context Protocol](https://modelcontextprotocol.io) servers. It is **off by default**. Mock demos and CI do not import the adapter, do not start a subprocess, and do not open an HTTP session. This is not an MCP host, not a marketplace, and not a per-tenant sandbox.

When `PROAGENT_MCP_ENABLED=true`, `build_tool_registry` (used by `AppServices`) parses `PROAGENT_MCP_SERVERS`. A stdio entry spawns the process. A Streamable HTTP entry POSTs to one MCP endpoint. Both send `initialize` plus `notifications/initialized`, then `tools/list`. Each advertised tool becomes a normal `Tool` on the existing `ToolRegistry`. The specialist loop is unchanged: the model sees `openai_tools` for names the agent lists, and `ToolRegistry.invoke` validates arguments before `tools/call`.

| Env | Default | Meaning |
| --- | --- | --- |
| `PROAGENT_MCP_ENABLED` | `false` | `true` imports the adapter and starts configured servers. `false` ignores `PROAGENT_MCP_SERVERS` |
| `PROAGENT_MCP_SERVERS` | empty | JSON array of server objects. Ignored when the flag is off. At most 8 entries are used |
| `PROAGENT_MCP_CALL_TIMEOUT_S` | `15` | Per JSON-RPC timeout, in seconds (max 120). A timeout or a dead process skips that server at startup, or returns an observation on a later call |

Shared fields:

| Field | Required | Meaning |
| --- | --- | --- |
| `name` | yes | Short label. The registry name is `mcp_{name}_{tool}` after non-alphanumeric characters become `_` |
| `transport` | no | `stdio` (default when `command` is set), or `streamable_http` / `http`. Omitted `transport` with `url` and no `command` infers `streamable_http` |
| `require_approval` | no | JSON boolean. `true` pauses every tool from this server for human approval. Omitted or `false` leaves those tools ungated unless `approval_tools` or `PROAGENT_TOOL_APPROVAL_REQUIRED` matches. A non-boolean skips the server |
| `approval_tools` | no | Remote tool names that pause (`["search"]`). Omitted or `[]` adds no extra gates. Invalid shape skips the server |

Stdio fields:

| Field | Required | Meaning |
| --- | --- | --- |
| `command` | yes | Executable path. Passed as argv, never through a shell |
| `args` | no | String list. Not split on spaces |
| `env` | no | String keys and values merged onto the child environment. A key that contains `=` skips that server (it does not stop the process). Values may contain `=`. Not logged. Not a secret store |
| `cwd` | no | Working directory for the child |

Streamable HTTP fields:

| Field | Required | Meaning |
| --- | --- | --- |
| `url` | yes | Single MCP endpoint. Scheme must be `http` or `https` |
| `headers` | no | Static request headers such as `Authorization`. Values are forwarded and never logged |
| `allow_private_url` | no | Default `false`. When false, loopback, private, link-local, multicast, unspecified, and reserved addresses are rejected for both literal IPs and DNS results. Each connection re-resolves and dials only a validated address, keeping the original hostname for Host and TLS. Redirects are not followed. Set `true` only for local MCP servers in development |

Example (local process, no network):

```bash
export PROAGENT_MCP_ENABLED=true
export PROAGENT_MCP_SERVERS='[{"name":"notes","command":"python","args":["server.py"],"approval_tools":["search"]}]'
# Streamable HTTP (public URL). Private or loopback URLs need "allow_private_url": true
# export PROAGENT_MCP_SERVERS='[{"name":"notes","url":"https://mcp.example.com/mcp","headers":{"Authorization":"Bearer …"}}]'
# Or gate by registry name after tools are registered:
# export PROAGENT_TOOL_APPROVAL_REQUIRED=mcp_notes_search
```

A specialist only sees the tool when its agent `tools:` list includes the registry name (for example `mcp_notes_search`). MCP tools are not added to the always-allowed set (`kb_search`, `clock`, `emit_recommendation`, `request_run_approval`). Names that collide with a tool already on the registry are skipped. Names longer than 64 characters are skipped.

`tools/call` observations are `{text, content}` from MCP text blocks, capped. Non-text blocks are omitted (`omitted: true`). `isError: true` is `ok: false`. Remote tools stay ungated unless `require_approval`, `approval_tools`, or `PROAGENT_TOOL_APPROVAL_REQUIRED` marks them. A gated MCP tool uses the same pause → approve → one `invoke` path as `request_run_approval`. Schema-invalid arguments are an observation and do not pause.

Global MCP sessions are process-wide. Every tenant whose agent lists the tool shares that subprocess or HTTP session. The child inherits the API process environment. Shut down stops the processes and sends a best-effort HTTP `DELETE` when a session id was negotiated (`registry.close()` from the API lifespan, the worker, and `reset_services`). Tenant-configured servers use a separate per-`(tenant_id, server_name)` session cache that is closed on config update, delete, and process shutdown. There is no `tools/listChanged` refresh. An HTTP `404` on a sessioned call is treated as session expiry and re-initialized once.

Stdio wire protocol is newline-delimited JSON-RPC, `initialize` protocol version `2024-11-05`. Server stderr is discarded.

Streamable HTTP follows MCP `2025-11-25` (and `2026-07-28` request headers). Each JSON-RPC message is an HTTP POST with `Content-Type: application/json` and `Accept: application/json, text/event-stream`. After `initialize`, requests send `MCP-Protocol-Version` with the negotiated version, `Mcp-Method`, and `Mcp-Name` on `tools/call`. A `2025-11-25` server may return `MCP-Session-Id`; later requests echo it. The POST response may be `application/json` or `text/event-stream`. SSE parsing joins multi-line `data:` fields, ignores comments, and waits for the JSON-RPC response whose `id` matches. Legacy HTTP+SSE (`GET` stream plus a separate POST endpoint) is not implemented.

## Per-tenant MCP servers

Independent of `PROAGENT_MCP_ENABLED`, a tenant may store Streamable HTTP MCP
servers with `PUT /api/v1/tenants/{tenant_id}/mcp-servers/{server_name}`.
`GET .../mcp-servers` lists them. `DELETE .../mcp-servers/{server_name}`
removes one row and returns 404 when it is missing. Reads require
`tenant.policy.read`; writes require `tenant.policy.write`. `tenant_readonly`
may GET and cannot PUT/DELETE. A non-admin key that names another tenant
receives 404.

| Field | Default | Meaning |
| --- | --- | --- |
| `url` | required | Streamable HTTP `http`/`https` endpoint. `stdio` is rejected. SSRF checks run on save and again at connect/request time |
| `enabled` | `true` | Disabled rows are stored and skipped at discovery |
| `tool_prefix` | empty | Empty uses `mcp_<name>_`, matching global MCP naming |
| `require_approval` | `false` | Pause every tool from this server |
| `approval_tools` | `[]` | Remote tool names that pause |
| `timeout_s` | `15` | JSON-RPC timeout, bounded `1.0..120.0` |
| `auth_env_var` | empty | Optional env var name `^[A-Z][A-Z0-9_]{0,63}$`. The value is sent as `Authorization: Bearer <val>` at runtime and is never stored or returned |
| `headers` | `{}` | Extra non-secret headers. `host`, `content-length`, and `transfer-encoding` are rejected. Secret-like values are redacted on read and in audit logs |

`PROAGENT_MCP_HTTP_ALLOW_PRIVATE_HOSTS` defaults to **false**. Loopback,
private, link-local, and metadata URLs (`127.0.0.1`, `169.254.169.254`) are
HTTP 422 on PUT unless that operator flag is true. Tenants cannot set the
flag themselves.

A run overlays that tenant's enabled MCP tools on the shared registry
without mutating it. Tenant A cannot list or invoke Tenant B's tools.
Discovered tenant MCP names are allowed for specialists even when the agent
YAML omits them. HITL gating, `Tool.preview()`, timeouts, rate limits, and
`POST .../resume` use the same overlay. No rows means no network. One
unreachable server is logged and skipped.

PUT/DELETE write `tenant.mcp_server.updated` / `tenant.mcp_server.deleted`
to `task_audit_events` without raw secrets.

| Shipped | Not in this cut |
| --- | --- |
| Stdio and Streamable HTTP clients, `tools/list`, `tools/call`, registry prefix, schema check before the call, opt-in approval via server config, `PROAGENT_TOOL_APPROVAL_REQUIRED`, or a tenant approval-policy override, HTTP SSRF defaults, per-tenant Streamable HTTP servers and isolated sessions | Legacy HTTP+SSE, resources, prompts, sampling, roots, OAuth, live tool-list refresh |

`tests/fixtures/mcp_fake_server.py` is a local stdio stub for pytest. Streamable HTTP tests use `httpx.MockTransport`. Neither is a product server.

## Per-tenant custom HTTP and OpenAPI 3.x tools

`PROAGENT_CUSTOM_HTTP_TOOLS_ENABLED` defaults to **false**. `/api/v1/tools/http` returns HTTP 404 and specialists do not see tenant HTTP tools. When enabled, a tenant stores rows in `tenant_http_tools` (migration `0031_custom_http_tools`).

Stored `name` must match `^[a-z][a-z0-9_]{1,63}$`. The registry name is always `http_<name>` (`weather` → `http_weather`). That prefix avoids collisions with builtins such as `http_fetch` and with MCP tools named `mcp_*`. A name whose registry form is already registered is rejected.

`GET/POST /api/v1/tools/http`, `GET/PATCH/DELETE /api/v1/tools/http/{tool_id}`, and `POST /api/v1/tools/http/import-openapi` require `http_tools.read` / `http_tools.write`. Secret header values are stored in `secret_headers_json` and never returned; responses list `secret_header_names` only. PATCH that omits `secret_headers` keeps the stored secrets.

HTTPS is required unless `PROAGENT_CUSTOM_HTTP_TOOLS_ALLOW_HTTP=true`. Before each request the host is resolved with `socket.getaddrinfo`. Loopback, private, link-local, multicast, reserved, unspecified, and metadata addresses are rejected unless `PROAGENT_CUSTOM_HTTP_TOOLS_ALLOW_PRIVATE_NETS=true`. Redirects are not followed (`follow_redirects=False`). Path parameters are URL-encoded and may not contain `/` or `..`. Responses larger than `PROAGENT_CUSTOM_HTTP_TOOLS_MAX_RESPONSE_BYTES` (default 65536) are truncated with `...[truncated]`. Default timeout is `PROAGENT_CUSTOM_HTTP_TOOLS_DEFAULT_TIMEOUT_SECONDS` (15). A tenant may store at most `PROAGENT_CUSTOM_HTTP_TOOLS_MAX_PER_TENANT` tools (default 50).

GET tools default `requires_approval=false` and are cacheable when the tenant response cache is on. POST/PUT/PATCH/DELETE default `requires_approval=true` and reuse HITL grants, guardrails, rate limits, DLP tool-output scrubbing, and the audit log. OpenAPI import accepts a JSON object or a JSON/YAML string, optional `base_url`, headers, `name_prefix`, `dry_run`, and `overwrite`. Non-GET imported operations set `requires_approval=true`.

## Related

- Code: `proagent_os/professional/tools/{base,validation,strict_schema,builtins,mcp_client,tenant_mcp,http_tools,approval,timeout,rate_limit}.py`
- Architecture map: [ARCHITECTURE.md](ARCHITECTURE.md)
- HITL pause/resume path: [ARCHITECTURE.md](ARCHITECTURE.md#task-run-hitl-pause--resume-mid-loop-continue)
