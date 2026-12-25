# Authentication

ProAgent OS authenticates `/api/v1` with a bearer token. The default mode is the admin key plus one API key per tenant. Roles and an OIDC mode are a sketch on top of that path. They are not a production single sign-on integration.

No client secret belongs in this repository. This sketch does not read one.

## What works today

`PROAGENT_AUTH_MODE` defaults to `api_key`. Leave it there for the README curl commands, the mock demo, and CI.

| Bearer | Role | What it can do |
|--------|------|----------------|
| `PROAGENT_ADMIN_KEY` | `admin` | Create and list tenants, rotate or revoke any tenant key, read usage (one tenant or all), read tasks. Same calls as before. Resume and reject still require a tenant API key. |
| Tenant API key, no override | `tenant_operator` | That tenant's existing write APIs, including create/run tasks, HITL resume/reject (`task.decide`), recommendation approve / reject / execute, and self-service key rotate / revoke. |
| Tenant API key with override `tenant_runner` | `tenant_runner` | Create and run that tenant's tasks (`task.write` / `task.run`) and read them. Cannot resume or reject a paused run. |
| Tenant API key with override `tenant_approver` | `tenant_approver` | Read that tenant's tasks and resume or reject a paused run (`task.decide`). Cannot create or run a task, and does not need the admin key. |
| Tenant API key with override `tenant_readonly` | `tenant_readonly` | Read that tenant's recommendations, usage, and tasks. The gated mutations below return 403. |

`GET /api/v1/tenants/me` includes `role`. `GET /api/v1/tenants` (admin) includes `role` and still omits the secret. `GET /health` includes `auth_mode`.

A2A JSON-RPC accepts the same `Authorization: Bearer` or `X-API-Key` credentials as `/api/v1`. Discovery cards are public and omit tenant secrets. The admin key cannot create A2A tasks. Named scoped keys must include `task.write` to send or cancel and `task.read` to fetch. A missing permission returns JSON-RPC `-32003`. Cross-tenant task ids return `-32001`.

The OpenAI-compatible gateway (`GET /v1/models`, `POST /v1/chat/completions`) uses the same tenant credentials when `PROAGENT_OPENAI_COMPAT_ENABLED=true`. `GET /v1/models` requires `task.read`. `POST /v1/chat/completions` requires `task.write`. Errors on `/v1/*` use the OpenAI `{"error": ...}` envelope.

A tenant key is `tenant_operator` until an admin sets an override:

```bash
curl -s -X PUT http://localhost:8080/api/v1/tenants/ten_xxx/role \
  -H "Authorization: Bearer $PROAGENT_ADMIN_KEY" \
  -H "Content-Type: application/json" \
  -d '{"role":"tenant_readonly"}'
```

`tenant_operator` puts the key back. `tenant_runner` and `tenant_approver` are the least-privilege split for task-run HITL: a runner key can start a gated run and cannot approve its own side effect. `admin` is not a value this endpoint accepts. The row lives in `tenant_role_overrides` (migration `0004_tenant_role_overrides`; migration `0008_tenant_hitl_roles` widens the CHECK to `tenant_runner` and `tenant_approver`). The table cannot store `admin`. Role changes are logged as `tenant_role` with the tenant id and the role. They are not written to `tenant_api_key_audit`.

A default tenant key stays `tenant_operator`, so the README curl commands, the mock demo, and CI keep the previous approve path.

## Named scoped keys

A tenant may mint extra named keys at `POST /api/v1/tenants/me/keys` with `name`, `scopes` (known `Permission` values), and optional `ttl_s` or `expires_at`. The raw `sk_…` secret is returned once. `GET /api/v1/tenants/me/keys` lists prefix, name, scopes, status (`active` / `expired` / `revoked`), and timestamps. It never returns `key_hash` or the raw secret. SQLite stores a SHA-256 hex digest (migration `0023_tenant_api_keys`).

Authentication accepts `Authorization: Bearer` or `X-API-Key`. The admin key and the tenant primary key are unchanged. An active scoped key authenticates as that tenant; `enforce` then requires the permission to be in both the tenant role and the key's scopes. A key scoped to `["task.read"]` can read tasks, memories, and KB documents, and receives HTTP 403 on mutating tenant routes such as brand update, monitor create/run/enable, skill invoke, outcome recording, `task.write`, `task.decide`, or key management. Primary tenant keys keep their historical ungated behavior on brand, monitor, skill, and outcome routes. Revoked or expired scoped keys return HTTP 401 `Invalid API key`. `last_used_at` is updated on a successful scoped-key authentication.

Managing keys requires `apikey.manage` (`tenant_operator` primary keys have it). A scoped key cannot mint or rotate a key with permissions it does not itself hold, and it cannot rotate or revoke the tenant primary key. `POST /api/v1/tenants/me/keys/{key_id}/rotate` mints a replacement with the same name and scopes (or an override within the caller's scopes). Rotating a revoked or already expired key is rejected. `grace_period_s` defaults to `0` (old key revoked immediately) and is clamped to 7 days; during the grace window both keys authenticate. If the old key already expires earlier than the grace deadline, that earlier `expires_at` is kept. `DELETE /api/v1/tenants/me/keys/{key_id}` sets `revoked_at` immediately. Cross-tenant or missing ids return 404. The admin key on `/api/v1/tenants/me/keys` returns HTTP 400 `Use a tenant API key`. Create, rotate, and revoke write `api_key.created`, `api_key.rotated`, and `api_key.revoked` with `key_id`, `key_prefix`, `name`, `scopes`, and `grace_period_s`. Raw secrets and hashes are not stored in the audit log.

## Permission checks

`proagent_os.rbac` names the permissions. `proagent_os.auth.enforce` returns HTTP 403 `Role <role> cannot <permission>` when the principal does not have it. The check is on these routes:

| Route | Permission | Readonly |
|-------|------------|----------|
| `GET /api/v1/tenants`, `PUT /api/v1/tenants/{id}/role` | `tenant.list` | 403 `Admin key required` (not an admin) |
| `POST /api/v1/tenants` | `tenant.create` | same |
| `POST /api/v1/tenants/{id}/api-key/rotate` | `apikey.rotate_any` | same |
| `POST /api/v1/tenants/{id}/api-key/revoke` | `apikey.revoke_any` | same |
| `POST /api/v1/tenants/me/api-key/rotate` | `apikey.rotate_self` | 403 |
| `POST /api/v1/tenants/me/api-key/revoke` | `apikey.revoke_self` | 403 |
| `POST` / `GET /api/v1/tenants/me/keys`, `POST .../keys/{id}/rotate`, `DELETE .../keys/{id}` | `apikey.manage` | 403 |
| `GET /api/v1/recommendations` | `recommendation.read` | allowed |
| `POST .../approve`, `.../reject`, `.../decide` | `recommendation.decide` | 403, and the row stays `pending` |
| `POST /api/v1/tasks` | `task.write` | 403 |
| `GET /api/v1/tasks`, `GET /api/v1/tasks/{id}`, `GET /api/v1/tasks/{id}/replay`, `GET /api/v1/tasks/{id}/audit`, `GET /api/v1/tenants/{id}/audit` | `task.read` | allowed |
| `POST /api/v1/tasks/{id}/pause` | `recommendation.decide` | 403; task status unchanged |
| `POST /api/v1/tasks/{id}/resume` / `reject` | `task.decide` (including recover of a stuck `running` task, `reexecute`, and reject of `running` when an open checkpoint is stored) | 403; task status unchanged, no receipt claimed |
| `GET /api/v1/usage` | `usage.read` | allowed for that tenant only |
| `GET /api/v1/tenants/{id}/approval-policy` | `tenant.policy.read` | allowed for that tenant |
| `PUT` / `DELETE /api/v1/tenants/{id}/approval-policy` | `tenant.policy.write` | 403. `PUT` with `mode=replace` also requires admin |
| `GET /api/v1/tenants/{id}/mcp-servers` | `tenant.policy.read` | allowed for that tenant |
| `PUT` / `DELETE /api/v1/tenants/{id}/mcp-servers/{name}` | `tenant.policy.write` | 403 |
| `PATCH /api/v1/tenants/me` | `tenant.brand.write` (scoped keys) | 403 for a scoped key without that scope |
| `POST /api/v1/monitors`, `POST .../run`, `POST .../enable` | `monitor.write` (scoped keys) | 403 for a scoped key without that scope |
| `POST /api/v1/metrics/outcomes` | `task.write` (scoped keys) | 403 for a scoped key without that scope |
| `POST /api/v1/skills/{id}/invoke` | `task.run` (scoped keys) | 403 for a scoped key without that scope |
| `POST /api/v1/a2a` `message/send`, `tasks/send`, `message/stream`, `tasks/sendSubscribe`, `tasks/cancel` | `task.write` | JSON-RPC `-32003` |
| `POST /api/v1/a2a` `tasks/get` | `task.read` | JSON-RPC `-32003` |
| `GET /.well-known/agent.json`, `GET /.well-known/agent-card.json` | none (public card) | HTTP 404 when `PROAGENT_A2A_ENABLED=false` |
| `POST /api/v1/mcp` | tenant Bearer or `X-API-Key` | HTTP 404 when `PROAGENT_MCP_SERVER_ENABLED=false`; HTTP 401 without a usable key |
| `POST /api/v1/mcp` `tools/call` `proagent_run_task`, `proagent_save_memory` | `task.write` | MCP `isError` / JSON-RPC forbidden |
| `POST /api/v1/mcp` `tools/call` `proagent_get_task`, `proagent_search_kb`, `proagent_list_skills`, `proagent_recall_memory` | `task.read` | MCP `isError` / JSON-RPC forbidden |
| `POST /api/v1/mcp` `resources/list`, `resources/read` | `task.read` | unauthorized callers see only permitted resources |
| `GET /v1/models` | `task.read` | HTTP 404 when `PROAGENT_OPENAI_COMPAT_ENABLED=false` |
| `POST /v1/chat/completions` | `task.write` | HTTP 404 when `PROAGENT_OPENAI_COMPAT_ENABLED=false` |
| `GET /api/v1/prompts`, `GET .../versions`, `POST .../resolve` | `prompt.read` | allowed |
| `POST /api/v1/prompts/{name}/versions`, `POST .../promote`, `POST .../rollback`, `PUT .../canary`, `DELETE /api/v1/prompts/{name}` | `prompt.write` | 403 |
| `GET /api/v1/dlp/policy`, `POST /api/v1/dlp/test` | `dlp.read` | allowed |
| `PUT` / `DELETE /api/v1/dlp/policy` | `dlp.write` | 403 |
| `GET /api/v1/tasks/{id}/feedback`, `GET /api/v1/feedback`, `GET /api/v1/feedback/summary`, `GET /api/v1/feedback/export` | `feedback.read` | allowed |
| `POST /api/v1/tasks/{id}/feedback`, `DELETE /api/v1/feedback/{id}` | `feedback.write` | 403 |
| `GET /api/v1/evals/suites`, `GET .../suites/{id}`, `GET .../cases`, `GET .../runs`, `GET /api/v1/evals/runs/{id}`, `GET .../compare/{baseline}` | `eval.read` | allowed |
| `POST /api/v1/evals/suites`, `DELETE .../suites/{id}`, `POST .../cases`, `DELETE .../cases/{id}`, `POST .../import-from-feedback`, `POST .../runs` | `eval.write` | 403 |
| `GET /api/v1/cache/policy`, `GET /api/v1/cache/stats`, `GET /api/v1/cache/entries` | `cache.read` | allowed |
| `PUT /api/v1/cache/policy`, `DELETE /api/v1/cache/entries`, `DELETE /api/v1/cache/entries/{id}` | `cache.write` | 403 |
| `GET /api/v1/tools/http`, `GET /api/v1/tools/http/{tool_id}` | `http_tools.read` | allowed; HTTP 404 when `PROAGENT_CUSTOM_HTTP_TOOLS_ENABLED=false` |
| `POST /api/v1/tools/http`, `PATCH` / `DELETE /api/v1/tools/http/{tool_id}`, `POST /api/v1/tools/http/import-openapi` | `http_tools.write` | 403; HTTP 404 when the feature flag is false |
| `GET /api/v1/triggers`, `GET /api/v1/triggers/{trigger_id}`, `GET /api/v1/triggers/{trigger_id}/deliveries` | `triggers.read` | allowed; HTTP 404 when `PROAGENT_EVENT_TRIGGERS_ENABLED=false` |
| `POST /api/v1/triggers`, `PATCH` / `DELETE /api/v1/triggers/{trigger_id}`, `POST .../rotate-secret` | `triggers.write` | 403; HTTP 404 when the feature flag is false |
| `POST /api/v1/hooks/{trigger_id}` | none (per-trigger HMAC-SHA256) | HTTP 404 when the feature flag is false, the trigger is missing, or the trigger is disabled; HTTP 401 on a missing or invalid signature |
| `GET /metrics` | none (optional `PROAGENT_PROMETHEUS_METRICS_TOKEN`) | HTTP 404 when `PROAGENT_PROMETHEUS_METRICS_ENABLED=false`; HTTP 401 when a token is set and the bearer is missing or wrong |
| `GET /healthz`, `GET /readyz` | none (public probes) | HTTP 503 while draining or, for `/readyz`, when SQLite or migrations fail |
| `POST /api/v1/admin/ops/db/backup`, `POST /api/v1/admin/ops/db/checkpoint`, `GET /api/v1/admin/ops/db/backups` | `ops.write` (admin) | HTTP 404 when `PROAGENT_ADMIN_OPS_ENABLED=false`; tenant keys receive 403 |

Recommendation approve, reject, and execute share `recommendation.decide`. Task-run resume and reject require `task.decide`, which is separate from `task.write` / `task.run`. A `tenant_runner` key can create a task and receives 403 on resume and reject. A `tenant_approver` key can inspect and decide without `admin`. `tenant_operator` still has both, so a default tenant key is unchanged. An admin key on recommendation decide routes and on task resume/reject is still HTTP 400 `Use a tenant API key`. The admin role includes `task.decide` in the matrix; those HITL routes still refuse the admin key. Resume and reject log `task_decide` with tenant id, actor, role, auth method, and resume `approval_scope` (`once`, `run`, or `session`). `GET`/`DELETE /api/v1/sessions/{session_id}/approval-grants` also require `task.decide`. Usage for another tenant is still HTTP 403.

Tenant approval-policy reads require `tenant.policy.read`. Writes require `tenant.policy.write` (`tenant_operator` or admin). `tenant_runner`, `tenant_approver`, and `tenant_readonly` receive 403 on `PUT` and `DELETE`. A non-admin key that names another tenant receives 404. `mode=replace` can drop the global `PROAGENT_TOOL_APPROVAL_REQUIRED` baseline, so only admin may set it. Policy writes log `tenant_approval_policy_updated` with tenant id, actor, mode, and pattern count. OIDC decisions record `sub` as the actor; API-key writes fall back to the tenant id.

`tenant.brand.write` and `monitor.write` are granted to `tenant_operator`. Brand update, monitors, skill invoke, and outcome recording still accept any usable primary tenant key, including `tenant_readonly`. Named scoped keys on those routes must hold the matching permission.

**Not gated yet.** Primary tenant keys, including `tenant_readonly`, still reach the historically ungated brand, monitor, skill, and outcome routes. Treating readonly as a global read-only policy is planned. It is not what this sketch does.

## OIDC mode (stub)

```bash
PROAGENT_AUTH_MODE=oidc
PROAGENT_OIDC_ISSUER=https://idp.example/realms/proagent
PROAGENT_OIDC_AUDIENCE=proagent-os
PROAGENT_OIDC_CLIENT_ID=proagent-os
```

`PROAGENT_OIDC_ISSUER` is the issuer URL a future login will use, and the exact `iss` claim a token must carry. `PROAGENT_OIDC_AUDIENCE` is the expected `aud`. `PROAGENT_OIDC_CLIENT_ID` is the public OAuth client id for a future authorization-code client. The API and the worker both refuse to start when `PROAGENT_AUTH_MODE=oidc` and any of the three is empty. The error names the missing variables and states that this process does not contact an identity provider.

There is no browser redirect, no authorization-code exchange, no session cookie, and no JWKS fetch. CI does not need a live IdP. The default `api_key` mode ignores the three variables.

When the three values are set, startup succeeds and **the admin key and tenant API keys still work**. A revoked key and any other non-JWT bearer still return 401 `Invalid API key`. A compact JWT (three dot-separated segments) is the OIDC bearer:

- No `TokenVerifier` is registered unless your process calls `set_token_verifier`. The response is HTTP 401 and says OIDC bearers are not accepted yet. The token is not echoed.
- A registered verifier's `verify(token)` returns claims or raises `InvalidToken`. ProAgent checks the claims again: `iss`, `aud` (string or list), `sub`, `role` (`admin`, `tenant_operator`, `tenant_runner`, `tenant_approver`, or `tenant_readonly`), `exp` (unix seconds, no clock skew), and `tenant_id` for tenant roles.
- `admin` becomes the same admin principal as the admin key, without copying the token into `api_key`.
- A tenant role loads that tenant. The API key stored for the tenant is cleared on the principal so `GET /tenants/me` does not return it. The token's `role` is the role for that request. It does not rewrite `tenant_role_overrides`, and the tenant API key keeps the override.

`HmacJwksVerifier` in `proagent_os.oidc` is an in-memory `kid` → HMAC secret map. Tests use it as a JWKS stand-in. It checks HS256 and does not open a socket. It is not selected by an environment variable. Do not register it in a deployment. The verifier you register is the trust boundary.

Rate-limit buckets for a JWT still hash the bearer. They are not keyed by tenant id yet.

## Planned

- Authorization-code login against `PROAGENT_OIDC_ISSUER`, with the client secret in a secret manager, not in git or in `.env.example`.
- Signature checks against the issuer's JWKS (RS256 or the alg the issuer advertises), not the HS256 test double.
- Group or claim mapping into the tenant-key roles, and an audit row when an override changes.
- `enforce` on every mutating route, so `tenant_readonly` cannot ingest, run a task, or update the brand profile.
- Rate-limit identity for an OIDC bearer taken from `tenant_id` / `sub` rather than a hash of the token.

Until that work lands, run `PROAGENT_AUTH_MODE=api_key`.
