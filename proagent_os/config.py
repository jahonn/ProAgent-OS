from __future__ import annotations

import json
import logging
from functools import lru_cache
from pathlib import Path
from typing import Any, List, Literal, Optional

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

logger = logging.getLogger("proagent.config")


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="PROAGENT_", env_file=".env", extra="ignore")

    admin_key: str = "dev-admin-key"
    # api_key: admin key + tenant API keys. oidc: sketch, no IdP call.
    # See proagent_os.oidc and docs/AUTH.md.
    auth_mode: Literal["api_key", "oidc"] = "api_key"
    oidc_issuer: str = ""
    oidc_audience: str = ""
    oidc_client_id: str = ""
    db_path: str = "./data/proagent.db"
    llm_provider: str = "mock"  # mock | openai
    llm_base_url: str = "https://api.openai.com/v1"
    llm_api_key: str = ""
    llm_model: str = "gpt-4o-mini"
    # Opt-in OpenAI structured tool schemas (``strict: true`` on function
    # tools). Default false so mock and third-party OpenAI-compatible
    # endpoints keep the historical wire format. Compatible tools are
    # rewritten by ``to_strict_openai_tool``; free-form / MCP maps fall
    # back to non-strict for that tool only. See docs/TOOLS.md.
    llm_strict_tools: bool = False
    # Opt-in ordered LLM fallback chain. Empty (default) leaves the primary
    # client unwrapped. JSON array of target objects. Invalid JSON or a
    # non-array value logs a warning and falls back to primary-only.
    # Malformed entries are skipped at client-build time. API keys are never
    # logged. See docs/ARCHITECTURE.md.
    llm_fallbacks_json: str = ""
    # Consecutive retryable failures before a fallback target's circuit opens.
    # Default 3, clamped to [1, 100]. Invalid / empty falls back to 3.
    llm_cb_failure_threshold: int = 3
    # Seconds an open circuit stays open before one half-open probe.
    # Default 30.0, clamped to [1.0, 3600.0]. Invalid / empty falls back to 30.0.
    llm_cb_cooldown_s: float = 30.0
    # Opt-in role-based model routing (planner / specialist / judge /
    # synthesizer). Empty (default) leaves every harness stage on the
    # primary client with zero extra hop. JSON object of role -> model
    # string or target object. Invalid JSON, a non-object value, an
    # unknown role, or a missing model raises ValueError. API keys are
    # never logged. See docs/ARCHITECTURE.md.
    llm_role_models_json: str = ""
    # Opt-in prompt caching request hints. off (default) leaves chat
    # payloads unchanged for strict OpenAI-compatible endpoints.
    # openai_key attaches a deterministic prompt_cache_key.
    # anthropic_ephemeral marks the system prefix and last tool with
    # cache_control ephemeral. See docs/ARCHITECTURE.md.
    prompt_cache_mode: Literal["off", "openai_key", "anthropic_ephemeral"] = "off"
    prompt_cache_key_prefix: str = ""
    # Cached-read discount vs full input price. Default 0.5 matches the
    # OpenAI 50% cached-read discount. Anthropic users can set 0.1.
    llm_cache_read_multiplier: float = 0.5
    # Cache-write premium vs full input price. Default 1.0. Anthropic
    # users can set 1.25.
    llm_cache_write_multiplier: float = 1.0
    host: str = "0.0.0.0"
    port: int = 8080
    skills_dirs: str = "./skills,./verticals/example/skills,./verticals/support_desk/skills,./verticals/ops_incident/skills"
    agents_config: str = "./config/agents.yaml"
    fixtures_dir: str = "./fixtures"
    max_tool_rounds: int = 8  # specialist tool-calling loop limit
    # Opt-in specialist-loop context compaction. 0 (default) disables the pass
    # so mock demos and CI keep the full in-memory tool history. A positive
    # character budget prunes old bulky tool results and, if still over budget,
    # folds older atomic tool-call groups. See docs/ARCHITECTURE.md.
    context_compact_enabled: bool = False
    context_compact_max_chars: int = 0
    context_compact_max_tokens: int = 0
    context_compact_keep_recent_groups: int = 4
    context_compact_max_tool_result_chars: int = 2000
    context_compact_preview_chars: int = 240
    # auto: try optional tiktoken, else the character heuristic.
    # heuristic: character count only. tiktoken: same as auto (falls back).
    context_compact_tokenizer: Literal["auto", "heuristic", "tiktoken"] = "auto"
    # Validate tool arguments against each tool's JSON schema before run
    # (OpenAI FunctionTool / Anthropic tool_use style). On failure the tool
    # does not execute; the specialist sees a structured observation.
    # See docs/TOOLS.md.
    tool_schema_strict: bool = True
    # Opt-in pre-invocation argument check + optional-null stripping
    # (``prepare_tool_arguments``). Default false. When
    # ``PROAGENT_LLM_STRICT_TOOLS`` is true, invoke also runs this path so
    # strict-mode ``null`` optionals become handler defaults. Failures
    # return ``invalid_arguments: ...`` and do not execute. See docs/TOOLS.md.
    tool_validate_args: bool = False
    # Opt-in HITL gate for registered tools. Empty (default) changes nothing:
    # only tools that already set requires_human_approval pause the run.
    # Comma-separated registered names, ``*`` for every registered tool, or a
    # prefix ending in ``*`` (``mcp_*``). Invalid tokens are skipped. Matching
    # tools reuse the existing awaiting_human pause and execute-once receipt.
    # See docs/TOOLS.md.
    tool_approval_required: str = ""
    # Per-tool execution bound for ToolRegistry.invoke. Default 30s so a stalled
    # tool cannot hang a specialist round or a HITL resume. 0 or any value <= 0
    # disables the default timeout. Positive values are clamped to 300s.
    # Fast mock tools finish well under 30s, so demos and CI stay unchanged.
    # See docs/TOOLS.md.
    tool_timeout_s: float = 30.0
    # Optional per-name overrides. JSON object ({"http_fetch": 10}) or
    # name=seconds,name2=seconds. Invalid entries are logged and skipped.
    # Resolution: this map > Tool.timeout_s > tool_timeout_s. A winning value
    # <= 0 disables the timeout for that tool. See docs/TOOLS.md.
    tool_timeouts: str = ""
    # Opt-in per-tool, per-tenant rate limits for ToolRegistry.invoke. Empty
    # (default) disables operator overrides so mock demos and CI stay
    # unlimited unless a Tool sets rate_limit. JSON object or
    # pattern=max_calls/window_s. 0 or "off" disables a tool's built-in
    # default. Invalid entries are logged and skipped. See docs/TOOLS.md.
    tool_rate_limits: str = ""
    # Opt-in pre-tool / post-tool guardrails. Empty / false (default) is a
    # no-op so mock demos and CI keep the historical invoke path.
    # See docs/ARCHITECTURE.md.
    tool_deny_patterns: str = ""
    tool_arg_deny_regex: str = ""
    tool_output_redact_patterns: str = ""
    tool_redact_secrets: bool = False

    # Opt-in MCP client. Default off: the adapter module is not imported,
    # no subprocess is started, no HTTP session is opened, and mock CI is
    # unchanged. When enabled, PROAGENT_MCP_SERVERS is a JSON array of stdio
    # and/or Streamable HTTP servers. Discovered tools are registered on
    # ToolRegistry as mcp_{server}_{tool}. See docs/TOOLS.md.
    mcp_enabled: bool = False
    mcp_servers: str = ""
    mcp_call_timeout_s: float = Field(default=15.0, gt=0, le=120)
    # Operator gate for tenant-configured Streamable HTTP MCP URLs and for
    # connect/request-time SSRF checks. Default false: loopback, private,
    # link-local, and metadata addresses are rejected. Tenants cannot set
    # this themselves. See docs/TOOLS.md.
    mcp_http_allow_private_hosts: bool = False
    # Opt-in MCP Streamable HTTP server. Default false so POST /api/v1/mcp
    # returns HTTP 404 and existing REST, MCP client, A2A, auth, RBAC, and
    # harness behavior stay unchanged. See docs/ARCHITECTURE.md.
    mcp_server_enabled: bool = False

    # Opt-in per-tenant signed outbound task / HITL lifecycle webhooks.
    # Process gate defaults true so a registered webhook can deliver; a
    # tenant with no enabled rows still does zero outbound webhook I/O.
    # Private / loopback / metadata URLs stay blocked unless
    # PROAGENT_WEBHOOK_ALLOW_PRIVATE_URLS=true (local dev / tests).
    webhooks_enabled: bool = True
    webhook_allow_private_urls: bool = False
    webhook_timeout_s: float = Field(default=5.0, gt=0, le=30)
    webhook_max_retries: int = Field(default=2, ge=0, le=5)
    webhook_max_concurrency: int = Field(default=4, ge=1, le=16)

    # Outer plan-and-replan loop (stub). Default off = zero behavior change vs
    # prior releases. When enabled, after specialist steps, heuristic triggers
    # (empty plan, empty/failed step results) may call the planner again with
    # prior plan + observations, capped by replan_max. Inner ReAct tool loop
    # unchanged. See docs/ARCHITECTURE.md.
    replan_enabled: bool = False
    replan_max: int = Field(default=1, ge=0)
    # Test/demo only: force one replan cycle while attempt < replan_max.
    # Production should leave this false and rely on heuristic triggers.
    replan_force: bool = False
    # heuristic (default): existing empty/failed-step triggers, zero extra LLM
    # calls. llm: after specialists, ask the configured chat client whether
    # observations are sufficient. Invalid values fall back to heuristic.
    # See docs/ARCHITECTURE.md.
    replan_judge: str = "heuristic"

    # Per-run token and cost caps. 0 / 0.0 (default) is unlimited, so mock
    # demos and CI keep the historical loop. A positive cap stops extra
    # specialist tool rounds and outer replans and still completes the task.
    run_max_tokens: int = 0
    run_max_cost_usd: float = 0.0
    # Opt-in parallel DAG wave execution. Default 1 keeps specialist steps
    # strictly sequential (zero extra task overhead). Values > 1 run ready
    # steps in the same valid DAG wave concurrently, bounded by this cap.
    # Flat plans and invalid DAGs stay sequential. Clamped to >= 1.
    # See docs/ARCHITECTURE.md.
    dag_max_concurrency: int = 1
    # Stripe-style Idempotency-Key TTL for POST /api/v1/tasks. Default 86400s
    # (24h). Clamped to [60, 604800]. Invalid or empty values fall back to
    # 86400. Omitting the header does zero extra DB I/O. See docs/ARCHITECTURE.md.
    idempotency_ttl_s: int = 86400
    # Opt-in background task execution (`background: true` on POST /api/v1/tasks).
    # Default create stays synchronous. Concurrent orchestrator runs are bounded
    # by bg_max_concurrency (default 4, clamped [1, 64]). Queued + active
    # submissions are bounded by bg_max_queue (default 64, clamped [1, 1000]).
    # Invalid or empty values fall back to the defaults. See docs/ARCHITECTURE.md.
    bg_max_concurrency: int = 4
    bg_max_queue: int = 64
    # Opt-in durable recovery for interrupted background tasks after a process
    # restart. Default false: the in-process queue is unchanged, startup does
    # not scan leftover ``queued`` / ``running`` rows, and mock CI stays the
    # same. When true, ``background_jobs`` (migration 0033) records each
    # background submission and lifespan requeues only work that never started
    # or never produced durable side-effect evidence. See docs/ARCHITECTURE.md.
    bg_recovery_enabled: bool = False
    # Lease TTL for a live background run when recovery is enabled. Default 60s.
    # A crashed owner's lease is stolen immediately when the pid is gone.
    bg_recovery_lease_ttl_s: float = 60.0
    # Opt-in background poller for per-tenant cron / interval task schedules.
    # Default false so tests and default runs do not start the loop.
    # See docs/RECIPES.md.
    scheduler_enabled: bool = False
    scheduler_poll_seconds: float = 15.0
    # Opt-in Agent2Agent (A2A) protocol server. Default false so existing
    # REST, auth, and harness behavior stay unchanged. When false,
    # ``/.well-known/agent.json``, ``/.well-known/agent-card.json``, and
    # ``POST /api/v1/a2a`` return HTTP 404. See docs/ARCHITECTURE.md.
    a2a_enabled: bool = False
    # Optional Agent Card ``url`` override. Empty falls back to the request
    # base URL plus ``/api/v1/a2a``. A bare origin is rewritten to that path.
    a2a_public_url: str = ""
    # Opt-in OpenAI-compatible gateway. Default false so ``GET /v1/models``
    # and ``POST /v1/chat/completions`` return HTTP 404 and existing REST,
    # A2A, MCP, auth, RBAC, and harness behavior stay unchanged. When true,
    # OpenAI SDKs, Open WebUI, Cursor, or LiteLLM can point ``base_url`` at
    # this process and inherit tenant auth, the task pipeline, DLP, HITL,
    # usage metering, and the response cache.
    openai_compat_enabled: bool = False
    # Opt-in per-tenant custom HTTP / OpenAPI 3.x tools. Default false so
    # ``/api/v1/tools/http`` returns HTTP 404 and runs do not overlay tenant
    # HTTP tools. See docs/TOOLS.md.
    custom_http_tools_enabled: bool = False
    # SSRF guard for custom HTTP tools. Default false: loopback, private,
    # link-local, multicast, reserved, unspecified, and metadata addresses
    # are rejected. Tenants cannot set this themselves.
    custom_http_tools_allow_private_nets: bool = False
    # Default false: custom HTTP tool URLs must use ``https://``. ``http://``
    # is accepted only when this operator flag is true.
    custom_http_tools_allow_http: bool = False
    custom_http_tools_default_timeout_seconds: float = 15.0
    custom_http_tools_max_response_bytes: int = 65536
    custom_http_tools_max_per_tenant: int = 50
    # Opt-in per-tenant inbound webhook event triggers. Default false so
    # ``/api/v1/triggers`` and ``/api/v1/hooks/{id}`` return HTTP 404 and
    # existing REST, auth, RBAC, and harness behavior stay unchanged.
    event_triggers_enabled: bool = False
    event_triggers_max_per_tenant: int = 50
    event_triggers_max_body_bytes: int = 262144
    event_triggers_timestamp_tolerance_seconds: int = 300
    # Opt-in context-isolated sub-agent delegation (``delegate_subagent``).
    # Default false so existing runs and tests never register the tool.
    # See docs/ARCHITECTURE.md.
    subagent_enabled: bool = False
    # Maximum child nesting. Top-level tasks are depth 0. Clamped to [1, 5].
    subagent_max_depth: int = 2
    # Maximum children a single parent task may spawn. Clamped to [1, 50].
    subagent_max_children_per_task: int = 8
    # SSE task stream keepalives. Idle longer than this many seconds emits
    # ``: keepalive``. 0 disables heartbeats. Default 15s. Tests may lower it.
    sse_heartbeat_s: float = 15.0
    # Bounded queue for ``POST /api/v1/tasks/stream``. Backpressure applies
    # when the client is slower than the orchestrator. Clamped to >= 1.
    sse_queue_maxsize: int = 256
    # Bounded repair passes after the aggregator when ``output_schema`` is set
    # and the first final answer fails JSON Schema validation. Default 2.
    # Clamped to >= 0. 0 disables repair and records the first failure.
    # Repair also stops when the per-run ``RunBudget`` is exhausted.
    structured_output_max_retries: int = 2

    # HITL mid-loop resume (OpenAI Agents interruption / LangGraph Command(resume)).
    # Default true: POST .../resume after awaiting_human re-enters the specialist
    # loop with the human decision injected when a checkpoint exists.
    # Set false to restore the v0.1.x stub (approve → mark completed, no continue).
    # Reject/cancel paths are unchanged either way. See docs/ARCHITECTURE.md.
    hitl_resume_continue: bool = True
    # After a mid-loop approve, run the paused requires_human_approval tool once
    # through ToolRegistry (schema checked again). Arguments come from the
    # stored snapshot, never from free text interpreted as a URL or shell.
    # Default true. Set false to continue the run with an ack and skip the tool
    # (predictable mock demos). Ignored when hitl_resume_continue is false:
    # the legacy stub does not execute the tool. Reject never executes.
    # When true, execute-on-approve always writes hitl_execute_receipts
    # (migration 0007) before invoke and will not run a succeeded or in-flight
    # receipt again. A task left in running after a finished receipt is
    # recovered by POST .../resume without a second invoke. A running task
    # with a started receipt fails closed even if reexecute is set.
    # There is no separate env switch for that guard.
    # See docs/ARCHITECTURE.md.
    hitl_execute_on_approve: bool = True
    # Cross-process HITL run lease TTL. Default 60s. A live continue renews
    # the lease; after expiry another worker may take over with fence_token+1.
    # Invalid values fall back to 60. Values below 1 second are raised to 1.
    # See docs/ARCHITECTURE.md.
    hitl_lease_ttl_s: float = 60.0
    # Session-wide HITL tool grants. Default 3600s. 0 disables new session
    # grants. Positive values are clamped to
    # [60, hitl_session_grant_max_ttl_s]. See docs/ARCHITECTURE.md.
    hitl_session_grant_ttl_s: int = 3600
    hitl_session_grant_max_ttl_s: int = 86400

    # Session / conversation compaction (stub). Summarize older turns; keep a
    # recent raw window. Default summarizer is extractive (no live LLM).
    # See docs/MEMORY.md. tiktoken is optional and not required.
    compaction_enabled: bool = True
    compaction_max_messages: int = Field(default=40, ge=1)
    compaction_max_chars: int = Field(default=24_000, ge=512)
    compaction_keep_recent: int = Field(default=12, ge=1)
    compaction_summary_max_chars: int = Field(default=2000, ge=64)
    # Opt-in long-term memory recall into planner/specialist prompts.
    # Default false: existing runs do zero agent_memories queries.
    # See docs/MEMORY.md.
    memory_auto_inject: bool = False
    memory_inject_limit: int = 5
    memory_inject_max_chars: int = 1500
    # extractive (default): join/truncate, no model call, so mock CI stays offline.
    # llm: summarize older turns with the configured chat provider (mock returns
    # a deterministic string; openai uses the OpenAI-compatible client). On
    # failure, fall back to extractive and record that on compaction meta/trace.
    compaction_summarizer: Literal["extractive", "llm"] = "extractive"

    # Golden-task eval score. ordered_subset (default) is the offline trajectory
    # matcher and does not call a model, so CI stays deterministic.
    # llm: after that check, one chat completion scores expected vs actual tools
    # plus the final answer. Mock returns deterministic JSON. On failure or
    # unparseable output, keep the ordered_subset pass/fail and set
    # judge_mode=ordered_subset_fallback. See docs/EVAL.md.
    eval_judge: Literal["ordered_subset", "llm"] = "ordered_subset"

    # Recommendation execution. noop acknowledges approval in-process (no network),
    # which is what the mock demo uses. webhook POSTs only to executor_webhook_url.
    # off records the decision and does not call an executor.
    executor_mode: Literal["off", "noop", "webhook"] = "noop"
    executor_webhook_url: str = ""
    executor_webhook_timeout_s: float = Field(default=5.0, gt=0)
    executor_webhook_token: str = ""
    executor_on_approve: bool = True

    # KB retrieval. Default bm25 so installs and CI need no embedding service.
    # hybrid: alpha * norm(vector) + (1 - alpha) * norm(bm25)
    # vector: cosine on stored embeddings
    # stub: offline hash-bag. openai: POST {base}/embeddings (OpenAI-compatible).
    kb_retrieval: Literal["bm25", "hybrid", "vector"] = "bm25"
    kb_embed_backend: Literal["stub", "openai"] = "stub"
    kb_embed_dims: int = Field(default=64, ge=1, le=4096)
    # Model id sent as `model` when the backend is openai. Ignored by stub.
    kb_embed_model: str = "text-embedding-3-small"
    # Empty values reuse PROAGENT_LLM_BASE_URL and PROAGENT_LLM_API_KEY.
    kb_embed_base_url: str = ""
    kb_embed_api_key: str = ""
    kb_hybrid_alpha: float = Field(default=0.5, ge=0.0, le=1.0)
    # blob: float32 rows in kb_chunk_embeddings, cosine in Python.
    # sqlite_vec: optional vec0 index (the vec extra). BM25 does not read this.
    kb_vector_store: Literal["blob", "sqlite_vec"] = "blob"
    # FTS5 BM25 + Reciprocal Rank Fusion stack. None (unset) keeps
    # PROAGENT_KB_RETRIEVAL (bm25 by default). When set, hybrid is the
    # documented default for that variable. Loaded from env and .env.
    kb_retrieval_mode: Optional[Literal["hybrid", "bm25", "vector"]] = None
    kb_rrf_k: int = Field(default=60, ge=1, le=1000)

    # In-process fixed window per tenant (admin and anonymous are separate buckets).
    # Not shared across processes and not a Redis quota. Restart clears the counters.
    rate_limit_enabled: bool = True
    rate_limit_requests: int = Field(default=120, ge=1)
    rate_limit_window_seconds: int = Field(default=60, ge=1)

    # OpenTelemetry SDK path is off unless this flag is set. The SDK is imported
    # only then, and only when the otel extra is installed. See observability/.
    otel_enabled: bool = False
    otel_service_name: str = "proagent-os"
    # none: default, zero export I/O. console / otlp: optional SDK exporters
    # (require PROAGENT_OTEL_ENABLED and the otel extra). memory / jsonl /
    # otlp_http: zero-dependency GenAI tracer (no SDK). See observability/otel.py.
    otel_exporter: Literal[
        "none", "console", "otlp", "memory", "jsonl", "otlp_http"
    ] = "none"
    otel_exporter_otlp_endpoint: str = ""
    # OTLP/HTTP JSON collector URL for the zero-dependency exporter.
    # Empty falls back to PROAGENT_OTEL_EXPORTER_OTLP_ENDPOINT.
    otel_endpoint: str = ""
    # Optional OTLP request headers, Key=Value pairs. Values are never logged.
    otel_headers: str = ""
    # JSONL exporter destination. Used when PROAGENT_OTEL_EXPORTER=jsonl.
    otel_jsonl_path: str = ""
    # When false (default), prompt and tool payloads stay off span attributes.
    otel_capture_content: bool = False

    # Opt-in per-tenant exact / semantic LLM and tool-result cache.
    # Default false: tenants without ``tenant_cache_policies.enabled=1`` keep
    # historical harness I/O and do zero cache lookups. A tenant may still
    # opt in through ``PUT /api/v1/cache/policy``. See docs/ARCHITECTURE.md.
    response_cache_enabled: bool = False
    # Skip LLM response caching when the request temperature is above this.
    # Default 0.2 matches the historical ``LLMProvider.chat`` default.
    response_cache_max_temperature: float = 0.2
    # Bounded semantic candidate scan per (tenant, namespace, scope).
    response_cache_semantic_candidates: int = 200

    # Opt-in Prometheus /metrics exposition. Default false: GET /metrics
    # returns HTTP 404 and the in-process registry stays idle.
    prometheus_metrics_enabled: bool = False
    # Optional static bearer token for GET /metrics. Empty leaves the
    # scrape endpoint open (when metrics are enabled). When set, requests
    # must send Authorization: Bearer <token>. Compared with
    # hmac.compare_digest. The value is never logged.
    prometheus_metrics_token: str = ""
    # Opt-in SQLite hot backup and WAL checkpoint admin routes. Default
    # false: /api/v1/admin/ops/* returns HTTP 404.
    admin_ops_enabled: bool = False
    # Directory for hot backups. Empty uses <db_dir>/backups. Resolved
    # paths must stay inside this directory.
    backup_dir: str = ""

    @field_validator(
        "kb_retrieval",
        "kb_retrieval_mode",
        "kb_embed_backend",
        "kb_vector_store",
        "executor_mode",
        "otel_exporter",
        "auth_mode",
        "compaction_summarizer",
        "eval_judge",
        "context_compact_tokenizer",
        "prompt_cache_mode",
        mode="before",
    )
    @classmethod
    def _normalize_choice(cls, value: object) -> object:
        if isinstance(value, str):
            return value.strip().lower()
        return value

    @field_validator("kb_retrieval_mode", mode="before")
    @classmethod
    def _unset_empty_kb_retrieval_mode(cls, value: object) -> object:
        if value is None:
            return None
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @field_validator("oidc_issuer", "oidc_audience", "oidc_client_id", mode="before")
    @classmethod
    def _strip_oidc(cls, value: object) -> object:
        if isinstance(value, str):
            return value.strip()
        return value

    @field_validator(
        "tool_approval_required",
        "tool_timeouts",
        "tool_rate_limits",
        mode="before",
    )
    @classmethod
    def _strip_tool_approval_required(cls, value: object) -> object:
        if isinstance(value, str):
            return value.strip()
        return value

    @field_validator(
        "webhooks_enabled",
        "webhook_allow_private_urls",
        "mcp_http_allow_private_hosts",
        mode="before",
    )
    @classmethod
    def _coerce_webhook_bools(cls, value: object) -> object:
        if value is None or value == "":
            return False
        if isinstance(value, bool):
            return value
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return bool(value)
        if isinstance(value, str):
            text = value.strip().lower()
            if text in {"1", "true", "yes", "on"}:
                return True
            if text in {"0", "false", "no", "off"}:
                return False
        return value

    @field_validator("webhook_timeout_s", mode="before")
    @classmethod
    def _coerce_webhook_timeout_s(cls, value: object) -> object:
        if value is None or value == "":
            return 5.0
        if isinstance(value, bool):
            return 5.0
        if isinstance(value, str):
            text = value.strip()
            if not text:
                return 5.0
            try:
                value = float(text)
            except ValueError:
                return 5.0
        try:
            parsed = float(value)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            return 5.0
        if parsed != parsed or parsed <= 0:
            return 5.0
        return parsed if parsed <= 30.0 else 30.0

    @field_validator("webhook_max_retries", mode="before")
    @classmethod
    def _coerce_webhook_max_retries(cls, value: object) -> object:
        if value is None or value == "":
            return 2
        if isinstance(value, bool):
            return 2
        if isinstance(value, str):
            text = value.strip()
            if not text:
                return 2
            try:
                value = int(text)
            except ValueError:
                try:
                    value = int(float(text))
                except ValueError:
                    return 2
        try:
            parsed = int(value)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            return 2
        if parsed < 0:
            return 0
        return parsed if parsed <= 5 else 5

    @field_validator("webhook_max_concurrency", mode="before")
    @classmethod
    def _coerce_webhook_max_concurrency(cls, value: object) -> object:
        return _coerce_positive_int(value, default=4)

    @field_validator("response_cache_enabled", mode="before")
    @classmethod
    def _coerce_response_cache_enabled(cls, value: object) -> object:
        if value is None or value == "":
            return False
        if isinstance(value, bool):
            return value
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return bool(value)
        if isinstance(value, str):
            text = value.strip().lower()
            if text in {"1", "true", "yes", "on"}:
                return True
            if text in {"0", "false", "no", "off"}:
                return False
        return value

    @field_validator("response_cache_max_temperature", mode="before")
    @classmethod
    def _coerce_response_cache_max_temperature(cls, value: object) -> object:
        default = 0.2
        if value is None or value == "":
            return default
        if isinstance(value, bool):
            return default
        try:
            parsed = float(value)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            return default
        if parsed != parsed or parsed < 0:
            return default
        return parsed if parsed <= 2.0 else 2.0

    @field_validator("response_cache_semantic_candidates", mode="before")
    @classmethod
    def _coerce_response_cache_semantic_candidates(cls, value: object) -> object:
        return _coerce_clamped_int(value, default=200, minimum=1, maximum=500)

    @field_validator("otel_capture_content", mode="before")
    @classmethod
    def _coerce_otel_capture_content(cls, value: object) -> object:
        if value is None or value == "":
            return False
        if isinstance(value, bool):
            return value
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return bool(value)
        if isinstance(value, str):
            text = value.strip().lower()
            if text in {"1", "true", "yes", "on"}:
                return True
            if text in {"0", "false", "no", "off"}:
                return False
        return False

    @field_validator("otel_endpoint", "otel_headers", "otel_jsonl_path", mode="before")
    @classmethod
    def _strip_otel_strings(cls, value: object) -> object:
        if isinstance(value, str):
            return value.strip()
        return value

    @field_validator("context_compact_enabled", mode="before")
    @classmethod
    def _coerce_context_compact_enabled(cls, value: object) -> object:
        if value is None or value == "":
            return False
        if isinstance(value, bool):
            return value
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return bool(value)
        if isinstance(value, str):
            text = value.strip().lower()
            if text in {"1", "true", "yes", "on"}:
                return True
            if text in {"0", "false", "no", "off"}:
                return False
        return False

    @field_validator("context_compact_max_chars", mode="before")
    @classmethod
    def _coerce_context_compact_max_chars(cls, value: object) -> object:
        # Invalid / negative / empty → disabled (0). Keep startup alive.
        if value is None or value == "":
            return 0
        if isinstance(value, bool):
            return 0
        if isinstance(value, str):
            text = value.strip()
            if not text:
                return 0
            try:
                value = int(text)
            except ValueError:
                try:
                    value = int(float(text))
                except ValueError:
                    return 0
        try:
            parsed = int(value)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            return 0
        return parsed if parsed > 0 else 0

    @field_validator("context_compact_max_tokens", mode="before")
    @classmethod
    def _coerce_context_compact_max_tokens(cls, value: object) -> object:
        # Invalid / negative / empty → unused (0). Keep startup alive.
        if value is None or value == "":
            return 0
        if isinstance(value, bool):
            return 0
        if isinstance(value, str):
            text = value.strip()
            if not text:
                return 0
            try:
                value = int(text)
            except ValueError:
                try:
                    value = int(float(text))
                except ValueError:
                    return 0
        try:
            parsed = int(value)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            return 0
        return parsed if parsed > 0 else 0

    @field_validator("context_compact_keep_recent_groups", mode="before")
    @classmethod
    def _coerce_context_compact_keep_recent_groups(cls, value: object) -> object:
        return _coerce_positive_int(value, default=4)

    @field_validator("context_compact_max_tool_result_chars", mode="before")
    @classmethod
    def _coerce_context_compact_max_tool_result_chars(cls, value: object) -> object:
        return _coerce_positive_int(value, default=2000)

    @field_validator("context_compact_preview_chars", mode="before")
    @classmethod
    def _coerce_context_compact_preview_chars(cls, value: object) -> object:
        return _coerce_positive_int(value, default=240)

    @field_validator("hitl_lease_ttl_s", mode="before")
    @classmethod
    def _coerce_hitl_lease_ttl_s(cls, value: object) -> object:
        # Keep startup alive on a bad env value. Lease helpers also clamp.
        if value is None or value == "":
            return 60.0
        if isinstance(value, bool):
            return 60.0
        if isinstance(value, str):
            text = value.strip()
            if not text:
                return 60.0
            try:
                value = float(text)
            except ValueError:
                return 60.0
        try:
            parsed = float(value)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            return 60.0
        if parsed != parsed:
            return 60.0
        return parsed if parsed >= 1.0 else 1.0

    @field_validator("hitl_session_grant_ttl_s", mode="before")
    @classmethod
    def _coerce_hitl_session_grant_ttl_s(cls, value: object) -> object:
        # 0 disables session grants. Invalid values fall back to 3600.
        if value is None or value == "":
            return 3600
        if isinstance(value, bool):
            return 3600
        if isinstance(value, str):
            text = value.strip()
            if not text:
                return 3600
            try:
                value = int(text)
            except ValueError:
                try:
                    value = int(float(text))
                except ValueError:
                    return 3600
        try:
            parsed = int(value)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            return 3600
        return parsed if parsed >= 0 else 3600

    @field_validator("hitl_session_grant_max_ttl_s", mode="before")
    @classmethod
    def _coerce_hitl_session_grant_max_ttl_s(cls, value: object) -> object:
        if value is None or value == "":
            return 86400
        if isinstance(value, bool):
            return 86400
        if isinstance(value, str):
            text = value.strip()
            if not text:
                return 86400
            try:
                value = int(text)
            except ValueError:
                try:
                    value = int(float(text))
                except ValueError:
                    return 86400
        try:
            parsed = int(value)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            return 86400
        return parsed if parsed >= 60 else 60

    @field_validator("replan_judge", mode="before")
    @classmethod
    def _coerce_replan_judge(cls, value: object) -> object:
        if value is None or value == "":
            return "heuristic"
        text = str(value).strip().lower()
        if text in {"heuristic", "llm"}:
            return text
        logger.warning(
            "invalid PROAGENT_REPLAN_JUDGE=%r; falling back to heuristic",
            value,
        )
        return "heuristic"

    @field_validator("run_max_tokens", mode="before")
    @classmethod
    def _coerce_run_max_tokens(cls, value: object) -> object:
        # Invalid / negative / empty → unlimited (0). Keep startup alive.
        if value is None or value == "":
            return 0
        if isinstance(value, bool):
            return 0
        if isinstance(value, str):
            text = value.strip()
            if not text:
                return 0
            try:
                value = int(text)
            except ValueError:
                try:
                    value = int(float(text))
                except ValueError:
                    return 0
        try:
            parsed = int(value)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            return 0
        return parsed if parsed > 0 else 0

    @field_validator("dag_max_concurrency", mode="before")
    @classmethod
    def _coerce_dag_max_concurrency(cls, value: object) -> object:
        # Invalid / empty → sequential default (1). Values < 1 clamp to 1.
        return _coerce_positive_int(value, default=1)

    @field_validator("bg_max_concurrency", mode="before")
    @classmethod
    def _coerce_bg_max_concurrency(cls, value: object) -> object:
        return _coerce_clamped_int(value, default=4, minimum=1, maximum=64)

    @field_validator("bg_max_queue", mode="before")
    @classmethod
    def _coerce_bg_max_queue(cls, value: object) -> object:
        return _coerce_clamped_int(value, default=64, minimum=1, maximum=1000)

    @field_validator("bg_recovery_lease_ttl_s", mode="before")
    @classmethod
    def _coerce_bg_recovery_lease_ttl_s(cls, value: object) -> object:
        if value is None or value == "":
            return 60.0
        if isinstance(value, bool):
            return 60.0
        if isinstance(value, str):
            text = value.strip()
            if not text:
                return 60.0
            try:
                value = float(text)
            except ValueError:
                return 60.0
        try:
            parsed = float(value)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            return 60.0
        if parsed != parsed:
            return 60.0
        return parsed if parsed >= 1.0 else 1.0

    @field_validator("idempotency_ttl_s", mode="before")
    @classmethod
    def _coerce_idempotency_ttl_s(cls, value: object) -> object:
        # Invalid / empty → 86400. Clamp to [60, 604800]. Keep startup alive.
        default = 86400
        min_ttl = 60
        max_ttl = 604800
        if value is None or value == "":
            return default
        if isinstance(value, bool):
            return default
        if isinstance(value, str):
            text = value.strip()
            if not text:
                return default
            try:
                value = int(text)
            except ValueError:
                try:
                    value = int(float(text))
                except ValueError:
                    return default
        try:
            parsed = int(value)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            return default
        if parsed < min_ttl:
            return min_ttl
        if parsed > max_ttl:
            return max_ttl
        return parsed

    @field_validator("llm_fallbacks_json", mode="before")
    @classmethod
    def _coerce_llm_fallbacks_json(cls, value: object) -> object:
        # Keep startup alive. Invalid JSON / non-array → primary-only ("").
        if value is None:
            return ""
        if isinstance(value, (list, tuple)):
            try:
                return json.dumps(list(value), ensure_ascii=False)
            except (TypeError, ValueError):
                logger.warning(
                    "invalid PROAGENT_LLM_FALLBACKS_JSON; falling back to primary-only"
                )
                return ""
        text = str(value).strip() if not isinstance(value, str) else value.strip()
        if not text:
            return ""
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            logger.warning(
                "PROAGENT_LLM_FALLBACKS_JSON is not valid JSON; falling back to primary-only"
            )
            return ""
        if not isinstance(parsed, list):
            logger.warning(
                "PROAGENT_LLM_FALLBACKS_JSON must be a JSON array; falling back to primary-only"
            )
            return ""
        return text

    @field_validator("prompt_cache_mode", mode="before")
    @classmethod
    def _coerce_prompt_cache_mode(cls, value: object) -> object:
        if value is None or value == "":
            return "off"
        text = str(value).strip().lower()
        if text in {"off", "openai_key", "anthropic_ephemeral"}:
            return text
        logger.warning(
            "invalid PROAGENT_PROMPT_CACHE_MODE=%r; falling back to off",
            value,
        )
        return "off"

    @field_validator("prompt_cache_key_prefix", mode="before")
    @classmethod
    def _strip_prompt_cache_key_prefix(cls, value: object) -> object:
        if value is None:
            return ""
        if isinstance(value, str):
            return value.strip()
        return str(value).strip()

    @field_validator("llm_cache_read_multiplier", mode="before")
    @classmethod
    def _coerce_llm_cache_read_multiplier(cls, value: object) -> object:
        return _coerce_nonneg_float(value, default=0.5)

    @field_validator("llm_cache_write_multiplier", mode="before")
    @classmethod
    def _coerce_llm_cache_write_multiplier(cls, value: object) -> object:
        return _coerce_nonneg_float(value, default=1.0)

    @field_validator("llm_role_models_json", mode="before")
    @classmethod
    def _coerce_llm_role_models_json(cls, value: object) -> object:
        if value is None:
            return ""
        if isinstance(value, dict):
            try:
                text = json.dumps(value, ensure_ascii=False)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    "PROAGENT_LLM_ROLE_MODELS_JSON is not valid JSON"
                ) from exc
        else:
            text = str(value).strip() if not isinstance(value, str) else value.strip()
        if not text:
            return ""
        from proagent_os.llm.router import parse_llm_role_models

        parse_llm_role_models(text)
        return text

    @field_validator("llm_cb_failure_threshold", mode="before")
    @classmethod
    def _coerce_llm_cb_failure_threshold(cls, value: object) -> object:
        default = 3
        if value is None or value == "":
            return default
        if isinstance(value, bool):
            return default
        if isinstance(value, str):
            text = value.strip()
            if not text:
                return default
            try:
                value = int(text)
            except ValueError:
                try:
                    value = int(float(text))
                except ValueError:
                    return default
        try:
            parsed = int(value)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            return default
        if parsed < 1:
            return 1
        if parsed > 100:
            return 100
        return parsed

    @field_validator("llm_cb_cooldown_s", mode="before")
    @classmethod
    def _coerce_llm_cb_cooldown_s(cls, value: object) -> object:
        default = 30.0
        if value is None or value == "":
            return default
        if isinstance(value, bool):
            return default
        if isinstance(value, str):
            text = value.strip()
            if not text:
                return default
            try:
                value = float(text)
            except ValueError:
                return default
        try:
            parsed = float(value)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            return default
        if parsed != parsed:
            return default
        if parsed < 1.0:
            return 1.0
        if parsed > 3600.0:
            return 3600.0
        return parsed

    @field_validator("scheduler_enabled", mode="before")
    @classmethod
    def _coerce_scheduler_enabled(cls, value: object) -> object:
        if value is None or value == "":
            return False
        if isinstance(value, bool):
            return value
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return bool(value)
        if isinstance(value, str):
            text = value.strip().lower()
            if text in {"1", "true", "yes", "on"}:
                return True
            if text in {"0", "false", "no", "off"}:
                return False
        return value

    @field_validator(
        "a2a_enabled",
        "mcp_server_enabled",
        "openai_compat_enabled",
        "custom_http_tools_enabled",
        "custom_http_tools_allow_private_nets",
        "custom_http_tools_allow_http",
        "event_triggers_enabled",
        "prometheus_metrics_enabled",
        "admin_ops_enabled",
        "bg_recovery_enabled",
        mode="before",
    )
    @classmethod
    def _coerce_a2a_enabled(cls, value: object) -> object:
        if value is None or value == "":
            return False
        if isinstance(value, bool):
            return value
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return bool(value)
        if isinstance(value, str):
            text = value.strip().lower()
            if text in {"1", "true", "yes", "on"}:
                return True
            if text in {"0", "false", "no", "off"}:
                return False
        return value

    @field_validator("custom_http_tools_default_timeout_seconds", mode="before")
    @classmethod
    def _coerce_custom_http_tools_default_timeout_seconds(cls, value: object) -> object:
        default = 15.0
        if value is None or value == "":
            return default
        if isinstance(value, bool):
            return default
        try:
            parsed = float(value)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            return default
        if parsed != parsed or parsed <= 0:
            return default
        return parsed if parsed <= 120.0 else 120.0

    @field_validator("custom_http_tools_max_response_bytes", mode="before")
    @classmethod
    def _coerce_custom_http_tools_max_response_bytes(cls, value: object) -> object:
        return _coerce_clamped_int(value, default=65536, minimum=256, maximum=1_048_576)

    @field_validator("custom_http_tools_max_per_tenant", mode="before")
    @classmethod
    def _coerce_custom_http_tools_max_per_tenant(cls, value: object) -> object:
        return _coerce_clamped_int(value, default=50, minimum=1, maximum=200)

    @field_validator("event_triggers_max_per_tenant", mode="before")
    @classmethod
    def _coerce_event_triggers_max_per_tenant(cls, value: object) -> object:
        return _coerce_clamped_int(value, default=50, minimum=1, maximum=200)

    @field_validator("event_triggers_max_body_bytes", mode="before")
    @classmethod
    def _coerce_event_triggers_max_body_bytes(cls, value: object) -> object:
        return _coerce_clamped_int(value, default=262144, minimum=256, maximum=1_048_576)

    @field_validator("event_triggers_timestamp_tolerance_seconds", mode="before")
    @classmethod
    def _coerce_event_triggers_timestamp_tolerance_seconds(cls, value: object) -> object:
        return _coerce_clamped_int(value, default=300, minimum=1, maximum=86400)

    @field_validator("a2a_public_url", mode="before")
    @classmethod
    def _strip_a2a_public_url(cls, value: object) -> object:
        if value is None:
            return ""
        if isinstance(value, str):
            return value.strip()
        return str(value).strip()

    @field_validator("prometheus_metrics_token", "backup_dir", mode="before")
    @classmethod
    def _strip_ops_strings(cls, value: object) -> object:
        if value is None:
            return ""
        if isinstance(value, str):
            return value.strip()
        return str(value).strip()

    @field_validator("subagent_enabled", mode="before")
    @classmethod
    def _coerce_subagent_enabled(cls, value: object) -> object:
        if value is None or value == "":
            return False
        if isinstance(value, bool):
            return value
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return bool(value)
        if isinstance(value, str):
            text = value.strip().lower()
            if text in {"1", "true", "yes", "on"}:
                return True
            if text in {"0", "false", "no", "off"}:
                return False
        return value

    @field_validator("subagent_max_depth", mode="before")
    @classmethod
    def _coerce_subagent_max_depth(cls, value: object) -> object:
        return _coerce_clamped_int(value, default=2, minimum=1, maximum=5)

    @field_validator("subagent_max_children_per_task", mode="before")
    @classmethod
    def _coerce_subagent_max_children_per_task(cls, value: object) -> object:
        return _coerce_clamped_int(value, default=8, minimum=1, maximum=50)

    @field_validator("scheduler_poll_seconds", mode="before")
    @classmethod
    def _coerce_scheduler_poll_seconds(cls, value: object) -> object:
        default = 15.0
        if value is None or value == "":
            return default
        if isinstance(value, bool):
            return default
        try:
            parsed = float(value)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            return default
        if parsed != parsed or parsed <= 0:
            return default
        return parsed

    @field_validator("sse_heartbeat_s", mode="before")
    @classmethod
    def _coerce_sse_heartbeat_s(cls, value: object) -> object:
        if value is None or value == "":
            return 15.0
        try:
            parsed = float(value)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            return 15.0
        return parsed if parsed >= 0 else 15.0

    @field_validator("sse_queue_maxsize", mode="before")
    @classmethod
    def _coerce_sse_queue_maxsize(cls, value: object) -> object:
        return _coerce_positive_int(value, default=256)

    @field_validator("structured_output_max_retries", mode="before")
    @classmethod
    def _coerce_structured_output_max_retries(cls, value: object) -> object:
        # Invalid / empty → default 2. Negative clamps to 0 (no repair).
        if value is None or value == "":
            return 2
        if isinstance(value, bool):
            return 2
        if isinstance(value, str):
            text = value.strip()
            if not text:
                return 2
            try:
                value = int(text)
            except ValueError:
                try:
                    value = int(float(text))
                except ValueError:
                    return 2
        try:
            parsed = int(value)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            return 2
        return parsed if parsed >= 0 else 0

    @field_validator("run_max_cost_usd", mode="before")
    @classmethod
    def _coerce_run_max_cost_usd(cls, value: object) -> object:
        # Invalid / negative / empty → unlimited (0.0). Keep startup alive.
        if value is None or value == "":
            return 0.0
        if isinstance(value, bool):
            return 0.0
        if isinstance(value, str):
            text = value.strip()
            if not text:
                return 0.0
            try:
                value = float(text)
            except ValueError:
                return 0.0
        try:
            parsed = float(value)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            return 0.0
        if parsed != parsed:
            return 0.0
        return parsed if parsed > 0 else 0.0

    @field_validator("memory_auto_inject", mode="before")
    @classmethod
    def _coerce_memory_auto_inject(cls, value: object) -> object:
        if value is None or value == "":
            return False
        if isinstance(value, bool):
            return value
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return bool(value)
        if isinstance(value, str):
            text = value.strip().lower()
            if text in {"1", "true", "yes", "on"}:
                return True
            if text in {"0", "false", "no", "off"}:
                return False
        return False

    @field_validator("memory_inject_limit", mode="before")
    @classmethod
    def _coerce_memory_inject_limit(cls, value: object) -> object:
        return _coerce_clamped_int(value, default=5, minimum=1, maximum=20)

    @field_validator("memory_inject_max_chars", mode="before")
    @classmethod
    def _coerce_memory_inject_max_chars(cls, value: object) -> object:
        return _coerce_clamped_int(value, default=1500, minimum=200, maximum=8000)

    @field_validator("tool_timeout_s", mode="before")
    @classmethod
    def _coerce_tool_timeout_s(cls, value: object) -> object:
        # Keep startup alive on a bad env value. invoke still clamps / disables.
        if value is None or value == "":
            return 30.0
        if isinstance(value, bool):
            return 30.0
        if isinstance(value, str):
            text = value.strip()
            if not text:
                return 30.0
            try:
                return float(text)
            except ValueError:
                return 30.0
        return value

    @property
    def skills_dir_list(self) -> List[Path]:
        return [Path(p.strip()) for p in self.skills_dirs.split(",") if p.strip()]

    @property
    def db_path_resolved(self) -> Path:
        p = Path(self.db_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        return p


def _coerce_nonneg_float(value: object, *, default: float) -> float:
    """Parse a non-negative float env value; invalid / empty → default."""
    if value is None or value == "":
        return default
    if isinstance(value, bool):
        return default
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return default
        try:
            value = float(text)
        except ValueError:
            return default
    try:
        parsed = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return default
    if parsed != parsed or parsed < 0:
        return default
    return parsed


def _coerce_positive_int(value: object, *, default: int) -> int:
    """Parse a positive int env value; invalid / empty → default; < 1 → 1."""
    if value is None or value == "":
        return default
    if isinstance(value, bool):
        return default
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return default
        try:
            value = int(text)
        except ValueError:
            try:
                value = int(float(text))
            except ValueError:
                return default
    try:
        parsed = int(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return default
    return parsed if parsed >= 1 else 1


def _coerce_clamped_int(
    value: object, *, default: int, minimum: int, maximum: int
) -> int:
    """Parse an int env value; invalid / empty → default; then clamp."""
    if value is None or value == "":
        return default
    if isinstance(value, bool):
        return default
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return default
        try:
            value = int(text)
        except ValueError:
            try:
                value = int(float(text))
            except ValueError:
                return default
    try:
        parsed = int(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return default
    if parsed < minimum:
        return minimum
    if parsed > maximum:
        return maximum
    return parsed


@lru_cache
def get_settings() -> Settings:
    return Settings()
