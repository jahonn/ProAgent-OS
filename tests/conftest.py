from __future__ import annotations

import os
from pathlib import Path

import pytest

# Ensure test DB isolation before imports that cache settings
TEST_DB = Path("/tmp/proagent_test.db")


@pytest.fixture(autouse=True)
def _isolate_db(tmp_path, monkeypatch):
    db_path = tmp_path / "test.db"
    monkeypatch.setenv("PROAGENT_DB_PATH", str(db_path))
    monkeypatch.setenv("PROAGENT_ADMIN_KEY", "test-admin-key")
    monkeypatch.setenv("PROAGENT_AUTH_MODE", "api_key")
    monkeypatch.setenv("PROAGENT_OIDC_ISSUER", "")
    monkeypatch.setenv("PROAGENT_OIDC_AUDIENCE", "")
    monkeypatch.setenv("PROAGENT_OIDC_CLIENT_ID", "")
    monkeypatch.setenv("PROAGENT_LLM_PROVIDER", "mock")
    # Strict OpenAI tool schemas and the extra arg check stay off so mock CI
    # and existing tool-export assertions keep the historical wire format.
    monkeypatch.setenv("PROAGENT_LLM_STRICT_TOOLS", "false")
    # Prompt caching stays off so mock CI keeps the historical chat payload.
    monkeypatch.setenv("PROAGENT_PROMPT_CACHE_MODE", "off")
    # Response / tool-result cache stays off unless a dedicated test opts in.
    monkeypatch.setenv("PROAGENT_RESPONSE_CACHE_ENABLED", "false")
    monkeypatch.setenv("PROAGENT_RESPONSE_CACHE_MAX_TEMPERATURE", "0.2")
    monkeypatch.setenv("PROAGENT_RESPONSE_CACHE_SEMANTIC_CANDIDATES", "200")
    monkeypatch.setenv("PROAGENT_PROMPT_CACHE_KEY_PREFIX", "")
    monkeypatch.setenv("PROAGENT_LLM_CACHE_READ_MULTIPLIER", "0.5")
    monkeypatch.setenv("PROAGENT_LLM_CACHE_WRITE_MULTIPLIER", "1.0")
    monkeypatch.setenv("PROAGENT_TOOL_VALIDATE_ARGS", "false")
    # Default trajectory matcher: judge tests opt into llm explicitly.
    monkeypatch.setenv("PROAGENT_EVAL_JUDGE", "ordered_subset")
    # Default executor is noop: CI stays offline and approval still records execution.
    monkeypatch.setenv("PROAGENT_EXECUTOR_MODE", "noop")
    monkeypatch.setenv("PROAGENT_EXECUTOR_ON_APPROVE", "true")
    monkeypatch.setenv("PROAGENT_EXECUTOR_WEBHOOK_URL", "")
    monkeypatch.setenv("PROAGENT_EXECUTOR_WEBHOOK_TOKEN", "")
    monkeypatch.setenv("PROAGENT_EXECUTOR_WEBHOOK_TIMEOUT_S", "5")
    monkeypatch.setenv("PROAGENT_KB_RETRIEVAL", "bm25")
    monkeypatch.setenv("PROAGENT_KB_EMBED_BACKEND", "stub")
    monkeypatch.setenv("PROAGENT_KB_EMBED_DIMS", "64")
    monkeypatch.setenv("PROAGENT_KB_EMBED_MODEL", "text-embedding-3-small")
    monkeypatch.setenv("PROAGENT_KB_EMBED_BASE_URL", "")
    monkeypatch.setenv("PROAGENT_KB_EMBED_API_KEY", "")
    monkeypatch.setenv("PROAGENT_KB_HYBRID_ALPHA", "0.5")
    monkeypatch.setenv("PROAGENT_KB_VECTOR_STORE", "blob")
    monkeypatch.setenv("PROAGENT_LLM_API_KEY", "")
    monkeypatch.setenv("PROAGENT_LLM_BASE_URL", "https://api.openai.com/v1")
    # Fallback chain stays off so mock CI keeps the unwrapped primary client.
    monkeypatch.setenv("PROAGENT_LLM_FALLBACKS_JSON", "")
    # Role routing stays off so mock CI keeps the single default client.
    monkeypatch.setenv("PROAGENT_LLM_ROLE_MODELS_JSON", "")
    monkeypatch.setenv("PROAGENT_LLM_CB_FAILURE_THRESHOLD", "3")
    monkeypatch.setenv("PROAGENT_LLM_CB_COOLDOWN_S", "30")
    # High ceiling so existing API tests do not trip the stub. Dedicated tests lower it.
    monkeypatch.setenv("PROAGENT_RATE_LIMIT_ENABLED", "true")
    monkeypatch.setenv("PROAGENT_RATE_LIMIT_REQUESTS", "10000")
    monkeypatch.setenv("PROAGENT_RATE_LIMIT_WINDOW_SECONDS", "60")
    # MCP adapter stays off so pytest does not import it, spawn a server, or open HTTP.
    monkeypatch.setenv("PROAGENT_MCP_ENABLED", "false")
    monkeypatch.setenv("PROAGENT_MCP_SERVERS", "")
    monkeypatch.setenv("PROAGENT_MCP_CALL_TIMEOUT_S", "15")
    monkeypatch.setenv("PROAGENT_MCP_HTTP_ALLOW_PRIVATE_HOSTS", "false")
    # Lifecycle webhooks stay process-enabled; tenants opt in by registering.
    # Private URLs stay blocked. Dedicated tests install a fake sender.
    monkeypatch.setenv("PROAGENT_WEBHOOKS_ENABLED", "true")
    monkeypatch.setenv("PROAGENT_WEBHOOK_ALLOW_PRIVATE_URLS", "false")
    monkeypatch.setenv("PROAGENT_WEBHOOK_TIMEOUT_S", "5")
    monkeypatch.setenv("PROAGENT_WEBHOOK_MAX_RETRIES", "2")
    monkeypatch.setenv("PROAGENT_WEBHOOK_MAX_CONCURRENCY", "4")
    # Extra HITL gates stay off so mock demos and existing tool calls are unchanged.
    monkeypatch.setenv("PROAGENT_TOOL_APPROVAL_REQUIRED", "")
    # Default 30s bound. Fast mock tools finish well under this. Dedicated
    # timeout tests lower it. 0 disables. Overrides stay empty unless a case sets them.
    monkeypatch.setenv("PROAGENT_TOOL_TIMEOUT_S", "30")
    monkeypatch.setenv("PROAGENT_TOOL_TIMEOUTS", "")
    # Tool rate limits stay off so mock demos and existing tool calls are unchanged.
    monkeypatch.setenv("PROAGENT_TOOL_RATE_LIMITS", "")
    # Tool guardrails stay off so mock demos and existing tool calls are unchanged.
    monkeypatch.setenv("PROAGENT_TOOL_DENY_PATTERNS", "")
    monkeypatch.setenv("PROAGENT_TOOL_ARG_DENY_REGEX", "")
    monkeypatch.setenv("PROAGENT_TOOL_OUTPUT_REDACT_PATTERNS", "")
    monkeypatch.setenv("PROAGENT_TOOL_REDACT_SECRETS", "false")
    # Tracing stays off so pytest does not import opentelemetry.
    monkeypatch.setenv("PROAGENT_OTEL_ENABLED", "false")
    monkeypatch.setenv("PROAGENT_OTEL_EXPORTER", "none")
    monkeypatch.setenv("PROAGENT_OTEL_EXPORTER_OTLP_ENDPOINT", "")
    monkeypatch.setenv("PROAGENT_OTEL_ENDPOINT", "")
    monkeypatch.setenv("PROAGENT_OTEL_HEADERS", "")
    monkeypatch.setenv("PROAGENT_OTEL_JSONL_PATH", "")
    monkeypatch.setenv("PROAGENT_OTEL_CAPTURE_CONTENT", "false")
    monkeypatch.setenv("PROAGENT_OTEL_SERVICE_NAME", "proagent-os")
    monkeypatch.setenv("PROAGENT_COMPACTION_ENABLED", "true")
    monkeypatch.setenv("PROAGENT_COMPACTION_MAX_MESSAGES", "40")
    monkeypatch.setenv("PROAGENT_COMPACTION_MAX_CHARS", "24000")
    monkeypatch.setenv("PROAGENT_COMPACTION_KEEP_RECENT", "12")
    monkeypatch.setenv("PROAGENT_COMPACTION_SUMMARY_MAX_CHARS", "2000")
    # Default extractive: compaction tests stay offline unless a case opts into llm.
    monkeypatch.setenv("PROAGENT_COMPACTION_SUMMARIZER", "extractive")
    # Long-term memory auto-inject stays off so existing runs do zero memory queries.
    monkeypatch.setenv("PROAGENT_MEMORY_AUTO_INJECT", "false")
    monkeypatch.setenv("PROAGENT_MEMORY_INJECT_LIMIT", "5")
    monkeypatch.setenv("PROAGENT_MEMORY_INJECT_MAX_CHARS", "1500")
    # Specialist-loop context compaction stays off unless a case opts in.
    monkeypatch.setenv("PROAGENT_CONTEXT_COMPACT_ENABLED", "false")
    monkeypatch.setenv("PROAGENT_CONTEXT_COMPACT_MAX_CHARS", "0")
    monkeypatch.setenv("PROAGENT_CONTEXT_COMPACT_MAX_TOKENS", "0")
    monkeypatch.setenv("PROAGENT_CONTEXT_COMPACT_KEEP_RECENT_GROUPS", "4")
    monkeypatch.setenv("PROAGENT_CONTEXT_COMPACT_MAX_TOOL_RESULT_CHARS", "2000")
    monkeypatch.setenv("PROAGENT_CONTEXT_COMPACT_PREVIEW_CHARS", "240")
    monkeypatch.setenv("PROAGENT_CONTEXT_COMPACT_TOKENIZER", "auto")
    # Outer replan stub: default off so existing tests keep zero extra plan calls.
    monkeypatch.setenv("PROAGENT_REPLAN_ENABLED", "false")
    monkeypatch.setenv("PROAGENT_REPLAN_MAX", "1")
    monkeypatch.setenv("PROAGENT_REPLAN_FORCE", "false")
    # Default heuristic judge and unlimited run budgets: mock CI stays unchanged.
    monkeypatch.setenv("PROAGENT_REPLAN_JUDGE", "heuristic")
    monkeypatch.setenv("PROAGENT_RUN_MAX_TOKENS", "0")
    monkeypatch.setenv("PROAGENT_RUN_MAX_COST_USD", "0")
    # Parallel DAG waves stay off unless a dedicated test opts in.
    monkeypatch.setenv("PROAGENT_DAG_MAX_CONCURRENCY", "1")
    # SSE keepalives stay at the production default unless a test lowers them.
    monkeypatch.setenv("PROAGENT_SSE_HEARTBEAT_S", "15")
    monkeypatch.setenv("PROAGENT_SSE_QUEUE_MAXSIZE", "256")
    monkeypatch.setenv("PROAGENT_STRUCTURED_OUTPUT_MAX_RETRIES", "2")
    monkeypatch.setenv("PROAGENT_IDEMPOTENCY_TTL_S", "86400")
    monkeypatch.setenv("PROAGENT_BG_MAX_CONCURRENCY", "4")
    monkeypatch.setenv("PROAGENT_BG_MAX_QUEUE", "64")
    # Durable background recovery stays off so leftover queued/running rows
    # are not scanned at startup and mock CI keeps the in-process queue.
    monkeypatch.setenv("PROAGENT_BG_RECOVERY_ENABLED", "false")
    monkeypatch.setenv("PROAGENT_BG_RECOVERY_LEASE_TTL_S", "60")
    # Recurring task-schedule poller stays off so pytest does not fire due rows.
    monkeypatch.setenv("PROAGENT_SCHEDULER_ENABLED", "false")
    monkeypatch.setenv("PROAGENT_SCHEDULER_POLL_SECONDS", "15")
    # A2A protocol server stays off so existing REST tests keep 404 on discovery.
    monkeypatch.setenv("PROAGENT_A2A_ENABLED", "false")
    monkeypatch.setenv("PROAGENT_A2A_PUBLIC_URL", "")
    # MCP Streamable HTTP server stays off so POST /api/v1/mcp remains 404.
    monkeypatch.setenv("PROAGENT_MCP_SERVER_ENABLED", "false")
    # OpenAI-compatible gateway stays off so GET /v1/models and
    # POST /v1/chat/completions remain 404.
    monkeypatch.setenv("PROAGENT_OPENAI_COMPAT_ENABLED", "false")
    # Custom HTTP / OpenAPI tools stay off so management routes remain 404
    # and specialist tool lists stay unchanged.
    monkeypatch.setenv("PROAGENT_CUSTOM_HTTP_TOOLS_ENABLED", "false")
    monkeypatch.setenv("PROAGENT_CUSTOM_HTTP_TOOLS_ALLOW_PRIVATE_NETS", "false")
    monkeypatch.setenv("PROAGENT_CUSTOM_HTTP_TOOLS_ALLOW_HTTP", "false")
    monkeypatch.setenv("PROAGENT_CUSTOM_HTTP_TOOLS_DEFAULT_TIMEOUT_SECONDS", "15")
    monkeypatch.setenv("PROAGENT_CUSTOM_HTTP_TOOLS_MAX_RESPONSE_BYTES", "65536")
    monkeypatch.setenv("PROAGENT_CUSTOM_HTTP_TOOLS_MAX_PER_TENANT", "50")
    # Inbound webhook event triggers stay off so management and ingest routes remain 404.
    monkeypatch.setenv("PROAGENT_EVENT_TRIGGERS_ENABLED", "false")
    monkeypatch.setenv("PROAGENT_EVENT_TRIGGERS_MAX_PER_TENANT", "50")
    monkeypatch.setenv("PROAGENT_EVENT_TRIGGERS_MAX_BODY_BYTES", "262144")
    monkeypatch.setenv("PROAGENT_EVENT_TRIGGERS_TIMESTAMP_TOLERANCE_SECONDS", "300")
    # Prometheus /metrics and admin SQLite ops stay off so default routes 404.
    monkeypatch.setenv("PROAGENT_PROMETHEUS_METRICS_ENABLED", "false")
    monkeypatch.setenv("PROAGENT_PROMETHEUS_METRICS_TOKEN", "")
    monkeypatch.setenv("PROAGENT_ADMIN_OPS_ENABLED", "false")
    monkeypatch.setenv("PROAGENT_BACKUP_DIR", "")
    # Sub-agent delegation stays off so existing specialist tool lists stay unchanged.
    monkeypatch.setenv("PROAGENT_SUBAGENT_ENABLED", "false")
    monkeypatch.setenv("PROAGENT_SUBAGENT_MAX_DEPTH", "2")
    monkeypatch.setenv("PROAGENT_SUBAGENT_MAX_CHILDREN_PER_TASK", "8")
    # HITL mid-loop continue after approve (default on). Dedicated tests may flip it.
    monkeypatch.setenv("PROAGENT_HITL_RESUME_CONTINUE", "true")
    # Approve runs the paused gated tool once (default on). Dedicated tests may flip it.
    monkeypatch.setenv("PROAGENT_HITL_EXECUTE_ON_APPROVE", "true")
    # Cross-process HITL lease TTL. Default 60s. Dedicated lease tests may lower it.
    monkeypatch.setenv("PROAGENT_HITL_LEASE_TTL_S", "60")
    # Session-wide HITL grants. Default 3600s. Dedicated tests may expire or revoke.
    monkeypatch.setenv("PROAGENT_HITL_SESSION_GRANT_TTL_S", "3600")
    monkeypatch.setenv("PROAGENT_HITL_SESSION_GRANT_MAX_TTL_S", "86400")
    monkeypatch.setenv("PROAGENT_AGENTS_CONFIG", str(Path("config/agents.yaml").resolve()))
    monkeypatch.setenv(
        "PROAGENT_SKILLS_DIRS",
        ",".join(
            [
                str(Path("skills").resolve()),
                str(Path("verticals/example/skills").resolve()),
                str(Path("verticals/support_desk/skills").resolve()),
                str(Path("verticals/ops_incident/skills").resolve()),
            ]
        ),
    )

    from proagent_os.config import get_settings
    from proagent_os.db import reset_db
    from proagent_os.llm.factory import reset_llm_cache
    from proagent_os.observability import reset_observability
    from proagent_os.oidc import reset_token_verifier
    from proagent_os.services import get_services, reset_services

    get_settings.cache_clear()
    reset_token_verifier()
    reset_observability()
    try:
        from proagent_os.observability.prometheus import reset_metrics
        from proagent_os.observability.probes import set_draining

        reset_metrics()
        set_draining(False)
    except Exception:
        pass
    reset_llm_cache()
    reset_db(db_path)
    reset_services()
    from proagent_os.ratelimit import reset_rate_limiter

    reset_rate_limiter()
    yield
    if get_services.cache_info().currsize:
        try:
            get_services().background.abort()
        except Exception:
            pass
        try:
            get_services().tools.close()
        except Exception:
            pass
        try:
            from proagent_os.professional.tools.tenant_mcp import close_tenant_mcp_manager

            close_tenant_mcp_manager()
        except Exception:
            pass
    try:
        from proagent_os.harness.webhooks import reset_webhooks

        reset_webhooks()
    except Exception:
        pass
    try:
        from proagent_os.harness.cancellation import reset_cancellation_registry

        reset_cancellation_registry()
    except Exception:
        pass
    try:
        from proagent_os.harness.cache import invalidate_policy_cache

        invalidate_policy_cache()
    except Exception:
        pass
    reset_token_verifier()
    get_settings.cache_clear()
    reset_llm_cache()
