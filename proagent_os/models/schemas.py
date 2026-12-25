from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field


class TenantCreate(BaseModel):
    name: str
    goals: str = ""
    constraints: str = ""
    tone: str = "professional"


class TenantUpdate(BaseModel):
    goals: Optional[str] = None
    constraints: Optional[str] = None
    tone: Optional[str] = None


class TenantOut(BaseModel):
    id: str
    name: str
    api_key: str
    goals: str = ""
    constraints: str = ""
    tone: str = "professional"
    created_at: str
    key_status: str = "active"


class ApiKeyRotateOut(BaseModel):
    tenant_id: str
    api_key: str
    prefix: str
    previous_prefix: Optional[str] = None
    key_status: Literal["active"] = "active"
    rotated_at: str
    detail: str


class TenantScopedKeyCreate(BaseModel):
    """POST body for ``/api/v1/tenants/me/keys``."""

    model_config = ConfigDict(extra="forbid")

    name: str
    scopes: List[str]
    ttl_s: Optional[int] = Field(default=None, gt=0)
    expires_at: Optional[str] = None


class TenantScopedKeyRotate(BaseModel):
    """POST body for ``/api/v1/tenants/me/keys/{key_id}/rotate``."""

    model_config = ConfigDict(extra="forbid")

    grace_period_s: int = 0
    name: Optional[str] = None
    scopes: Optional[List[str]] = None


class DlpCustomRule(BaseModel):
    """One tenant custom DLP regex rule."""

    model_config = ConfigDict(extra="forbid")

    name: str
    pattern: str
    replacement: Optional[str] = None


class DlpPolicyUpdate(BaseModel):
    """PUT body for ``/api/v1/dlp/policy``."""

    model_config = ConfigDict(extra="forbid")

    enabled: Optional[bool] = None
    mode: Optional[str] = None
    detectors: Optional[List[str]] = None
    custom_rules: Optional[List[DlpCustomRule]] = None
    scopes: Optional[List[str]] = None


class CachePolicyUpdate(BaseModel):
    """PUT body for ``/api/v1/cache/policy``."""

    model_config = ConfigDict(extra="forbid")

    enabled: Optional[bool] = None
    llm_cache_enabled: Optional[bool] = None
    tool_cache_enabled: Optional[bool] = None
    semantic_enabled: Optional[bool] = None
    similarity_threshold: Optional[float] = None
    default_ttl_seconds: Optional[int] = None
    max_entries: Optional[int] = None
    cacheable_tools: Optional[List[str]] = None
    excluded_tools: Optional[List[str]] = None


class DlpTestRequest(BaseModel):
    """POST body for ``/api/v1/dlp/test``."""

    model_config = ConfigDict(extra="forbid")

    text: str
    mode: Optional[str] = None
    detectors: Optional[List[str]] = None
    custom_rules: Optional[List[DlpCustomRule]] = None


class PromptVersionCreate(BaseModel):
    """POST body for ``/api/v1/prompts/{name}/versions``."""

    model_config = ConfigDict(extra="forbid")

    template: str
    variables: Optional[List[str]] = None
    metadata: Optional[Dict[str, Any]] = None
    created_by: Optional[str] = None
    activate: bool = False


class PromptPromote(BaseModel):
    """POST body for ``/api/v1/prompts/{name}/promote``."""

    model_config = ConfigDict(extra="forbid")

    version: int


class PromptRollback(BaseModel):
    """POST body for ``/api/v1/prompts/{name}/rollback``."""

    model_config = ConfigDict(extra="forbid")

    version: Optional[int] = None


class PromptCanaryUpdate(BaseModel):
    """PUT body for ``/api/v1/prompts/{name}/canary``."""

    model_config = ConfigDict(extra="forbid")

    version: Optional[int] = None
    percent: int = 0


class PromptResolveRequest(BaseModel):
    """POST body for ``/api/v1/prompts/{name}/resolve``."""

    model_config = ConfigDict(extra="forbid")

    seed: str = ""
    variables: Optional[Dict[str, Any]] = None
    fallback: str = ""


class EvalSuiteCreate(BaseModel):
    """POST body for ``/api/v1/evals/suites``."""

    model_config = ConfigDict(extra="forbid")

    name: str
    description: str = ""
    prompt_key: str = ""
    graders: Optional[List[Dict[str, Any]]] = None
    thresholds: Optional[Dict[str, Any]] = None


class EvalCaseCreate(BaseModel):
    """POST body for ``/api/v1/evals/suites/{suite_id}/cases``."""

    model_config = ConfigDict(extra="forbid")

    goal: str
    expected_output: Optional[str] = None
    expected_tools: Optional[List[str]] = None
    assertions: Optional[List[Dict[str, Any]]] = None
    metadata: Optional[Dict[str, Any]] = None
    source_task_id: Optional[str] = None


class EvalImportFromFeedback(BaseModel):
    """POST body for ``/api/v1/evals/suites/{suite_id}/cases/import-from-feedback``."""

    model_config = ConfigDict(extra="forbid")

    min_rating: Optional[int] = Field(default=None, ge=1, le=5)
    max_rating: Optional[int] = Field(default=None, ge=1, le=5)
    thumbs: Optional[Literal[-1, 1]] = None
    label: Optional[str] = None
    only_with_expected_output: bool = False
    since: Optional[str] = None
    limit: int = Field(default=100, ge=1, le=500)


class EvalRunCreate(BaseModel):
    """POST body for ``/api/v1/evals/suites/{suite_id}/runs``."""

    model_config = ConfigDict(extra="forbid")

    prompt_version: Optional[int] = Field(default=None, ge=1)
    baseline_run_id: Optional[str] = None


class TaskFeedbackCreate(BaseModel):
    """POST body for ``/api/v1/tasks/{task_id}/feedback``."""

    model_config = ConfigDict(extra="forbid")

    rating: Optional[int] = Field(default=None, ge=1, le=5)
    thumbs: Optional[Literal[-1, 1]] = None
    label: str = ""
    comment: str = ""
    expected_output: Optional[str] = None
    source: Literal["human", "auto", "llm_judge"] = "human"
    metadata: Optional[Dict[str, Any]] = None


class TenantRoleUpdate(BaseModel):
    role: Literal[
        "tenant_operator",
        "tenant_runner",
        "tenant_approver",
        "tenant_readonly",
    ]


class TenantApprovalPolicyUpdate(BaseModel):
    mode: Literal["merge", "replace"] = "merge"
    patterns: List[str] = Field(default_factory=list, max_length=100)


class TenantContextPolicyUpdate(BaseModel):
    """PUT body for ``/api/v1/tenants/{tenant_id}/context-policy``.

    ``None`` on a nullable field stores SQL NULL, which inherits the
    process-wide ``PROAGENT_CONTEXT_COMPACT_*`` default.
    """

    enabled: Optional[bool] = None
    max_tokens: Optional[int] = Field(default=None, ge=256, le=2_000_000)
    keep_recent_groups: Optional[int] = Field(default=None, ge=1, le=50)
    observation_max_chars: Optional[int] = Field(default=None, ge=64, le=200_000)
    tokenizer: Literal["auto", "heuristic", "tiktoken"] = "auto"


class TenantQuotaUpdate(BaseModel):
    """PUT body for ``/api/v1/tenants/me/quota``.

    ``None`` on a field stores SQL NULL, which means that limit is unlimited.
    A non-null limit must be greater than zero.
    """

    model_config = ConfigDict(extra="forbid")

    daily_max_tokens: Optional[int] = Field(default=None, gt=0)
    monthly_max_tokens: Optional[int] = Field(default=None, gt=0)
    daily_max_cost_usd: Optional[float] = Field(default=None, gt=0)
    monthly_max_cost_usd: Optional[float] = Field(default=None, gt=0)
    daily_max_tasks: Optional[int] = Field(default=None, gt=0)
    monthly_max_tasks: Optional[int] = Field(default=None, gt=0)


class TenantWebhookCreate(BaseModel):
    """POST body for ``/api/v1/tenants/{tenant_id}/webhooks``.

    ``secret`` is optional. When omitted the server mints a ``whsec_``
    signing key and returns it once. GET never includes the secret.
    """

    model_config = ConfigDict(extra="forbid")

    url: str
    events: Optional[List[str]] = None
    secret: Optional[str] = None
    enabled: bool = True


class TenantMcpServerUpdate(BaseModel):
    """PUT body for ``/api/v1/tenants/{tenant_id}/mcp-servers/{server_name}``.

    Streamable HTTP only. ``auth_env_var`` is an environment variable name,
    never a bearer token. Extra headers must be non-secret.
    """

    model_config = ConfigDict(extra="forbid")

    url: str
    enabled: bool = True
    tool_prefix: str = ""
    require_approval: bool = False
    approval_tools: List[str] = Field(default_factory=list, max_length=64)
    timeout_s: float = Field(default=15.0, ge=1.0, le=120.0)
    auth_env_var: str = ""
    headers: Dict[str, str] = Field(default_factory=dict)


class ApiKeyRevokeOut(BaseModel):
    tenant_id: str
    revoked: bool = True
    already_revoked: bool = False
    prefix: str = ""
    key_status: Literal["revoked"] = "revoked"
    revoked_at: str
    recovery: str


class TaskCreate(BaseModel):
    input: str
    conversation_id: Optional[str] = None
    session_id: Optional[str] = None
    output_schema: Optional[Dict[str, Any]] = None
    output_schema_name: Optional[str] = None
    background: bool = False
    bypass_cache: bool = False


class KbIngestUrl(BaseModel):
    url: str


class KbIngestText(BaseModel):
    title: str
    content: str
    source: str = "manual"
    metadata: Optional[Dict[str, Any]] = None
    tags: Optional[List[str]] = None


class KbSearchQuery(BaseModel):
    query: str
    top_k: int = 5
    mode: Optional[Literal["hybrid", "bm25", "vector"]] = None
    filters: Optional[Dict[str, Any]] = None


class MemoryCreate(BaseModel):
    """POST body for ``/api/v1/memories``. Optional ``memory_key`` upserts."""

    model_config = ConfigDict(extra="forbid")

    content: str
    scope: Literal["tenant", "session"] = "tenant"
    session_id: Optional[str] = None
    memory_key: Optional[str] = None
    tags: List[str] = Field(default_factory=list)
    importance: float = Field(default=0.5, ge=0.0, le=1.0)
    ttl_s: Optional[float] = Field(default=None, gt=0)


class MonitorCreate(BaseModel):
    name: str
    kind: str = Field(description="kb_change | metric_stub | data_source")
    config: Dict[str, Any] = Field(default_factory=dict)
    interval_seconds: int = 60


class TaskScheduleCreate(BaseModel):
    """POST body for ``/api/v1/schedules``. Exactly one of cron or interval."""

    model_config = ConfigDict(extra="forbid")

    name: str
    goal: str
    context: Dict[str, Any] = Field(default_factory=dict)
    session_id: Optional[str] = None
    cron_expr: Optional[str] = None
    interval_seconds: Optional[int] = None
    timezone: str = "UTC"
    overlap_policy: Literal["skip", "allow"] = "skip"
    max_runs: Optional[int] = Field(default=None, ge=1)
    enabled: bool = True


class TaskScheduleUpdate(BaseModel):
    """PATCH body for ``/api/v1/schedules/{schedule_id}``."""

    model_config = ConfigDict(extra="forbid")

    name: Optional[str] = None
    goal: Optional[str] = None
    context: Optional[Dict[str, Any]] = None
    session_id: Optional[str] = None
    cron_expr: Optional[str] = None
    interval_seconds: Optional[int] = None
    timezone: Optional[str] = None
    overlap_policy: Optional[Literal["skip", "allow"]] = None
    max_runs: Optional[int] = Field(default=None, ge=1)
    enabled: Optional[bool] = None


class TaskScheduleTrigger(BaseModel):
    """POST body for ``/api/v1/schedules/{schedule_id}/trigger``."""

    model_config = ConfigDict(extra="forbid")

    force: bool = False


class RecommendationDecide(BaseModel):
    status: Literal["approved", "rejected", "executed"]


class OutcomeCreate(BaseModel):
    action_id: str
    metric_name: str
    value: float
    meta: Dict[str, Any] = Field(default_factory=dict)
    skill_id: Optional[str] = None
    success_threshold: float = 0.0


class SkillInvoke(BaseModel):
    arguments: Dict[str, Any] = Field(default_factory=dict)


class TaskPause(BaseModel):
    """Explicit pause of a running task (run-level HITL stub)."""

    reason: str = "human_approval_required"
    pending_action: Dict[str, Any] = Field(default_factory=dict)


class TaskCancel(BaseModel):
    """Optional body for ``POST /api/v1/tasks/{task_id}/cancel``.

    ``reason`` is stripped. Empty is allowed. Longer than 500 characters
    after strip is rejected by the route with HTTP 422.
    """

    model_config = ConfigDict(extra="forbid")

    reason: str = ""


class TaskHitlNote(BaseModel):
    """Optional note on resume / reject.

    ``reexecute`` applies only to resume, and only while the task is still
    ``awaiting_human``. It is the explicit re-approve for a gated-tool execute
    receipt left in ``started`` (crash mid-flight). Default false: that resume
    fails closed and does not run the side effect again. A ``succeeded`` or
    ``failed`` receipt is never run again, even when this is true. A task
    already ``running`` ignores this field: a finished receipt is recovered
    without another invoke, and a ``started`` receipt stays fail-closed.
    Reject ignores the field and still does not execute.

    ``scope`` applies only to resume. Default ``once`` approves this single
    gated invocation. ``run`` also grants that exact tool name for later
    calls in the same task. ``session`` grants that tool for later tasks that
    share this task's non-empty ``session_id``, with a bounded TTL, and also
    covers the rest of the current run. Builtin ``request_run_approval`` is
    never granted. Manual pauses ignore ``run`` and ``session``. Invalid
    values return HTTP 422. ``grant_ttl_s`` applies only to ``scope="session"``
    and is clamped to ``[60, PROAGENT_HITL_SESSION_GRANT_MAX_TTL_S]``.
    """

    note: str = ""
    reexecute: bool = False
    scope: Literal["once", "run", "session"] = "once"
    grant_ttl_s: Optional[int] = None


class HitlExecuteReceiptSummary(BaseModel):
    """Safe operator view of one HITL execute receipt.

    The argument object is not a field. ``args_hash`` is the SHA-256 of those
    arguments. ``fingerprint_prefix`` is the first 12 hex characters only.
    Observation and error are capped. Secret-like keys and token-shaped
    values are ``[redacted]``.
    """

    id: str
    tool_name: str
    tool_call_id: str = ""
    fingerprint_prefix: str = Field(
        description="First 12 hex characters of the execute fingerprint. The full fingerprint is omitted."
    )
    args_hash: str = Field(description="SHA-256 of the canonical tool arguments. The arguments themselves are omitted.")
    status: Literal["started", "succeeded", "failed"]
    created_at: str
    updated_at: str
    error: str = ""
    observation: Any = None
    observation_truncated: bool = False


class HitlActionPreview(BaseModel):
    """Redacted dry-run of a gated tool call waiting at ``awaiting_human``.

    ``fields`` never includes raw secrets. Manual pauses and older rows
    without a stored preview omit this object (``null`` on the task).
    """

    summary: str
    risk_level: Literal["low", "medium", "high", "critical"] = "medium"
    reversible: Optional[bool] = None
    fields: Dict[str, Any] = Field(default_factory=dict)
    source: Literal["tool", "schema"] = "schema"


class TaskListItem(BaseModel):
    """One row from ``GET /api/v1/tasks``.

    ``hitl_execute_receipts`` is the same safe summary as the task detail.
    ``hitl_action_preview`` is the redacted gated-tool preview, or ``null``.
    """

    id: str
    tenant_id: str
    status: str
    input: str = ""
    pause_reason: str = ""
    hitl_decision: str = ""
    created_at: str
    updated_at: str
    hitl_execute_receipts: List[HitlExecuteReceiptSummary] = Field(default_factory=list)
    hitl_lease_active: bool = False
    hitl_approved_tools: List[str] = Field(default_factory=list)
    hitl_action_preview: Optional[HitlActionPreview] = None
    parent_task_id: Optional[str] = None
    root_task_id: Optional[str] = None
    delegation_depth: int = 0


class TaskRead(BaseModel):
    """``GET /api/v1/tasks/{id}``.

    Existing task fields stay. ``hitl_execute_receipts`` is added beside them.
    Extra columns on the task row are kept.
    """

    model_config = ConfigDict(extra="allow")

    id: str
    tenant_id: str
    conversation_id: Optional[str] = None
    session_id: str = ""
    status: str
    input: str = ""
    result: str = ""
    plan: Any = Field(default_factory=list)
    trace: Any = Field(default_factory=list)
    pending_action: Any = Field(default_factory=dict)
    hitl_checkpoint: Any = Field(default_factory=dict)
    pause_reason: str = ""
    hitl_decision: str = ""
    hitl_decided_at: str = ""
    created_at: str = ""
    updated_at: str = ""
    hitl_execute_receipts: List[HitlExecuteReceiptSummary] = Field(default_factory=list)
    hitl_lease_active: bool = False
    hitl_approved_tools: List[str] = Field(default_factory=list)
    hitl_action_preview: Optional[HitlActionPreview] = None
    output_schema: Optional[Dict[str, Any]] = None
    output_schema_name: Optional[str] = None
    structured_output: Optional[Any] = None
    structured_output_valid: Optional[bool] = None
    structured_output_error: Optional[str] = None
    parent_task_id: Optional[str] = None
    root_task_id: Optional[str] = None
    delegation_depth: int = 0


class HttpToolCreate(BaseModel):
    """POST body for ``/api/v1/tools/http``."""

    model_config = ConfigDict(extra="forbid")

    name: str
    url_template: str
    method: str = "GET"
    description: str = ""
    headers: Optional[Dict[str, str]] = None
    secret_headers: Optional[Dict[str, str]] = None
    parameters_schema: Optional[Dict[str, Any]] = None
    param_locations: Optional[Dict[str, str]] = None
    timeout_seconds: Optional[float] = None
    requires_approval: Optional[bool] = None
    enabled: Optional[bool] = None


class HttpToolUpdate(BaseModel):
    """PATCH body for ``/api/v1/tools/http/{tool_id}``."""

    model_config = ConfigDict(extra="forbid")

    name: Optional[str] = None
    url_template: Optional[str] = None
    method: Optional[str] = None
    description: Optional[str] = None
    headers: Optional[Dict[str, str]] = None
    secret_headers: Optional[Dict[str, str]] = None
    parameters_schema: Optional[Dict[str, Any]] = None
    param_locations: Optional[Dict[str, str]] = None
    timeout_seconds: Optional[float] = None
    requires_approval: Optional[bool] = None
    enabled: Optional[bool] = None


class EventTriggerCreate(BaseModel):
    """POST body for ``/api/v1/triggers``."""

    model_config = ConfigDict(extra="forbid")

    name: str
    prompt_template: str
    description: str = ""
    enabled: bool = True
    signing_secret: Optional[str] = None
    signature_header: str = "X-ProAgent-Signature-256"
    delivery_id_header: Optional[str] = "X-Delivery-Id"
    event_filters: Optional[Dict[str, Any]] = None
    session_id_template: Optional[str] = None
    execution_mode: Literal["sync", "background"] = "background"
    cooldown_seconds: int = Field(default=0, ge=0)


class EventTriggerUpdate(BaseModel):
    """PATCH body for ``/api/v1/triggers/{trigger_id}``."""

    model_config = ConfigDict(extra="forbid")

    name: Optional[str] = None
    prompt_template: Optional[str] = None
    description: Optional[str] = None
    enabled: Optional[bool] = None
    signature_header: Optional[str] = None
    delivery_id_header: Optional[str] = None
    event_filters: Optional[Dict[str, Any]] = None
    session_id_template: Optional[str] = None
    execution_mode: Optional[Literal["sync", "background"]] = None
    cooldown_seconds: Optional[int] = Field(default=None, ge=0)


class HttpToolImportOpenAPI(BaseModel):
    """POST body for ``/api/v1/tools/http/import-openapi``.

    ``spec`` is a JSON object. ``spec_text`` may be a JSON or YAML string.
    """

    model_config = ConfigDict(extra="forbid")

    spec: Optional[Any] = None
    spec_text: Optional[str] = None
    base_url: Optional[str] = None
    headers: Optional[Dict[str, str]] = None
    secret_headers: Optional[Dict[str, str]] = None
    name_prefix: Optional[str] = None
    dry_run: bool = False
    overwrite: bool = False

