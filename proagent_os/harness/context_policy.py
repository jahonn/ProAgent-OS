"""Per-tenant specialist-loop context compaction policy store.

Empty ``tenant_context_policies`` means every tenant uses the process-wide
``PROAGENT_CONTEXT_COMPACT_*`` defaults. A stored row may leave any numeric
or enabled field NULL to inherit that global value. ``enabled=0`` turns
compaction off for that tenant even when the process-wide budget is on.

See docs/ARCHITECTURE.md.
"""

from __future__ import annotations

import logging
import sqlite3
from typing import Any, Dict, Optional

from proagent_os.harness.context_compaction import (
    ContextCompactionPolicy,
    estimate_tokens,
    normalize_tokenizer,
)

logger = logging.getLogger("proagent.context_policy")

MIN_MAX_TOKENS = 256
MAX_MAX_TOKENS = 2_000_000
MIN_KEEP_RECENT_GROUPS = 1
MAX_KEEP_RECENT_GROUPS = 50
MIN_OBSERVATION_MAX_CHARS = 64
MAX_OBSERVATION_MAX_CHARS = 200_000
_TOKENIZERS = frozenset({"auto", "heuristic", "tiktoken"})


def get_tenant_context_policy(tenant_id: str) -> Optional[Dict[str, Any]]:
    """Return the stored override, or ``None`` when the tenant uses globals."""
    from proagent_os.db import get_db

    if not isinstance(tenant_id, str) or not tenant_id:
        return None
    row = get_db().fetchone(
        """
        SELECT tenant_id, enabled, max_tokens, keep_recent_groups,
               observation_max_chars, tokenizer, updated_at, updated_by
        FROM tenant_context_policies WHERE tenant_id=?
        """,
        (tenant_id,),
    )
    if row is None:
        return None
    tokenizer = normalize_tokenizer(row.get("tokenizer") or "auto")
    return {
        "tenant_id": row["tenant_id"],
        "enabled": _nullable_bool(row.get("enabled")),
        "max_tokens": _nullable_int(row.get("max_tokens")),
        "keep_recent_groups": _nullable_int(row.get("keep_recent_groups")),
        "observation_max_chars": _nullable_int(row.get("observation_max_chars")),
        "tokenizer": tokenizer,
        "updated_at": row.get("updated_at") or "",
        "updated_by": row.get("updated_by") or "",
    }


def set_tenant_context_policy(
    tenant_id: str,
    *,
    enabled: Optional[bool] = None,
    max_tokens: Optional[int] = None,
    keep_recent_groups: Optional[int] = None,
    observation_max_chars: Optional[int] = None,
    tokenizer: str = "auto",
    updated_by: str = "",
) -> Dict[str, Any]:
    """Insert or replace one tenant override.

    Raises ``KeyError`` when the tenant does not exist and ``ValueError``
    when a bound or tokenizer value is not usable. ``None`` stores SQL NULL
    so that field inherits the process-wide default.
    """
    from proagent_os.db import get_db, utcnow

    found = get_db().fetchone("SELECT id FROM tenants WHERE id=?", (tenant_id,))
    if found is None:
        raise KeyError(tenant_id)

    enabled_sql = _validate_enabled(enabled)
    max_tokens_sql = _validate_optional_bound(
        max_tokens, name="max_tokens", minimum=MIN_MAX_TOKENS, maximum=MAX_MAX_TOKENS
    )
    keep_sql = _validate_optional_bound(
        keep_recent_groups,
        name="keep_recent_groups",
        minimum=MIN_KEEP_RECENT_GROUPS,
        maximum=MAX_KEEP_RECENT_GROUPS,
    )
    observation_sql = _validate_optional_bound(
        observation_max_chars,
        name="observation_max_chars",
        minimum=MIN_OBSERVATION_MAX_CHARS,
        maximum=MAX_OBSERVATION_MAX_CHARS,
    )
    tokenizer_sql = _validate_tokenizer(tokenizer)
    now = utcnow()
    actor = updated_by if isinstance(updated_by, str) else ""
    try:
        with get_db().connect() as conn:
            conn.execute(
                """
                INSERT INTO tenant_context_policies (
                    tenant_id, enabled, max_tokens, keep_recent_groups,
                    observation_max_chars, tokenizer, updated_at, updated_by
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(tenant_id) DO UPDATE SET
                    enabled=excluded.enabled,
                    max_tokens=excluded.max_tokens,
                    keep_recent_groups=excluded.keep_recent_groups,
                    observation_max_chars=excluded.observation_max_chars,
                    tokenizer=excluded.tokenizer,
                    updated_at=excluded.updated_at,
                    updated_by=excluded.updated_by
                """,
                (
                    tenant_id,
                    enabled_sql,
                    max_tokens_sql,
                    keep_sql,
                    observation_sql,
                    tokenizer_sql,
                    now,
                    actor,
                ),
            )
    except sqlite3.IntegrityError as exc:
        raise KeyError(tenant_id) from exc
    stored = get_tenant_context_policy(tenant_id)
    if stored is None:
        raise KeyError(tenant_id)
    logger.info(
        "tenant_context_policy_updated tenant_id=%s actor=%s enabled=%s max_tokens=%s tokenizer=%s",
        tenant_id,
        actor,
        stored.get("enabled"),
        stored.get("max_tokens"),
        stored.get("tokenizer"),
    )
    return stored


def delete_tenant_context_policy(tenant_id: str) -> bool:
    """Drop the override so the tenant returns to global defaults.

    Returns True when a row was removed. Raises ``KeyError`` when the
    tenant does not exist.
    """
    from proagent_os.db import get_db

    found = get_db().fetchone("SELECT id FROM tenants WHERE id=?", (tenant_id,))
    if found is None:
        raise KeyError(tenant_id)
    with get_db().connect() as conn:
        cur = conn.execute(
            "DELETE FROM tenant_context_policies WHERE tenant_id=?",
            (tenant_id,),
        )
        deleted = cur.rowcount > 0
    if deleted:
        logger.info("tenant_context_policy_deleted tenant_id=%s", tenant_id)
    return deleted


def resolve_context_compaction_config(tenant_id: str) -> Dict[str, Any]:
    """Effective compaction config for one tenant.

    Process-wide env defaults are the baseline. Non-null tenant override
    fields replace the matching global. ``enabled`` is true only when the
    resolved flag is on and a positive token or character budget exists.
    """
    from proagent_os.config import get_settings

    settings = get_settings()
    override = get_tenant_context_policy(tenant_id) if tenant_id else None

    global_max_chars = int(getattr(settings, "context_compact_max_chars", 0) or 0)
    global_max_tokens = int(getattr(settings, "context_compact_max_tokens", 0) or 0)
    global_keep = int(getattr(settings, "context_compact_keep_recent_groups", 4) or 4)
    global_observation = int(
        getattr(settings, "context_compact_max_tool_result_chars", 2000) or 2000
    )
    global_preview = int(getattr(settings, "context_compact_preview_chars", 240) or 240)
    global_tokenizer = normalize_tokenizer(
        getattr(settings, "context_compact_tokenizer", "auto")
    )
    global_enabled_flag = bool(getattr(settings, "context_compact_enabled", False))
    # Historical MAX_CHARS > 0 still enables the pass when ENABLED is unset.
    global_enabled = global_enabled_flag or global_max_chars > 0 or global_max_tokens > 0

    enabled = global_enabled
    max_tokens = global_max_tokens if global_max_tokens > 0 else 0
    max_chars = global_max_chars if global_max_chars > 0 else 0
    keep_recent = global_keep
    observation = global_observation
    tokenizer = global_tokenizer

    if override:
        if override.get("enabled") is not None:
            enabled = bool(override["enabled"])
        if override.get("max_tokens") is not None:
            max_tokens = int(override["max_tokens"])
        if override.get("keep_recent_groups") is not None:
            keep_recent = int(override["keep_recent_groups"])
        if override.get("observation_max_chars") is not None:
            observation = int(override["observation_max_chars"])
        if override.get("tokenizer"):
            tokenizer = normalize_tokenizer(override.get("tokenizer"))

    has_budget = max_tokens > 0 or max_chars > 0
    effective_enabled = bool(enabled and has_budget)
    model = getattr(settings, "llm_model", None)
    _probe, backend = estimate_tokens("", tokenizer=tokenizer, model=model)
    return {
        "tenant_id": tenant_id,
        "enabled": effective_enabled,
        "enabled_flag": bool(enabled),
        "max_tokens": max_tokens if max_tokens > 0 else 0,
        "max_context_chars": max_chars if max_chars > 0 else 0,
        "keep_recent_groups": keep_recent,
        "observation_max_chars": observation,
        "preview_chars": global_preview,
        "tokenizer": tokenizer,
        "tokenizer_backend": backend,
        "model": model,
        "override": override,
    }


def policy_from_resolved_config(config: Dict[str, Any]) -> ContextCompactionPolicy:
    """Build a ``ContextCompactionPolicy`` from ``resolve_context_compaction_config``."""
    enabled = bool(config.get("enabled"))
    return ContextCompactionPolicy(
        max_context_chars=int(config.get("max_context_chars") or 0) if enabled else 0,
        max_tokens=int(config.get("max_tokens") or 0) if enabled else 0,
        keep_recent_groups=int(config.get("keep_recent_groups") or 4),
        max_tool_result_chars=int(config.get("observation_max_chars") or 2000),
        preview_chars=int(config.get("preview_chars") or 240),
        tokenizer=str(config.get("tokenizer") or "auto"),
        model=config.get("model"),
        enabled_override=enabled,
    )


def _nullable_int(value: Any) -> Optional[int]:
    if value is None or value == "":
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _nullable_bool(value: Any) -> Optional[bool]:
    if value is None or value == "":
        return None
    if isinstance(value, bool):
        return value
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return None
    if parsed in (0, 1):
        return bool(parsed)
    return None


def _validate_enabled(value: Any) -> Optional[int]:
    if value is None:
        return None
    if isinstance(value, bool):
        return 1 if value else 0
    if isinstance(value, int) and not isinstance(value, bool) and value in (0, 1):
        return value
    raise ValueError("enabled must be true, false, or null")


def _validate_optional_bound(
    value: Any, *, name: str, minimum: int, maximum: int
) -> Optional[int]:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        try:
            if isinstance(value, str) and value.strip():
                value = int(value.strip())
            else:
                raise ValueError
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{name} must be an integer or null") from exc
    parsed = int(value)
    if parsed < minimum or parsed > maximum:
        raise ValueError(f"{name} must be between {minimum} and {maximum}")
    return parsed


def _validate_tokenizer(value: Any) -> str:
    if value is None or value == "":
        return "auto"
    if not isinstance(value, str):
        raise ValueError("tokenizer must be auto, heuristic, or tiktoken")
    text = value.strip().lower()
    if text not in _TOKENIZERS:
        raise ValueError("tokenizer must be auto, heuristic, or tiktoken")
    return text
