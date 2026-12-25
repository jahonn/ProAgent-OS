"""Opt-in per-tenant exact and semantic LLM / tool-result cache.

Tenants without an enabled ``tenant_cache_policies`` row, and processes
with ``PROAGENT_RESPONSE_CACHE_ENABLED=false`` (the default), keep the
historical harness path: no cache lookups, no extra writes, and no
change to LLM or tool results.

Exact keys are SHA-256 over a canonical JSON payload. Semantic lookup
is stdlib word + character 3-gram cosine similarity, scoped to
``(tenant_id, namespace, scope_key)`` and a bounded candidate scan.
HITL-gated, mutating, excluded, and time-varying tools are never
served from cache. When tenant DLP is enabled, cache rows store
redacted text only; ``block`` skips persistence.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import math
import re
import threading
from collections import Counter
from contextlib import contextmanager
from contextvars import ContextVar, Token
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, Iterable, Iterator, List, Mapping, Optional, Sequence, Tuple

from proagent_os.config import get_settings
from proagent_os.db import dumps, get_db, loads, new_id, utcnow

logger = logging.getLogger("proagent.cache")

NAMESPACE_LLM = "llm"
NAMESPACE_TOOL = "tool"
VALID_NAMESPACES = frozenset({NAMESPACE_LLM, NAMESPACE_TOOL})

CACHE_HIT = "HIT"
CACHE_MISS = "MISS"
CACHE_SEMANTIC_HIT = "SEMANTIC_HIT"
CACHE_BYPASS = "BYPASS"

MIN_SIMILARITY = 0.5
MAX_SIMILARITY = 1.0
MIN_TTL_SECONDS = 1
MAX_TTL_SECONDS = 604_800
MIN_MAX_ENTRIES = 1
MAX_MAX_ENTRIES = 10_000
DEFAULT_TTL_SECONDS = 3600
DEFAULT_MAX_ENTRIES = 1000
DEFAULT_SIMILARITY = 0.92
MAX_QUERY_CHARS = 16_000
MAX_PAYLOAD_CHARS = 200_000
PREVIEW_CHARS = 240
DEFAULT_LIST_LIMIT = 50
MAX_LIST_LIMIT = 200

# Time-varying or mutating builtins. HITL policy is checked separately.
DEFAULT_TOOL_DENYLIST = frozenset(
    {
        "clock",
        "memory_save",
        "emit_recommendation",
        "request_run_approval",
        "delegate_subagent",
    }
)
DEFAULT_READ_ONLY_TOOLS = frozenset(
    {
        "http_fetch",
        "file_read",
        "kb_search",
        "memory_search",
    }
)

_WORD_RE = re.compile(r"[A-Za-z0-9_]+|[\u4e00-\u9fff]")

_bypass_cache: ContextVar[bool] = ContextVar("proagent_bypass_response_cache", default=False)
_run_stats: ContextVar[Optional["RunCacheStats"]] = ContextVar(
    "proagent_response_cache_run_stats", default=None
)
_policy_lock = threading.Lock()
_policy_cache: Dict[str, "CachePolicy"] = {}


class CacheError(ValueError):
    """Invalid cache policy or request."""


class CacheNotFound(KeyError):
    """Missing cache entry for this tenant."""


@dataclass
class CachePolicy:
    tenant_id: str
    enabled: bool = False
    llm_cache_enabled: bool = True
    tool_cache_enabled: bool = True
    semantic_enabled: bool = False
    similarity_threshold: float = DEFAULT_SIMILARITY
    default_ttl_seconds: int = DEFAULT_TTL_SECONDS
    max_entries: int = DEFAULT_MAX_ENTRIES
    cacheable_tools: List[str] = field(default_factory=list)
    excluded_tools: List[str] = field(default_factory=list)
    updated_at: str = ""
    source: str = "default"

    def to_public(self) -> Dict[str, Any]:
        return {
            "tenant_id": self.tenant_id,
            "enabled": bool(self.enabled),
            "llm_cache_enabled": bool(self.llm_cache_enabled),
            "tool_cache_enabled": bool(self.tool_cache_enabled),
            "semantic_enabled": bool(self.semantic_enabled),
            "similarity_threshold": float(self.similarity_threshold),
            "default_ttl_seconds": int(self.default_ttl_seconds),
            "max_entries": int(self.max_entries),
            "cacheable_tools": list(self.cacheable_tools),
            "excluded_tools": list(self.excluded_tools),
            "updated_at": self.updated_at,
            "source": self.source,
            "global_enabled": bool(get_settings().response_cache_enabled),
        }


@dataclass
class CacheLookup:
    status: str
    payload: Any = None
    entry_id: str = ""
    similarity: float = 0.0
    estimated_cost_usd: float = 0.0
    namespace: str = ""
    scope_key: str = ""


@dataclass
class RunCacheStats:
    hits: int = 0
    misses: int = 0
    semantic_hits: int = 0
    bypass: int = 0
    estimated_cost_saved_usd: float = 0.0
    last_status: str = ""

    def record(self, status: str, *, cost_saved: float = 0.0) -> None:
        self.last_status = status
        if status == CACHE_HIT:
            self.hits += 1
            self.estimated_cost_saved_usd += max(0.0, float(cost_saved or 0.0))
        elif status == CACHE_SEMANTIC_HIT:
            self.semantic_hits += 1
            self.estimated_cost_saved_usd += max(0.0, float(cost_saved or 0.0))
        elif status == CACHE_BYPASS:
            self.bypass += 1
        else:
            self.misses += 1

    def header_value(self) -> str:
        if self.bypass and not (self.hits or self.misses or self.semantic_hits):
            return CACHE_BYPASS
        if self.semantic_hits and not self.misses:
            return CACHE_SEMANTIC_HIT
        if self.hits and not self.misses and not self.semantic_hits:
            return CACHE_HIT
        if self.hits or self.semantic_hits:
            return CACHE_HIT if not self.semantic_hits else CACHE_SEMANTIC_HIT
        if self.misses:
            return CACHE_MISS
        return self.last_status or CACHE_MISS

    def to_public(self) -> Dict[str, Any]:
        lookups = self.hits + self.misses + self.semantic_hits
        hit_rate = 0.0
        if lookups:
            hit_rate = float(self.hits + self.semantic_hits) / float(lookups)
        return {
            "status": self.header_value(),
            "hits": self.hits,
            "misses": self.misses,
            "semantic_hits": self.semantic_hits,
            "bypass": self.bypass,
            "hit_rate": round(hit_rate, 6),
            "estimated_cost_saved_usd": round(self.estimated_cost_saved_usd, 8),
        }


def bypass_response_cache() -> bool:
    return bool(_bypass_cache.get())


def bind_bypass_response_cache(enabled: bool) -> Token[bool]:
    return _bypass_cache.set(bool(enabled))


def unbind_bypass_response_cache(token: Token[bool]) -> None:
    _bypass_cache.reset(token)


@contextmanager
def bypass_cache_scope(enabled: bool = True) -> Iterator[None]:
    token = bind_bypass_response_cache(enabled)
    try:
        yield
    finally:
        unbind_bypass_response_cache(token)


def current_run_cache_stats() -> Optional[RunCacheStats]:
    return _run_stats.get()


def bind_run_cache_stats(stats: Optional[RunCacheStats] = None) -> Token[Optional[RunCacheStats]]:
    return _run_stats.set(stats if stats is not None else RunCacheStats())


def unbind_run_cache_stats(token: Token[Optional[RunCacheStats]]) -> None:
    _run_stats.reset(token)


def invalidate_policy_cache(tenant_id: str = "") -> None:
    with _policy_lock:
        if tenant_id:
            _policy_cache.pop(str(tenant_id), None)
        else:
            _policy_cache.clear()


def _as_bool(value: Any, default: bool = False) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return bool(value)
    text = str(value).strip().lower()
    if text in {"1", "true", "yes", "on"}:
        return True
    if text in {"0", "false", "no", "off", ""}:
        return False
    return default


def _as_int(value: Any, default: int) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _as_float(value: Any, default: float) -> float:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return default
    if parsed != parsed:
        return default
    return parsed


def _clamp_int(value: Any, *, default: int, minimum: int, maximum: int) -> int:
    parsed = _as_int(value, default)
    if parsed < minimum:
        return minimum
    if parsed > maximum:
        return maximum
    return parsed


def _parse_name_list(value: Any, *, field_name: str) -> List[str]:
    if value is None:
        return []
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return []
        try:
            value = json.loads(text)
        except json.JSONDecodeError as exc:
            raise CacheError(f"{field_name} must be a JSON array of tool names") from exc
    if not isinstance(value, (list, tuple)):
        raise CacheError(f"{field_name} must be a list of tool names")
    names: List[str] = []
    seen = set()
    for item in value:
        name = str(item or "").strip()
        if not name:
            continue
        if len(name) > 128:
            raise CacheError(f"{field_name} entries must be at most 128 characters")
        if name in seen:
            continue
        seen.add(name)
        names.append(name)
    if len(names) > 256:
        raise CacheError(f"{field_name} may contain at most 256 names")
    return names


def _canonical(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _canonical(value[key]) for key in sorted(value, key=lambda item: str(item))}
    if isinstance(value, (list, tuple)):
        return [_canonical(item) for item in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def canonical_json(value: Any) -> str:
    return json.dumps(_canonical(value), ensure_ascii=False, separators=(",", ":"), sort_keys=True)


def sha256_hex(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _parse_iso(value: str) -> Optional[datetime]:
    text = str(value or "").strip()
    if not text:
        return None
    try:
        parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed


def _expires_at(ttl_seconds: int) -> str:
    when = datetime.now(timezone.utc) + timedelta(seconds=max(MIN_TTL_SECONDS, int(ttl_seconds)))
    return when.isoformat()


def _is_expired(expires_at: str, *, now: Optional[str] = None) -> bool:
    stamp = str(now or utcnow())
    return str(expires_at or "") <= stamp


def tokenize_features(text: str) -> Counter:
    """Word tokens plus character 3-grams for stdlib cosine similarity."""
    lowered = str(text or "").lower()
    counts: Counter = Counter()
    for word in _WORD_RE.findall(lowered):
        counts[f"w:{word}"] += 1
    compact = re.sub(r"\s+", " ", lowered).strip()
    if len(compact) >= 3:
        for index in range(len(compact) - 2):
            counts[f"g:{compact[index:index + 3]}"] += 1
    elif compact:
        counts[f"g:{compact}"] += 1
    return counts


def cosine_similarity(left: Mapping[str, Any], right: Mapping[str, Any]) -> float:
    if not left or not right:
        return 0.0
    dot = 0.0
    for key, weight in left.items():
        other = right.get(key)
        if other:
            try:
                dot += float(weight) * float(other)
            except (TypeError, ValueError):
                continue
    if dot <= 0:
        return 0.0
    left_norm = math.sqrt(sum(float(value) * float(value) for value in left.values()))
    right_norm = math.sqrt(sum(float(value) * float(value) for value in right.values()))
    if left_norm <= 0 or right_norm <= 0:
        return 0.0
    score = dot / (left_norm * right_norm)
    if score > 1.0:
        return 1.0
    if score < 0.0:
        return 0.0
    return score


def _weights_from_json(raw: Any) -> Dict[str, float]:
    parsed = raw
    if isinstance(raw, str):
        parsed = loads(raw, {})
    if not isinstance(parsed, dict):
        return {}
    out: Dict[str, float] = {}
    for key, value in parsed.items():
        try:
            out[str(key)] = float(value)
        except (TypeError, ValueError):
            continue
    return out


def _default_policy(tenant_id: str) -> CachePolicy:
    settings = get_settings()
    enabled = bool(settings.response_cache_enabled)
    return CachePolicy(
        tenant_id=tenant_id,
        enabled=enabled,
        source="global" if enabled else "default",
        updated_at="",
    )


def _row_to_policy(row: Mapping[str, Any]) -> CachePolicy:
    return CachePolicy(
        tenant_id=str(row.get("tenant_id") or ""),
        enabled=_as_bool(row.get("enabled"), False),
        llm_cache_enabled=_as_bool(row.get("llm_cache_enabled"), True),
        tool_cache_enabled=_as_bool(row.get("tool_cache_enabled"), True),
        semantic_enabled=_as_bool(row.get("semantic_enabled"), False),
        similarity_threshold=_as_float(row.get("similarity_threshold"), DEFAULT_SIMILARITY),
        default_ttl_seconds=_clamp_int(
            row.get("default_ttl_seconds"),
            default=DEFAULT_TTL_SECONDS,
            minimum=MIN_TTL_SECONDS,
            maximum=MAX_TTL_SECONDS,
        ),
        max_entries=_clamp_int(
            row.get("max_entries"),
            default=DEFAULT_MAX_ENTRIES,
            minimum=MIN_MAX_ENTRIES,
            maximum=MAX_MAX_ENTRIES,
        ),
        cacheable_tools=_parse_name_list(row.get("cacheable_tools_json") or "[]", field_name="cacheable_tools"),
        excluded_tools=_parse_name_list(row.get("excluded_tools_json") or "[]", field_name="excluded_tools"),
        updated_at=str(row.get("updated_at") or ""),
        source="tenant",
    )


def load_policy(tenant_id: str, *, db: Any = None) -> CachePolicy:
    tenant = str(tenant_id or "").strip()
    if not tenant:
        return _default_policy("")
    with _policy_lock:
        cached = _policy_cache.get(tenant)
        if cached is not None:
            return cached
    store = db if db is not None else get_db()
    row = store.fetchone("SELECT * FROM tenant_cache_policies WHERE tenant_id=?", (tenant,))
    policy = _row_to_policy(row) if row else _default_policy(tenant)
    with _policy_lock:
        _policy_cache[tenant] = policy
    return policy


def cache_enabled_for(tenant_id: str, *, namespace: str = "") -> bool:
    if bypass_response_cache():
        return False
    tenant = str(tenant_id or "").strip()
    if not tenant:
        return False
    policy = load_policy(tenant)
    if not policy.enabled:
        return False
    if namespace == NAMESPACE_LLM:
        return bool(policy.llm_cache_enabled)
    if namespace == NAMESPACE_TOOL:
        return bool(policy.tool_cache_enabled)
    return True


def get_policy_payload(tenant_id: str) -> Dict[str, Any]:
    return load_policy(tenant_id).to_public()


def upsert_policy(
    tenant_id: str,
    *,
    enabled: Optional[bool] = None,
    llm_cache_enabled: Optional[bool] = None,
    tool_cache_enabled: Optional[bool] = None,
    semantic_enabled: Optional[bool] = None,
    similarity_threshold: Optional[float] = None,
    default_ttl_seconds: Optional[int] = None,
    max_entries: Optional[int] = None,
    cacheable_tools: Optional[Sequence[str]] = None,
    excluded_tools: Optional[Sequence[str]] = None,
) -> CachePolicy:
    tenant = str(tenant_id or "").strip()
    if not tenant:
        raise CacheError("tenant_id is required")
    found = get_db().fetchone("SELECT id FROM tenants WHERE id=?", (tenant,))
    if found is None:
        raise KeyError(tenant)
    current = load_policy(tenant)
    next_enabled = current.enabled if enabled is None else bool(enabled)
    next_llm = current.llm_cache_enabled if llm_cache_enabled is None else bool(llm_cache_enabled)
    next_tool = current.tool_cache_enabled if tool_cache_enabled is None else bool(tool_cache_enabled)
    next_semantic = current.semantic_enabled if semantic_enabled is None else bool(semantic_enabled)
    if similarity_threshold is None:
        next_threshold = float(current.similarity_threshold)
    else:
        next_threshold = _as_float(similarity_threshold, DEFAULT_SIMILARITY)
        if next_threshold < MIN_SIMILARITY or next_threshold > MAX_SIMILARITY:
            raise CacheError("similarity_threshold must be between 0.5 and 1.0")
    if default_ttl_seconds is None:
        next_ttl = int(current.default_ttl_seconds)
    else:
        next_ttl = _as_int(default_ttl_seconds, DEFAULT_TTL_SECONDS)
        if next_ttl < MIN_TTL_SECONDS or next_ttl > MAX_TTL_SECONDS:
            raise CacheError(f"default_ttl_seconds must be between {MIN_TTL_SECONDS} and {MAX_TTL_SECONDS}")
    if max_entries is None:
        next_max = int(current.max_entries)
    else:
        next_max = _as_int(max_entries, DEFAULT_MAX_ENTRIES)
        if next_max < MIN_MAX_ENTRIES or next_max > MAX_MAX_ENTRIES:
            raise CacheError(f"max_entries must be between {MIN_MAX_ENTRIES} and {MAX_MAX_ENTRIES}")
    next_cacheable = (
        list(current.cacheable_tools)
        if cacheable_tools is None
        else _parse_name_list(cacheable_tools, field_name="cacheable_tools")
    )
    next_excluded = (
        list(current.excluded_tools)
        if excluded_tools is None
        else _parse_name_list(excluded_tools, field_name="excluded_tools")
    )
    now = utcnow()
    with get_db().connect() as conn:
        conn.execute(
            """
            INSERT INTO tenant_cache_policies (
                tenant_id, enabled, llm_cache_enabled, tool_cache_enabled,
                semantic_enabled, similarity_threshold, default_ttl_seconds,
                max_entries, cacheable_tools_json, excluded_tools_json, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(tenant_id) DO UPDATE SET
                enabled=excluded.enabled,
                llm_cache_enabled=excluded.llm_cache_enabled,
                tool_cache_enabled=excluded.tool_cache_enabled,
                semantic_enabled=excluded.semantic_enabled,
                similarity_threshold=excluded.similarity_threshold,
                default_ttl_seconds=excluded.default_ttl_seconds,
                max_entries=excluded.max_entries,
                cacheable_tools_json=excluded.cacheable_tools_json,
                excluded_tools_json=excluded.excluded_tools_json,
                updated_at=excluded.updated_at
            """,
            (
                tenant,
                1 if next_enabled else 0,
                1 if next_llm else 0,
                1 if next_tool else 0,
                1 if next_semantic else 0,
                float(next_threshold),
                int(next_ttl),
                int(next_max),
                dumps(next_cacheable),
                dumps(next_excluded),
                now,
            ),
        )
    invalidate_policy_cache(tenant)
    return load_policy(tenant)


def _ensure_stats_row(conn: Any, tenant_id: str, namespace: str) -> None:
    conn.execute(
        """
        INSERT OR IGNORE INTO response_cache_stats (
            tenant_id, namespace, hits, misses, semantic_hits, evictions,
            estimated_cost_saved_usd, updated_at
        ) VALUES (?, ?, 0, 0, 0, 0, 0.0, ?)
        """,
        (tenant_id, namespace, utcnow()),
    )


def _bump_stats(
    tenant_id: str,
    namespace: str,
    *,
    hits: int = 0,
    misses: int = 0,
    semantic_hits: int = 0,
    evictions: int = 0,
    cost_saved: float = 0.0,
) -> None:
    now = utcnow()
    with get_db().connect() as conn:
        _ensure_stats_row(conn, tenant_id, namespace)
        conn.execute(
            """
            UPDATE response_cache_stats
            SET hits = hits + ?,
                misses = misses + ?,
                semantic_hits = semantic_hits + ?,
                evictions = evictions + ?,
                estimated_cost_saved_usd = estimated_cost_saved_usd + ?,
                updated_at = ?
            WHERE tenant_id=? AND namespace=?
            """,
            (
                int(hits),
                int(misses),
                int(semantic_hits),
                int(evictions),
                float(cost_saved or 0.0),
                now,
                tenant_id,
                namespace,
            ),
        )


def _record_run(status: str, *, cost_saved: float = 0.0) -> None:
    stats = current_run_cache_stats()
    if stats is not None:
        stats.record(status, cost_saved=cost_saved)


def _note_status(status: str, *, cost_saved: float = 0.0) -> None:
    _record_run(status, cost_saved=cost_saved)


def _record_cache_metric(result: str) -> None:
    try:
        from proagent_os.observability.prometheus import record_cache_event

        record_cache_event(result)
    except Exception:
        pass


def _prune_expired(conn: Any, tenant_id: str, *, namespace: str = "") -> int:
    now = utcnow()
    if namespace:
        cur = conn.execute(
            "DELETE FROM response_cache_entries WHERE tenant_id=? AND namespace=? AND expires_at<=?",
            (tenant_id, namespace, now),
        )
    else:
        cur = conn.execute(
            "DELETE FROM response_cache_entries WHERE tenant_id=? AND expires_at<=?",
            (tenant_id, now),
        )
    return int(cur.rowcount or 0)


def _evict_overflow(conn: Any, tenant_id: str, max_entries: int) -> int:
    row = conn.execute(
        "SELECT COUNT(*) AS n FROM response_cache_entries WHERE tenant_id=?",
        (tenant_id,),
    ).fetchone()
    count = int(row["n"] if row is not None else 0)
    overflow = count - int(max_entries)
    if overflow <= 0:
        return 0
    victims = conn.execute(
        """
        SELECT id FROM response_cache_entries
        WHERE tenant_id=?
        ORDER BY last_hit_at ASC, created_at ASC
        LIMIT ?
        """,
        (tenant_id, overflow),
    ).fetchall()
    ids = [str(item["id"]) for item in victims]
    if not ids:
        return 0
    placeholders = ",".join("?" for _ in ids)
    conn.execute(
        f"DELETE FROM response_cache_entries WHERE tenant_id=? AND id IN ({placeholders})",
        (tenant_id, *ids),
    )
    return len(ids)


def _dlp_prepare_for_store(tenant_id: str, query_text: str, payload: Any) -> Optional[Tuple[str, Any]]:
    """Redact cache rows when tenant DLP is on. ``block`` skips persistence."""
    try:
        from proagent_os.harness.dlp import (
            MODE_BLOCK,
            load_policy as load_dlp_policy,
            scan_text,
            scrub_value,
        )
    except Exception:
        return query_text, payload
    try:
        policy = load_dlp_policy(tenant_id)
    except Exception:
        logger.exception("dlp policy load failed tenant_id=%s", tenant_id)
        return query_text, payload
    if policy is None or not getattr(policy, "enabled", False):
        return query_text, payload
    try:
        query_matches = scan_text(query_text or "", policy=policy)
        payload_text = payload if isinstance(payload, str) else dumps(payload)
        payload_matches = scan_text(str(payload_text or ""), policy=policy)
    except Exception:
        logger.exception("dlp scan failed tenant_id=%s", tenant_id)
        return None
    matched = bool(query_matches) or bool(payload_matches)
    if matched and str(getattr(policy, "mode", "") or "") == MODE_BLOCK:
        return None
    try:
        scrubbed_query, _ = scrub_value(
            query_text,
            policy=policy,
            tenant_id=tenant_id,
            surface="",
            force_redact=True,
        )
        scrubbed_payload, _ = scrub_value(
            payload,
            policy=policy,
            tenant_id=tenant_id,
            surface="",
            force_redact=True,
        )
    except Exception:
        logger.exception("dlp cache scrub failed tenant_id=%s", tenant_id)
        return None
    return str(scrubbed_query or ""), scrubbed_payload


def _message_payload(message: Any) -> Dict[str, Any]:
    tool_calls = []
    for call in getattr(message, "tool_calls", None) or []:
        tool_calls.append(
            {
                "id": getattr(call, "id", "") or "",
                "name": getattr(call, "name", "") or "",
                "arguments": _canonical(getattr(call, "arguments", None) or {}),
            }
        )
    return {
        "role": getattr(message, "role", "") or "",
        "content": getattr(message, "content", None),
        "name": getattr(message, "name", None),
        "tool_call_id": getattr(message, "tool_call_id", None),
        "tool_calls": tool_calls,
    }


def llm_query_text(messages: Sequence[Any]) -> str:
    parts: List[str] = []
    for message in messages or []:
        content = getattr(message, "content", None)
        if isinstance(content, str) and content.strip():
            parts.append(content.strip())
    text = "\n".join(parts)
    if len(text) > MAX_QUERY_CHARS:
        return text[:MAX_QUERY_CHARS]
    return text


def llm_scope_key(
    *,
    model: str,
    role: str,
    tools: Any,
    provider: str = "",
    temperature: float = 0.2,
    response_format: Any = None,
    prompt_versions: Any = None,
) -> str:
    """Semantic candidate scope. Non-text request invariants stay exact."""
    material = canonical_json(
        {
            "model": str(model or ""),
            "provider": str(provider or ""),
            "role": str(role or ""),
            "tools": _canonical(tools or []),
            "temperature": float(temperature),
            "response_format": _canonical(response_format) if response_format is not None else None,
            "prompt_versions": _canonical(prompt_versions or {}),
        }
    )
    return sha256_hex(material)[:32]


def llm_exact_key(
    *,
    tenant_id: str,
    scope_key: str,
    model: str,
    provider: str,
    role: str,
    messages: Sequence[Any],
    tools: Any,
    temperature: float,
    response_format: Any,
    prompt_versions: Any,
) -> str:
    material = canonical_json(
        {
            "tenant_id": tenant_id,
            "namespace": NAMESPACE_LLM,
            "scope_key": scope_key,
            "model": str(model or ""),
            "provider": str(provider or ""),
            "role": str(role or ""),
            "messages": [_message_payload(message) for message in messages or []],
            "tools": _canonical(tools or []),
            "temperature": float(temperature),
            "response_format": _canonical(response_format) if response_format is not None else None,
            "prompt_versions": _canonical(prompt_versions or {}),
        }
    )
    return sha256_hex(material)


def tool_scope_key(tool_name: str, *, session_id: str = "") -> str:
    name = str(tool_name or "")
    if name == "memory_search":
        return f"{name}:{str(session_id or '')}"
    return name


def tool_exact_key(
    *,
    tenant_id: str,
    tool_name: str,
    arguments: Any,
    session_id: str = "",
) -> str:
    material = canonical_json(
        {
            "tenant_id": tenant_id,
            "namespace": NAMESPACE_TOOL,
            "scope_key": tool_scope_key(tool_name, session_id=session_id),
            "tool": str(tool_name or ""),
            "session_id": str(session_id or "") if str(tool_name or "") == "memory_search" else "",
            "arguments": _canonical(arguments or {}),
        }
    )
    return sha256_hex(material)


def tool_query_text(tool_name: str, arguments: Any) -> str:
    text = f"{tool_name} {canonical_json(arguments or {})}"
    if len(text) > MAX_QUERY_CHARS:
        return text[:MAX_QUERY_CHARS]
    return text


def current_prompt_versions() -> Dict[str, Any]:
    try:
        from proagent_os.harness.prompts import prompt_resolution_metadata, remembered_prompt_resolution
    except Exception:
        return {}
    out: Dict[str, Any] = {}
    for name in ("planner", "specialist", "replan_judge", "synthesizer", "judge"):
        meta = prompt_resolution_metadata(remembered_prompt_resolution(name))
        if meta:
            out[name] = meta
    return out


def _llm_model_and_provider(client: Any) -> Tuple[str, str]:
    model = str(getattr(client, "model", "") or "")
    provider = client.__class__.__name__ if client is not None else ""
    inner = getattr(client, "primary", None) or getattr(client, "default", None)
    if not model and inner is not None:
        model = str(getattr(inner, "model", "") or "")
    settings = get_settings()
    if not model:
        model = str(settings.llm_model or "")
    if not provider:
        provider = str(settings.llm_provider or "")
    return model, provider


def serialize_llm_response(response: Any) -> Dict[str, Any]:
    tool_calls = []
    for call in getattr(response, "tool_calls", None) or []:
        tool_calls.append(
            {
                "id": getattr(call, "id", "") or "",
                "name": getattr(call, "name", "") or "",
                "arguments": getattr(call, "arguments", None) or {},
                "raw_arguments": getattr(call, "raw_arguments", "") or "",
            }
        )
    usage = getattr(response, "usage", None) or {}
    return {
        "content": getattr(response, "content", None),
        "model": getattr(response, "model", "") or "",
        "usage": usage if isinstance(usage, dict) else {},
        "tool_calls": tool_calls,
        "cached_input_tokens": int(getattr(response, "cached_input_tokens", 0) or 0),
        "cache_write_tokens": int(getattr(response, "cache_write_tokens", 0) or 0),
    }


def deserialize_llm_response(payload: Any) -> Any:
    from proagent_os.llm.base import LLMResponse, ToolCall

    data = payload if isinstance(payload, dict) else {}
    calls = []
    for item in data.get("tool_calls") or []:
        if not isinstance(item, dict):
            continue
        calls.append(
            ToolCall(
                id=str(item.get("id") or ""),
                name=str(item.get("name") or ""),
                arguments=item.get("arguments") if isinstance(item.get("arguments"), dict) else {},
                raw_arguments=str(item.get("raw_arguments") or ""),
            )
        )
    usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
    return LLMResponse(
        content=data.get("content"),
        model=str(data.get("model") or "unknown"),
        usage=usage,
        tool_calls=calls,
        cached_input_tokens=int(data.get("cached_input_tokens") or 0),
        cache_write_tokens=int(data.get("cache_write_tokens") or 0),
    )


def estimate_response_cost_usd(response: Any, messages: Any = None) -> float:
    from proagent_os.metering import (
        estimate_llm_cost_usd,
        llm_token_quantity,
        normalize_provider_usage,
    )

    usage = getattr(response, "usage", None) or {}
    if not isinstance(usage, dict):
        usage = {}
    normalized = normalize_provider_usage(usage)
    prompt = int(normalized.get("prompt_tokens") or 0)
    completion = int(normalized.get("completion_tokens") or 0)
    if prompt == 0 and completion == 0:
        quantity = llm_token_quantity(response)
        prompt = quantity
    try:
        return float(
            estimate_llm_cost_usd(
                prompt,
                completion,
                usage=usage,
                cached_input_tokens=int(getattr(response, "cached_input_tokens", 0) or 0),
                cache_write_tokens=int(getattr(response, "cache_write_tokens", 0) or 0),
            )
        )
    except Exception:
        return 0.0


def _lookup_exact(
    tenant_id: str,
    namespace: str,
    exact_key: str,
) -> Optional[Dict[str, Any]]:
    row = get_db().fetchone(
        """
        SELECT * FROM response_cache_entries
        WHERE tenant_id=? AND namespace=? AND exact_key=?
        """,
        (tenant_id, namespace, exact_key),
    )
    if row is None:
        return None
    if _is_expired(str(row.get("expires_at") or "")):
        get_db().execute(
            "DELETE FROM response_cache_entries WHERE id=? AND tenant_id=?",
            (row["id"], tenant_id),
        )
        return None
    return row


def _semantic_candidates(
    tenant_id: str,
    namespace: str,
    scope_key: str,
    *,
    limit: int,
) -> List[Dict[str, Any]]:
    now = utcnow()
    return get_db().fetchall(
        """
        SELECT * FROM response_cache_entries
        WHERE tenant_id=? AND namespace=? AND scope_key=? AND expires_at>?
        ORDER BY created_at DESC
        LIMIT ?
        """,
        (tenant_id, namespace, scope_key, now, int(limit)),
    )


def _score_semantic(
    query_weights: Mapping[str, float],
    rows: Sequence[Mapping[str, Any]],
    threshold: float,
) -> Optional[Tuple[Dict[str, Any], float]]:
    best: Optional[Dict[str, Any]] = None
    best_score = 0.0
    for row in rows:
        weights = _weights_from_json(row.get("token_weights_json"))
        score = cosine_similarity(query_weights, weights)
        if score >= threshold and score > best_score:
            best = dict(row)
            best_score = score
    if best is None:
        return None
    return best, best_score


def _mark_hit(row: Mapping[str, Any]) -> None:
    now = utcnow()
    get_db().execute(
        """
        UPDATE response_cache_entries
        SET hit_count = hit_count + 1, last_hit_at=?
        WHERE id=? AND tenant_id=?
        """,
        (now, row["id"], row["tenant_id"]),
    )


def _payload_from_row(row: Mapping[str, Any]) -> Any:
    return loads(str(row.get("payload_json") or ""), None)


async def lookup_entry(
    *,
    tenant_id: str,
    namespace: str,
    exact_key: str,
    scope_key: str,
    query_text: str,
) -> CacheLookup:
    if bypass_response_cache():
        _note_status(CACHE_BYPASS)
        return CacheLookup(status=CACHE_BYPASS, namespace=namespace, scope_key=scope_key)
    if not cache_enabled_for(tenant_id, namespace=namespace):
        return CacheLookup(status=CACHE_BYPASS, namespace=namespace, scope_key=scope_key)
    policy = load_policy(tenant_id)
    exact = await asyncio.to_thread(_lookup_exact, tenant_id, namespace, exact_key)
    if exact is not None:
        await asyncio.to_thread(_mark_hit, exact)
        cost = float(exact.get("estimated_cost_usd") or 0.0)
        await asyncio.to_thread(
            _bump_stats, tenant_id, namespace, hits=1, cost_saved=cost
        )
        _note_status(CACHE_HIT, cost_saved=cost)
        _record_cache_metric("hit")
        return CacheLookup(
            status=CACHE_HIT,
            payload=_payload_from_row(exact),
            entry_id=str(exact.get("id") or ""),
            estimated_cost_usd=cost,
            namespace=namespace,
            scope_key=scope_key,
        )
    # Tool results identify resources (paths, URLs, filters, session memories).
    # Semantic matching stays LLM-only so near-duplicate arguments cannot
    # return a different file, URL, or session's private memories.
    if policy.semantic_enabled and query_text and namespace == NAMESPACE_LLM:
        settings = get_settings()
        limit = int(settings.response_cache_semantic_candidates or 200)
        rows = await asyncio.to_thread(
            _semantic_candidates, tenant_id, namespace, scope_key, limit=limit
        )
        query_weights = tokenize_features(query_text)
        scored = await asyncio.to_thread(
            _score_semantic, query_weights, rows, float(policy.similarity_threshold)
        )
        if scored is not None:
            row, score = scored
            await asyncio.to_thread(_mark_hit, row)
            cost = float(row.get("estimated_cost_usd") or 0.0)
            await asyncio.to_thread(
                _bump_stats, tenant_id, namespace, semantic_hits=1, cost_saved=cost
            )
            _note_status(CACHE_SEMANTIC_HIT, cost_saved=cost)
            _record_cache_metric("hit")
            return CacheLookup(
                status=CACHE_SEMANTIC_HIT,
                payload=_payload_from_row(row),
                entry_id=str(row.get("id") or ""),
                similarity=score,
                estimated_cost_usd=cost,
                namespace=namespace,
                scope_key=scope_key,
            )
    await asyncio.to_thread(_bump_stats, tenant_id, namespace, misses=1)
    _note_status(CACHE_MISS)
    _record_cache_metric("miss")
    return CacheLookup(status=CACHE_MISS, namespace=namespace, scope_key=scope_key)


def _store_entry_sync(
    *,
    tenant_id: str,
    namespace: str,
    exact_key: str,
    scope_key: str,
    query_text: str,
    payload: Any,
    estimated_cost_usd: float,
    ttl_seconds: int,
    max_entries: int,
) -> Optional[str]:
    prepared = _dlp_prepare_for_store(tenant_id, query_text, payload)
    if prepared is None:
        return None
    safe_query, safe_payload = prepared
    payload_json = dumps(safe_payload)
    if len(payload_json) > MAX_PAYLOAD_CHARS:
        return None
    weights = dict(tokenize_features(safe_query))
    now = utcnow()
    entry_id = new_id("cch")
    expires = _expires_at(ttl_seconds)
    evicted = 0
    with get_db().connect() as conn:
        _prune_expired(conn, tenant_id)
        existing = conn.execute(
            """
            SELECT id FROM response_cache_entries
            WHERE tenant_id=? AND namespace=? AND exact_key=?
            """,
            (tenant_id, namespace, exact_key),
        ).fetchone()
        if existing is not None:
            conn.execute(
                """
                UPDATE response_cache_entries
                SET scope_key=?, query_text=?, token_weights_json=?, payload_json=?,
                    estimated_cost_usd=?, last_hit_at=?, expires_at=?
                WHERE id=? AND tenant_id=?
                """,
                (
                    scope_key,
                    safe_query,
                    dumps(weights),
                    payload_json,
                    float(estimated_cost_usd or 0.0),
                    now,
                    expires,
                    existing["id"],
                    tenant_id,
                ),
            )
            entry_id = str(existing["id"])
        else:
            conn.execute(
                """
                INSERT INTO response_cache_entries (
                    id, tenant_id, namespace, exact_key, scope_key, query_text,
                    token_weights_json, payload_json, estimated_cost_usd, hit_count,
                    created_at, last_hit_at, expires_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?, ?, ?)
                """,
                (
                    entry_id,
                    tenant_id,
                    namespace,
                    exact_key,
                    scope_key,
                    safe_query,
                    dumps(weights),
                    payload_json,
                    float(estimated_cost_usd or 0.0),
                    now,
                    now,
                    expires,
                ),
            )
        evicted = _evict_overflow(conn, tenant_id, max_entries)
    if evicted:
        _bump_stats(tenant_id, namespace, evictions=evicted)
    return entry_id


async def store_entry(
    *,
    tenant_id: str,
    namespace: str,
    exact_key: str,
    scope_key: str,
    query_text: str,
    payload: Any,
    estimated_cost_usd: float = 0.0,
) -> Optional[str]:
    if bypass_response_cache() or not cache_enabled_for(tenant_id, namespace=namespace):
        return None
    policy = load_policy(tenant_id)
    return await asyncio.to_thread(
        _store_entry_sync,
        tenant_id=tenant_id,
        namespace=namespace,
        exact_key=exact_key,
        scope_key=scope_key,
        query_text=query_text,
        payload=payload,
        estimated_cost_usd=estimated_cost_usd,
        ttl_seconds=policy.default_ttl_seconds,
        max_entries=policy.max_entries,
    )


def llm_temperature_allows_cache(temperature: Any) -> bool:
    settings = get_settings()
    try:
        value = float(temperature)
    except (TypeError, ValueError):
        value = 0.2
    return value <= float(settings.response_cache_max_temperature)


async def lookup_llm_response(
    *,
    tenant_id: str,
    client: Any,
    role: str,
    messages: Sequence[Any],
    tools: Any = None,
    temperature: float = 0.2,
    response_format: Any = None,
) -> Optional[CacheLookup]:
    if not cache_enabled_for(tenant_id, namespace=NAMESPACE_LLM):
        if bypass_response_cache() and load_policy(tenant_id).enabled:
            _note_status(CACHE_BYPASS)
        return None
    if not llm_temperature_allows_cache(temperature):
        _note_status(CACHE_BYPASS)
        return None
    model, provider = _llm_model_and_provider(client)
    prompt_versions = current_prompt_versions()
    scope = llm_scope_key(
        model=model,
        role=role,
        tools=tools,
        provider=provider,
        temperature=temperature,
        response_format=response_format,
        prompt_versions=prompt_versions,
    )
    exact = llm_exact_key(
        tenant_id=tenant_id,
        scope_key=scope,
        model=model,
        provider=provider,
        role=role,
        messages=messages,
        tools=tools,
        temperature=temperature,
        response_format=response_format,
        prompt_versions=prompt_versions,
    )
    lookup = await lookup_entry(
        tenant_id=tenant_id,
        namespace=NAMESPACE_LLM,
        exact_key=exact,
        scope_key=scope,
        query_text=llm_query_text(messages),
    )
    if lookup.status in {CACHE_HIT, CACHE_SEMANTIC_HIT} and lookup.payload is not None:
        return lookup
    return lookup


async def store_llm_response(
    *,
    tenant_id: str,
    client: Any,
    role: str,
    messages: Sequence[Any],
    response: Any,
    tools: Any = None,
    temperature: float = 0.2,
    response_format: Any = None,
) -> Optional[str]:
    if not cache_enabled_for(tenant_id, namespace=NAMESPACE_LLM):
        return None
    if not llm_temperature_allows_cache(temperature):
        return None
    model, provider = _llm_model_and_provider(client)
    prompt_versions = current_prompt_versions()
    scope = llm_scope_key(
        model=model,
        role=role,
        tools=tools,
        provider=provider,
        temperature=temperature,
        response_format=response_format,
        prompt_versions=prompt_versions,
    )
    exact = llm_exact_key(
        tenant_id=tenant_id,
        scope_key=scope,
        model=model,
        provider=provider,
        role=role,
        messages=messages,
        tools=tools,
        temperature=temperature,
        response_format=response_format,
        prompt_versions=prompt_versions,
    )
    return await store_entry(
        tenant_id=tenant_id,
        namespace=NAMESPACE_LLM,
        exact_key=exact,
        scope_key=scope,
        query_text=llm_query_text(messages),
        payload=serialize_llm_response(response),
        estimated_cost_usd=estimate_response_cost_usd(response, messages),
    )


def _tool_is_read_only(tool: Any, name: str) -> bool:
    if tool is not None and bool(getattr(tool, "read_only", False)):
        return True
    return name in DEFAULT_READ_ONLY_TOOLS


def tool_is_cacheable(
    *,
    tenant_id: str,
    tool_name: str,
    tool: Any = None,
) -> bool:
    name = str(tool_name or "").strip()
    if not name:
        return False
    if not cache_enabled_for(tenant_id, namespace=NAMESPACE_TOOL):
        return False
    policy = load_policy(tenant_id)
    excluded = {item for item in policy.excluded_tools}
    if name in excluded or name in DEFAULT_TOOL_DENYLIST:
        return False
    if name.startswith("mcp_") and name not in set(policy.cacheable_tools):
        return False
    try:
        from proagent_os.professional.tools.approval import tool_requires_approval_for_tenant

        if tool_requires_approval_for_tenant(tool, tenant_id):
            return False
    except Exception:
        if tool is not None and bool(getattr(tool, "requires_human_approval", False)):
            return False
    if tool is not None and bool(getattr(tool, "requires_human_approval", False)):
        return False
    if tool is not None and bool(getattr(tool, "requires_human_approval_base", False)):
        return False
    allowed = list(policy.cacheable_tools)
    if allowed:
        return name in set(allowed) and _tool_is_read_only(tool, name)
    return _tool_is_read_only(tool, name)


async def lookup_tool_result(
    *,
    tenant_id: str,
    tool_name: str,
    arguments: Any,
    tool: Any = None,
    session_id: str = "",
) -> Optional[CacheLookup]:
    if not tool_is_cacheable(tenant_id=tenant_id, tool_name=tool_name, tool=tool):
        if bypass_response_cache() and load_policy(tenant_id).enabled:
            _note_status(CACHE_BYPASS)
        return None
    exact = tool_exact_key(
        tenant_id=tenant_id,
        tool_name=tool_name,
        arguments=arguments,
        session_id=session_id,
    )
    return await lookup_entry(
        tenant_id=tenant_id,
        namespace=NAMESPACE_TOOL,
        exact_key=exact,
        scope_key=tool_scope_key(tool_name, session_id=session_id),
        query_text=tool_query_text(tool_name, arguments),
    )


async def store_tool_result(
    *,
    tenant_id: str,
    tool_name: str,
    arguments: Any,
    result: Any,
    tool: Any = None,
    session_id: str = "",
) -> Optional[str]:
    if not tool_is_cacheable(tenant_id=tenant_id, tool_name=tool_name, tool=tool):
        return None
    if result is None or not bool(getattr(result, "ok", False)):
        return None
    exact = tool_exact_key(
        tenant_id=tenant_id,
        tool_name=tool_name,
        arguments=arguments,
        session_id=session_id,
    )
    payload = {
        "ok": bool(getattr(result, "ok", False)),
        "output": getattr(result, "output", None),
        "error": getattr(result, "error", None),
    }
    return await store_entry(
        tenant_id=tenant_id,
        namespace=NAMESPACE_TOOL,
        exact_key=exact,
        scope_key=tool_scope_key(tool_name, session_id=session_id),
        query_text=tool_query_text(tool_name, arguments),
        payload=payload,
        estimated_cost_usd=0.0,
    )


def tool_result_from_payload(payload: Any) -> Any:
    from proagent_os.professional.tools.base import ToolResult

    data = payload if isinstance(payload, dict) else {}
    return ToolResult(
        ok=bool(data.get("ok")),
        output=data.get("output"),
        error=data.get("error"),
    )


def _preview_text(value: Any) -> str:
    if isinstance(value, str):
        text = value
    else:
        try:
            text = dumps(value)
        except Exception:
            text = str(value)
    text = text.replace("\n", " ").strip()
    if len(text) > PREVIEW_CHARS:
        return text[: PREVIEW_CHARS - 3] + "..."
    return text


def _public_entry(row: Mapping[str, Any], *, tenant_id: str) -> Dict[str, Any]:
    payload = loads(str(row.get("payload_json") or ""), None)
    preview_source: Any = payload
    if isinstance(payload, dict):
        preview_source = payload.get("content") or payload.get("output") or payload
    preview = _preview_text(preview_source)
    query_preview = _preview_text(row.get("query_text") or "")
    try:
        from proagent_os.harness.dlp import scrub_tool_output

        preview = str(scrub_tool_output(preview, tenant_id=tenant_id) or preview)
        query_preview = str(scrub_tool_output(query_preview, tenant_id=tenant_id) or query_preview)
    except Exception:
        pass
    return {
        "id": str(row.get("id") or ""),
        "tenant_id": str(row.get("tenant_id") or ""),
        "namespace": str(row.get("namespace") or ""),
        "scope_key": str(row.get("scope_key") or ""),
        "exact_key": str(row.get("exact_key") or "")[:16],
        "query_preview": query_preview,
        "payload_preview": preview,
        "estimated_cost_usd": float(row.get("estimated_cost_usd") or 0.0),
        "hit_count": int(row.get("hit_count") or 0),
        "created_at": str(row.get("created_at") or ""),
        "last_hit_at": str(row.get("last_hit_at") or ""),
        "expires_at": str(row.get("expires_at") or ""),
    }


def list_entries(
    tenant_id: str,
    *,
    namespace: str = "",
    scope_key: str = "",
    limit: int = DEFAULT_LIST_LIMIT,
    offset: int = 0,
) -> Dict[str, Any]:
    tenant = str(tenant_id or "").strip()
    ns = str(namespace or "").strip()
    if ns and ns not in VALID_NAMESPACES:
        raise CacheError("namespace must be llm or tool")
    limit_n = _clamp_int(limit, default=DEFAULT_LIST_LIMIT, minimum=1, maximum=MAX_LIST_LIMIT)
    offset_n = max(0, _as_int(offset, 0))
    now = utcnow()
    clauses = ["tenant_id=?", "expires_at>?"]
    params: List[Any] = [tenant, now]
    if ns:
        clauses.append("namespace=?")
        params.append(ns)
    if scope_key:
        clauses.append("scope_key=?")
        params.append(str(scope_key))
    where = " AND ".join(clauses)
    total_row = get_db().fetchone(
        f"SELECT COUNT(*) AS n FROM response_cache_entries WHERE {where}",
        tuple(params),
    )
    rows = get_db().fetchall(
        f"""
        SELECT * FROM response_cache_entries
        WHERE {where}
        ORDER BY created_at DESC
        LIMIT ? OFFSET ?
        """,
        tuple(params + [limit_n, offset_n]),
    )
    return {
        "items": [_public_entry(row, tenant_id=tenant) for row in rows],
        "total": int((total_row or {}).get("n") or 0),
        "limit": limit_n,
        "offset": offset_n,
    }


def delete_entry(tenant_id: str, entry_id: str) -> Dict[str, Any]:
    tenant = str(tenant_id or "").strip()
    eid = str(entry_id or "").strip()
    row = get_db().fetchone(
        "SELECT id, namespace FROM response_cache_entries WHERE id=? AND tenant_id=?",
        (eid, tenant),
    )
    if row is None:
        raise CacheNotFound(eid)
    get_db().execute(
        "DELETE FROM response_cache_entries WHERE id=? AND tenant_id=?",
        (eid, tenant),
    )
    return {"id": eid, "deleted": True, "namespace": str(row.get("namespace") or "")}


def invalidate_entries(
    tenant_id: str,
    *,
    namespace: str = "",
    scope_key: str = "",
) -> Dict[str, Any]:
    tenant = str(tenant_id or "").strip()
    ns = str(namespace or "").strip()
    if ns and ns not in VALID_NAMESPACES:
        raise CacheError("namespace must be llm or tool")
    clauses = ["tenant_id=?"]
    params: List[Any] = [tenant]
    if ns:
        clauses.append("namespace=?")
        params.append(ns)
    if scope_key:
        clauses.append("scope_key=?")
        params.append(str(scope_key))
    where = " AND ".join(clauses)
    with get_db().connect() as conn:
        cur = conn.execute(f"DELETE FROM response_cache_entries WHERE {where}", tuple(params))
        deleted = int(cur.rowcount or 0)
    return {
        "deleted": deleted,
        "namespace": ns or None,
        "scope_key": str(scope_key or "") or None,
    }


def _namespace_stats(tenant_id: str, namespace: str) -> Dict[str, Any]:
    row = get_db().fetchone(
        "SELECT * FROM response_cache_stats WHERE tenant_id=? AND namespace=?",
        (tenant_id, namespace),
    )
    hits = int((row or {}).get("hits") or 0)
    misses = int((row or {}).get("misses") or 0)
    semantic_hits = int((row or {}).get("semantic_hits") or 0)
    lookups = hits + misses + semantic_hits
    hit_rate = float(hits + semantic_hits) / float(lookups) if lookups else 0.0
    active = get_db().fetchone(
        """
        SELECT COUNT(*) AS n FROM response_cache_entries
        WHERE tenant_id=? AND namespace=? AND expires_at>?
        """,
        (tenant_id, namespace, utcnow()),
    )
    return {
        "namespace": namespace,
        "hits": hits,
        "misses": misses,
        "semantic_hits": semantic_hits,
        "evictions": int((row or {}).get("evictions") or 0),
        "hit_rate": round(hit_rate, 6),
        "active_entries": int((active or {}).get("n") or 0),
        "estimated_cost_saved_usd": round(float((row or {}).get("estimated_cost_saved_usd") or 0.0), 8),
    }


def get_stats_payload(tenant_id: str) -> Dict[str, Any]:
    tenant = str(tenant_id or "").strip()
    llm = _namespace_stats(tenant, NAMESPACE_LLM)
    tool = _namespace_stats(tenant, NAMESPACE_TOOL)
    hits = llm["hits"] + tool["hits"]
    misses = llm["misses"] + tool["misses"]
    semantic_hits = llm["semantic_hits"] + tool["semantic_hits"]
    lookups = hits + misses + semantic_hits
    hit_rate = float(hits + semantic_hits) / float(lookups) if lookups else 0.0
    return {
        "tenant_id": tenant,
        "hits": hits,
        "misses": misses,
        "semantic_hits": semantic_hits,
        "evictions": llm["evictions"] + tool["evictions"],
        "hit_rate": round(hit_rate, 6),
        "active_entries": llm["active_entries"] + tool["active_entries"],
        "estimated_cost_saved_usd": round(
            llm["estimated_cost_saved_usd"] + tool["estimated_cost_saved_usd"], 8
        ),
        "namespaces": {"llm": llm, "tool": tool},
    }


def attach_run_cache_metadata(payload: Dict[str, Any]) -> Dict[str, Any]:
    stats = current_run_cache_stats()
    if stats is None:
        return payload
    if not (stats.hits or stats.misses or stats.semantic_hits or stats.bypass):
        return payload
    payload["cache"] = stats.to_public()
    return payload


def cache_header_for_result(result: Mapping[str, Any]) -> Optional[str]:
    cache = result.get("cache") if isinstance(result, Mapping) else None
    if isinstance(cache, dict) and cache.get("status"):
        return str(cache["status"])
    stats = current_run_cache_stats()
    if stats is None:
        return None
    if stats.hits or stats.misses or stats.semantic_hits or stats.bypass:
        return stats.header_value()
    return None
