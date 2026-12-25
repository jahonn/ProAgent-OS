"""Named scoped tenant API keys with hash-only storage and grace-period rotation.

The primary ``tenants.api_key`` secret is unchanged. These rows are extra
credentials: the raw value is shown once, and SQLite stores a SHA-256 hex
digest plus a short display prefix. Lookup hashes the presented secret and
compares the stored digest with ``hmac.compare_digest``.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
import secrets
import sqlite3
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence

from proagent_os.db import get_db, new_id, utcnow
from proagent_os.rbac import KNOWN_PERMISSION_VALUES, role_permission_values

logger = logging.getLogger("proagent.tenant_api_keys")

SCOPED_KEY_PREFIX = "sk_"
DISPLAY_PREFIX_LEN = 12
MAX_GRACE_PERIOD_S = 7 * 24 * 60 * 60
MAX_NAME_LEN = 80
MAX_TTL_S = 365 * 24 * 60 * 60


class TenantApiKeyError(ValueError):
    """Invalid create, rotate, or scope payload."""


def hash_api_key(raw: str) -> str:
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def mint_scoped_api_key() -> str:
    return f"{SCOPED_KEY_PREFIX}{secrets.token_urlsafe(24)}"


def display_prefix(raw: str) -> str:
    if not raw:
        return ""
    return raw[:DISPLAY_PREFIX_LEN]


def parse_iso(value: str | None) -> Optional[datetime]:
    text = (value or "").strip()
    if not text:
        return None
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError as exc:
        raise TenantApiKeyError("expires_at must be an ISO-8601 timestamp") from exc
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _parse_iso_lenient(value: str | None) -> Optional[datetime]:
    try:
        return parse_iso(value)
    except TenantApiKeyError:
        return None


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _iso(moment: datetime) -> str:
    return moment.astimezone(timezone.utc).isoformat()


def key_status(row: Mapping[str, Any], *, now: Optional[datetime] = None) -> str:
    if row.get("revoked_at"):
        return "revoked"
    expires = _parse_iso_lenient(str(row.get("expires_at") or "") or None)
    current = now or _now()
    if expires is not None and expires <= current:
        return "expired"
    return "active"


def key_is_usable(row: Mapping[str, Any], *, now: Optional[datetime] = None) -> bool:
    return key_status(row, now=now) == "active"


def parse_scopes(raw: Any) -> List[str]:
    if isinstance(raw, list):
        values = raw
    elif isinstance(raw, str):
        try:
            loaded = json.loads(raw or "[]")
        except json.JSONDecodeError as exc:
            raise TenantApiKeyError("scopes must be a JSON list of permission strings") from exc
        if not isinstance(loaded, list):
            raise TenantApiKeyError("scopes must be a JSON list of permission strings")
        values = loaded
    else:
        raise TenantApiKeyError("scopes must be a JSON list of permission strings")
    scopes: List[str] = []
    seen = set()
    for item in values:
        if not isinstance(item, str) or not item.strip():
            raise TenantApiKeyError("scopes must be a JSON list of permission strings")
        value = item.strip()
        if value in seen:
            continue
        seen.add(value)
        scopes.append(value)
    return scopes


def normalize_scopes(scopes: Sequence[str] | None) -> List[str]:
    parsed = parse_scopes(list(scopes or []))
    if not parsed:
        raise TenantApiKeyError("scopes must be a non-empty list of known permissions")
    unknown = [value for value in parsed if value not in KNOWN_PERMISSION_VALUES]
    if unknown:
        raise TenantApiKeyError(f"unknown scopes: {', '.join(unknown)}")
    return parsed


def caller_grantable_scopes(principal: Mapping[str, Any]) -> frozenset[str]:
    """Permissions this principal may put on a scoped key."""
    allowed = set(role_permission_values(str(principal.get("role") or "")))
    scopes = principal.get("scopes")
    if scopes is not None:
        allowed &= {str(item) for item in scopes}
    return frozenset(allowed)


def assert_scopes_allowed(principal: Mapping[str, Any], scopes: Sequence[str]) -> List[str]:
    normalized = normalize_scopes(scopes)
    grantable = caller_grantable_scopes(principal)
    extra = [value for value in normalized if value not in grantable]
    if extra:
        raise PermissionError(
            "cannot grant scopes the caller does not hold: " + ", ".join(extra)
        )
    return normalized


def clamp_grace_period_s(value: Any) -> int:
    try:
        seconds = int(value)
    except (TypeError, ValueError) as exc:
        raise TenantApiKeyError("grace_period_s must be an integer") from exc
    if seconds < 0:
        return 0
    if seconds > MAX_GRACE_PERIOD_S:
        return MAX_GRACE_PERIOD_S
    return seconds


def resolve_expiry(*, ttl_s: Any = None, expires_at: Any = None) -> Optional[str]:
    if ttl_s is not None and expires_at not in (None, ""):
        raise TenantApiKeyError("provide ttl_s or expires_at, not both")
    if ttl_s is not None:
        try:
            seconds = int(ttl_s)
        except (TypeError, ValueError) as exc:
            raise TenantApiKeyError("ttl_s must be an integer") from exc
        if seconds <= 0:
            raise TenantApiKeyError("ttl_s must be > 0")
        if seconds > MAX_TTL_S:
            raise TenantApiKeyError(f"ttl_s must be <= {MAX_TTL_S}")
        return _iso(_now() + timedelta(seconds=seconds))
    if expires_at in (None, ""):
        return None
    parsed = parse_iso(str(expires_at))
    if parsed is None:
        return None
    if parsed <= _now():
        raise TenantApiKeyError("expires_at must be in the future")
    return _iso(parsed)


def normalize_name(name: Any) -> str:
    text = str(name or "").strip()
    if not text:
        raise TenantApiKeyError("name is required")
    if len(text) > MAX_NAME_LEN:
        raise TenantApiKeyError(f"name must be <= {MAX_NAME_LEN} characters")
    return text


def public_key_record(row: Mapping[str, Any]) -> Dict[str, Any]:
    scopes = parse_scopes(row.get("scopes_json") or "[]")
    return {
        "id": str(row.get("id") or ""),
        "tenant_id": str(row.get("tenant_id") or ""),
        "name": str(row.get("name") or ""),
        "key_prefix": str(row.get("key_prefix") or ""),
        "scopes": scopes,
        "status": key_status(row),
        "created_at": str(row.get("created_at") or ""),
        "expires_at": row.get("expires_at") or None,
        "revoked_at": row.get("revoked_at") or None,
        "last_used_at": row.get("last_used_at") or None,
        "rotated_from_key_id": row.get("rotated_from_key_id") or None,
    }


def lookup_scoped_key(raw: str) -> Optional[Dict[str, Any]]:
    """Return the matching row after a SHA-256 lookup and constant-time compare."""
    if not raw:
        return None
    digest = hash_api_key(raw)
    row = get_db().fetchone("SELECT * FROM tenant_api_keys WHERE key_hash=?", (digest,))
    if row is None:
        return None
    stored = str(row.get("key_hash") or "")
    if not stored or not hmac.compare_digest(stored, digest):
        return None
    return row


def lookup_usable_scoped_key(raw: str) -> Optional[Dict[str, Any]]:
    row = lookup_scoped_key(raw)
    if row is None or not key_is_usable(row):
        return None
    return row


def touch_last_used(key_id: str) -> None:
    """Best-effort last-used stamp. A read-only database must not fail auth."""
    try:
        get_db().execute(
            "UPDATE tenant_api_keys SET last_used_at=? WHERE id=?",
            (utcnow(), key_id),
        )
    except sqlite3.Error:
        logger.debug("tenant_api_key last_used_at update skipped key_id=%s", key_id)
    except Exception:
        logger.debug("tenant_api_key last_used_at update skipped key_id=%s", key_id)


def list_tenant_keys(tenant_id: str) -> List[Dict[str, Any]]:
    rows = get_db().fetchall(
        "SELECT * FROM tenant_api_keys WHERE tenant_id=? ORDER BY created_at DESC, id DESC",
        (tenant_id,),
    )
    return [public_key_record(row) for row in rows]


def get_tenant_key(tenant_id: str, key_id: str) -> Optional[Dict[str, Any]]:
    return get_db().fetchone(
        "SELECT * FROM tenant_api_keys WHERE id=? AND tenant_id=?",
        (key_id, tenant_id),
    )


def create_tenant_key(
    tenant_id: str,
    *,
    name: str,
    scopes: Sequence[str],
    ttl_s: Any = None,
    expires_at: Any = None,
    rotated_from_key_id: Optional[str] = None,
) -> Dict[str, Any]:
    raw = mint_scoped_api_key()
    key_id = new_id("tak")
    created_at = utcnow()
    expiry = resolve_expiry(ttl_s=ttl_s, expires_at=expires_at)
    record = {
        "id": key_id,
        "tenant_id": tenant_id,
        "name": normalize_name(name),
        "key_prefix": display_prefix(raw),
        "key_hash": hash_api_key(raw),
        "scopes_json": json.dumps(list(scopes), ensure_ascii=False),
        "created_at": created_at,
        "expires_at": expiry,
        "revoked_at": None,
        "last_used_at": None,
        "rotated_from_key_id": rotated_from_key_id,
    }
    get_db().insert("tenant_api_keys", record)
    public = public_key_record(record)
    public["api_key"] = raw
    return public


def revoke_tenant_key_row(tenant_id: str, key_id: str) -> Dict[str, Any]:
    row = get_tenant_key(tenant_id, key_id)
    if row is None:
        raise KeyError(key_id)
    now = utcnow()
    if not row.get("revoked_at"):
        get_db().execute(
            "UPDATE tenant_api_keys SET revoked_at=? WHERE id=? AND tenant_id=?",
            (now, key_id, tenant_id),
        )
        row = get_tenant_key(tenant_id, key_id) or row
        row["revoked_at"] = now
    return public_key_record(row)


def rotate_tenant_key_row(
    tenant_id: str,
    key_id: str,
    *,
    grace_period_s: int = 0,
    name: Optional[str] = None,
    scopes: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    row = get_tenant_key(tenant_id, key_id)
    if row is None:
        raise KeyError(key_id)
    if row.get("revoked_at"):
        raise TenantApiKeyError("cannot rotate a revoked key")
    if key_status(row) == "expired":
        raise TenantApiKeyError("cannot rotate an expired key")
    grace = clamp_grace_period_s(grace_period_s)
    current_scopes = parse_scopes(row.get("scopes_json") or "[]")
    next_scopes = list(scopes) if scopes is not None else current_scopes
    next_name = normalize_name(name) if name is not None else str(row.get("name") or "")
    created = create_tenant_key(
        tenant_id,
        name=next_name,
        scopes=next_scopes,
        rotated_from_key_id=key_id,
    )
    now_dt = _now()
    now = _iso(now_dt)
    if grace == 0:
        get_db().execute(
            "UPDATE tenant_api_keys SET revoked_at=? WHERE id=? AND tenant_id=?",
            (now, key_id, tenant_id),
        )
    else:
        grace_deadline = now_dt + timedelta(seconds=grace)
        existing_raw = str(row.get("expires_at") or "").strip()
        existing_expires = _parse_iso_lenient(existing_raw or None)
        if existing_expires is not None and existing_expires <= grace_deadline:
            expires = existing_raw
        else:
            expires = _iso(grace_deadline)
        get_db().execute(
            "UPDATE tenant_api_keys SET expires_at=? WHERE id=? AND tenant_id=?",
            (expires, key_id, tenant_id),
        )
    previous = get_tenant_key(tenant_id, key_id) or row
    created["previous"] = public_key_record(previous)
    created["grace_period_s"] = grace
    created["rotated_from_key_id"] = key_id
    return created


def hashes_equal(left: str, right: str) -> bool:
    if not left or not right or len(left) != len(right):
        return False
    return hmac.compare_digest(left, right)


def iter_known_permissions() -> Iterable[str]:
    return sorted(KNOWN_PERMISSION_VALUES)
