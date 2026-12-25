"""Stripe-style ``Idempotency-Key`` store for ``POST /api/v1/tasks``.

A client that retries after a timeout or a gateway 502 can send the same
key. The first caller claims ``(tenant_id, key)`` as ``in_progress``, runs
the orchestrator once, then stores the public JSON response. A later
identical request replays that payload and does not call the LLM or tools.
A different payload, or a still-running claim, returns HTTP 409. An
unhandled exception before a response is produced deletes the claim so the
same key can be retried.

Omitting the header does no extra database I/O. Keys are scoped to the
authenticated tenant. TTL is ``PROAGENT_IDEMPOTENCY_TTL_S`` (default 86400,
clamped to ``[60, 604800]``). See ``docs/ARCHITECTURE.md``.
"""

from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, Mapping, Optional

from proagent_os.config import get_settings
from proagent_os.db import dumps, get_db, loads, utcnow
from proagent_os.harness.replay import redact_secrets

logger = logging.getLogger("proagent.idempotency")

STATUS_IN_PROGRESS = "in_progress"
STATUS_COMPLETED = "completed"

DEFAULT_IDEMPOTENCY_TTL_S = 86400
MIN_IDEMPOTENCY_TTL_S = 60
MAX_IDEMPOTENCY_TTL_S = 604800
MAX_IDEMPOTENCY_KEY_LEN = 255

CONFLICT_PAYLOAD_DETAIL = (
    "Idempotency-Key already used with a different request payload"
)
CONFLICT_IN_PROGRESS_DETAIL = (
    "A request with this Idempotency-Key is already in progress"
)
INVALID_KEY_DETAIL = (
    "Idempotency-Key must be 1..255 printable ASCII characters"
)


class IdempotencyKeyError(ValueError):
    """The supplied Idempotency-Key is empty, too long, or not printable ASCII."""


class IdempotencyConflict(Exception):
    """The key is already claimed with a different payload or is still running."""

    def __init__(self, detail: str) -> None:
        self.detail = detail
        super().__init__(detail)


@dataclass(frozen=True)
class IdempotencyClaim:
    """Outcome of an atomic claim for ``(tenant_id, key)``."""

    owned: bool
    replayed: bool
    key: str
    http_status: int = 200
    response: Optional[Dict[str, Any]] = None


def resolve_idempotency_ttl_s(ttl_s: Optional[int] = None) -> int:
    """Return a usable TTL. Explicit ``ttl_s`` wins; else settings / default."""
    if ttl_s is not None:
        return _clamp_ttl(ttl_s)
    raw: Any = DEFAULT_IDEMPOTENCY_TTL_S
    try:
        raw = get_settings().idempotency_ttl_s
    except Exception:
        raw = DEFAULT_IDEMPOTENCY_TTL_S
    return _clamp_ttl(raw)


def _clamp_ttl(value: Any) -> int:
    if value is None or value == "":
        return DEFAULT_IDEMPOTENCY_TTL_S
    if isinstance(value, bool):
        return DEFAULT_IDEMPOTENCY_TTL_S
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        try:
            parsed = int(float(value))
        except (TypeError, ValueError):
            return DEFAULT_IDEMPOTENCY_TTL_S
    if parsed < MIN_IDEMPOTENCY_TTL_S:
        return MIN_IDEMPOTENCY_TTL_S
    if parsed > MAX_IDEMPOTENCY_TTL_S:
        return MAX_IDEMPOTENCY_TTL_S
    return parsed


def validate_idempotency_key(raw: Optional[str]) -> str:
    """Strip and validate a client-supplied key.

    The value must be 1..255 printable ASCII characters after stripping
    leading and trailing whitespace. Control characters and newlines are
    rejected.
    """
    if raw is None:
        raise IdempotencyKeyError(INVALID_KEY_DETAIL)
    key = str(raw).strip()
    if not key or len(key) > MAX_IDEMPOTENCY_KEY_LEN:
        raise IdempotencyKeyError(INVALID_KEY_DETAIL)
    for char in key:
        code = ord(char)
        if code < 32 or code > 126:
            raise IdempotencyKeyError(INVALID_KEY_DETAIL)
    return key


def canonical_request_payload(
    *,
    input_text: str,
    conversation_id: Optional[str],
    session_id: Optional[str],
    output_schema: Optional[Mapping[str, Any]],
    output_schema_name: Optional[str],
    background: bool = False,
) -> Dict[str, Any]:
    """Normalized create-task fields that participate in the request hash."""
    schema = dict(output_schema) if isinstance(output_schema, Mapping) else None
    name = output_schema_name if schema is not None else None
    if isinstance(name, str):
        name = name or None
    return {
        "input": input_text,
        "conversation_id": conversation_id,
        "session_id": session_id,
        "output_schema": schema,
        "output_schema_name": name,
        "background": bool(background),
    }


def hash_request_payload(payload: Mapping[str, Any]) -> str:
    """SHA-256 hex digest of canonical JSON for ``payload``."""
    canonical = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        default=str,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def hash_create_request(
    *,
    input_text: str,
    conversation_id: Optional[str],
    session_id: Optional[str],
    output_schema: Optional[Mapping[str, Any]],
    output_schema_name: Optional[str],
    background: bool = False,
) -> str:
    return hash_request_payload(
        canonical_request_payload(
            input_text=input_text,
            conversation_id=conversation_id,
            session_id=session_id,
            output_schema=output_schema,
            output_schema_name=output_schema_name,
            background=background,
        )
    )


def public_idempotent_payload(result: Mapping[str, Any]) -> Dict[str, Any]:
    """Secret-redacted copy of the create-task response body."""
    redacted = redact_secrets(dict(result))
    if isinstance(redacted, dict):
        return redacted
    return dict(result)


def _iso_after(seconds: int, *, now: Optional[datetime] = None) -> str:
    moment = now or datetime.now(timezone.utc)
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    else:
        moment = moment.astimezone(timezone.utc)
    return (moment + timedelta(seconds=seconds)).isoformat()


def _row_expired(expires_at: str, now_iso: str) -> bool:
    text = (expires_at or "").strip()
    if not text:
        return True
    return text <= now_iso


def claim_idempotency_key(
    tenant_id: str,
    key: str,
    request_hash: str,
    *,
    ttl_s: Optional[int] = None,
    now: Optional[str] = None,
) -> IdempotencyClaim:
    """Atomically claim ``(tenant_id, key)`` or return the stored outcome.

    Expired rows for this key are deleted first. ``INSERT OR IGNORE`` then
    decides ownership. A live row with a different hash or ``in_progress``
    status raises :class:`IdempotencyConflict`. A completed row is replayed.
    """
    now_iso = now or utcnow()
    ttl = resolve_idempotency_ttl_s(ttl_s)
    expires_at = _iso_after(ttl)
    db = get_db()
    with db.connect() as conn:
        conn.execute("PRAGMA busy_timeout = 5000")
        conn.execute("BEGIN IMMEDIATE")
        conn.execute(
            """
            DELETE FROM task_idempotency_keys
            WHERE tenant_id=? AND idempotency_key=? AND expires_at<=?
            """,
            (tenant_id, key, now_iso),
        )
        # Opportunistic cleanup of other expired rows. The expires_at index
        # keeps this bounded to the expired slice.
        conn.execute(
            "DELETE FROM task_idempotency_keys WHERE expires_at<=?",
            (now_iso,),
        )
        cur = conn.execute(
            """
            INSERT OR IGNORE INTO task_idempotency_keys (
                tenant_id, idempotency_key, request_hash, status, task_id,
                http_status, response_json, created_at, updated_at, expires_at
            ) VALUES (?, ?, ?, ?, '', 200, '', ?, ?, ?)
            """,
            (
                tenant_id,
                key,
                request_hash,
                STATUS_IN_PROGRESS,
                now_iso,
                now_iso,
                expires_at,
            ),
        )
        if cur.rowcount == 1:
            logger.info(
                "idempotency_claimed tenant_id=%s key_len=%s",
                tenant_id,
                len(key),
            )
            return IdempotencyClaim(owned=True, replayed=False, key=key)

        row = conn.execute(
            """
            SELECT request_hash, status, task_id, http_status, response_json, expires_at
            FROM task_idempotency_keys
            WHERE tenant_id=? AND idempotency_key=?
            """,
            (tenant_id, key),
        ).fetchone()
        if row is None:
            raise RuntimeError("idempotency claim lost the inserted row")
        existing = dict(row)
        if _row_expired(str(existing.get("expires_at") or ""), now_iso):
            # Lost a race with expiry cleanup; treat as a conflict so the
            # client retries rather than double-running.
            raise IdempotencyConflict(CONFLICT_IN_PROGRESS_DETAIL)
        if str(existing.get("request_hash") or "") != request_hash:
            raise IdempotencyConflict(CONFLICT_PAYLOAD_DETAIL)
        status = str(existing.get("status") or "")
        if status == STATUS_IN_PROGRESS:
            raise IdempotencyConflict(CONFLICT_IN_PROGRESS_DETAIL)
        if status != STATUS_COMPLETED:
            raise IdempotencyConflict(CONFLICT_IN_PROGRESS_DETAIL)
        stored = loads(str(existing.get("response_json") or ""), {})
        if not isinstance(stored, dict):
            stored = {}
        http_status = int(existing.get("http_status") or 200)
        logger.info(
            "idempotency_replayed tenant_id=%s task_id=%s",
            tenant_id,
            existing.get("task_id") or "",
        )
        return IdempotencyClaim(
            owned=False,
            replayed=True,
            key=key,
            http_status=http_status,
            response=stored,
        )


def complete_idempotency_key(
    tenant_id: str,
    key: str,
    *,
    task_id: str,
    response: Mapping[str, Any],
    http_status: int = 200,
    now: Optional[str] = None,
) -> None:
    """Persist the public response for a claim this caller owns."""
    now_iso = now or utcnow()
    payload = public_idempotent_payload(response)
    get_db().execute(
        """
        UPDATE task_idempotency_keys
        SET status=?, task_id=?, http_status=?, response_json=?, updated_at=?
        WHERE tenant_id=? AND idempotency_key=? AND status=?
        """,
        (
            STATUS_COMPLETED,
            str(task_id or ""),
            int(http_status),
            dumps(payload),
            now_iso,
            tenant_id,
            key,
            STATUS_IN_PROGRESS,
        ),
    )


def release_idempotency_key(tenant_id: str, key: str) -> None:
    """Drop an ``in_progress`` claim so the client can retry the same key."""
    get_db().execute(
        """
        DELETE FROM task_idempotency_keys
        WHERE tenant_id=? AND idempotency_key=? AND status=?
        """,
        (tenant_id, key, STATUS_IN_PROGRESS),
    )
    logger.info(
        "idempotency_released tenant_id=%s key_len=%s",
        tenant_id,
        len(key),
    )
