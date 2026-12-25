"""Opt-in per-tenant signed outbound task and HITL lifecycle webhooks.

A tenant with no enabled webhook rows does no outbound webhook I/O. Delivery
is fire-and-forget on a bounded thread pool so a slow or failing endpoint
cannot fail or stall the task response. Signing follows the Stripe /
Standard Webhooks HMAC-SHA256 pattern. URLs reuse the MCP client's SSRF /
DNS-rebinding checks on registration and again at delivery time.

The signing secret is stored so deliveries can be signed. It is returned
once on create and never listed, logged, or written to the delivery table.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
import re
import secrets
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor, wait
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence
from urllib.parse import urlparse

import httpx

from proagent_os.config import get_settings
from proagent_os.db import dumps, get_db, loads, new_id, utcnow
from proagent_os.harness.replay import redact_secrets

logger = logging.getLogger("proagent.webhooks")

EVENT_TASK_COMPLETED = "task.completed"
EVENT_TASK_FAILED = "task.failed"
EVENT_TASK_CANCELED = "task.canceled"
EVENT_HITL_PAUSED = "hitl.paused"
EVENT_HITL_RESUMED = "hitl.resumed"
EVENT_HITL_REJECTED = "hitl.rejected"

SUPPORTED_EVENTS = (
    EVENT_TASK_COMPLETED,
    EVENT_TASK_FAILED,
    EVENT_TASK_CANCELED,
    EVENT_HITL_PAUSED,
    EVENT_HITL_RESUMED,
    EVENT_HITL_REJECTED,
)
SUPPORTED_EVENT_SET = frozenset(SUPPORTED_EVENTS)
WILDCARD_EVENT = "*"

STATUS_DELIVERED = "delivered"
STATUS_FAILED = "failed"
STATUS_SKIPPED_SSRF = "skipped_ssrf"

SIGNATURE_TOLERANCE_S = 300
MAX_WEBHOOKS_PER_TENANT = 16
MAX_URL_LENGTH = 2048
MAX_ERROR_CHARS = 400
DEFAULT_DELIVERY_LIMIT = 100
MAX_DELIVERY_LIMIT = 500

HEADER_EVENT = "X-ProAgent-Event"
HEADER_DELIVERY = "X-ProAgent-Delivery"
HEADER_TIMESTAMP = "X-ProAgent-Timestamp"
HEADER_SIGNATURE = "X-ProAgent-Signature"

_WHSEC_RE = re.compile(r"whsec_[A-Za-z0-9_\-]+")
_SECRET_ASSIGN_RE = re.compile(
    r"(?i)(secret|signature|authorization)\s*[:=]\s*\S+"
)

WebhookSender = Callable[[str, bytes, Mapping[str, str], float], "WebhookSendResult"]


class WebhookError(ValueError):
    """Invalid tenant webhook configuration."""


@dataclass(frozen=True)
class WebhookSendResult:
    status_code: Optional[int] = None
    error: str = ""


_sender_lock = threading.Lock()
_sender: Optional[WebhookSender] = None
_pool_lock = threading.Lock()
_pool: Optional[ThreadPoolExecutor] = None
_pending: List[Future[Any]] = []
_pending_lock = threading.Lock()
_concurrency: Optional[threading.BoundedSemaphore] = None


def mint_webhook_secret() -> str:
    """Return a random ``whsec_`` signing secret."""
    return "whsec_" + secrets.token_urlsafe(32)


def sign_webhook_payload(secret: str, timestamp: int, body: str) -> str:
    """Return ``t=<unix_ts>,v1=<hex hmac>`` for ``{timestamp}.{body}``."""
    signed = f"{int(timestamp)}.{body}".encode("utf-8")
    digest = hmac.new(str(secret).encode("utf-8"), signed, hashlib.sha256).hexdigest()
    return f"t={int(timestamp)},v1={digest}"


def _parse_signature_header(signature_header: str) -> tuple[Optional[int], str]:
    timestamp: Optional[int] = None
    digest = ""
    for part in str(signature_header or "").split(","):
        item = part.strip()
        if item.startswith("t=") and timestamp is None:
            try:
                timestamp = int(item[2:])
            except ValueError:
                timestamp = None
        elif item.startswith("v1=") and not digest:
            digest = item[3:].strip()
    return timestamp, digest


def verify_webhook_signature(
    secret: str,
    timestamp: int | str,
    body: str | bytes,
    signature_header: str,
    tolerance_s: int = SIGNATURE_TOLERANCE_S,
) -> bool:
    """Constant-time HMAC-SHA256 check with a timestamp tolerance window.

    ``signature_header`` is the ``X-ProAgent-Signature`` value
    ``t=<unix_ts>,v1=<hex>``. Returns False on any parse, expiry, or
    mismatch. Does not raise.
    """
    try:
        header_ts, digest = _parse_signature_header(signature_header)
        try:
            ts = int(timestamp)
        except (TypeError, ValueError):
            return False
        if header_ts is not None and header_ts != ts:
            return False
        if not digest:
            return False
        now = int(time.time())
        window = int(tolerance_s) if tolerance_s is not None else SIGNATURE_TOLERANCE_S
        if window < 0:
            window = 0
        if abs(now - ts) > window:
            return False
        if isinstance(body, bytes):
            raw = body.decode("utf-8")
        else:
            raw = str(body)
        expected = sign_webhook_payload(str(secret), ts, raw)
        _, expected_digest = _parse_signature_header(expected)
        if not expected_digest or len(expected_digest) != len(digest):
            return False
        return hmac.compare_digest(expected_digest, digest)
    except Exception:
        return False


def allow_private_webhook_urls() -> bool:
    return bool(get_settings().webhook_allow_private_urls)


def _mcp():
    from proagent_os.professional.tools import mcp_client

    return mcp_client


def validate_webhook_url(url: str) -> str:
    """Return a usable webhook URL or raise ``WebhookError``.

    Reuses the MCP Streamable HTTP SSRF / private-IP / DNS checks.
    Non-http(s) schemes are rejected. Private addresses require
    ``PROAGENT_WEBHOOK_ALLOW_PRIVATE_URLS=true``.
    """
    if not isinstance(url, str) or not url.strip() or "\x00" in url:
        raise WebhookError("url must be a non-empty http(s) endpoint")
    text = url.strip()
    if len(text) > MAX_URL_LENGTH:
        raise WebhookError("url is too long")
    parsed = urlparse(text)
    if parsed.scheme not in ("http", "https"):
        raise WebhookError("url scheme must be http or https")
    if parsed.username or parsed.password:
        raise WebhookError("url must not include credentials")
    mcp = _mcp()
    try:
        return mcp.validate_mcp_http_url(
            text, allow_private_url=allow_private_webhook_urls()
        )
    except mcp.McpClientError as exc:
        raise WebhookError(str(exc).replace("MCP HTTP url", "webhook url")) from exc


def normalize_webhook_events(events: Any) -> List[str]:
    """Return a de-duplicated event list or raise ``WebhookError``."""
    if events is None:
        raw: Sequence[Any] = list(SUPPORTED_EVENTS)
    elif isinstance(events, str):
        raw = [events]
    elif isinstance(events, (list, tuple)):
        raw = list(events)
    else:
        raise WebhookError("events must be a list of event types")
    if not raw:
        raise WebhookError("events must include at least one event type")
    cleaned: List[str] = []
    seen = set()
    for item in raw:
        if not isinstance(item, str) or not item.strip():
            raise WebhookError("unknown event type")
        name = item.strip()
        if name != WILDCARD_EVENT and name not in SUPPORTED_EVENT_SET:
            raise WebhookError(f"unknown event type: {name}")
        if name not in seen:
            cleaned.append(name)
            seen.add(name)
    if WILDCARD_EVENT in seen:
        return [WILDCARD_EVENT]
    return cleaned


def event_is_subscribed(events: Sequence[str], event_type: str) -> bool:
    if WILDCARD_EVENT in events:
        return event_type in SUPPORTED_EVENT_SET
    return event_type in events


def _require_tenant(tenant_id: str) -> None:
    if not isinstance(tenant_id, str) or not tenant_id:
        raise KeyError(tenant_id)
    found = get_db().fetchone("SELECT id FROM tenants WHERE id=?", (tenant_id,))
    if found is None:
        raise KeyError(tenant_id)


def _events_from_row(row: Mapping[str, Any]) -> List[str]:
    parsed = loads(str(row.get("events_json") or ""), [])
    if not isinstance(parsed, list):
        return []
    return [str(item) for item in parsed if isinstance(item, str)]


def public_webhook(row: Mapping[str, Any], *, include_secret: bool = False) -> Dict[str, Any]:
    """Public webhook dict. ``secret`` is included only when requested."""
    payload = {
        "id": str(row.get("id") or ""),
        "tenant_id": str(row.get("tenant_id") or ""),
        "url": str(row.get("url") or ""),
        "events": _events_from_row(row),
        "enabled": bool(int(row.get("enabled") or 0)),
        "created_at": str(row.get("created_at") or ""),
        "updated_at": str(row.get("updated_at") or ""),
    }
    if include_secret:
        payload["secret"] = str(row.get("secret") or "")
    return payload


def public_delivery(row: Mapping[str, Any]) -> Dict[str, Any]:
    http_status = row.get("http_status")
    return {
        "id": str(row.get("id") or ""),
        "webhook_id": str(row.get("webhook_id") or ""),
        "tenant_id": str(row.get("tenant_id") or ""),
        "task_id": str(row.get("task_id") or ""),
        "event_type": str(row.get("event_type") or ""),
        "status": str(row.get("status") or ""),
        "attempts": int(row.get("attempts") or 0),
        "http_status": None if http_status is None or http_status == "" else int(http_status),
        "error": sanitize_webhook_error(str(row.get("error") or "")),
        "created_at": str(row.get("created_at") or ""),
        "delivered_at": str(row.get("delivered_at") or ""),
    }


def list_tenant_webhooks(tenant_id: str) -> List[Dict[str, Any]]:
    _require_tenant(tenant_id)
    rows = get_db().fetchall(
        """
        SELECT id, tenant_id, url, events_json, enabled, created_at, updated_at
        FROM tenant_webhooks
        WHERE tenant_id=?
        ORDER BY created_at ASC, id ASC
        """,
        (tenant_id,),
    )
    return [public_webhook(row) for row in rows]


def get_tenant_webhook(tenant_id: str, webhook_id: str) -> Optional[Dict[str, Any]]:
    _require_tenant(tenant_id)
    row = get_db().fetchone(
        """
        SELECT id, tenant_id, url, events_json, enabled, created_at, updated_at
        FROM tenant_webhooks
        WHERE tenant_id=? AND id=?
        """,
        (tenant_id, webhook_id),
    )
    return None if row is None else public_webhook(row)


def create_tenant_webhook(
    tenant_id: str,
    *,
    url: str,
    events: Any = None,
    secret: Optional[str] = None,
    enabled: bool = True,
) -> Dict[str, Any]:
    """Insert one webhook and return the public row plus the signing secret."""
    _require_tenant(tenant_id)
    checked_url = validate_webhook_url(url)
    checked_events = normalize_webhook_events(events)
    if secret is None or str(secret).strip() == "":
        signing_secret = mint_webhook_secret()
    else:
        signing_secret = str(secret).strip()
        if len(signing_secret) < 16 or len(signing_secret) > 256:
            raise WebhookError("secret must be between 16 and 256 characters")
    count_row = get_db().fetchone(
        "SELECT COUNT(*) AS n FROM tenant_webhooks WHERE tenant_id=?",
        (tenant_id,),
    )
    if int((count_row or {}).get("n") or 0) >= MAX_WEBHOOKS_PER_TENANT:
        raise WebhookError(
            f"tenant webhook limit is {MAX_WEBHOOKS_PER_TENANT}"
        )
    webhook_id = new_id("wh")
    now = utcnow()
    get_db().insert(
        "tenant_webhooks",
        {
            "id": webhook_id,
            "tenant_id": tenant_id,
            "url": checked_url,
            "events_json": dumps(checked_events),
            "secret": signing_secret,
            "enabled": 1 if enabled else 0,
            "created_at": now,
            "updated_at": now,
        },
    )
    logger.info(
        "tenant_webhook_created tenant_id=%s webhook_id=%s enabled=%s events=%s",
        tenant_id,
        webhook_id,
        bool(enabled),
        ",".join(checked_events),
    )
    stored = get_db().fetchone(
        "SELECT * FROM tenant_webhooks WHERE id=?", (webhook_id,)
    )
    return public_webhook(stored or {}, include_secret=True)


def delete_tenant_webhook(tenant_id: str, webhook_id: str) -> bool:
    _require_tenant(tenant_id)
    row = get_db().fetchone(
        "SELECT id FROM tenant_webhooks WHERE tenant_id=? AND id=?",
        (tenant_id, webhook_id),
    )
    if row is None:
        return False
    with get_db().connect() as conn:
        conn.execute(
            "DELETE FROM webhook_deliveries WHERE tenant_id=? AND webhook_id=?",
            (tenant_id, webhook_id),
        )
        conn.execute(
            "DELETE FROM tenant_webhooks WHERE tenant_id=? AND id=?",
            (tenant_id, webhook_id),
        )
    logger.info(
        "tenant_webhook_deleted tenant_id=%s webhook_id=%s",
        tenant_id,
        webhook_id,
    )
    return True


def clamp_delivery_limit(limit: Any, *, default: int = DEFAULT_DELIVERY_LIMIT) -> int:
    try:
        value = int(limit)
    except (TypeError, ValueError):
        value = default
    if value < 1:
        return 1
    if value > MAX_DELIVERY_LIMIT:
        return MAX_DELIVERY_LIMIT
    return value


def list_webhook_deliveries(
    tenant_id: str,
    webhook_id: str,
    *,
    limit: int = DEFAULT_DELIVERY_LIMIT,
) -> List[Dict[str, Any]]:
    _require_tenant(tenant_id)
    found = get_db().fetchone(
        "SELECT id FROM tenant_webhooks WHERE tenant_id=? AND id=?",
        (tenant_id, webhook_id),
    )
    if found is None:
        raise KeyError(webhook_id)
    rows = get_db().fetchall(
        """
        SELECT id, webhook_id, tenant_id, task_id, event_type, status, attempts,
               http_status, error, created_at, delivered_at
        FROM webhook_deliveries
        WHERE tenant_id=? AND webhook_id=?
        ORDER BY created_at DESC, id DESC
        LIMIT ?
        """,
        (tenant_id, webhook_id, clamp_delivery_limit(limit)),
    )
    return [public_delivery(row) for row in rows]


def tenant_has_enabled_webhooks(tenant_id: str) -> bool:
    """Cheap existence check. False means the caller should skip dispatch."""
    settings = get_settings()
    if not settings.webhooks_enabled:
        return False
    if not tenant_id:
        return False
    try:
        row = get_db().fetchone(
            """
            SELECT 1 AS ok FROM tenant_webhooks
            WHERE tenant_id=? AND enabled=1
            LIMIT 1
            """,
            (tenant_id,),
        )
    except Exception:
        logger.exception("webhook existence check failed tenant_id=%s", tenant_id)
        return False
    return row is not None


def sanitize_webhook_error(message: str) -> str:
    text = str(message or "")
    redacted = redact_secrets(text)
    if not isinstance(redacted, str):
        redacted = text
    redacted = _WHSEC_RE.sub("[redacted]", redacted)
    redacted = _SECRET_ASSIGN_RE.sub(r"\1=[redacted]", redacted)
    redacted = " ".join(redacted.split())
    if len(redacted) > MAX_ERROR_CHARS:
        redacted = redacted[: MAX_ERROR_CHARS - 3] + "..."
    return redacted


def _redact_payload(data: Any) -> Any:
    redacted = redact_secrets(data)
    return _redact_webhook_secrets(redacted)


def _redact_webhook_secrets(obj: Any) -> Any:
    if isinstance(obj, dict):
        out: Dict[str, Any] = {}
        for key, value in obj.items():
            name = str(key).strip().lower().replace("-", "_")
            if name in {"secret", "signing_secret", "webhook_secret"}:
                out[str(key)] = "[redacted]"
            else:
                out[str(key)] = _redact_webhook_secrets(value)
        return out
    if isinstance(obj, list):
        return [_redact_webhook_secrets(item) for item in obj]
    if isinstance(obj, str):
        return _WHSEC_RE.sub("[redacted]", obj)
    return obj


def set_webhook_sender(sender: Optional[WebhookSender]) -> None:
    """Install a test sender. ``None`` restores the default HTTP client."""
    global _sender
    with _sender_lock:
        _sender = sender


def get_webhook_sender() -> Optional[WebhookSender]:
    with _sender_lock:
        return _sender


def _default_send(
    url: str, body: bytes, headers: Mapping[str, str], timeout_s: float
) -> WebhookSendResult:
    mcp = _mcp()
    allow_private = allow_private_webhook_urls()
    transport = mcp.SsrfSafeTransport(allow_private_url=allow_private)
    try:
        with httpx.Client(
            transport=transport,
            timeout=timeout_s,
            follow_redirects=False,
        ) as client:
            response = client.post(url, content=body, headers=dict(headers))
        return WebhookSendResult(status_code=int(response.status_code), error="")
    except Exception as exc:
        return WebhookSendResult(
            status_code=None,
            error=sanitize_webhook_error(f"{type(exc).__name__}: {exc}"),
        )


def _send(
    url: str, body: bytes, headers: Mapping[str, str], timeout_s: float
) -> WebhookSendResult:
    sender = get_webhook_sender()
    if sender is None:
        return _default_send(url, body, headers, timeout_s)
    try:
        result = sender(url, body, headers, timeout_s)
    except Exception as exc:
        return WebhookSendResult(
            status_code=None,
            error=sanitize_webhook_error(f"{type(exc).__name__}: {exc}"),
        )
    if isinstance(result, WebhookSendResult):
        return result
    if isinstance(result, tuple) and result:
        status = result[0]
        error = result[1] if len(result) > 1 else ""
        return WebhookSendResult(
            status_code=None if status is None else int(status),
            error=sanitize_webhook_error(str(error or "")),
        )
    if isinstance(result, int):
        return WebhookSendResult(status_code=int(result), error="")
    return WebhookSendResult(status_code=None, error="invalid webhook sender result")


def _retryable(status_code: Optional[int], error: str) -> bool:
    if status_code is None:
        return True
    if status_code == 429:
        return True
    if status_code >= 500:
        return True
    return False


def _ensure_pool() -> ThreadPoolExecutor:
    global _pool, _concurrency
    with _pool_lock:
        if _pool is None:
            workers = int(get_settings().webhook_max_concurrency)
            if workers < 1:
                workers = 1
            _pool = ThreadPoolExecutor(
                max_workers=workers, thread_name_prefix="proagent-webhook"
            )
            _concurrency = threading.BoundedSemaphore(workers)
        return _pool


def _track(future: Future[Any]) -> None:
    with _pending_lock:
        _pending.append(future)

    def _done(done: Future[Any]) -> None:
        with _pending_lock:
            try:
                _pending.remove(done)
            except ValueError:
                pass

    future.add_done_callback(_done)


def flush_webhook_deliveries(timeout_s: float = 10.0) -> None:
    """Wait for in-flight deliveries. Used by tests and process shutdown."""
    deadline = time.monotonic() + max(0.0, float(timeout_s))
    while True:
        with _pending_lock:
            pending = list(_pending)
        if not pending:
            return
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return
        wait(pending, timeout=remaining)


def shutdown_webhooks(timeout_s: float = 5.0) -> None:
    """Drain in-flight deliveries and stop the worker pool."""
    global _pool, _concurrency
    flush_webhook_deliveries(timeout_s=timeout_s)
    with _pool_lock:
        pool = _pool
        _pool = None
        _concurrency = None
    if pool is not None:
        pool.shutdown(wait=False, cancel_futures=False)


def reset_webhooks() -> None:
    """Test helper: drop the sender, drain work, and reset the pool."""
    set_webhook_sender(None)
    shutdown_webhooks(timeout_s=5.0)


def _insert_delivery(
    *,
    delivery_id: str,
    webhook_id: str,
    tenant_id: str,
    task_id: str,
    event_type: str,
    status: str,
    attempts: int,
    http_status: Optional[int],
    error: str,
    created_at: str,
    delivered_at: str,
) -> None:
    get_db().insert(
        "webhook_deliveries",
        {
            "id": delivery_id,
            "webhook_id": webhook_id,
            "tenant_id": tenant_id,
            "task_id": task_id or "",
            "event_type": event_type,
            "status": status,
            "attempts": int(attempts),
            "http_status": http_status,
            "error": sanitize_webhook_error(error),
            "created_at": created_at,
            "delivered_at": delivered_at,
        },
    )


def _deliver_one(
    webhook: Mapping[str, Any],
    *,
    event_type: str,
    task_id: str,
    payload: Mapping[str, Any],
) -> None:
    settings = get_settings()
    delivery_id = str(payload.get("id") or new_id("whd"))
    created_at = utcnow()
    url = str(webhook.get("url") or "")
    secret = str(webhook.get("secret") or "")
    webhook_id = str(webhook.get("id") or "")
    tenant_id = str(webhook.get("tenant_id") or "")
    body_obj = dict(payload)
    body_obj["id"] = delivery_id
    raw_body = json.dumps(body_obj, ensure_ascii=False, separators=(",", ":"), default=str)
    timestamp = int(time.time())
    signature = sign_webhook_payload(secret, timestamp, raw_body)
    headers = {
        "Content-Type": "application/json",
        HEADER_EVENT: event_type,
        HEADER_DELIVERY: delivery_id,
        HEADER_TIMESTAMP: str(timestamp),
        HEADER_SIGNATURE: signature,
    }

    try:
        validate_webhook_url(url)
    except WebhookError as exc:
        _insert_delivery(
            delivery_id=delivery_id,
            webhook_id=webhook_id,
            tenant_id=tenant_id,
            task_id=task_id,
            event_type=event_type,
            status=STATUS_SKIPPED_SSRF,
            attempts=0,
            http_status=None,
            error=str(exc),
            created_at=created_at,
            delivered_at="",
        )
        logger.info(
            "webhook_skipped_ssrf tenant_id=%s webhook_id=%s delivery_id=%s event=%s",
            tenant_id,
            webhook_id,
            delivery_id,
            event_type,
        )
        return

    timeout_s = float(settings.webhook_timeout_s)
    max_retries = int(settings.webhook_max_retries)
    max_attempts = 1 + max(0, max_retries)
    attempts = 0
    last_status: Optional[int] = None
    last_error = ""
    body_bytes = raw_body.encode("utf-8")

    while attempts < max_attempts:
        attempts += 1
        result = _send(url, body_bytes, headers, timeout_s)
        last_status = result.status_code
        last_error = result.error
        if last_status is not None and 200 <= last_status < 300:
            _insert_delivery(
                delivery_id=delivery_id,
                webhook_id=webhook_id,
                tenant_id=tenant_id,
                task_id=task_id,
                event_type=event_type,
                status=STATUS_DELIVERED,
                attempts=attempts,
                http_status=last_status,
                error="",
                created_at=created_at,
                delivered_at=utcnow(),
            )
            logger.info(
                "webhook_delivered tenant_id=%s webhook_id=%s delivery_id=%s "
                "event=%s attempts=%s http_status=%s",
                tenant_id,
                webhook_id,
                delivery_id,
                event_type,
                attempts,
                last_status,
            )
            return
        if attempts < max_attempts and _retryable(last_status, last_error):
            time.sleep(min(0.05 * attempts, 0.2))
            timestamp = int(time.time())
            signature = sign_webhook_payload(secret, timestamp, raw_body)
            headers[HEADER_TIMESTAMP] = str(timestamp)
            headers[HEADER_SIGNATURE] = signature
            continue
        break

    error_text = last_error
    if not error_text and last_status is not None:
        error_text = f"http {last_status}"
    if not error_text:
        error_text = "delivery failed"
    _insert_delivery(
        delivery_id=delivery_id,
        webhook_id=webhook_id,
        tenant_id=tenant_id,
        task_id=task_id,
        event_type=event_type,
        status=STATUS_FAILED,
        attempts=attempts,
        http_status=last_status,
        error=error_text,
        created_at=created_at,
        delivered_at="",
    )
    logger.info(
        "webhook_failed tenant_id=%s webhook_id=%s delivery_id=%s event=%s "
        "attempts=%s http_status=%s error=%s",
        tenant_id,
        webhook_id,
        delivery_id,
        event_type,
        attempts,
        last_status,
        sanitize_webhook_error(error_text),
    )


def _deliver_event(
    tenant_id: str,
    event_type: str,
    task_id: str,
    data: Mapping[str, Any],
) -> None:
    sem = _concurrency
    acquired = False
    try:
        if sem is not None:
            acquired = sem.acquire(timeout=30.0)
        rows = get_db().fetchall(
            """
            SELECT id, tenant_id, url, events_json, secret, enabled
            FROM tenant_webhooks
            WHERE tenant_id=? AND enabled=1
            """,
            (tenant_id,),
        )
        if not rows:
            return
        safe_data = _redact_payload(dict(data or {}))
        if not isinstance(safe_data, dict):
            safe_data = {"value": safe_data}
        try:
            from proagent_os.harness.dlp import scrub_webhook_payload

            scrubbed = scrub_webhook_payload(safe_data, tenant_id=tenant_id)
            if isinstance(scrubbed, dict):
                safe_data = scrubbed
        except Exception:
            logger.exception("dlp webhook scrub failed tenant_id=%s", tenant_id)
        created_at = utcnow()
        for row in rows:
            events = _events_from_row(row)
            if not event_is_subscribed(events, event_type):
                continue
            delivery_id = new_id("whd")
            payload = {
                "id": delivery_id,
                "type": event_type,
                "created_at": created_at,
                "tenant_id": tenant_id,
                "task_id": task_id or "",
                "data": safe_data,
            }
            try:
                _deliver_one(
                    row,
                    event_type=event_type,
                    task_id=task_id or "",
                    payload=payload,
                )
            except Exception:
                logger.exception(
                    "webhook delivery crashed tenant_id=%s webhook_id=%s event=%s",
                    tenant_id,
                    row.get("id"),
                    event_type,
                )
    except Exception:
        logger.exception(
            "webhook dispatch failed tenant_id=%s event=%s task_id=%s",
            tenant_id,
            event_type,
            task_id,
        )
    finally:
        if acquired and sem is not None:
            sem.release()


def dispatch_lifecycle_event(
    tenant_id: str,
    event_type: str,
    *,
    task_id: str = "",
    data: Optional[Mapping[str, Any]] = None,
) -> None:
    """Queue matching webhook deliveries. Never raises to the caller.

    Returns immediately when the process gate is off or the tenant has no
    enabled webhook rows. Does not open a network connection on that path.
    """
    try:
        if event_type not in SUPPORTED_EVENT_SET:
            return
        if not tenant_has_enabled_webhooks(tenant_id):
            return
        pool = _ensure_pool()
        future = pool.submit(
            _deliver_event,
            str(tenant_id),
            str(event_type),
            str(task_id or ""),
            dict(data or {}),
        )
        _track(future)
    except Exception:
        logger.exception(
            "webhook dispatch schedule failed tenant_id=%s event=%s",
            tenant_id,
            event_type,
        )


def dispatch_task_lifecycle(
    tenant_id: str,
    event_type: str,
    task: Optional[Mapping[str, Any]] = None,
    *,
    task_id: str = "",
    extra: Optional[Mapping[str, Any]] = None,
) -> None:
    """Build a redacted task snapshot and dispatch. Never raises."""
    try:
        row = dict(task or {})
        resolved_id = str(task_id or row.get("id") or row.get("task_id") or "")
        snapshot: Dict[str, Any] = {
            "task_id": resolved_id,
            "status": row.get("status") or "",
            "result": row.get("result") or "",
            "pause_reason": row.get("pause_reason") or "",
            "hitl_decision": row.get("hitl_decision") or "",
        }
        if extra:
            snapshot.update(dict(extra))
        dispatch_lifecycle_event(
            tenant_id,
            event_type,
            task_id=resolved_id,
            data=snapshot,
        )
    except Exception:
        logger.exception(
            "webhook task snapshot failed tenant_id=%s event=%s",
            tenant_id,
            event_type,
        )
