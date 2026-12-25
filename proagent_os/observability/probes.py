"""Kubernetes liveness and readiness helpers.

``GET /health`` stays the historical process check. ``/healthz`` and
``/readyz`` add drain-aware probes for orchestrators.
"""

from __future__ import annotations

import threading
import time
from typing import Any, Dict, Tuple

_LOCK = threading.Lock()
_DRAINING = False
_STARTED = time.monotonic()


def set_draining(value: bool) -> None:
    """Mark the process as draining (shutdown) or ready to serve."""
    global _DRAINING
    with _LOCK:
        _DRAINING = bool(value)


def is_draining() -> bool:
    with _LOCK:
        return bool(_DRAINING)


def uptime_seconds() -> float:
    return max(0.0, time.monotonic() - _STARTED)


def liveness_payload() -> Tuple[int, Dict[str, Any]]:
    draining = is_draining()
    body = {
        "status": "ok" if not draining else "draining",
        "draining": draining,
        "uptime_seconds": round(uptime_seconds(), 3),
    }
    return (503 if draining else 200), body


def _database_ok() -> Tuple[bool, str]:
    try:
        from proagent_os.db import get_db

        row = get_db().fetchone("SELECT 1 AS ok")
        if row and int(row.get("ok") or 0) == 1:
            return True, ""
        return False, "select_1_failed"
    except Exception as exc:
        return False, type(exc).__name__


def _migrations_ok() -> Tuple[bool, Dict[str, Any]]:
    detail: Dict[str, Any] = {"applied": 0, "expected": 0, "latest": 0, "expected_latest": 0}
    try:
        from proagent_os.db import get_db
        from proagent_os.migrations import MIGRATIONS

        expected = len(MIGRATIONS)
        expected_latest = int(MIGRATIONS[-1].version) if MIGRATIONS else 0
        row = get_db().fetchone(
            "SELECT COUNT(*) AS n, MAX(version) AS latest FROM schema_migrations"
        )
        applied = int((row or {}).get("n") or 0)
        latest = int((row or {}).get("latest") or 0)
        detail = {
            "applied": applied,
            "expected": expected,
            "latest": latest,
            "expected_latest": expected_latest,
        }
        ok = applied == expected and latest == expected_latest
        return ok, detail
    except Exception as exc:
        detail["error"] = type(exc).__name__
        return False, detail


def readiness_payload() -> Tuple[int, Dict[str, Any]]:
    draining = is_draining()
    db_ok, db_error = _database_ok()
    mig_ok, mig_detail = _migrations_ok()
    checks = {
        "draining": {"ok": not draining, "draining": draining},
        "database": {"ok": db_ok, **({"error": db_error} if db_error else {})},
        "migrations": {"ok": mig_ok, **mig_detail},
    }
    ready = (not draining) and db_ok and mig_ok
    body = {"status": "ready" if ready else "not_ready", "checks": checks}
    return (200 if ready else 503), body
