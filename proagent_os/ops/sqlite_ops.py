"""SQLite hot backup and WAL checkpoint using the stdlib only.

Backups stay inside the resolved ``PROAGENT_BACKUP_DIR`` (default
``<db_dir>/backups``). Filenames are allowlisted; path traversal is rejected.
"""

from __future__ import annotations

import os
import re
import sqlite3
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from proagent_os.config import get_settings
from proagent_os.db import get_db, utcnow

FILENAME_RE = re.compile(r"^[a-zA-Z0-9._-]{1,120}$")
CHECKPOINT_MODES = frozenset({"PASSIVE", "FULL", "RESTART", "TRUNCATE"})
_MEMORY_PATHS = frozenset({":memory:", "file::memory:"})


class OpsError(ValueError):
    """Invalid operator request (filename, mode, or path)."""


class MemoryDatabaseError(OpsError):
    """Hot backup is not available for an in-memory SQLite database."""


def _is_memory_database(path: Path, configured: str) -> bool:
    raw = (configured or "").strip()
    if raw in _MEMORY_PATHS or raw.startswith("file::memory:"):
        return True
    text = str(path)
    return text in _MEMORY_PATHS or path.name == ":memory:"


def resolve_backup_dir() -> Path:
    settings = get_settings()
    configured = str(getattr(settings, "backup_dir", "") or "").strip()
    if configured:
        directory = Path(configured)
    else:
        directory = Path(get_db().path).resolve().parent / "backups"
    directory.mkdir(parents=True, exist_ok=True)
    return directory.resolve()


def validate_backup_filename(filename: str) -> str:
    name = str(filename or "").strip()
    if not name or not FILENAME_RE.fullmatch(name):
        raise OpsError(
            "filename must match ^[a-zA-Z0-9._-]{1,120}$ and must not contain path separators"
        )
    if name in {".", ".."} or ".." in name:
        raise OpsError("filename must not contain '..'")
    if "/" in name or "\\" in name or os.sep in name:
        raise OpsError("filename must not contain path separators")
    return name


def default_backup_filename() -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"proagent-backup-{stamp}.db"


def _safe_destination(filename: str) -> Path:
    backup_dir = resolve_backup_dir()
    destination = (backup_dir / filename).resolve()
    try:
        destination.relative_to(backup_dir)
    except ValueError as exc:
        raise OpsError("backup path escapes the backup directory") from exc
    if destination.parent != backup_dir:
        raise OpsError("backup path escapes the backup directory")
    return destination


def _same_file(left: Path, right: Path) -> bool:
    try:
        if left.exists() and right.exists():
            return os.path.samefile(left, right)
    except OSError:
        pass
    try:
        return left.resolve() == right.resolve()
    except OSError:
        return False


def _reject_live_database_destination(destination: Path, source_path: Path) -> None:
    live = Path(source_path)
    candidates = [live]
    live_text = str(live)
    candidates.append(Path(live_text + "-wal"))
    candidates.append(Path(live_text + "-shm"))
    for candidate in candidates:
        if _same_file(destination, candidate):
            raise OpsError("backup destination must not be the live database")


def hot_backup(filename: Optional[str] = None) -> Dict[str, Any]:
    """Copy the live SQLite file with ``Connection.backup()``.

    Writes ``<name>.tmp`` first, then atomically replaces the destination.
    """
    settings = get_settings()
    db = get_db()
    source_path = Path(db.path)
    if _is_memory_database(source_path, str(settings.db_path)):
        raise MemoryDatabaseError("hot backup is not supported for :memory: databases")
    if not source_path.exists():
        raise OpsError("database file does not exist")

    chosen = validate_backup_filename(filename) if filename else default_backup_filename()
    if not chosen.endswith(".db"):
        # Keep the allowlist, but persist a .db suffix so listings stay consistent.
        if len(chosen) > 117:
            raise OpsError("filename is too long to add a .db suffix")
        chosen = f"{chosen}.db"
        chosen = validate_backup_filename(chosen)

    destination = _safe_destination(chosen)
    _reject_live_database_destination(destination, source_path)
    tmp_path = destination.with_name(f"{destination.name}.{uuid.uuid4().hex}.tmp")
    try:
        tmp_path.resolve().relative_to(resolve_backup_dir())
    except ValueError as exc:
        raise OpsError("backup path escapes the backup directory") from exc

    started = time.perf_counter()
    src = sqlite3.connect(str(source_path))
    dst = sqlite3.connect(str(tmp_path))
    dst.isolation_level = None
    try:
        src.backup(dst)
    except Exception:
        dst.close()
        src.close()
        if tmp_path.exists():
            tmp_path.unlink()
        raise
    else:
        dst.close()
        src.close()

    try:
        _reject_live_database_destination(destination, source_path)
        os.replace(str(tmp_path), str(destination))
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise
    duration_ms = round((time.perf_counter() - started) * 1000, 3)
    size_bytes = destination.stat().st_size
    return {
        "filename": destination.name,
        "path": str(destination),
        "size_bytes": int(size_bytes),
        "duration_ms": duration_ms,
        "created_at": utcnow(),
    }


def wal_checkpoint(mode: str = "PASSIVE") -> Dict[str, Any]:
    chosen = str(mode or "PASSIVE").strip().upper()
    if chosen not in CHECKPOINT_MODES:
        raise OpsError("mode must be one of: PASSIVE, FULL, RESTART, TRUNCATE")
    db = get_db()
    if _is_memory_database(Path(db.path), str(get_settings().db_path)):
        raise MemoryDatabaseError("WAL checkpoint is not supported for :memory: databases")
    with db.connect() as conn:
        row = conn.execute(f"PRAGMA wal_checkpoint({chosen})").fetchone()
    busy = int(row[0]) if row is not None else 0
    log_frames = int(row[1]) if row is not None else 0
    checkpointed = int(row[2]) if row is not None else 0
    return {
        "mode": chosen,
        "busy": busy,
        "log_frames": log_frames,
        "checkpointed_frames": checkpointed,
    }


def list_backups() -> List[Dict[str, Any]]:
    backup_dir = resolve_backup_dir()
    live = Path(get_db().path)
    items: List[Dict[str, Any]] = []
    for path in sorted(backup_dir.glob("*.db")):
        if not path.is_file():
            continue
        resolved = path.resolve()
        if _same_file(resolved, live):
            continue
        try:
            resolved.relative_to(backup_dir)
        except ValueError:
            continue
        if resolved.parent != backup_dir:
            continue
        stat = resolved.stat()
        modified = datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc).isoformat()
        items.append(
            {
                "filename": resolved.name,
                "size_bytes": int(stat.st_size),
                "modified_at": modified,
            }
        )
    return items
