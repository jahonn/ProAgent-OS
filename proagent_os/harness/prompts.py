"""Per-tenant versioned prompt registry with promote, rollback, and canary.

Versions in ``prompt_versions`` are immutable. ``prompt_deployments`` holds the
active version and an optional canary. Resolution is deterministic for a given
``(tenant_id, name, seed)`` so one task run keeps a stable prompt version.

When a tenant has no deployed override, :func:`resolve_prompt` returns the
caller-supplied fallback unchanged (after optional ``{{var}}`` rendering).
JSON braces in prompt text are left alone; only ``{{name}}`` placeholders
are substituted.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import sqlite3
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence

from proagent_os.db import dumps, get_db, loads, new_id, utcnow
from proagent_os.harness.audit import (
    EVENT_PROMPT_CANARY_UPDATED,
    EVENT_PROMPT_DELETED,
    EVENT_PROMPT_PROMOTED,
    EVENT_PROMPT_RESOLVED,
    EVENT_PROMPT_ROLLED_BACK,
    record_audit_event,
)

logger = logging.getLogger("proagent.prompts")

PROMPT_NAME_RE = re.compile(r"^[a-zA-Z0-9._-]{1,64}$")
VARIABLE_NAME_RE = re.compile(r"^[a-zA-Z0-9._-]{1,64}$")
TEMPLATE_VAR_RE = re.compile(r"\{\{\s*([a-zA-Z0-9._-]+)\s*\}\}")
MAX_TEMPLATE_BYTES = 64 * 1024
MAX_CREATE_RETRIES = 8
HARNESS_PROMPT_NAMES = ("planner", "specialist", "replan_judge", "synthesizer")

_prompt_resolutions: ContextVar[Optional[Dict[str, "ResolvedPrompt"]]] = ContextVar(
    "proagent_prompt_resolutions",
    default=None,
)
_prompt_pins: ContextVar[Optional[Dict[str, int]]] = ContextVar(
    "proagent_prompt_pins",
    default=None,
)


class PromptRegistryError(ValueError):
    """Invalid prompt name, template, version, or deployment payload."""


class PromptNotFound(KeyError):
    """No matching prompt version or deployment for this tenant."""


@dataclass(frozen=True)
class ResolvedPrompt:
    source: str
    name: str
    version: Optional[int]
    channel: str
    text: str

    def as_dict(self) -> Dict[str, Any]:
        return {
            "source": self.source,
            "name": self.name,
            "version": self.version,
            "channel": self.channel,
            "text": self.text,
        }


def validate_prompt_name(name: str) -> str:
    value = str(name or "").strip()
    if not PROMPT_NAME_RE.fullmatch(value):
        raise PromptRegistryError(
            "name must match [a-zA-Z0-9._-]{1,64}"
        )
    return value


def validate_template(template: str) -> str:
    if template is None:
        raise PromptRegistryError("template is required")
    text = str(template)
    if not text.strip():
        raise PromptRegistryError("template must be non-empty")
    encoded = text.encode("utf-8")
    if len(encoded) > MAX_TEMPLATE_BYTES:
        raise PromptRegistryError(
            f"template must be at most {MAX_TEMPLATE_BYTES} bytes"
        )
    return text


def normalize_variables(variables: Optional[Sequence[Any]]) -> List[str]:
    if variables is None:
        return []
    if not isinstance(variables, (list, tuple)):
        raise PromptRegistryError("variables must be a list of names")
    out: List[str] = []
    seen = set()
    for item in variables:
        name = str(item or "").strip()
        if not VARIABLE_NAME_RE.fullmatch(name):
            raise PromptRegistryError(
                "variable names must match [a-zA-Z0-9._-]{1,64}"
            )
        if name in seen:
            continue
        seen.add(name)
        out.append(name)
    return out


def normalize_metadata(metadata: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    if metadata is None:
        return {}
    if not isinstance(metadata, Mapping):
        raise PromptRegistryError("metadata must be an object")
    return dict(metadata)


def render_template(template: str, variables: Optional[Mapping[str, Any]] = None) -> str:
    """Replace ``{{var}}`` placeholders. Literal JSON ``{...}`` is preserved."""
    text = "" if template is None else str(template)
    if not variables:
        return text

    def _replace(match: re.Match[str]) -> str:
        key = match.group(1)
        if key not in variables:
            return match.group(0)
        value = variables[key]
        if value is None:
            return ""
        if isinstance(value, (dict, list)):
            return json.dumps(value, ensure_ascii=False)
        return str(value)

    return TEMPLATE_VAR_RE.sub(_replace, text)


def canary_bucket(tenant_id: str, name: str, seed: str) -> int:
    digest = hashlib.sha256(f"{tenant_id}:{name}:{seed}".encode("utf-8")).digest()
    return int.from_bytes(digest, "big") % 100


def _public_version(row: Mapping[str, Any]) -> Dict[str, Any]:
    variables = loads(str(row.get("variables_json") or "[]"), [])
    metadata = loads(str(row.get("metadata_json") or "{}"), {})
    return {
        "id": str(row.get("id") or ""),
        "tenant_id": str(row.get("tenant_id") or ""),
        "name": str(row.get("name") or ""),
        "version": int(row.get("version") or 0),
        "template": str(row.get("template") or ""),
        "variables": variables if isinstance(variables, list) else [],
        "metadata": metadata if isinstance(metadata, dict) else {},
        "created_by": row.get("created_by"),
        "created_at": str(row.get("created_at") or ""),
    }


def _public_deployment(row: Optional[Mapping[str, Any]], *, tenant_id: str, name: str) -> Dict[str, Any]:
    if row is None:
        return {
            "tenant_id": tenant_id,
            "name": name,
            "active_version": None,
            "canary_version": None,
            "canary_percent": 0,
            "updated_at": None,
        }
    active = row.get("active_version")
    canary = row.get("canary_version")
    return {
        "tenant_id": str(row.get("tenant_id") or tenant_id),
        "name": str(row.get("name") or name),
        "active_version": int(active) if active is not None else None,
        "canary_version": int(canary) if canary is not None else None,
        "canary_percent": int(row.get("canary_percent") or 0),
        "updated_at": str(row.get("updated_at") or "") or None,
    }


def _version_exists(conn: sqlite3.Connection, tenant_id: str, name: str, version: int) -> bool:
    row = conn.execute(
        "SELECT 1 FROM prompt_versions WHERE tenant_id=? AND name=? AND version=?",
        (tenant_id, name, int(version)),
    ).fetchone()
    return row is not None


def _load_version_row(
    conn: sqlite3.Connection, tenant_id: str, name: str, version: int
) -> Optional[sqlite3.Row]:
    return conn.execute(
        """
        SELECT id, tenant_id, name, version, template, variables_json,
               metadata_json, created_by, created_at
        FROM prompt_versions
        WHERE tenant_id=? AND name=? AND version=?
        """,
        (tenant_id, name, int(version)),
    ).fetchone()


def _load_deployment_row(
    conn: sqlite3.Connection, tenant_id: str, name: str
) -> Optional[sqlite3.Row]:
    return conn.execute(
        """
        SELECT tenant_id, name, active_version, canary_version, canary_percent, updated_at
        FROM prompt_deployments
        WHERE tenant_id=? AND name=?
        """,
        (tenant_id, name),
    ).fetchone()


def _upsert_deployment(
    conn: sqlite3.Connection,
    *,
    tenant_id: str,
    name: str,
    active_version: Optional[int],
    canary_version: Optional[int],
    canary_percent: int,
    updated_at: str,
) -> None:
    conn.execute(
        """
        INSERT INTO prompt_deployments (
            tenant_id, name, active_version, canary_version, canary_percent, updated_at
        ) VALUES (?, ?, ?, ?, ?, ?)
        ON CONFLICT(tenant_id, name) DO UPDATE SET
            active_version=excluded.active_version,
            canary_version=excluded.canary_version,
            canary_percent=excluded.canary_percent,
            updated_at=excluded.updated_at
        """,
        (
            tenant_id,
            name,
            active_version,
            canary_version,
            int(canary_percent),
            updated_at,
        ),
    )


def _audit(
    tenant_id: str,
    event_type: str,
    *,
    task_id: str = "",
    actor: str = "",
    role: str = "",
    auth_method: str = "",
    details: Optional[Mapping[str, Any]] = None,
) -> None:
    try:
        record_audit_event(
            tenant_id,
            event_type,
            task_id=task_id,
            actor=actor,
            role=role,
            auth_method=auth_method,
            details=dict(details or {}),
        )
    except Exception:
        logger.exception(
            "prompt audit failed event_type=%s tenant_id=%s", event_type, tenant_id
        )


def create_prompt_version(
    tenant_id: str,
    name: str,
    template: str,
    *,
    variables: Optional[Sequence[Any]] = None,
    metadata: Optional[Mapping[str, Any]] = None,
    created_by: Optional[str] = None,
    activate: bool = False,
    actor: str = "",
    role: str = "",
    auth_method: str = "",
) -> Dict[str, Any]:
    """Insert an immutable version with ``MAX(version)+1``. Retries unique races."""
    tenant = str(tenant_id or "").strip()
    if not tenant:
        raise PromptRegistryError("tenant_id is required")
    prompt_name = validate_prompt_name(name)
    text = validate_template(template)
    declared = normalize_variables(variables)
    meta = normalize_metadata(metadata)
    created_by_value = None if created_by is None else str(created_by)
    last_error: Optional[BaseException] = None
    for _ in range(MAX_CREATE_RETRIES):
        version_id = new_id("prm")
        created_at = utcnow()
        try:
            with get_db().connect() as conn:
                conn.execute("PRAGMA busy_timeout = 5000")
                conn.execute("BEGIN IMMEDIATE")
                row = conn.execute(
                    "SELECT MAX(version) FROM prompt_versions WHERE tenant_id=? AND name=?",
                    (tenant, prompt_name),
                ).fetchone()
                next_version = int(row[0] or 0) + 1
                conn.execute(
                    """
                    INSERT INTO prompt_versions (
                        id, tenant_id, name, version, template, variables_json,
                        metadata_json, created_by, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        version_id,
                        tenant,
                        prompt_name,
                        next_version,
                        text,
                        dumps(declared),
                        dumps(meta),
                        created_by_value,
                        created_at,
                    ),
                )
                existing = _load_deployment_row(conn, tenant, prompt_name)
                if existing is None:
                    _upsert_deployment(
                        conn,
                        tenant_id=tenant,
                        name=prompt_name,
                        active_version=None,
                        canary_version=None,
                        canary_percent=0,
                        updated_at=created_at,
                    )
            created = {
                "id": version_id,
                "tenant_id": tenant,
                "name": prompt_name,
                "version": next_version,
                "template": text,
                "variables": declared,
                "metadata": meta,
                "created_by": created_by_value,
                "created_at": created_at,
            }
            if activate:
                deployment = promote_prompt_version(
                    tenant,
                    prompt_name,
                    next_version,
                    actor=actor or created_by_value or tenant,
                    role=role,
                    auth_method=auth_method,
                )
                created["deployment"] = deployment
            return created
        except sqlite3.IntegrityError as exc:
            last_error = exc
            continue
    raise PromptRegistryError("could not allocate a prompt version") from last_error


def get_prompt_version(tenant_id: str, name: str, version: int) -> Dict[str, Any]:
    prompt_name = validate_prompt_name(name)
    with get_db().connect() as conn:
        row = _load_version_row(conn, str(tenant_id), prompt_name, int(version))
    if row is None:
        raise PromptNotFound(f"prompt {prompt_name} version {version} not found")
    return _public_version(dict(row))


def list_prompt_versions(tenant_id: str, name: str) -> List[Dict[str, Any]]:
    prompt_name = validate_prompt_name(name)
    rows = get_db().fetchall(
        """
        SELECT id, tenant_id, name, version, template, variables_json,
               metadata_json, created_by, created_at
        FROM prompt_versions
        WHERE tenant_id=? AND name=?
        ORDER BY version DESC
        """,
        (str(tenant_id), prompt_name),
    )
    return [_public_version(row) for row in rows]


def list_prompts(tenant_id: str) -> List[Dict[str, Any]]:
    tenant = str(tenant_id)
    names = get_db().fetchall(
        """
        SELECT name FROM prompt_versions WHERE tenant_id=?
        UNION
        SELECT name FROM prompt_deployments WHERE tenant_id=?
        ORDER BY name
        """,
        (tenant, tenant),
    )
    items: List[Dict[str, Any]] = []
    for row in names:
        prompt_name = str(row["name"])
        deployment = get_db().fetchone(
            """
            SELECT tenant_id, name, active_version, canary_version, canary_percent, updated_at
            FROM prompt_deployments WHERE tenant_id=? AND name=?
            """,
            (tenant, prompt_name),
        )
        latest = get_db().fetchone(
            "SELECT MAX(version) AS version FROM prompt_versions WHERE tenant_id=? AND name=?",
            (tenant, prompt_name),
        )
        item = _public_deployment(deployment, tenant_id=tenant, name=prompt_name)
        item["latest_version"] = int(latest["version"]) if latest and latest["version"] is not None else None
        items.append(item)
    return items


def promote_prompt_version(
    tenant_id: str,
    name: str,
    version: int,
    *,
    actor: str = "",
    role: str = "",
    auth_method: str = "",
) -> Dict[str, Any]:
    tenant = str(tenant_id or "").strip()
    prompt_name = validate_prompt_name(name)
    try:
        target = int(version)
    except (TypeError, ValueError) as exc:
        raise PromptRegistryError("version must be an integer") from exc
    if target < 1:
        raise PromptRegistryError("version must be >= 1")
    now = utcnow()
    with get_db().connect() as conn:
        conn.execute("PRAGMA busy_timeout = 5000")
        conn.execute("BEGIN IMMEDIATE")
        if not _version_exists(conn, tenant, prompt_name, target):
            raise PromptNotFound(f"prompt {prompt_name} version {target} not found")
        current = _load_deployment_row(conn, tenant, prompt_name)
        canary_version = None if current is None else current["canary_version"]
        canary_percent = 0 if current is None else int(current["canary_percent"] or 0)
        if canary_version is not None and int(canary_version) == target:
            canary_version = None
            canary_percent = 0
        _upsert_deployment(
            conn,
            tenant_id=tenant,
            name=prompt_name,
            active_version=target,
            canary_version=None if canary_version is None else int(canary_version),
            canary_percent=canary_percent if canary_version is not None else 0,
            updated_at=now,
        )
        stored = _load_deployment_row(conn, tenant, prompt_name)
    public = _public_deployment(dict(stored) if stored is not None else None, tenant_id=tenant, name=prompt_name)
    _audit(
        tenant,
        EVENT_PROMPT_PROMOTED,
        actor=actor or tenant,
        role=role,
        auth_method=auth_method,
        details={"name": prompt_name, "version": target, "active_version": target},
    )
    return public


def rollback_prompt(
    tenant_id: str,
    name: str,
    target_version: Optional[int] = None,
    *,
    actor: str = "",
    role: str = "",
    auth_method: str = "",
) -> Dict[str, Any]:
    tenant = str(tenant_id or "").strip()
    prompt_name = validate_prompt_name(name)
    now = utcnow()
    with get_db().connect() as conn:
        conn.execute("PRAGMA busy_timeout = 5000")
        conn.execute("BEGIN IMMEDIATE")
        current = _load_deployment_row(conn, tenant, prompt_name)
        active = None if current is None else current["active_version"]
        if target_version is None:
            if active is None:
                raise PromptRegistryError("no active prompt version to roll back")
            previous = conn.execute(
                """
                SELECT MAX(version) FROM prompt_versions
                WHERE tenant_id=? AND name=? AND version < ?
                """,
                (tenant, prompt_name, int(active)),
            ).fetchone()
            if previous is None or previous[0] is None:
                raise PromptRegistryError("no previous prompt version to roll back to")
            chosen = int(previous[0])
        else:
            try:
                chosen = int(target_version)
            except (TypeError, ValueError) as exc:
                raise PromptRegistryError("version must be an integer") from exc
            if chosen < 1:
                raise PromptRegistryError("version must be >= 1")
            if not _version_exists(conn, tenant, prompt_name, chosen):
                raise PromptNotFound(f"prompt {prompt_name} version {chosen} not found")
        _upsert_deployment(
            conn,
            tenant_id=tenant,
            name=prompt_name,
            active_version=chosen,
            canary_version=None,
            canary_percent=0,
            updated_at=now,
        )
        stored = _load_deployment_row(conn, tenant, prompt_name)
        previous_active = None if active is None else int(active)
    public = _public_deployment(dict(stored) if stored is not None else None, tenant_id=tenant, name=prompt_name)
    _audit(
        tenant,
        EVENT_PROMPT_ROLLED_BACK,
        actor=actor or tenant,
        role=role,
        auth_method=auth_method,
        details={
            "name": prompt_name,
            "from_version": previous_active,
            "to_version": chosen,
        },
    )
    return public


def set_prompt_canary(
    tenant_id: str,
    name: str,
    canary_version: Optional[int],
    canary_percent: int,
    *,
    actor: str = "",
    role: str = "",
    auth_method: str = "",
) -> Dict[str, Any]:
    tenant = str(tenant_id or "").strip()
    prompt_name = validate_prompt_name(name)
    try:
        percent = int(canary_percent)
    except (TypeError, ValueError) as exc:
        raise PromptRegistryError("canary_percent must be an integer") from exc
    if percent < 0 or percent > 100:
        raise PromptRegistryError("canary_percent must be between 0 and 100")
    clear = percent == 0 or canary_version is None
    chosen: Optional[int] = None
    if not clear:
        try:
            chosen = int(canary_version)  # type: ignore[arg-type]
        except (TypeError, ValueError) as exc:
            raise PromptRegistryError("canary version must be an integer") from exc
        if chosen < 1:
            raise PromptRegistryError("canary version must be >= 1")
    now = utcnow()
    with get_db().connect() as conn:
        conn.execute("PRAGMA busy_timeout = 5000")
        conn.execute("BEGIN IMMEDIATE")
        current = _load_deployment_row(conn, tenant, prompt_name)
        if current is None:
            versions = conn.execute(
                "SELECT 1 FROM prompt_versions WHERE tenant_id=? AND name=? LIMIT 1",
                (tenant, prompt_name),
            ).fetchone()
            if versions is None:
                raise PromptNotFound(f"prompt {prompt_name} not found")
        if not clear and chosen is not None and not _version_exists(conn, tenant, prompt_name, chosen):
            raise PromptNotFound(f"prompt {prompt_name} version {chosen} not found")
        active = None if current is None else current["active_version"]
        _upsert_deployment(
            conn,
            tenant_id=tenant,
            name=prompt_name,
            active_version=None if active is None else int(active),
            canary_version=None if clear else chosen,
            canary_percent=0 if clear else percent,
            updated_at=now,
        )
        stored = _load_deployment_row(conn, tenant, prompt_name)
    public = _public_deployment(dict(stored) if stored is not None else None, tenant_id=tenant, name=prompt_name)
    _audit(
        tenant,
        EVENT_PROMPT_CANARY_UPDATED,
        actor=actor or tenant,
        role=role,
        auth_method=auth_method,
        details={
            "name": prompt_name,
            "canary_version": public["canary_version"],
            "canary_percent": public["canary_percent"],
        },
    )
    return public


def delete_prompt(
    tenant_id: str,
    name: str,
    *,
    actor: str = "",
    role: str = "",
    auth_method: str = "",
) -> Dict[str, Any]:
    tenant = str(tenant_id or "").strip()
    prompt_name = validate_prompt_name(name)
    with get_db().connect() as conn:
        conn.execute("PRAGMA busy_timeout = 5000")
        conn.execute("BEGIN IMMEDIATE")
        versions = conn.execute(
            "SELECT COUNT(*) FROM prompt_versions WHERE tenant_id=? AND name=?",
            (tenant, prompt_name),
        ).fetchone()
        deployment = _load_deployment_row(conn, tenant, prompt_name)
        count = int(versions[0] if versions is not None else 0)
        if count == 0 and deployment is None:
            raise PromptNotFound(f"prompt {prompt_name} not found")
        conn.execute(
            "DELETE FROM prompt_deployments WHERE tenant_id=? AND name=?",
            (tenant, prompt_name),
        )
        conn.execute(
            "DELETE FROM prompt_versions WHERE tenant_id=? AND name=?",
            (tenant, prompt_name),
        )
    _audit(
        tenant,
        EVENT_PROMPT_DELETED,
        actor=actor or tenant,
        role=role,
        auth_method=auth_method,
        details={"name": prompt_name, "versions_deleted": count},
    )
    return {"deleted": True, "name": prompt_name, "versions_deleted": count}


def resolve_prompt(
    tenant_id: str,
    name: str,
    *,
    seed: str = "",
    fallback: str = "",
    variables: Optional[Mapping[str, Any]] = None,
) -> ResolvedPrompt:
    """Pick active or canary text, or the built-in fallback when undeployed."""
    prompt_name = validate_prompt_name(name)
    tenant = str(tenant_id or "").strip()
    rendered_fallback = render_template(fallback or "", variables)
    if not tenant:
        return ResolvedPrompt(
            source="default",
            name=prompt_name,
            version=None,
            channel="default",
            text=rendered_fallback,
        )
    pinned = (_prompt_pins.get() or {}).get(prompt_name)
    if pinned is not None:
        return _resolve_pinned_prompt(
            tenant,
            prompt_name,
            int(pinned),
            fallback=rendered_fallback,
            variables=variables,
        )
    db = get_db()
    deployment = db.fetchone(
        """
        SELECT tenant_id, name, active_version, canary_version, canary_percent, updated_at
        FROM prompt_deployments WHERE tenant_id=? AND name=?
        """,
        (tenant, prompt_name),
    )
    active = None if deployment is None else deployment.get("active_version")
    canary = None if deployment is None else deployment.get("canary_version")
    percent = 0 if deployment is None else int(deployment.get("canary_percent") or 0)
    chosen_version: Optional[int] = None
    channel = "default"
    if canary is not None and percent > 0:
        if canary_bucket(tenant, prompt_name, str(seed or "")) < percent:
            chosen_version = int(canary)
            channel = "canary"
        elif active is not None:
            chosen_version = int(active)
            channel = "active"
    elif active is not None:
        chosen_version = int(active)
        channel = "active"
    if chosen_version is None:
        return ResolvedPrompt(
            source="default",
            name=prompt_name,
            version=None,
            channel="default",
            text=rendered_fallback,
        )
    row = db.fetchone(
        """
        SELECT template FROM prompt_versions
        WHERE tenant_id=? AND name=? AND version=?
        """,
        (tenant, prompt_name, chosen_version),
    )
    if row is None:
        return ResolvedPrompt(
            source="default",
            name=prompt_name,
            version=None,
            channel="default",
            text=rendered_fallback,
        )
    return ResolvedPrompt(
        source="registry",
        name=prompt_name,
        version=chosen_version,
        channel=channel,
        text=render_template(str(row.get("template") or ""), variables),
    )


def _resolve_pinned_prompt(
    tenant_id: str,
    name: str,
    version: int,
    *,
    fallback: str,
    variables: Optional[Mapping[str, Any]] = None,
) -> ResolvedPrompt:
    """Load one immutable version. Does not read or write canary weights."""
    row = get_db().fetchone(
        """
        SELECT template FROM prompt_versions
        WHERE tenant_id=? AND name=? AND version=?
        """,
        (tenant_id, name, int(version)),
    )
    if row is None:
        return ResolvedPrompt(
            source="default",
            name=name,
            version=None,
            channel="default",
            text=fallback,
        )
    return ResolvedPrompt(
        source="registry",
        name=name,
        version=int(version),
        channel="pinned",
        text=render_template(str(row.get("template") or ""), variables),
    )


@contextmanager
def pinned_prompt_versions(pins: Optional[Mapping[str, int]]) -> Iterator[None]:
    """Pin prompt versions for the current context without changing deployments."""
    cleaned: Dict[str, int] = {}
    for raw_name, raw_version in dict(pins or {}).items():
        name = validate_prompt_name(str(raw_name))
        try:
            version = int(raw_version)
        except (TypeError, ValueError) as exc:
            raise PromptRegistryError("pinned version must be an integer") from exc
        if version < 1:
            raise PromptRegistryError("pinned version must be >= 1")
        cleaned[name] = version
    token = _prompt_pins.set(cleaned or None)
    try:
        yield
    finally:
        _prompt_pins.reset(token)


def annotate_prompt_span(resolved: ResolvedPrompt) -> None:
    """Attach prompt registry attributes to the active GenAI span when tracing."""
    if resolved.source == "default" or resolved.version is None:
        return
    try:
        from proagent_os.observability.otel import current_span

        span = current_span()
        if span is None:
            return
        span.set_attribute("proagent.prompt.name", resolved.name)
        span.set_attribute("proagent.prompt.version", int(resolved.version))
        span.set_attribute("proagent.prompt.channel", resolved.channel)
    except Exception:
        logger.debug("prompt span annotation skipped", exc_info=True)


def record_prompt_resolved(
    tenant_id: str,
    resolved: ResolvedPrompt,
    *,
    task_id: str = "",
) -> None:
    if resolved.source == "default" or resolved.version is None:
        return
    _audit(
        tenant_id,
        EVENT_PROMPT_RESOLVED,
        task_id=task_id,
        actor="orchestrator",
        details={
            "name": resolved.name,
            "version": resolved.version,
            "channel": resolved.channel,
            "source": resolved.source,
            "prompt_versions": {resolved.name: resolved.version},
        },
    )
    annotate_prompt_span(resolved)


def apply_harness_prompt(
    name: str,
    fallback: str,
    *,
    tenant_id: str = "",
    task_id: str = "",
    seed: str = "",
    variables: Optional[Mapping[str, Any]] = None,
    record: bool = True,
) -> str:
    """Resolve a harness role prompt. Empty tenant keeps the built-in text."""
    tenant = str(tenant_id or "").strip()
    if not tenant:
        try:
            from proagent_os.metering import current_tenant_id

            tenant = str(current_tenant_id() or "")
        except Exception:
            tenant = ""
    run_id = str(task_id or seed or "")
    resolved = resolve_prompt(
        tenant,
        name,
        seed=run_id,
        fallback=fallback,
        variables=variables,
    )
    _remember_prompt_resolution(resolved)
    if record and tenant:
        record_prompt_resolved(tenant, resolved, task_id=run_id)
    return resolved.text


def _remember_prompt_resolution(resolved: ResolvedPrompt) -> None:
    current = _prompt_resolutions.get()
    updated = dict(current or {})
    updated[resolved.name] = resolved
    _prompt_resolutions.set(updated)


def remembered_prompt_resolution(name: str) -> Optional[ResolvedPrompt]:
    current = _prompt_resolutions.get() or {}
    return current.get(str(name or ""))


def prompt_resolution_metadata(resolved: Optional[ResolvedPrompt]) -> Optional[Dict[str, Any]]:
    if resolved is None or resolved.source == "default" or resolved.version is None:
        return None
    return {
        "name": resolved.name,
        "version": int(resolved.version),
        "channel": resolved.channel,
        "source": resolved.source,
    }


def restore_prompt_resolution(meta: Any) -> Optional[ResolvedPrompt]:
    """Re-annotate a resumed run with the prompt version actually sent earlier."""
    if not isinstance(meta, Mapping):
        return None
    name = str(meta.get("name") or "").strip()
    source = str(meta.get("source") or "")
    channel = str(meta.get("channel") or "")
    try:
        version = int(meta.get("version"))
    except (TypeError, ValueError):
        return None
    if not name or source == "default" or version < 1:
        return None
    resolved = ResolvedPrompt(
        source=source or "registry",
        name=name,
        version=version,
        channel=channel or "active",
        text="",
    )
    _remember_prompt_resolution(resolved)
    annotate_prompt_span(resolved)
    return resolved
