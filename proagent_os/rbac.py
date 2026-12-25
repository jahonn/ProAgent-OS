"""Roles for the admin key and tenant API keys.

These roles are a small matrix, not a full policy language.

* ``admin`` — the bootstrap admin key, or a future IdP token that carries this role.
* ``tenant_operator`` — a normal tenant API key. This is today's write access,
  including HITL approve/reject (``task.decide``).
* ``tenant_runner`` — create and run tasks. Cannot approve or reject a gated pause.
* ``tenant_approver`` — inspect tasks and decide HITL pauses. Cannot create or run
  a task, and does not need the admin key.
* ``tenant_readonly`` — the same tenant, without the mutations this sketch gates.

A tenant key is ``tenant_operator`` unless ``tenant_role_overrides`` says
otherwise. That table cannot store ``admin``. An override does not apply to
an OIDC token; the token's ``role`` claim is the role for that request.

Permission checks in this module are pure. HTTP 403 lives in
``proagent_os.auth.enforce``.
"""

from __future__ import annotations

import logging
import sqlite3
from enum import Enum
from typing import Dict, Mapping

from proagent_os.db import get_db, utcnow

logger = logging.getLogger("proagent.rbac")


class Role(str, Enum):
    ADMIN = "admin"
    TENANT_OPERATOR = "tenant_operator"
    TENANT_RUNNER = "tenant_runner"
    TENANT_APPROVER = "tenant_approver"
    TENANT_READONLY = "tenant_readonly"


class Permission(str, Enum):
    TENANT_LIST = "tenant.list"
    TENANT_CREATE = "tenant.create"
    API_KEY_ROTATE_SELF = "apikey.rotate_self"
    API_KEY_REVOKE_SELF = "apikey.revoke_self"
    API_KEY_ROTATE_ANY = "apikey.rotate_any"
    API_KEY_REVOKE_ANY = "apikey.revoke_any"
    API_KEY_MANAGE = "apikey.manage"
    RECOMMENDATION_READ = "recommendation.read"
    RECOMMENDATION_DECIDE = "recommendation.decide"
    USAGE_READ = "usage.read"
    TASK_READ = "task.read"
    TASK_WRITE = "task.write"
    TASK_RUN = "task.run"
    TASK_DECIDE = "task.decide"
    TENANT_POLICY_READ = "tenant.policy.read"
    TENANT_POLICY_WRITE = "tenant.policy.write"
    TENANT_BRAND_WRITE = "tenant.brand.write"
    MONITOR_WRITE = "monitor.write"
    PROMPT_READ = "prompt.read"
    PROMPT_WRITE = "prompt.write"
    DLP_READ = "dlp.read"
    DLP_WRITE = "dlp.write"
    FEEDBACK_READ = "feedback.read"
    FEEDBACK_WRITE = "feedback.write"
    EVAL_READ = "eval.read"
    EVAL_WRITE = "eval.write"
    CACHE_READ = "cache.read"
    CACHE_WRITE = "cache.write"
    HTTP_TOOLS_READ = "http_tools.read"
    HTTP_TOOLS_WRITE = "http_tools.write"
    TRIGGERS_READ = "triggers.read"
    TRIGGERS_WRITE = "triggers.write"
    OPS_WRITE = "ops.write"


# Admin does not decide recommendations. Those routes stay on a tenant key,
# which is the behavior callers already have. Admin does carry ``task.decide``
# in this matrix; task resume/reject still require a tenant API key (HTTP 400),
# matching the previous HITL route guard.
ROLE_PERMISSIONS: Mapping[Role, frozenset[Permission]] = {
    Role.ADMIN: frozenset(
        {
            Permission.TENANT_LIST,
            Permission.TENANT_CREATE,
            Permission.API_KEY_ROTATE_ANY,
            Permission.API_KEY_REVOKE_ANY,
            Permission.USAGE_READ,
            Permission.TASK_READ,
            Permission.TASK_DECIDE,
            Permission.TENANT_POLICY_READ,
            Permission.TENANT_POLICY_WRITE,
            Permission.PROMPT_READ,
            Permission.DLP_READ,
            Permission.FEEDBACK_READ,
            Permission.EVAL_READ,
            Permission.CACHE_READ,
            Permission.HTTP_TOOLS_READ,
            Permission.TRIGGERS_READ,
            Permission.OPS_WRITE,
        }
    ),
    Role.TENANT_OPERATOR: frozenset(
        {
            Permission.API_KEY_ROTATE_SELF,
            Permission.API_KEY_REVOKE_SELF,
            Permission.API_KEY_MANAGE,
            Permission.RECOMMENDATION_READ,
            Permission.RECOMMENDATION_DECIDE,
            Permission.USAGE_READ,
            Permission.TASK_READ,
            Permission.TASK_WRITE,
            Permission.TASK_RUN,
            Permission.TASK_DECIDE,
            Permission.TENANT_POLICY_READ,
            Permission.TENANT_POLICY_WRITE,
            Permission.TENANT_BRAND_WRITE,
            Permission.MONITOR_WRITE,
            Permission.PROMPT_READ,
            Permission.PROMPT_WRITE,
            Permission.DLP_READ,
            Permission.DLP_WRITE,
            Permission.FEEDBACK_READ,
            Permission.FEEDBACK_WRITE,
            Permission.EVAL_READ,
            Permission.EVAL_WRITE,
            Permission.CACHE_READ,
            Permission.CACHE_WRITE,
            Permission.HTTP_TOOLS_READ,
            Permission.HTTP_TOOLS_WRITE,
            Permission.TRIGGERS_READ,
            Permission.TRIGGERS_WRITE,
        }
    ),
    Role.TENANT_RUNNER: frozenset(
        {
            Permission.RECOMMENDATION_READ,
            Permission.USAGE_READ,
            Permission.TASK_READ,
            Permission.TASK_WRITE,
            Permission.TASK_RUN,
            Permission.TENANT_POLICY_READ,
            Permission.PROMPT_READ,
            Permission.DLP_READ,
            Permission.FEEDBACK_READ,
            Permission.EVAL_READ,
            Permission.CACHE_READ,
            Permission.HTTP_TOOLS_READ,
            Permission.TRIGGERS_READ,
        }
    ),
    Role.TENANT_APPROVER: frozenset(
        {
            Permission.RECOMMENDATION_READ,
            Permission.USAGE_READ,
            Permission.TASK_READ,
            Permission.TASK_DECIDE,
            Permission.TENANT_POLICY_READ,
            Permission.PROMPT_READ,
            Permission.DLP_READ,
            Permission.FEEDBACK_READ,
            Permission.EVAL_READ,
            Permission.CACHE_READ,
            Permission.HTTP_TOOLS_READ,
            Permission.TRIGGERS_READ,
        }
    ),
    Role.TENANT_READONLY: frozenset(
        {
            Permission.RECOMMENDATION_READ,
            Permission.USAGE_READ,
            Permission.TASK_READ,
            Permission.TENANT_POLICY_READ,
            Permission.PROMPT_READ,
            Permission.DLP_READ,
            Permission.FEEDBACK_READ,
            Permission.EVAL_READ,
            Permission.CACHE_READ,
            Permission.HTTP_TOOLS_READ,
            Permission.TRIGGERS_READ,
        }
    ),
}

_TENANT_KEY_ROLES = frozenset(
    {
        Role.TENANT_OPERATOR,
        Role.TENANT_RUNNER,
        Role.TENANT_APPROVER,
        Role.TENANT_READONLY,
    }
)

TENANT_KEY_ROLE_VALUES = tuple(sorted(role.value for role in _TENANT_KEY_ROLES))

KNOWN_PERMISSION_VALUES = frozenset(permission.value for permission in Permission)


def has_permission(role: str | None, permission: Permission) -> bool:
    try:
        parsed = Role(role or "")
    except ValueError:
        return False
    return permission in ROLE_PERMISSIONS[parsed]


def role_permission_values(role: str | None) -> frozenset[str]:
    """Permission strings granted to ``role``. Unknown roles grant nothing."""
    try:
        parsed = Role(role or "")
    except ValueError:
        return frozenset()
    return frozenset(permission.value for permission in ROLE_PERMISSIONS[parsed])


def effective_tenant_role(stored: str | None) -> Role:
    """Map a stored override to a tenant-key role. Anything else is operator."""
    try:
        parsed = Role(stored or "")
    except ValueError:
        return Role.TENANT_OPERATOR
    if parsed not in _TENANT_KEY_ROLES:
        return Role.TENANT_OPERATOR
    return parsed


def resolve_tenant_role(tenant_id: str) -> Role:
    row = get_db().fetchone(
        "SELECT role FROM tenant_role_overrides WHERE tenant_id=?",
        (tenant_id,),
    )
    if row is None:
        return Role.TENANT_OPERATOR
    return effective_tenant_role(row.get("role"))


def load_role_overrides() -> Dict[str, str]:
    rows = get_db().fetchall("SELECT tenant_id, role FROM tenant_role_overrides")
    return {
        row["tenant_id"]: effective_tenant_role(row.get("role")).value
        for row in rows
    }


def set_tenant_role(tenant_id: str, role: str) -> Dict[str, str]:
    """Record the API-key role for one tenant. ``admin`` is rejected.

    Raises ``KeyError`` when the tenant does not exist and ``ValueError``
    when ``role`` is not a tenant-key role.
    """
    try:
        parsed = Role(role)
    except ValueError as exc:
        raise ValueError(
            "role must be tenant_operator, tenant_runner, tenant_approver, or tenant_readonly"
        ) from exc
    if parsed not in _TENANT_KEY_ROLES:
        raise ValueError("admin is reserved for the admin key and a future IdP claim")
    found = get_db().fetchone("SELECT id FROM tenants WHERE id=?", (tenant_id,))
    if found is None:
        raise KeyError(tenant_id)
    now = utcnow()
    try:
        with get_db().connect() as conn:
            conn.execute(
                """
                INSERT INTO tenant_role_overrides (tenant_id, role, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(tenant_id) DO UPDATE SET
                    role=excluded.role,
                    updated_at=excluded.updated_at
                """,
                (tenant_id, parsed.value, now),
            )
    except sqlite3.IntegrityError as exc:
        raise KeyError(tenant_id) from exc
    logger.info("tenant_role tenant_id=%s role=%s", tenant_id, parsed.value)
    return {"tenant_id": tenant_id, "role": parsed.value, "updated_at": now}
