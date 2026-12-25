"""Request authentication.

Default mode is ``api_key``: the admin key and tenant API keys behave as they
did before roles existed. Each principal gains a ``role``.

``oidc`` mode still accepts those keys, so a configured-but-unwired issuer
does not lock operators out. Any other bearer is a JWT, and only a registered
``TokenVerifier`` can accept it. Incomplete OIDC settings never reach this
function: startup raises ``AuthConfigError`` first.

Named scoped keys in ``tenant_api_keys`` authenticate after the admin key and
the tenant primary key. Their ``scopes`` further restrict ``enforce``.
"""

from __future__ import annotations

from typing import Annotated, Any, Mapping, Optional

from fastapi import Depends, Header, HTTPException, status

from proagent_os.config import get_settings
from proagent_os.db import get_db
from proagent_os.keys import key_usable
from proagent_os.oidc import (
    OIDC_VERIFIER_MISSING,
    InvalidToken,
    claims_from_payload,
    get_token_verifier,
)
from proagent_os.rbac import Permission, Role, has_permission, resolve_tenant_role
from proagent_os.tenant_api_keys import (
    lookup_scoped_key,
    parse_scopes,
    touch_last_used,
    key_is_usable,
)


def extract_bearer(authorization: Optional[str]) -> Optional[str]:
    if not authorization or not authorization.lower().startswith("bearer "):
        return None
    token = authorization.split(" ", 1)[1].strip()
    return token or None


def extract_request_token(
    authorization: Optional[str] = None,
    x_api_key: Optional[str] = None,
) -> Optional[str]:
    """Prefer ``Authorization: Bearer``, then ``X-API-Key``."""
    bearer = extract_bearer(authorization)
    if bearer:
        return bearer
    header = (x_api_key or "").strip()
    return header or None


def enforce(principal: Mapping[str, Any], permission: Permission) -> None:
    """403 when ``principal``'s role or scoped-key scopes omit ``permission``."""
    role = str(principal.get("role") or "")
    if not has_permission(role, permission):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=f"Role {role or 'unknown'} cannot {permission.value}",
        )
    scopes = principal.get("scopes")
    if scopes is not None and permission.value not in {str(item) for item in scopes}:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=f"API key scopes cannot {permission.value}",
        )


def enforce_if_scoped(principal: Mapping[str, Any], permission: Permission) -> None:
    """Apply ``enforce`` only for named scoped keys.

    Primary tenant keys keep historical ungated routes (KB ingest, monitors,
    brand update). A scoped key still needs the matching permission.
    """
    if principal.get("scopes") is None:
        return
    enforce(principal, permission)


def _admin_principal(token: str, *, auth_method: str) -> dict:
    return {
        "id": "admin",
        "name": "Admin",
        "api_key": token if auth_method == "admin_key" else "",
        "is_admin": True,
        "key_status": "active",
        "role": Role.ADMIN.value,
        "auth_method": auth_method,
    }


def _tenant_api_key_principal(row: dict) -> dict:
    row["is_admin"] = False
    row["role"] = resolve_tenant_role(row["id"]).value
    row["auth_method"] = "api_key"
    return row


def _scoped_api_key_principal(tenant_row: dict, key_row: Mapping[str, Any]) -> dict:
    principal = dict(tenant_row)
    # Never copy the tenant primary secret onto a scoped-key principal.
    principal["api_key"] = ""
    principal["is_admin"] = False
    principal["role"] = resolve_tenant_role(tenant_row["id"]).value
    principal["auth_method"] = "scoped_api_key"
    principal["scopes"] = parse_scopes(key_row.get("scopes_json") or "[]")
    principal["scoped_key_id"] = str(key_row.get("id") or "")
    principal["key_prefix"] = str(key_row.get("key_prefix") or "")
    principal["key_status"] = "active"
    return principal


def _principal_from_claims(claims: Mapping[str, Any]) -> dict:
    role = Role(claims["role"])
    sub = str(claims["sub"])
    if role is Role.ADMIN:
        principal = _admin_principal("", auth_method="oidc")
        principal["name"] = claims.get("name") or sub
        principal["sub"] = sub
        return principal
    tenant_id = str(claims["tenant_id"])
    row = get_db().fetchone("SELECT * FROM tenants WHERE id=?", (tenant_id,))
    if row is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="OIDC token tenant_id does not match a tenant",
        )
    # Drop the stored API key so an SSO caller does not receive that secret.
    row["api_key"] = ""
    row["is_admin"] = False
    row["role"] = role.value
    row["auth_method"] = "oidc"
    row["sub"] = sub
    return row


def _principal_from_oidc_bearer(token: str) -> dict:
    verifier = get_token_verifier()
    if verifier is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=OIDC_VERIFIER_MISSING,
        )
    try:
        raw = verifier.verify(token)
        settings = get_settings()
        claims = claims_from_payload(
            raw,
            issuer=settings.oidc_issuer.strip(),
            audience=settings.oidc_audience.strip(),
        )
    except InvalidToken as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=exc.detail,
        ) from None
    return _principal_from_claims(claims)


def _principal_from_scoped_key(token: str) -> Optional[dict]:
    key_row = lookup_scoped_key(token)
    if key_row is None:
        return None
    # Revoked, expired, and unknown secrets share one 401 so a dead key is
    # not confirmed.
    if not key_is_usable(key_row):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid API key")
    tenant_row = get_db().fetchone("SELECT * FROM tenants WHERE id=?", (key_row["tenant_id"],))
    if tenant_row is None:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid API key")
    touch_last_used(str(key_row["id"]))
    return _scoped_api_key_principal(tenant_row, key_row)


async def require_tenant(
    authorization: Annotated[Optional[str], Header()] = None,
    x_api_key: Annotated[Optional[str], Header()] = None,
) -> dict:
    token = extract_request_token(authorization, x_api_key)
    if not token:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Missing Bearer token")
    settings = get_settings()
    if token == settings.admin_key:
        return _admin_principal(token, auth_method="admin_key")
    row = get_db().fetchone("SELECT * FROM tenants WHERE api_key = ?", (token,))
    # Revoked and unknown secrets share one error so a revoked key is not confirmed.
    if row and key_usable(row):
        return _tenant_api_key_principal(row)
    scoped = _principal_from_scoped_key(token)
    if scoped is not None:
        return scoped
    # Only a compact JWT is an OIDC bearer. Revoked keys and other secrets
    # stay on the same 401 as an unknown key, so a revoked key is not confirmed.
    if settings.auth_mode == "oidc" and _looks_like_compact_jwt(token):
        return _principal_from_oidc_bearer(token)
    raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid API key")


def _looks_like_compact_jwt(token: str) -> bool:
    parts = token.split(".")
    return len(parts) == 3 and all(parts)


async def require_admin(tenant: Annotated[dict, Depends(require_tenant)]) -> dict:
    if tenant.get("role") != Role.ADMIN.value:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Admin key required")
    return tenant


TenantDep = Annotated[dict, Depends(require_tenant)]
AdminDep = Annotated[dict, Depends(require_admin)]
