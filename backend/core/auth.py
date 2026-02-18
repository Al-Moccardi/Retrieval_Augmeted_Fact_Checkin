from __future__ import annotations

from dataclasses import dataclass

from fastapi import Header, HTTPException


@dataclass(frozen=True)
class AuthSettings:
    admin_api_key: str = ""
    analyst_api_key: str = ""


def require_role(settings: AuthSettings, allowed_roles: set[str]):
    """Dependency factory for simple API-key RBAC.

    Header: X-API-Key
    """

    async def _dep(x_api_key: str | None = Header(default=None, alias="X-API-Key")) -> dict:
        # local/dev compatibility: if no keys configured, bypass auth
        if not (settings.admin_api_key or settings.analyst_api_key):
            return {"role": "admin", "auth": "disabled"}

        if not x_api_key:
            raise HTTPException(status_code=401, detail="Missing X-API-Key")

        role = None
        if settings.admin_api_key and x_api_key == settings.admin_api_key:
            role = "admin"
        elif settings.analyst_api_key and x_api_key == settings.analyst_api_key:
            role = "analyst"

        if role is None:
            raise HTTPException(status_code=401, detail="Invalid API key")
        if role not in allowed_roles:
            raise HTTPException(status_code=403, detail="Forbidden")
        return {"role": role, "auth": "enabled"}

    return _dep
