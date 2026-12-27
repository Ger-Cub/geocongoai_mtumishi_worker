"""Independent, fail-closed authorization policy for the MCP pilot.

This module does not authenticate callers and has no effect until its guard is
called at every trusted MCP entry point. See MCP_OAUTH_SETUP.md.
"""
from __future__ import annotations

import os
import re
from uuid import UUID

from fastapi import HTTPException


_UUID = re.compile(r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}", re.ASCII)


def _parse_uuid(value: object) -> UUID:
    # UUID() also accepts braces, URNs and unhyphenated strings; do not silently
    # accept those forms in security configuration or authenticated identities.
    if not isinstance(value, str) or not _UUID.fullmatch(value):
        raise ValueError("Invalid UUID")
    return UUID(value)


def require_pilot_user(user_id: object) -> None:
    """Require an authenticated or securely state-bound user's pilot access.

    Never pass an unverified request field or a decoded-but-unverified token.
    Disabled or invalid configuration is unavailable; an invalid or unlisted
    identity is forbidden. No configuration or identity is included in errors.
    """
    if os.getenv("MCP_PILOT_ENABLED") != "1":
        raise HTTPException(503, "Pilote MCP indisponible")

    configured = os.getenv("MCP_PILOT_ALLOWED_USER_IDS", "")
    try:
        entries = configured.split(",")
        allowed = {_parse_uuid(entry.strip()) for entry in entries}
    except ValueError:
        raise HTTPException(503, "Pilote MCP indisponible") from None

    try:
        identity = _parse_uuid(user_id)
    except ValueError:
        raise HTTPException(403, "Accès au pilote MCP refusé") from None
    if identity not in allowed:
        raise HTTPException(403, "Accès au pilote MCP refusé")