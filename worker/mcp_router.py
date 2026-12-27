"""FastAPI routes for personal MCP servers."""
from __future__ import annotations

import asyncio
import logging
import os
import re
from datetime import datetime, timezone
from typing import Annotated, Any, Dict, List, Optional
from uuid import UUID

from fastapi import APIRouter, Header, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse
from fastapi.routing import APIRoute
from pydantic import BaseModel, Field, field_validator
from supabase import create_client

from worker import mcp_gateway, mcp_approval, mcp_oauth_pilot as pilot
from worker.config import load_config
from worker.mcp_manager import MCPManager, MCPSecretError
from worker.mcp_pilot_authorization import require_pilot_user

logger = logging.getLogger("geocongoai.worker.mcp.router")


class MCPRoute(APIRoute):
    def get_route_handler(self):
        handler = super().get_route_handler()
        is_server_write = ((self.path.endswith("/servers") and "POST" in self.methods)
                           or (self.path.endswith("/servers/{server_id}") and "PATCH" in self.methods))

        async def safe_handler(request: Request):
            try:
                return await handler(request)
            except RequestValidationError:
                # FastAPI normally includes the invalid input, potentially an
                # entire request body containing a URL, in its 422 response.
                if is_server_write:
                    raise HTTPException(422, "Données du serveur MCP invalides") from None
                raise

        return safe_handler


router = APIRouter(prefix="/api/mcp", tags=["mtumishi-mcp"], route_class=MCPRoute)


# Keep this syntax in sync with gateway/policy.py. Acceptance here does not
# authorize a destination: the gateway still enforces its allowlist and egress policy.
_ENDPOINT_PATTERN = re.compile(
    r"https://(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+[a-z]{2,63}/[a-zA-Z0-9_./~-]*"
)


def _validate_endpoint(value: Any) -> Optional[str]:
    if value is None:
        return None
    if not isinstance(value, str) or any(ord(char) < 32 or ord(char) == 127 for char in value):
        raise HTTPException(400, "endpoint_url invalide : utilisez une URL HTTPS conforme à la passerelle, sans identifiants, query ni fragment")
    value = value.strip()
    if not value:
        return None
    if (len(value) > 512 or not _ENDPOINT_PATTERN.fullmatch(value)
            or any(part in (".", "..") for part in value.split("/", 3)[-1].split("/"))
            or "//" in value.split("/", 3)[-1]):
        raise HTTPException(400, "endpoint_url invalide : utilisez une URL HTTPS conforme à la passerelle, sans identifiants, query ni fragment")
    return value


class MCPServerEndpoint(BaseModel):
    endpoint_url: Optional[str] = Field(default=None, max_length=2048)

    @field_validator("endpoint_url", mode="before")
    @classmethod
    def validate_endpoint_url(cls, value: Any) -> Optional[str]:
        # Raise HTTPException rather than a Pydantic error, which echoes input.
        return _validate_endpoint(value)


class MCPServerCreate(MCPServerEndpoint):
    name: str = Field(min_length=1, max_length=100)
    transport: str = Field(pattern="^(sse|http|stdio)$")
    command: Optional[str] = Field(default=None, max_length=2048)
    args: List[str] = Field(default_factory=list, max_length=128)
    env: Optional[Dict[str, str]] = None
    headers: Optional[Dict[str, str]] = None
    auth_mode: str = Field(default="none", pattern="^(none|bearer|oauth)$")
    is_enabled: bool = True
    destructive_tools: List[str] = Field(default_factory=list, max_length=256)


class MCPServerUpdate(MCPServerEndpoint):
    name: Optional[str] = Field(default=None, min_length=1, max_length=100)
    transport: Optional[str] = Field(default=None, pattern="^(sse|http|stdio)$")
    command: Optional[str] = Field(default=None, max_length=2048)
    args: Optional[List[str]] = Field(default=None, max_length=128)
    env: Optional[Dict[str, str]] = None
    headers: Optional[Dict[str, str]] = None
    auth_mode: Optional[str] = Field(default=None, pattern="^(none|bearer|oauth)$")
    is_enabled: Optional[bool] = None
    destructive_tools: Optional[List[str]] = Field(default=None, max_length=256)


class MCPToolCall(BaseModel):
    arguments: Dict[str, Any] = Field(default_factory=dict)
    confirmed: bool = False
    approval_id: Optional[UUID] = None
    decision: Optional[str] = Field(default=None, pattern="^(approve|deny)$")
    session_id: Optional[str] = Field(default=None, max_length=200)
    run_id: Optional[UUID] = None


def _authenticate_user(authorization: Optional[str]) -> str:
    config = load_config()
    if not authorization:
        raise HTTPException(401, "Authentification Supabase requise")
    scheme, _, token = authorization.partition(" ")
    token = token.strip()
    if scheme.lower() != "bearer" or not token:
        raise HTTPException(401, "Jeton Bearer invalide")
    try:
        client = create_client(config.supabase_url, config.supabase_service_role_key)
        response = client.auth.get_user(token)
        user = getattr(response, "user", None)
        user_id = getattr(user, "id", None)
        if not user_id:
            raise HTTPException(401, "Session Supabase invalide")
        return str(user_id)
    except HTTPException:
        raise
    except Exception as exc:
        logger.warning("Supabase JWT validation failed")
        raise HTTPException(401, "Session Supabase expirée ou invalide") from exc


def _verify_user(authorization: Optional[str]) -> str:
    user_id = _authenticate_user(authorization)
    require_pilot_user(user_id)
    return user_id


def _client():
    config = load_config()
    return create_client(config.supabase_url, config.supabase_service_role_key)


def _public_row(row: Dict[str, Any]) -> Dict[str, Any]:
    redacted = dict(row)
    # Legacy rows or writes outside this API may contain credentials in URLs.
    try:
        _validate_endpoint(redacted.get("endpoint_url"))
    except HTTPException:
        redacted["endpoint_url"] = None
    redacted.pop("env_ciphertext", None)
    redacted.pop("headers_ciphertext", None)
    redacted.pop("oauth_tokens_ciphertext", None)
    redacted.pop("oauth_client_ciphertext", None)
    # These fields are writable by the Supabase client, not authoritative
    # evidence of a live worker session or of an approved tool inventory.
    if redacted.get("status") in ("connected", "connecting"):
        redacted["status"] = "disconnected"
    redacted["tools"] = []
    redacted["connected_at"] = None
    if redacted.get("last_error"):
        redacted["last_error"] = "Une erreur MCP s’est produite."
    if pilot.provider(row):
        redacted["oauth_available"] = True
        try:
            pilot.access(row)
            redacted["status"] = "connected"
        except HTTPException:
            pass
    return redacted


def _manager(request: Request) -> MCPManager:
    manager = getattr(request.app.state, "mcp_manager", None)
    if manager is None:
        raise HTTPException(503, "Gestionnaire MCP indisponible")
    return manager


@router.get("/servers")
async def list_servers(authorization: Annotated[Optional[str], Header()] = None):
    user_id = _verify_user(authorization)
    response = (
        _client().table("mcp_servers")
        .select("*")
        .eq("user_id", user_id)
        .eq("scope", "personal")
        .order("name")
        .execute()
    )
    return {"servers": [_public_row(row) for row in (response.data or [])],
            "discovery_enabled": mcp_gateway.enabled(),
            "oauth_enabled": mcp_gateway.enabled() and os.getenv("MCP_OAUTH_ENABLED") == "1"
            and bool(os.getenv("MCP_OAUTH_PROVIDERS") and os.getenv("MCP_SECRET_KEY"))}


@router.post("/servers", status_code=201)
async def create_server(
    payload: MCPServerCreate,
    request: Request,
    authorization: Annotated[Optional[str], Header()] = None,
):
    user_id = _verify_user(authorization)
    manager = _manager(request)

    if not payload.name.strip():
        raise HTTPException(400, "name ne peut pas être vide")
    if payload.transport in ("sse", "http"):
        if not payload.endpoint_url or not payload.endpoint_url.strip():
            raise HTTPException(400, "endpoint_url est requis pour SSE ou HTTP")
    else:
        if not payload.command or not payload.command.strip():
            raise HTTPException(400, "command est requise pour STDIO")

    try:
        if payload.auth_mode == "oauth" and (payload.env or payload.headers):
            raise HTTPException(400, "Ne saisissez pas de token manuel avec le mode OAuth")
        env_ciphertext = manager.encrypt_secret_map(payload.env)
        headers_ciphertext = manager.encrypt_secret_map(payload.headers)
    except MCPSecretError as exc:
        raise HTTPException(503, "Configuration des secrets MCP indisponible") from exc

    row = {
        "user_id": user_id,
        "name": payload.name.strip(),
        "transport": payload.transport,
        "endpoint_url": payload.endpoint_url.strip() if payload.endpoint_url else None,
        "command": payload.command.strip() if payload.command else None,
        "args": payload.args,
        "env_ciphertext": env_ciphertext,
        "headers_ciphertext": headers_ciphertext,
        "auth_mode": payload.auth_mode,
        "scope": "personal",
        "is_enabled": payload.is_enabled,
        "status": "disconnected",
        "tools": [],
        "destructive_tools": payload.destructive_tools,
    }

    try:
        response = _client().table("mcp_servers").insert(row).execute()
    except Exception as exc:
        logger.warning("MCP server insert failed user=%s", user_id)
        raise HTTPException(409, "Serveur MCP introuvable ou nom déjà utilisé") from exc
    if not response.data:
        raise HTTPException(500, "Impossible de créer le serveur MCP")
    created = response.data[0]
    return _public_row(created)


@router.patch("/servers/{server_id}")
async def update_server(
    server_id: UUID,
    payload: MCPServerUpdate,
    request: Request,
    authorization: Annotated[Optional[str], Header()] = None,
):
    user_id = _verify_user(authorization)
    manager = _manager(request)
    client = _client()
    response = (
        client.table("mcp_servers")
        .select("*")
        .eq("id", str(server_id))
        .eq("user_id", user_id)
        .eq("scope", "personal")
        .limit(1)
        .execute()
    )
    if not response.data:
        raise HTTPException(404, "Serveur MCP introuvable")
    existing = response.data[0]

    changes = payload.model_dump(exclude_unset=True)
    for field in ("name", "transport", "args", "auth_mode", "is_enabled", "destructive_tools"):
        if field in changes and changes[field] is None:
            raise HTTPException(400, f"{field} ne peut pas être nul")
    if changes.get("auth_mode", existing.get("auth_mode")) == "oauth" and (changes.get("env") or changes.get("headers")):
        raise HTTPException(400, "Ne saisissez pas de token manuel avec le mode OAuth")
    for secret_field in ("env", "headers"):
        if secret_field in changes:
            try:
                ciphertext = manager.encrypt_secret_map(changes.pop(secret_field))
            except MCPSecretError as exc:
                raise HTTPException(503, "Configuration des secrets MCP indisponible") from exc
            changes[f"{secret_field}_ciphertext"] = ciphertext
    if "name" in changes:
        changes["name"] = changes["name"].strip()
        if not changes["name"]:
            raise HTTPException(400, "name ne peut pas être vide")
    if "endpoint_url" in changes and changes["endpoint_url"] is not None:
        changes["endpoint_url"] = changes["endpoint_url"].strip()
    if "command" in changes and changes["command"] is not None:
        changes["command"] = changes["command"].strip()

    transport = changes.get("transport", existing["transport"])
    endpoint_url = _validate_endpoint(changes.get("endpoint_url", existing.get("endpoint_url")))
    if transport in ("sse", "http") and not endpoint_url:
        raise HTTPException(400, "endpoint_url est requis pour SSE ou HTTP")
    if transport == "stdio" and not changes.get("command", existing.get("command")):
        raise HTTPException(400, "command est requise pour STDIO")
    if changes.get("auth_mode") == "oauth":
        changes["headers_ciphertext"] = None
        changes["env_ciphertext"] = None
    elif changes.get("auth_mode") is not None:
        changes["oauth_tokens_ciphertext"] = None
        changes["oauth_client_ciphertext"] = None

    if changes:
        if changes.get("is_enabled") is False or any(key in changes for key in ("transport", "endpoint_url", "command", "args", "auth_mode", "headers_ciphertext", "env_ciphertext")):
            await manager.disconnect(user_id, str(server_id))
            changes.update({
                "status": "disconnected", "last_error": None, "tools": [], "connected_at": None, "last_synced_at": None,
                "oauth_tokens_ciphertext": None, "oauth_client_ciphertext": None,
            })
        result = (
            client.table("mcp_servers")
            .update(changes)
            .eq("id", str(server_id))
            .eq("user_id", user_id)
            .eq("scope", "personal")
            .execute()
        )
        if not result.data:
            raise HTTPException(404, "Serveur MCP introuvable")
        updated = result.data[0]
    else:
        updated = existing

    return _public_row(updated)


@router.delete("/servers/{server_id}", status_code=204)
async def delete_server(
    server_id: UUID,
    request: Request,
    authorization: Annotated[Optional[str], Header()] = None,
):
    # Cleanup remains possible for authenticated owners removed from the pilot.
    user_id = _authenticate_user(authorization)
    await _manager(request).disconnect(user_id, str(server_id))
    response = (
        _client().table("mcp_servers")
        .delete()
        .eq("id", str(server_id))
        .eq("user_id", user_id)
        .eq("scope", "personal")
        .execute()
    )
    if not response.data:
        raise HTTPException(404, "Serveur MCP introuvable")
    return None


@router.post("/servers/{server_id}/sync")
async def sync_server(
    server_id: UUID,
    request: Request,
    authorization: Annotated[Optional[str], Header()] = None,
):
    user_id = _verify_user(authorization)
    client = _client()
    response = (
        client.table("mcp_servers")
        .select("*")
        .eq("id", str(server_id))
        .eq("user_id", user_id)
        .eq("scope", "personal")
        .limit(1)
        .execute()
    )
    if not response.data:
        raise HTTPException(404, "Serveur MCP introuvable")
    row = response.data[0]
    if not row.get("is_enabled"):
        raise HTTPException(409, "Activez le serveur MCP avant la synchronisation")

    if mcp_gateway.enabled():
        # One-shot list only. No persisted inventory, connected state or agent exposure.
        revision = row["updated_at"]
        tools = await mcp_gateway.discover(row)
        current = (client.table("mcp_servers").select("*").eq("id", str(server_id))
                   .eq("user_id", user_id).eq("scope", "personal").eq("is_enabled", True)
                   .limit(1).execute())
        if not current.data or current.data[0]["updated_at"] != revision:
            raise HTTPException(409, "Configuration MCP modifiée pendant la découverte")
        for tool in tools:
            rule = mcp_approval.rules(row).get(tool["name"])
            if rule:
                tool.update(risk=rule["risk"], fields=rule["fields"])
        return {**_public_row(current.data[0]), "tools": tools, "status": "discovered"}

    manager = _manager(request)
    client.table("mcp_servers").update({"status": "connecting", "last_error": None, "tools": [], "connected_at": None}).eq("id", str(server_id)).eq("user_id", user_id).eq("scope", "personal").execute()
    try:
        if row.get("auth_mode") == "oauth":
            if not os.getenv("MCP_OAUTH_REDIRECT_URI", "").strip():
                client.table("mcp_servers").update({"status": "error", "last_error": "OAuth non configuré"}).eq("id", str(server_id)).eq("user_id", user_id).eq("scope", "personal").execute()
                raise HTTPException(503, "MCP_OAUTH_REDIRECT_URI doit être configurée")
            discovered = await manager.connect(user_id, row, persist=_oauth_persist(client, user_id, str(server_id)))
        else:
            discovered = await manager.connect(user_id, row)
        now = datetime.now(timezone.utc).isoformat()
        updated = (
            client.table("mcp_servers")
            .update({
                "status": "connected",
                "tools": discovered["tools"],
                "last_error": None,
                "connected_at": now,
                "last_synced_at": now,
            })
            .eq("id", str(server_id))
            .eq("user_id", user_id)
            .eq("scope", "personal")
            .eq("is_enabled", True)
            .eq("status", "connecting")
            .execute()
        )
        if not updated.data:
            await manager.disconnect(user_id, str(server_id))
            raise HTTPException(409, "Configuration MCP modifiée pendant la connexion")
        return _public_row(updated.data[0])
    except asyncio.TimeoutError:
        message = "La connexion MCP a expiré"
        client.table("mcp_servers").update({"status": "error", "last_error": message}).eq("id", str(server_id)).eq("user_id", user_id).eq("scope", "personal").eq("status", "connecting").execute()
        raise HTTPException(504, message)
    except HTTPException:
        raise
    except Exception as exc:
        message = "Connexion MCP impossible"
        client.table("mcp_servers").update({"status": "error", "last_error": message}).eq("id", str(server_id)).eq("user_id", user_id).eq("scope", "personal").eq("status", "connecting").execute()
        logger.warning("MCP sync failed server=%s user=%s", server_id, user_id)
        raise HTTPException(502, message) from exc


def _oauth_persist(client, user_id: str, server_id: str):
    async def persist(column: str, ciphertext: str) -> None:
        if column not in {"oauth_tokens_ciphertext", "oauth_client_ciphertext"}:
            raise ValueError("Champ OAuth non autorisé")
        require_pilot_user(user_id)
        response = await asyncio.to_thread(
            lambda: client.table("mcp_servers")
            .update({column: ciphertext})
            .eq("id", server_id)
            .eq("user_id", user_id)
            .eq("scope", "personal")
            .eq("is_enabled", True)
            .eq("auth_mode", "oauth")
            .in_("status", ["connecting", "connected"])
            .execute()
        )
        if not response.data:
            raise RuntimeError("Autorisation OAuth MCP révoquée")

    return persist


def _oauth_redirect_uri() -> str:
    redirect_uri = os.getenv("MCP_OAUTH_REDIRECT_URI", "").strip()
    if not redirect_uri:
        raise HTTPException(503, "MCP_OAUTH_REDIRECT_URI doit être configurée")
    from urllib.parse import urlparse

    try:
        parsed = urlparse(redirect_uri)
        hostname = parsed.hostname
        parsed.port  # Validate malformed ports before passing the URL to the SDK.
    except ValueError as exc:
        raise HTTPException(503, "MCP_OAUTH_REDIRECT_URI invalide") from exc
    if (parsed.scheme not in ("http", "https") or not hostname or parsed.username is not None
            or parsed.password is not None or parsed.fragment):
        raise HTTPException(503, "MCP_OAUTH_REDIRECT_URI invalide")
    if parsed.scheme != "https" and hostname not in ("localhost", "127.0.0.1", "::1"):
        raise HTTPException(503, "MCP_OAUTH_REDIRECT_URI doit utiliser HTTPS")
    return redirect_uri


@router.post("/servers/{server_id}/oauth/start")
async def start_oauth(
    server_id: UUID,
    request: Request,
    authorization: Annotated[Optional[str], Header()] = None,
):
    user_id = _verify_user(authorization)
    client = _client()
    response = (
        client.table("mcp_servers")
        .select("*")
        .eq("id", str(server_id))
        .eq("user_id", user_id)
        .eq("scope", "personal")
        .limit(1)
        .execute()
    )
    if not response.data:
        raise HTTPException(404, "Serveur MCP introuvable")
    row = response.data[0]
    if not row.get("is_enabled"):
        raise HTTPException(409, "Activez le serveur avant de lancer OAuth")
    if row.get("auth_mode") != "oauth":
        raise HTTPException(409, "Ce serveur n’utilise pas OAuth")
    return pilot.start(client, row)


class OAuthReply(BaseModel):
    code: str = Field(min_length=1, max_length=2048)
    state: str = Field(min_length=1, max_length=128)
    iss: str = Field(min_length=1, max_length=512)


@router.post("/servers/{server_id}/oauth/finish")
async def finish_oauth(server_id: UUID, payload: OAuthReply,
                       authorization: Annotated[Optional[str], Header()] = None):
    user_id = _verify_user(authorization)
    client = _client()
    found = (client.table("mcp_servers").select("*").eq("id", str(server_id))
             .eq("user_id", user_id).eq("scope", "personal").limit(1).execute())
    if not found.data:
        raise HTTPException(404, "Serveur MCP introuvable")
    return await pilot.finish(client, found.data[0], payload.state, payload.code, payload.iss)


@router.get("/oauth/callback", response_class=HTMLResponse)
async def oauth_callback(
    request: Request,
    code: Optional[str] = None,
    state: Optional[str] = None,
    iss: Optional[str] = None,
    error: Optional[str] = None,
):
    """The sessionless legacy callback is disabled, independently of the manager."""
    # Uvicorn logs the request URL after the handler returns; remove OAuth code/state first.
    request.scope["query_string"] = b""
    raise HTTPException(410, "Callback OAuth historique désactivé", headers={
        "Cache-Control": "no-store", "Referrer-Policy": "no-referrer"})


@router.get("/servers/{server_id}/oauth/status")
async def oauth_status(
    server_id: UUID,
    authorization: Annotated[Optional[str], Header()] = None,
):
    user_id = _verify_user(authorization)
    response = (
        _client().table("mcp_servers")
        .select("*")
        .eq("id", str(server_id))
        .eq("user_id", user_id)
        .eq("scope", "personal")
        .limit(1)
        .execute()
    )
    if not response.data:
        raise HTTPException(404, "Serveur MCP introuvable")
    return _public_row(response.data[0])


@router.post("/servers/{server_id}/disconnect")
async def disconnect_server(
    server_id: UUID,
    request: Request,
    authorization: Annotated[Optional[str], Header()] = None,
):
    user_id = _authenticate_user(authorization)
    client = _client()
    owner = (
        client.table("mcp_servers")
        .select("id")
        .eq("id", str(server_id))
        .eq("user_id", user_id)
        .eq("scope", "personal")
        .limit(1)
        .execute()
    )
    if not owner.data:
        raise HTTPException(404, "Serveur MCP introuvable")
    await _manager(request).disconnect(user_id, str(server_id))
    client.table("mcp_servers").update({
        "status": "disconnected", "last_error": None, "tools": [], "connected_at": None, "last_synced_at": None,
        "oauth_tokens_ciphertext": None, "oauth_client_ciphertext": None,
    }).eq("id", str(server_id)).eq("user_id", user_id).eq("scope", "personal").execute()
    return {"status": "disconnected"}


@router.post("/servers/{server_id}/tools/{tool_name}/call")
async def call_mcp_tool(
    server_id: UUID,
    tool_name: str,
    payload: MCPToolCall,
    request: Request,
    authorization: Annotated[Optional[str], Header()] = None,
):
    user_id = _verify_user(authorization)
    client = _client()
    response = (
        client.table("mcp_servers")
        .select("*")
        .eq("id", str(server_id))
        .eq("user_id", user_id)
        .eq("scope", "personal")
        .limit(1)
        .execute()
    )
    if not response.data:
        raise HTTPException(404, "Serveur MCP introuvable")
    row = response.data[0]
    if not row.get("is_enabled"):
        raise HTTPException(409, "Serveur MCP désactivé")
    if tool_name in mcp_approval.rules(row) and not payload.confirmed:
        if payload.approval_id is None and payload.decision is None:
            return mcp_approval.prepare(client, user_id, row, tool_name, payload.arguments)
        if payload.approval_id and payload.decision:
            return await mcp_approval.decide(client, user_id, row, tool_name, payload.arguments,
                                             str(payload.approval_id), payload.decision == "approve")
        raise HTTPException(422, "Décision incomplète")
    audit = {
        "user_id": user_id,
        "server_id": str(server_id),
        "tool_name": tool_name[:256],
        "arguments": {},
        "status": "error",
        "error": "Appel MCP refusé : autorisation fiable indisponible",
    }
    try:
        recorded = client.table("mcp_tool_calls").insert(audit).execute()
        if not recorded.data:
            raise RuntimeError("MCP audit insert returned no row")
    except Exception as exc:
        logger.warning("Unable to record denied MCP call server=%s user=%s", server_id, user_id)
        raise HTTPException(503, "Audit MCP indisponible ; appel refusé") from exc
    raise HTTPException(403, "Appel MCP désactivé : autorisation utilisateur fiable indisponible")
