"""Opt-in public clients. No dynamic registration or discovery of OAuth URLs."""
import base64
import hashlib
import json
import os
import re
import secrets
import time
from urllib.parse import urlencode

import httpx
from fastapi import HTTPException

from worker.mcp_manager import MCPManager


def provider(row):
    if (os.getenv("MCP_OAUTH_ENABLED") != "1" or os.getenv("MCP_DISCOVERY_ENABLED") != "1"
            or len(os.getenv("MCP_GATEWAY_TOKEN", "")) < 32 or not os.getenv("MCP_SECRET_KEY")
            or row.get("transport") != "http" or row.get("auth_mode") != "oauth"
            or not row.get("is_enabled") or row.get("headers_ciphertext")):
        return None
    try:
        endpoint = row["endpoint_url"]
        config = json.loads(os.environ["MCP_OAUTH_PROVIDERS"])[endpoint]
        redirect = os.environ["MCP_OAUTH_REDIRECT_URI"]
        if not re.fullmatch(r"https://[a-z0-9.-]+/mcp-oauth.html", redirect):
            return None
        issuer = config["issuer"]
        if not re.fullmatch(r"https://[a-z0-9.-]+", issuer):
            return None
        for key in ("authorize", "token"):
            if not re.fullmatch(re.escape(issuer) + r"/[a-zA-Z0-9_/-]+", config[key]):
                return None
        if not config["client_id"] or not config["scope"]:
            return None
        return dict(config, resource=endpoint, redirect_uri=redirect)
    except (ValueError, KeyError, TypeError):
        return None


def context(row):
    config = provider(row)
    if not config:
        raise HTTPException(403, "Fournisseur OAuth indisponible")
    return dict(config=config, server=row["id"], user=row["user_id"])


def unpack(row, column):
    try:
        data = json.loads(MCPManager().decrypt_secret_json(row[column]))
        if data["context"] == context(row) and data["expires"] > time.time():
            return data
    except Exception:
        pass
    raise HTTPException(409, "Autorisation OAuth absente ou expirée")


def access(row):
    return unpack(row, "oauth_tokens_ciphertext")["access"]


def save(db, row, **changes):
    updated = (db.table("mcp_servers").update(changes).eq("id", row["id"])
               .eq("user_id", row["user_id"]).eq("scope", "personal")
               .eq("auth_mode", "oauth").eq("is_enabled", True)
               .eq("updated_at", row["updated_at"]).execute())
    if not updated.data:
        raise HTTPException(409, "Configuration modifiée ou autorisation déjà traitée")
    return updated.data[0]


def start(db, row):
    ctx = context(row)
    config = ctx["config"]
    verifier = secrets.token_urlsafe(48)
    state = secrets.token_urlsafe(32)
    challenge = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest()).decode().rstrip("=")
    pending = MCPManager().encrypt_secret_json(dict(context=ctx, state=state, verifier=verifier,
                                                   expires=time.time()+300))
    save(db, row, oauth_client_ciphertext=pending, oauth_tokens_ciphertext=None,
         status="connecting", tools=[], last_error=None)
    query = {key: config[key] for key in ("client_id", "redirect_uri", "scope", "resource")}
    query.update(response_type="code", state=state, code_challenge=challenge, code_challenge_method="S256")
    return {"authorization_url": config["authorize"] + "?" + urlencode(query)}


async def finish(db, row, state, code, iss):
    pending = unpack(row, "oauth_client_ciphertext")
    config = pending["context"]["config"]
    if not secrets.compare_digest(pending["state"].encode(), state.encode()) or iss != config["issuer"]:
        raise HTTPException(400, "Réponse OAuth invalide")
    # Consume the pending revision before exchange, including across replicas.
    current = save(db, row, oauth_client_ciphertext=None, status="disconnected")
    try:
        async with httpx.AsyncClient(trust_env=False, timeout=15, follow_redirects=False) as client:
            response = await client.post("http://mcp-gateway:8080/oauth/token",
                headers={"Authorization": "Bearer " + os.environ["MCP_GATEWAY_TOKEN"]},
                json=dict(endpoint=config["resource"], code=code, verifier=pending["verifier"]))
            response.raise_for_status()
            result = response.json()
            expires = min(3600, result["expires_in"]) - 30
            if expires <= 0 or not re.fullmatch(r"[A-Za-z0-9._~+/-]+=*", result["access_token"]):
                raise ValueError()
            token = MCPManager().encrypt_secret_json(dict(context=pending["context"],
                expires=time.time()+expires, access=result["access_token"]))
    except Exception:
        raise HTTPException(502, "Échange OAuth non confirmé. Recommencez la connexion.") from None
    save(db, current, oauth_tokens_ciphertext=token, status="connected")
    return {"status":"connected"}
