"""Private gateway client for discovery and approved calls."""
import os
import re

import httpx
from fastapi import HTTPException


def enabled():
    return os.getenv("MCP_DISCOVERY_ENABLED") == "1" and len(os.getenv("MCP_GATEWAY_TOKEN", "")) >= 32


def credentials(row):
    if row.get("auth_mode") == "oauth":
        from worker.mcp_oauth_pilot import access
        return {"bearer": access(row)}
    return {}


async def discover(row):
    if not enabled():
        raise HTTPException(503, "Passerelle MCP désactivée")
    if row.get("transport") not in ("http", "sse") or row.get("auth_mode") not in ("none", "oauth") or row.get("headers_ciphertext"):
        raise HTTPException(403, "La découverte est limitée aux serveurs HTTP/SSE sans identifiants")
    if row.get("auth_mode") == "oauth":
        from worker.mcp_oauth_pilot import provider
        if not provider(row):
            raise HTTPException(403, "Fournisseur OAuth non autorisé")
    try:
        async with httpx.AsyncClient(trust_env=False, timeout=23, follow_redirects=False) as client:
            response = await client.post(
                "http://mcp-gateway:8080/discover",
                headers={"Authorization": "Bearer " + os.environ["MCP_GATEWAY_TOKEN"]},
                json={**credentials(row), "transport": row["transport"], "endpoint": row.get("endpoint_url")},
            )
        if response.status_code == 403:
            raise HTTPException(403, "Destination non autorisée par la passerelle")
        response.raise_for_status()
        tools = response.json()["tools"]
        if not isinstance(tools, list) or len(tools) > 64:
            raise ValueError()
        clean = []
        for tool in tools:
            if not re.fullmatch(r"[a-zA-Z0-9_.-]{1,128}", tool["name"]):
                raise ValueError()
            clean.append({"name": tool["name"], "description": str(tool.get("description", ""))[:256]})
        return clean
    except (httpx.HTTPError, ValueError, TypeError, KeyError):
        raise HTTPException(502, "Inventaire MCP indisponible") from None


async def execute(row, tool, arguments):
    async with httpx.AsyncClient(trust_env=False, timeout=24, follow_redirects=False) as client:
        response = await client.post(
            "http://mcp-gateway:8080/execute",
            headers={"Authorization": "Bearer " + os.environ["MCP_GATEWAY_TOKEN"]},
            json={**credentials(row), "transport":row["transport"], "endpoint":row["endpoint_url"],
                  "tool":tool, "arguments":arguments},
        )
    response.raise_for_status()
    result = response.json()["result"]
    if not isinstance(result, str) or len(result) > 8192:
        raise ValueError("Invalid result")
    return result
