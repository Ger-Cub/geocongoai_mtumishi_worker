"""Bridge a user's connected MCP tools into one Mtumishi agent run."""
from __future__ import annotations

import asyncio
import hashlib
import logging
import re
from typing import Any, Dict, Iterable, Optional

from fastapi import HTTPException

logger = logging.getLogger("geocongoai.worker.mcp.agent_tools")
_MAX_TOOLS_PER_RUN = 64
_SENSITIVE_KEY = re.compile(r"token|secret|password|authorization|credential|api.?key", re.IGNORECASE)


def _mcp_tool_schema(tool: Dict[str, Any]) -> Dict[str, Any]:
    schema = tool.get("inputSchema") or tool.get("input_schema") or {}
    if not isinstance(schema, dict) or schema.get("type", "object") != "object":
        return {"type": "object", "properties": {}}
    normalized = dict(schema)
    normalized["type"] = "object"
    if not isinstance(normalized.get("properties"), dict):
        normalized["properties"] = {}
    normalized.pop("$schema", None)
    return normalized


def _tool_alias(server_id: str, server_name: str, original_name: str) -> str:
    server_key = re.sub(r"[^a-zA-Z0-9_-]", "_", server_name).strip("_").lower() or "server"
    tool_key = re.sub(r"[^a-zA-Z0-9_-]", "_", original_name).strip("_") or "tool"
    identity = f"{server_id}:{original_name}"
    digest = hashlib.sha256(identity.encode("utf-8")).hexdigest()[:6]
    return f"mcp_{server_key[:18]}_{tool_key[:24]}_{digest}"[:64]


def _redact_arguments(value: Any, depth: int = 0) -> Any:
    if depth > 8:
        return "[depth-limited]"
    if isinstance(value, dict):
        return {
            str(key): "[redacted]" if _SENSITIVE_KEY.search(str(key)) else _redact_arguments(item, depth + 1)
            for key, item in list(value.items())[:100]
        }
    if isinstance(value, list):
        return [_redact_arguments(item, depth + 1) for item in value[:100]]
    if isinstance(value, str):
        return value[:2000]
    if value is None or isinstance(value, (bool, int, float)):
        return value
    return str(value)[:500]


def _sanitize_mcp_output(value: Any, depth: int = 0) -> Any:
    if depth > 8:
        return "[depth-limited]"
    if isinstance(value, dict):
        return {
            str(key): "[redacted]" if _SENSITIVE_KEY.search(str(key)) else _sanitize_mcp_output(item, depth + 1)
            for key, item in list(value.items())[:100]
        }
    if isinstance(value, list):
        return [_sanitize_mcp_output(item, depth + 1) for item in value[:100]]
    if isinstance(value, str):
        return value[:20000]
    if value is None or isinstance(value, (bool, int, float)):
        return value
    return str(value)[:2000]


def _mcp_result(payload: Any) -> Dict[str, Any]:
    if not isinstance(payload, dict):
        return {"status": "error", "error": "Réponse MCP invalide."}
    if payload.get("isError") or payload.get("is_error"):
        return {"status": "error", "error": "Le serveur MCP a signalé une erreur."}
    result: Dict[str, Any] = {"status": "success"}
    if "structuredContent" in payload:
        result["result"] = _sanitize_mcp_output(payload["structuredContent"])
    elif "structured_content" in payload:
        result["result"] = _sanitize_mcp_output(payload["structured_content"])
    if payload.get("content"):
        result["content"] = _sanitize_mcp_output(payload["content"])
    return result


def _get_tool_schema(tool: Dict[str, Any]) -> Dict[str, Any]:
    schema = _mcp_tool_schema(tool)
    # The model API expects JSON Schema object parameters. Keep the provider's
    # declared schema rather than inventing arguments or weakening required fields.
    return schema


def register_mcp_tools(
    agent: Any,
    servers: Iterable[Dict[str, Any]],
    *,
    manager: Any,
    user_id: str,
    loop: asyncio.AbstractEventLoop,
    database: Any,
    session_id: str,
    oauth_persist_factory,
    max_tools: int = _MAX_TOOLS_PER_RUN,
    pending_questions=None,
) -> int:
    """Only local policy defines proposal tools. The model cannot submit a decision."""
    from geocongoai.mtumishi.tools import GeoTool
    from worker import mcp_approval
    from worker.mcp_pilot_authorization import require_pilot_user

    require_pilot_user(user_id)
    if pending_questions is None or not mcp_approval.enabled():
        return 0

    def propose(row, name):
        def handler(**arguments):
            try:
                require_pilot_user(user_id)
            except HTTPException:
                return {"status": "error", "error": "Accès au pilote MCP indisponible."}
            if pending_questions:
                return {"status":"awaiting_user_response"}
            try:
                review = mcp_approval.prepare(database, user_id, row, name, arguments)
            except Exception:
                return {"status":"error","error":"Proposition MCP refusée. Vérifiez les paramètres."}
            pending_questions.append({"question":"Mtumishi propose une action MCP à examiner.",
                                      "options":[], "mcp_review":review})
            return {"status":"awaiting_user_response"}
        return handler

    count = 0
    for row in servers:
        if row.get("user_id") != user_id:
            continue
        for name, rule in mcp_approval.rules(row).items():
            if count >= max_tools:
                return count
            fields = rule["fields"]
            agent.register_tool(GeoTool(
                name=_tool_alias(row["id"], "proposal", name),
                description=f"Proposer {name} sur {row['endpoint_url']} pour accord explicite. Aucun appel direct.",
                parameters={"type":"object","properties":{k:{"type":v} for k,v in fields.items()},
                            "required":list(fields),"additionalProperties":False},
                handler=propose(row, name)))
            count += 1
    return count
