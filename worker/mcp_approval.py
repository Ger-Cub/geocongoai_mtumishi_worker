"""Server policy and one-use approvals. Never store arguments or provider output."""
import hashlib
import hmac
import json
import os
import re
import time
from uuid import uuid4

from fastapi import HTTPException

from worker import mcp_gateway
from worker.mcp_pilot_authorization import require_pilot_user


def enabled():
    return (mcp_gateway.enabled() and os.getenv("MCP_CALLS_ENABLED") == "1"
            and len(os.getenv("MCP_APPROVAL_KEY", "")) >= 32
            and os.getenv("MCP_APPROVAL_KEY") != os.getenv("MCP_GATEWAY_TOKEN"))


def rules(row):
    if row.get("auth_mode") == "oauth":
        try:
            mcp_gateway.credentials(row)
        except HTTPException:
            return {}
    if (not enabled() or row.get("scope") != "personal" or not row.get("is_enabled")
            or row.get("auth_mode") not in ("none", "oauth") or row.get("headers_ciphertext")
            or row.get("transport") not in ("http", "sse")):
        return {}
    try:
        config = json.loads(os.environ["MCP_TOOL_POLICY"])[row["endpoint_url"]]
        if not isinstance(config, dict):
            return {}
        return {k: v for k, v in config.items() if re.fullmatch(r"[A-Za-z0-9_-]{1,64}", k)
                and isinstance(v, dict) and v.get("risk") in ("read", "write", "destructive")
                and isinstance(v.get("fields"), dict)
                and all(re.fullmatch(r"[A-Za-z][A-Za-z0-9_]{0,63}", name)
                        and kind in ("string", "boolean", "integer", "number")
                        for name, kind in v["fields"].items())}
    except (ValueError, KeyError, TypeError):
        return {}


def bind(row, user, name, arguments, approval):
    rule = rules(row).get(name)
    if not rule or row.get("user_id") != user:
        raise HTTPException(403, "Outil non autorisé")
    types = {"string": (str,), "integer": (int,), "boolean": (bool,), "number": (int, float)}
    fields = rule["fields"]
    if set(arguments) != set(fields) or any(type(arguments[k]) not in types[t] for k,t in fields.items()):
        raise HTTPException(422, "Arguments incompatibles avec la politique du serveur")
    values = [user, row["id"], row["updated_at"], row["endpoint_url"], row["transport"],
              name, rule, arguments, approval]
    try:
        data = json.dumps(values, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    except ValueError:
        raise HTTPException(422, "Arguments invalides") from None
    if len(data) > 8192:
        raise HTTPException(413, "Arguments trop volumineux")
    return hmac.new(os.environ["MCP_APPROVAL_KEY"].encode(), data, hashlib.sha256).hexdigest()


def prepare(client, user, row, name, arguments):
    require_pilot_user(user)
    approval = str(uuid4())
    tag = bind(row, user, name, arguments, approval)
    try:
        audit = client.table("mcp_tool_calls").insert(dict(
            id=approval, server_id=row["id"], user_id=user, tool_name=name,
            status="awaiting_confirmation", arguments={}, result_summary=tag)).execute()
        if not audit.data:
            raise ValueError()
    except Exception:
        raise HTTPException(503, "Autorisation indisponible") from None
    return dict(approval_id=approval, server_id=row["id"], endpoint=row["endpoint_url"],
                tool=name, arguments=arguments, risk=rules(row)[name]["risk"])


async def decide(client, user, row, name, arguments, approval, allow):
    require_pilot_user(user)
    tag = bind(row, user, name, arguments, approval)
    try:
        consumed = client.rpc("mcp_decide_once", dict(account=user, server=row["id"], approval=approval,
                              revision=row["updated_at"], tool=name, binding=tag, allow_call=allow)).execute()
    except Exception:
        raise HTTPException(503, "Vérification indisponible. Aucun appel lancé.") from None
    if consumed.data is not True:
        raise HTTPException(409, "Autorisation expirée, modifiée ou déjà utilisée")
    if not allow:
        return {"status": "cancelled"}
    # A decision can outlive registration or be revoked while the RPC runs.
    require_pilot_user(user)
    start = time.monotonic()
    success = False
    try:
        result = await mcp_gateway.execute(row, name, arguments)
        success = True
    except Exception:
        raise HTTPException(502, "Résultat non confirmé. Vérifiez le serveur avant toute nouvelle demande.") from None
    finally:
        duration = round((time.monotonic() - start)*1000)
        try:
            saved = (client.table("mcp_tool_calls")
                     .update(dict(status="success" if success else "error", duration_ms=duration))
                     .eq("id", approval).eq("user_id",user).eq("status","started").execute())
            if not saved.data:
                raise ValueError()
        except Exception:
            raise HTTPException(503, "Appel lancé, journal final non confirmé. Ne relancez pas automatiquement.") from None
    return {"status":"success", "result":result, "duration_ms":duration}
