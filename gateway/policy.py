"""Operator-owned destinations. No wildcard, port override, URL credentials or query."""
import os
import re
from urllib.parse import urlsplit


def endpoint(value):
    if not isinstance(value, str) or len(value) > 512 or not re.fullmatch(
        r"https://(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+[a-z]{2,63}/[a-zA-Z0-9_./~-]*", value
    ):
        raise ValueError("Invalid HTTPS endpoint")
    url = urlsplit(value)
    if any(p in (".", "..") for p in url.path.split("/")) or "//" in url.path:
        raise ValueError("Invalid path")
    return url


def destinations():
    return {url: endpoint(url) for url in os.getenv("MCP_ALLOWED_ENDPOINTS", "").split(",") if url}


def providers():
    import json
    if os.getenv("MCP_OAUTH_ENABLED") != "1":
        return {}
    entries = json.loads(os.environ["MCP_OAUTH_PROVIDERS"])
    for resource, config in entries.items():
        token = config["token"]
        if (resource not in destinations() or token in destinations()
                or "https://" + endpoint(token).hostname != config["issuer"]):
            raise ValueError("Invalid OAuth provider")
    return entries
