"""Managed MCP connections for the Mtumishi worker.

MCP transports are disabled until independent process and network isolation
can be enforced. Configuration and encrypted OAuth storage remain available.
"""
from __future__ import annotations

import asyncio
import httpx2
import logging
import os
from contextlib import AsyncExitStack
from datetime import datetime, timezone
from typing import Any, Awaitable, Callable, Dict, Optional
from urllib.parse import parse_qs, urlparse

from cryptography.fernet import Fernet, InvalidToken
from mcp import ClientSession, StdioServerParameters
from mcp.client.auth import OAuthClientProvider, TokenStorage
from mcp.client.sse import sse_client
from mcp.client.stdio import stdio_client
from mcp.client.streamable_http import streamable_http_client
from mcp.shared.auth import AuthorizationCodeResult, OAuthClientInformationFull, OAuthClientMetadata, OAuthToken

logger = logging.getLogger("geocongoai.worker.mcp")


class _OAuthLogRedactionFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        if record.levelno >= logging.ERROR:
            record.msg = "MCP OAuth operation failed; provider details redacted"
            record.args = ()
            record.exc_info = None
            record.exc_text = None
        return True


logging.getLogger("mcp.client.auth.oauth2").addFilter(_OAuthLogRedactionFilter())


class MCPSecretError(RuntimeError):
    pass


class MCPOAuthCompletionError(RuntimeError):
    def __init__(self, user_id: str, server_id: str):
        super().__init__("Échec de la connexion OAuth au serveur MCP")
        self.user_id = user_id
        self.server_id = server_id


class EncryptedOAuthStorage(TokenStorage):
    """OAuth token/client storage persisted as encrypted JSON through a callback."""

    def __init__(self, manager: "MCPManager", row: Dict[str, Any], persist: Callable[[str, str], Awaitable[None]]):
        self.manager = manager
        self.row = row
        self.persist = persist
        self._tokens: Optional[OAuthToken] = None
        self._client_info: Optional[OAuthClientInformationFull] = None
        try:
            if row.get("oauth_tokens_ciphertext"):
                self._tokens = OAuthToken.model_validate_json(
                    manager.decrypt_secret_json(row["oauth_tokens_ciphertext"])
                )
            if row.get("oauth_client_ciphertext"):
                self._client_info = OAuthClientInformationFull.model_validate_json(
                    manager.decrypt_secret_json(row["oauth_client_ciphertext"])
                )
        except Exception as exc:
            raise MCPSecretError("Impossible de déchiffrer les identifiants OAuth MCP") from exc

    async def get_tokens(self) -> Optional[OAuthToken]:
        return self._tokens

    async def set_tokens(self, tokens: OAuthToken) -> None:
        self._tokens = tokens
        ciphertext = self.manager.encrypt_secret_json(tokens.model_dump(exclude_none=True))
        await self.persist("oauth_tokens_ciphertext", ciphertext)

    async def get_client_info(self) -> Optional[OAuthClientInformationFull]:
        return self._client_info

    async def set_client_info(self, client_info: OAuthClientInformationFull) -> None:
        self._client_info = client_info
        ciphertext = self.manager.encrypt_secret_json(client_info.model_dump(exclude_none=True))
        await self.persist("oauth_client_ciphertext", ciphertext)


class MCPManager:
    def __init__(self, secret_key: Optional[str] = None, call_timeout_seconds: float = 120.0) -> None:
        self.secret_key = secret_key or os.getenv("MCP_SECRET_KEY")
        self.call_timeout_seconds = call_timeout_seconds
        self._sessions: Dict[tuple[str, str], Dict[str, Any]] = {}
        self._lock = asyncio.Lock()
        self._oauth_flows: Dict[tuple[str, str], Dict[str, Any]] = {}
        self._oauth_states: Dict[str, tuple[str, str]] = {}

    def encrypt_secret_map(self, value: Optional[Dict[str, str]]) -> Optional[str]:
        if value is None:
            return None
        if not value:
            return None
        if not self.secret_key:
            raise MCPSecretError("MCP_SECRET_KEY is required before storing MCP secrets")
        import json

        try:
            fernet = Fernet(self.secret_key.encode("utf-8"))
        except Exception as exc:
            raise MCPSecretError("MCP_SECRET_KEY must be a valid Fernet key") from exc
        return fernet.encrypt(json.dumps(value, ensure_ascii=False).encode("utf-8")).decode("ascii")

    def decrypt_secret_map(self, ciphertext: Optional[str]) -> Dict[str, str]:
        if not ciphertext:
            return {}
        if not self.secret_key:
            raise MCPSecretError("MCP_SECRET_KEY is missing")
        import json

        try:
            fernet = Fernet(self.secret_key.encode("utf-8"))
            return json.loads(fernet.decrypt(ciphertext.encode("ascii")).decode("utf-8"))
        except (InvalidToken, ValueError, UnicodeDecodeError) as exc:
            raise MCPSecretError("Unable to decrypt MCP secrets") from exc

    def encrypt_secret_json(self, value: Dict[str, Any]) -> str:
        import json

        if not self.secret_key:
            raise MCPSecretError("MCP_SECRET_KEY is required for OAuth token storage")
        try:
            return Fernet(self.secret_key.encode("utf-8")).encrypt(
                json.dumps(value, ensure_ascii=False).encode("utf-8")
            ).decode("ascii")
        except Exception as exc:
            raise MCPSecretError("Unable to encrypt OAuth data") from exc

    def decrypt_secret_json(self, ciphertext: str) -> str:
        if not self.secret_key:
            raise MCPSecretError("MCP_SECRET_KEY is missing")
        try:
            return Fernet(self.secret_key.encode("utf-8")).decrypt(ciphertext.encode("ascii")).decode("utf-8")
        except (InvalidToken, ValueError, UnicodeDecodeError) as exc:
            raise MCPSecretError("Unable to decrypt OAuth data") from exc

    @staticmethod
    def validate_server_config(row: Dict[str, Any]) -> None:
        transport = row.get("transport")
        if transport not in ("sse", "http", "stdio"):
            raise ValueError("Transport MCP invalide")
        # A DNS preflight does not constrain the address actually connected to,
        # redirects, SSE endpoints or SDK OAuth discovery/token requests. Nor
        # can an executable/argument allowlist safely sandbox arbitrary STDIO.
        raise ValueError("Transports MCP désactivés : isolation de sécurité indisponible")

    async def connect(
        self,
        user_id: str,
        row: Dict[str, Any],
        persist: Optional[Callable[[str, str], Awaitable[None]]] = None,
    ) -> Dict[str, Any]:
        """Connect and initialize one MCP server, returning its discovered tools."""
        self.validate_server_config(row)
        server_id = str(row["id"])
        key = (user_id, server_id)

        async with self._lock:
            existing = self._sessions.get(key)
        if existing:
            return await self.list_tools(user_id, row)

        stack = AsyncExitStack()
        retained = False
        try:
            transport = row["transport"]
            if transport in ("sse", "http") and row.get("auth_mode") == "oauth":
                if persist is None:
                    raise MCPSecretError("Stockage OAuth indisponible pour ce serveur")
                redirect_uri = os.getenv("MCP_OAUTH_REDIRECT_URI", "").strip()
                if not redirect_uri:
                    raise MCPSecretError("MCP_OAUTH_REDIRECT_URI doit être configurée")
                storage = EncryptedOAuthStorage(self, row, persist)
                auth = OAuthClientProvider(
                    server_url=str(row["endpoint_url"]),
                    client_metadata=OAuthClientMetadata(
                        redirect_uris=[redirect_uri],
                        client_name="GeoCongoAI Mtumishi",
                        application_type="web",
                    ),
                    storage=storage,
                )
                read_stream, write_stream = await self._open_network_transport(stack, row, auth=auth)
            elif transport in ("sse", "http"):
                read_stream, write_stream = await self._open_network_transport(stack, row)
            else:
                env = self.decrypt_secret_map(row.get("env_ciphertext"))
                args = row.get("args") or []
                if not isinstance(args, list) or not all(isinstance(item, str) for item in args):
                    raise ValueError("Arguments MCP STDIO invalides")
                parameters = StdioServerParameters(
                    command=str(row["command"]),
                    args=args,
                    env=env or None,
                )
                read_stream, write_stream = await stack.enter_async_context(stdio_client(parameters))

            session = await stack.enter_async_context(ClientSession(read_stream, write_stream))
            await asyncio.wait_for(session.initialize(), timeout=15.0)
            result = await asyncio.wait_for(session.list_tools(), timeout=15.0)
            tools = [tool.model_dump(exclude_none=True) for tool in result.tools]

            async with self._lock:
                self._sessions[key] = {
                    "session": session,
                    "stack": stack,
                    "tools": tools,
                    "connected_at": datetime.now(timezone.utc),
                }
                retained = True
            return {"tools": tools, "count": len(tools)}
        except BaseException:
            raise
        finally:
            if not retained:
                await stack.aclose()

    async def start_oauth(
        self,
        user_id: str,
        row: Dict[str, Any],
        redirect_uri: str,
        persist: Callable[[str, str], Awaitable[None]],
        on_connected: Callable[[Dict[str, Any]], Awaitable[None]],
    ) -> str:
        """Start the SDK OAuth authorization-code/PKCE flow and return its authorization URL."""
        if row.get("auth_mode") != "oauth":
            raise ValueError("Ce serveur MCP n’est pas configuré pour OAuth")
        if row.get("transport") not in ("sse", "http"):
            raise ValueError("OAuth MCP n’est disponible que sur les transports HTTP/SSE")
        self.validate_server_config(row)
        if not self.secret_key:
            raise MCPSecretError("MCP_SECRET_KEY est requis pour stocker les jetons OAuth")

        key = (user_id, str(row["id"]))
        async with self._lock:
            existing = self._oauth_flows.get(key)
            if existing and not existing["task"].done():
                return await existing["authorization_url"]
            loop = asyncio.get_running_loop()
            url_future: asyncio.Future[str] = loop.create_future()
            callback_future: asyncio.Future[AuthorizationCodeResult] = loop.create_future()
            flow: Dict[str, Any] = {
                "authorization_url": url_future,
                "callback": callback_future,
                "state": None,
                "task": None,
            }
            self._oauth_flows[key] = flow

        async def redirect_handler(url: str) -> None:
            state = parse_qs(urlparse(url).query).get("state", [None])[0]
            if not state:
                raise RuntimeError("Le serveur OAuth n’a pas retourné de state")
            flow["state"] = state
            self._oauth_states[state] = key
            if not url_future.done():
                url_future.set_result(url)

        async def callback_handler() -> AuthorizationCodeResult:
            return await callback_future

        async def run_flow() -> None:
            stack = AsyncExitStack()
            retained = False
            try:
                storage = EncryptedOAuthStorage(self, row, persist)
                metadata = OAuthClientMetadata(
                    redirect_uris=[redirect_uri],
                    client_name="GeoCongoAI Mtumishi",
                    application_type="web",
                )
                auth = OAuthClientProvider(
                    server_url=str(row["endpoint_url"]),
                    client_metadata=metadata,
                    storage=storage,
                    redirect_handler=redirect_handler,
                    callback_handler=callback_handler,
                )
                read_stream, write_stream = await self._open_network_transport(stack, row, auth=auth)
                session = await stack.enter_async_context(ClientSession(read_stream, write_stream))
                await asyncio.wait_for(session.initialize(), timeout=300.0)
                result = await asyncio.wait_for(session.list_tools(), timeout=30.0)
                tools = [tool.model_dump(exclude_none=True) for tool in result.tools]
                async with self._lock:
                    self._sessions[key] = {
                        "session": session,
                        "stack": stack,
                        "tools": tools,
                        "connected_at": datetime.now(timezone.utc),
                    }
                    retained = True
                await on_connected({"tools": tools, "count": len(tools)})
            except BaseException as exc:
                if not url_future.done():
                    url_future.set_exception(exc)
                raise
            finally:
                state = flow.get("state")
                if state:
                    self._oauth_states.pop(state, None)
                if key in self._oauth_flows and self._oauth_flows[key] is flow:
                    self._oauth_flows.pop(key, None)
                if not retained:
                    await stack.aclose()

        task = asyncio.create_task(run_flow(), name=f"mcp-oauth-{row['id']}")
        flow["task"] = task
        try:
            return await asyncio.wait_for(asyncio.shield(url_future), timeout=30.0)
        except BaseException:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            raise

    async def complete_oauth_callback(
        self,
        state: str,
        code: str,
        iss: Optional[str] = None,
        error: Optional[str] = None,
    ) -> tuple[str, str]:
        """Reject callbacks while OAuth transport is disabled."""
        raise ValueError("OAuth MCP désactivé : isolation de sécurité indisponible")

    async def _open_network_transport(self, stack: AsyncExitStack, row: Dict[str, Any], auth=None):
        self.validate_server_config(row)
        transport = row["transport"]
        if transport == "sse":
            headers = {} if auth else self.decrypt_secret_map(row.get("headers_ciphertext"))
            context = sse_client(
                str(row["endpoint_url"]), headers=headers or None, timeout=10.0,
                sse_read_timeout=300.0, auth=auth,
            )
            return await stack.enter_async_context(context)
        headers = {} if auth else self.decrypt_secret_map(row.get("headers_ciphertext"))
        http_client = await stack.enter_async_context(
            httpx2.AsyncClient(headers=headers or None, auth=auth, timeout=10.0, follow_redirects=False)
        )
        context = streamable_http_client(str(row["endpoint_url"]), http_client=http_client, terminate_on_close=True)
        return await stack.enter_async_context(context)

    async def list_tools(self, user_id: str, row: Dict[str, Any]) -> Dict[str, Any]:
        self.validate_server_config(row)
        key = (user_id, str(row["id"]))
        async with self._lock:
            active = self._sessions.get(key)
        if not active:
            return await self.connect(user_id, row)
        result = await asyncio.wait_for(active["session"].list_tools(), timeout=15.0)
        tools = [tool.model_dump(exclude_none=True) for tool in result.tools]
        active["tools"] = tools
        return {"tools": tools, "count": len(tools)}

    async def call_tool(
        self,
        user_id: str,
        row: Dict[str, Any],
        tool_name: str,
        arguments: Dict[str, Any],
        persist: Optional[Callable[[str, str], Awaitable[None]]] = None,
    ) -> Dict[str, Any]:
        self.validate_server_config(row)
        key = (user_id, str(row["id"]))
        async with self._lock:
            active = self._sessions.get(key)
        if not active:
            await self.connect(user_id, row, persist=persist)
            active = self._sessions[key]

        result = await asyncio.wait_for(
            active["session"].call_tool(tool_name, arguments=arguments),
            timeout=self.call_timeout_seconds,
        )
        if hasattr(result, "model_dump"):
            payload = result.model_dump(exclude_none=True)
        else:
            payload = dict(result)
        return payload

    async def disconnect(self, user_id: str, server_id: str) -> bool:
        key = (user_id, server_id)
        async with self._lock:
            active = self._sessions.pop(key, None)
            flow = self._oauth_flows.pop(key, None)
            if flow and flow.get("state"):
                self._oauth_states.pop(flow["state"], None)
            if flow and not flow["callback"].done():
                flow["callback"].cancel()
        if flow and not flow["task"].done():
            flow["task"].cancel()
            await asyncio.gather(flow["task"], return_exceptions=True)
        if not active:
            return bool(flow)
        await active["stack"].aclose()
        return True

    async def close_all(self) -> None:
        for flow in list(self._oauth_flows.values()):
            flow["task"].cancel()
        if self._oauth_flows:
            await asyncio.gather(*(flow["task"] for flow in self._oauth_flows.values()), return_exceptions=True)
        self._oauth_flows.clear()
        self._oauth_states.clear()
        async with self._lock:
            actives = list(self._sessions.values())
            self._sessions.clear()
        stacks = {id(active["stack"]): active["stack"] for active in actives}
        for stack in stacks.values():
            await stack.aclose()
