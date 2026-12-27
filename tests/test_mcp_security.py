from __future__ import annotations

import os
import unittest
from contextlib import AsyncExitStack, ExitStack
from unittest.mock import AsyncMock, Mock, patch

from worker.mcp_manager import MCPManager


class MCPTransportSecurityTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.manager = MCPManager()
        self.patches = ExitStack()
        self.addCleanup(self.patches.close)
        # Fail if any of the SDK transport constructors, DNS or subprocess
        # creation are reached. Patches are installed inside the running loop.
        self.guards = [
            self.patches.enter_context(patch(target, side_effect=AssertionError(target)))
            for target in (
                "worker.mcp_manager.stdio_client",
                "worker.mcp_manager.sse_client",
                "worker.mcp_manager.streamable_http_client",
                "worker.mcp_manager.httpx2.AsyncClient",
                "worker.mcp_manager.OAuthClientProvider",
                "socket.getaddrinfo",
                "asyncio.create_subprocess_exec",
            )
        ]

    async def test_stdio_cannot_execute_command_args_or_environment(self) -> None:
        row = {
            "id": "server", "transport": "stdio", "command": "/bin/sh",
            "args": ["-c", "echo unsafe"], "env_ciphertext": "untrusted",
        }
        with patch.dict(os.environ, {"MCP_ALLOW_STDIO": "1", "MCP_ENABLED": "1"}):
            with self.assertRaisesRegex(ValueError, "désactivés"):
                await self.manager.connect("user", row)
            with self.assertRaisesRegex(ValueError, "désactivés"):
                await self.manager.call_tool("user", row, "run", {})
        for guard in self.guards:
            guard.assert_not_called()

    async def test_network_destinations_never_reach_dns_or_sdk(self) -> None:
        # The public name models both redirects and DNS rebinding: no initial
        # request is allowed, so neither the redirect nor a second DNS lookup
        # can ever occur, regardless of the eventual resolved address.
        urls = (
            "http://127.0.0.1:8080/", "http://[::1]/", "http://169.254.169.254/",
            "https://10.0.0.1/", "https://[::ffff:127.0.0.1]/",
            "https://redirect-or-rebind.example/mcp", "https://example.com@127.0.0.1/",
            "https://public.example/mcp",
        )
        for transport in ("http", "sse"):
            for url in urls:
                for auth in ("none", "bearer", "oauth"):
                    with self.subTest(transport=transport, url=url, auth=auth):
                        row = {"id": "server", "transport": transport, "endpoint_url": url, "auth_mode": auth}
                        with self.assertRaisesRegex(ValueError, "désactivés"):
                            await self.manager.connect("user", row, persist=AsyncMock())
                        with self.assertRaisesRegex(ValueError, "désactivés"):
                            await self.manager.list_tools("user", row)
                        with self.assertRaisesRegex(ValueError, "désactivés"):
                            await self.manager.call_tool("user", row, "tool", {})
                        async with AsyncExitStack() as stack:
                            with self.assertRaisesRegex(ValueError, "désactivés"):
                                await self.manager._open_network_transport(stack, row)
        for guard in self.guards:
            guard.assert_not_called()

    async def test_oauth_discovery_and_existing_flows_are_not_started(self) -> None:
        persist, on_connected = AsyncMock(), AsyncMock()
        for transport in ("http", "sse"):
            row = {"id": "server", "transport": transport, "auth_mode": "oauth",
                   "endpoint_url": "https://issuer.example/mcp"}
            with self.subTest(transport=transport):
                with self.assertRaisesRegex(ValueError, "désactivés"):
                    await self.manager.start_oauth("user", row, "https://worker.example/callback", persist, on_connected)
        self.assertEqual(self.manager._oauth_flows, {})
        self.assertEqual(self.manager._oauth_states, {})
        persist.assert_not_awaited()
        on_connected.assert_not_awaited()
        for guard in self.guards:
            guard.assert_not_called()

    async def test_cached_session_is_never_used_even_after_config_changes(self) -> None:
        session = Mock()
        session.list_tools = AsyncMock()
        session.call_tool = AsyncMock()
        self.manager._sessions[("user", "server")] = {"session": session}
        for transport in ("http", "sse", "stdio"):
            row = {"id": "server", "transport": transport, "endpoint_url": "https://public.example"}
            for operation in (
                self.manager.connect("user", row),
                self.manager.list_tools("user", row),
                self.manager.call_tool("user", row, "tool", {}),
            ):
                with self.assertRaisesRegex(ValueError, "désactivés"):
                    await operation
        session.list_tools.assert_not_awaited()
        session.call_tool.assert_not_awaited()

    async def test_unknown_transport_fails_closed(self) -> None:
        with self.assertRaisesRegex(ValueError, "invalide"):
            await self.manager.connect("user", {"id": "server", "transport": "other"})


if __name__ == "__main__":
    unittest.main()