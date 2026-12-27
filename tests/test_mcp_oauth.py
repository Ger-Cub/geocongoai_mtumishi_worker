from __future__ import annotations

import asyncio
import json
import os
import unittest
from cryptography.fernet import Fernet
from mcp.shared.auth import OAuthToken
from unittest.mock import patch

from worker.mcp_manager import EncryptedOAuthStorage, MCPManager, MCPSecretError


class TestMCPOAuth(unittest.TestCase):
    def test_oauth_token_storage_encrypts_refresh_and_access_tokens(self) -> None:
        manager = MCPManager(Fernet.generate_key().decode())
        stored: dict[str, str] = {}

        async def persist(column: str, ciphertext: str) -> None:
            stored[column] = ciphertext

        storage = EncryptedOAuthStorage(manager, {"id": "server-1"}, persist)
        token = OAuthToken(access_token="access-secret", refresh_token="refresh-secret", expires_in=3600)
        asyncio.run(storage.set_tokens(token))

        ciphertext = stored["oauth_tokens_ciphertext"]
        self.assertNotIn("access-secret", ciphertext)
        self.assertNotIn("refresh-secret", ciphertext)
        self.assertEqual(json.loads(manager.decrypt_secret_json(ciphertext)), token.model_dump(exclude_none=True))

    def test_oauth_token_storage_fails_without_encryption_key(self) -> None:
        with patch.dict(os.environ, {"MCP_SECRET_KEY": ""}):
            manager = MCPManager(secret_key=None)
        with self.assertRaisesRegex(MCPSecretError, "MCP_SECRET_KEY"):
            manager.encrypt_secret_json({"access_token": "secret"})

    def test_oauth_callback_does_not_resume_a_preexisting_flow(self) -> None:
        manager = MCPManager(Fernet.generate_key().decode())

        async def scenario() -> None:
            async def finished() -> None:
                return None

            flow = {
                "callback": asyncio.get_running_loop().create_future(),
                "task": asyncio.create_task(finished()),
            }
            manager._oauth_flows[("user-1", "server-1")] = flow
            manager._oauth_states["random-state"] = ("user-1", "server-1")
            await flow["task"]

            with self.assertRaisesRegex(ValueError, "désactivé"):
                await manager.complete_oauth_callback("random-state", "oauth-code")
            self.assertFalse(flow["callback"].done())
            self.assertIn("random-state", manager._oauth_states)

        asyncio.run(scenario())


if __name__ == "__main__":
    unittest.main()
