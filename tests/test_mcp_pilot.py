import os
import json
import unittest
from unittest.mock import patch, AsyncMock, Mock
from urllib.parse import parse_qs, urlsplit

from cryptography.fernet import Fernet
from fastapi import HTTPException
from test_mcp_router_security import Database
from worker import mcp_oauth_pilot as pilot, mcp_router, mcp_gateway


class Pilot(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.db = Database()
        self.row = self.db.servers[0]
        self.row.update(updated_at="v1")
        self.issuer = "https://login.example.org"
        config = dict(issuer=self.issuer, authorize=self.issuer+"/authorize", token=self.issuer+"/token",
                      client_id="public", scope="read")
        env = patch.dict(os.environ, MCP_DISCOVERY_ENABLED="1", MCP_GATEWAY_TOKEN="X"*32,
                         MCP_OAUTH_ENABLED="1", MCP_SECRET_KEY=Fernet.generate_key().decode(),
                         MCP_OAUTH_REDIRECT_URI="https://web.example.org/mcp-oauth.html",
                         MCP_OAUTH_PROVIDERS=json.dumps({self.row["endpoint_url"]: config}))
        env.start()
        self.addCleanup(env.stop)

    async def test_pkce(self):
        url = pilot.start(self.db, self.row)["authorization_url"]
        query = parse_qs(urlsplit(url).query)
        self.assertEqual(query["code_challenge_method"], ["S256"])
        state = query["state"][0]
        self.assertNotIn(state, self.row["oauth_client_ciphertext"])
        for wrong, issuer in [(state+"x", self.issuer), (state, "wrong")]:
            with self.assertRaises(HTTPException):
                await pilot.finish(self.db, self.row, wrong, "code", issuer)
        result = Mock()
        result.json.return_value = {"access_token":"test-token", "expires_in":90}
        with patch("httpx.AsyncClient.post", AsyncMock(return_value=result)) as exchange:
            await pilot.finish(self.db, self.row, state, "code", self.issuer)
            with self.assertRaises(HTTPException):
                await pilot.finish(self.db, self.row, state, "code", self.issuer)
            exchange.assert_awaited_once()
        self.assertEqual(mcp_gateway.credentials(self.row), {"bearer":"test-token"})
        public = mcp_router._public_row(self.row)
        self.assertEqual(public["status"], "connected")
        self.assertNotIn("test-token", str(public))
        self.assertNotIn("oauth_tokens_ciphertext", public)
        with patch("time.time", return_value=10**10), self.assertRaises(HTTPException):
            pilot.access(self.row)
        with self.assertRaises(HTTPException):
            pilot.access(dict(self.row, user_id="bob"))

    async def test_disabled_and_stale(self):
        with patch.dict(os.environ, MCP_OAUTH_ENABLED="0"), self.assertRaises(HTTPException):
            pilot.start(self.db, self.row)
        with self.assertRaises(HTTPException):
            pilot.start(self.db, dict(self.row, updated_at="old"))
