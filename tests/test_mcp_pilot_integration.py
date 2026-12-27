import json
import os
import unittest
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch
from urllib.parse import parse_qs, urlsplit

from cryptography.fernet import Fernet
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient
from geocongoai.mtumishi.events import GeoTraceEvent

from test_mcp_router_security import Database, SERVER_ID
from worker import agent_stream_router, mcp_approval, mcp_router

ALICE = "10000000-0000-0000-0000-000000000001"
BOB = "20000000-0000-0000-0000-000000000002"
URL = "https://example.test/mcp"
ENV = {"MCP_PILOT_ENABLED": "1", "MCP_PILOT_ALLOWED_USER_IDS": ALICE,
    "MTUMISHI_REQUIRE_AUTH": "0",
       "MCP_CALLS_ENABLED": "1", "MCP_DISCOVERY_ENABLED": "1",
       "MCP_GATEWAY_TOKEN": "g" * 40, "MCP_APPROVAL_KEY": "a" * 40,
       "MCP_TOOL_POLICY": json.dumps({URL: {"echo": {"risk": "read", "fields": {"message": "string"}}}})}


def supabase_auth(token):
    if token == "bad":
        error = ValueError("bad token")
        error.code = "bad_jwt"
        raise error
    identity = {"alice": ALICE, "bob": BOB}.get(token)
    return SimpleNamespace(user=SimpleNamespace(id=identity) if identity else None)


class RouteIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.stack.enter_context(patch.dict(os.environ, ENV))
        self.db = Database()
        self.db.servers[0].update(user_id=ALICE, auth_mode="none", updated_at="v1")
        self.db_client = self.stack.enter_context(patch.object(mcp_router, "_client", return_value=self.db))
        self.stack.enter_context(patch.object(mcp_router, "load_config", return_value=SimpleNamespace(
            supabase_url="https://supabase.test", supabase_service_role_key="key")))
        self.auth = MagicMock(side_effect=supabase_auth)
        self.stack.enter_context(patch.object(mcp_router, "create_client", return_value=SimpleNamespace(
            auth=SimpleNamespace(get_user=self.auth))))
        self.manager = SimpleNamespace(disconnect=AsyncMock(), complete_oauth_callback=AsyncMock(),
                                       encrypt_secret_map=lambda value: None)
        app = FastAPI()
        app.include_router(mcp_router.router)
        app.state.mcp_manager = self.manager
        self.http = self.stack.enter_context(TestClient(app))
        self.routes = [
            ("GET", "/api/mcp/servers", None),
            ("POST", "/api/mcp/servers", {"name": "x", "transport": "http", "endpoint_url": URL}),
            ("PATCH", f"/api/mcp/servers/{SERVER_ID}", {"name": "new"}),
            ("POST", f"/api/mcp/servers/{SERVER_ID}/sync", {}),
            ("GET", f"/api/mcp/servers/{SERVER_ID}/oauth/status", None),
            ("POST", f"/api/mcp/servers/{SERVER_ID}/oauth/start", {}),
            ("POST", f"/api/mcp/servers/{SERVER_ID}/oauth/finish", {"state": "s", "code": "c", "iss": "i"}),
            ("POST", f"/api/mcp/servers/{SERVER_ID}/tools/echo/call", {"arguments": {"message": "hi"}}),
            ("POST", f"/api/mcp/servers/{SERVER_ID}/tools/echo/call", {
                "arguments": {"message": "hi"}, "approval_id": str(SERVER_ID), "decision": "approve"}),
        ]

    def test_all_routes_authenticate_then_gate_before_database(self):
        for token, expected in ((None, 401), ("bad", 401), ("bob", 403)):
            for method, path, body in self.routes:
                with self.subTest(token=token, path=path):
                    self.db_client.reset_mock()
                    response = self.http.request(method, path, json=body,
                        headers={"Authorization": f"Bearer {token}"} if token else {})
                    self.assertEqual(response.status_code, expected, response.text)
                    self.db_client.assert_not_called()
        self.manager.disconnect.assert_not_awaited()
        self.assertEqual(self.db.audits, [])

    def test_missing_or_invalid_pilot_configuration_fails_closed_after_auth(self):
        for settings in ({"MCP_PILOT_ENABLED": "0"}, {"MCP_PILOT_ENABLED": "1", "MCP_PILOT_ALLOWED_USER_IDS": "bad"}):
            with patch.dict(os.environ, settings):
                for method, path, body in self.routes:
                    self.db_client.reset_mock()
                    response = self.http.request(method, path, json=body, headers={"Authorization": "Bearer alice"})
                    self.assertEqual(response.status_code, 503, path)
                    self.db_client.assert_not_called()
                self.assertEqual(self.http.get("/api/mcp/servers", headers={"Authorization": "Bearer bad"}).status_code, 401)

    def test_allowed_user_and_owner_bound_effects(self):
        headers = {"Authorization": "Bearer alice"}
        self.assertEqual(self.http.get("/api/mcp/servers", headers=headers).status_code, 200)
        with patch.object(mcp_router.mcp_gateway, "discover", AsyncMock(return_value=[])) as discover:
            self.assertEqual(self.http.post(f"/api/mcp/servers/{SERVER_ID}/sync", headers=headers).status_code, 200)
            discover.assert_awaited_once()
        with patch.object(mcp_router.pilot, "finish", AsyncMock(return_value={"status": "connected"})) as finish:
            body = {"state": "s", "code": "c", "iss": "i"}
            self.assertEqual(self.http.post(f"/api/mcp/servers/{SERVER_ID}/oauth/finish", json=body, headers=headers).status_code, 200)
            self.db.servers[0]["user_id"] = BOB
            self.assertEqual(self.http.post(f"/api/mcp/servers/{SERVER_ID}/oauth/finish", json=body, headers=headers).status_code, 404)
            finish.assert_awaited_once()

    def test_revoked_owner_can_only_cleanup_own_rows(self):
        with patch.dict(os.environ, {"MCP_PILOT_ENABLED": "0"}):
            path = f"/api/mcp/servers/{SERVER_ID}"
            self.assertEqual(self.http.post(path + "/disconnect", headers={"Authorization": "Bearer bob"}).status_code, 404)
            self.assertEqual(self.http.delete(path, headers={"Authorization": "Bearer bad"}).status_code, 401)
            self.assertEqual(self.http.post(path + "/disconnect", headers={"Authorization": "Bearer alice"}).status_code, 200)
            self.assertIsNone(self.db.servers[0]["oauth_tokens_ciphertext"])
            self.assertEqual(self.http.delete(path, headers={"Authorization": "Bearer alice"}).status_code, 204)
            self.assertEqual(self.db.servers, [])

    def test_proposal_and_approved_execution_with_revocation(self):
        headers = {"Authorization": "Bearer alice"}
        path = f"/api/mcp/servers/{SERVER_ID}/tools/echo/call"
        args = {"message": "hello"}
        proposal = self.http.post(path, json={"arguments": args}, headers=headers)
        self.assertEqual(proposal.status_code, 200, proposal.text)
        approval_id = proposal.json()["approval_id"]
        self.db.rpc = MagicMock(return_value=SimpleNamespace(execute=lambda: SimpleNamespace(data=True)))
        body = {"arguments": args, "approval_id": approval_id, "decision": "approve"}
        with patch.object(mcp_approval.mcp_gateway, "execute", AsyncMock(return_value="ok")) as execute:
            with patch.dict(os.environ, {"MCP_PILOT_ALLOWED_USER_IDS": BOB}):
                self.assertEqual(self.http.post(path, json=body, headers=headers).status_code, 403)
                self.db.rpc.assert_not_called()
                execute.assert_not_awaited()
            response = self.http.post(path, json=body, headers=headers)
            self.assertEqual(response.status_code, 200, response.text)
            execute.assert_awaited_once()

    def test_oauth_start_and_finish_through_authenticated_routes(self):
        self.db.servers[0]["auth_mode"] = "oauth"
        issuer = "https://login.example.org"
        provider = {URL: {"issuer": issuer, "authorize": issuer + "/authorize", "token": issuer + "/token",
                          "client_id": "public", "scope": "read"}}
        env = {"MCP_OAUTH_ENABLED": "1", "MCP_SECRET_KEY": Fernet.generate_key().decode(),
               "MCP_OAUTH_REDIRECT_URI": "https://web.example.org/mcp-oauth.html",
               "MCP_OAUTH_PROVIDERS": json.dumps(provider)}
        headers = {"Authorization": "Bearer alice"}
        path = f"/api/mcp/servers/{SERVER_ID}/oauth"
        with patch.dict(os.environ, env):
            start = self.http.post(path + "/start", headers=headers)
            self.assertEqual(start.status_code, 200, start.text)
            state = parse_qs(urlsplit(start.json()["authorization_url"]).query)["state"][0]
            body = {"state": state, "code": "code", "iss": issuer}
            result = MagicMock()
            result.json.return_value = {"access_token": "safe-token", "expires_in": 90}
            with patch("httpx.AsyncClient.post", AsyncMock(return_value=result)) as exchange:
                with patch.dict(os.environ, {"MCP_PILOT_ALLOWED_USER_IDS": BOB}):
                    self.assertEqual(self.http.post(path + "/finish", json=body, headers=headers).status_code, 403)
                    exchange.assert_not_awaited()
                response = self.http.post(path + "/finish", json=body, headers=headers)
                self.assertEqual(response.status_code, 200, response.text)
                self.assertEqual(self.http.post(path + "/finish", json=body, headers=headers).status_code, 409)
                exchange.assert_awaited_once()

    def test_legacy_callback_always_blocked_without_manager_or_storage(self):
        for query in ("", "?state=unknown&code=secret", "?error=secret", "?state=replay&code=secret"):
            response = self.http.get("/api/mcp/oauth/callback" + query)
            self.assertEqual(response.status_code, 410)
            self.assertNotIn("secret", response.text)
        self.manager.complete_oauth_callback.assert_not_awaited()
        self.db_client.assert_not_called()


class AgentIntegrationTests(unittest.IsolatedAsyncioTestCase):
    async def test_authenticated_stream_registers_and_revoked_handler_cannot_prepare(self):
        db = Database()
        db.servers[0].update(user_id=ALICE, auth_mode="none", updated_at="v1")
        manager = SimpleNamespace()
        config = SimpleNamespace(supabase_url="https://supabase.test", supabase_service_role_key="key",
            gemini_api_key="", qgis_rpc_port=1, openrouter_api_key="offline", default_model_name="test")
        agents = []

        class Agent:
            runtime_type = "test"
            def __init__(self):
                self.memory = SimpleNamespace(steps=[], messages=[])
                self.registry = SimpleNamespace(_tools={})
            def register_tool(self, tool):
                self.registry._tools[tool.name] = tool

        def create_agent(*args, **kwargs):
            agent = Agent()
            agents.append(agent)
            return agent

        async def stream(*args):
            yield GeoTraceEvent.text("ok")

        app = FastAPI()
        app.include_router(agent_stream_router.router)
        app.state.mcp_manager = manager
        with ExitStack() as stack:
            stack.enter_context(patch.dict(os.environ, ENV))
            stack.enter_context(patch.object(agent_stream_router, "load_config", return_value=config))
            stack.enter_context(patch.object(agent_stream_router, "create_client", return_value=SimpleNamespace(
                auth=SimpleNamespace(get_user=supabase_auth))))
            db_client = stack.enter_context(patch.object(mcp_router, "_client", return_value=db))
            stack.enter_context(patch.object(agent_stream_router, "_get_or_create_session", side_effect=create_agent))
            stack.enter_context(patch.object(agent_stream_router, "_register_web_tools"))
            stack.enter_context(patch.object(agent_stream_router, "restore_history"))
            stack.enter_context(patch.object(agent_stream_router, "_stream_with_tool_results", side_effect=stream))
            with TestClient(app) as http:
                self.assertEqual(http.post("/api/v1/agent/stream", json={"prompt": "Analyse"}, headers={"Authorization": "Bearer bad"}).status_code, 401)
                for token in (None, "bob", "alice"):
                    db_client.reset_mock()
                    headers = {"Authorization": "Bearer " + token} if token else {}
                    response = http.post("/api/v1/agent/stream", json={"prompt": "Analyse"}, headers=headers)
                    self.assertEqual(response.status_code, 200, response.text)
                    if token != "alice":
                        db_client.assert_not_called()
                        self.assertFalse(agents[-1].registry._tools)
                    else:
                        db_client.assert_called_once()
                        tool = next(iter(agents[-1].registry._tools.values()))
                        with patch.dict(os.environ, {"MCP_PILOT_ALLOWED_USER_IDS": BOB}):
                            self.assertEqual(tool.handler(message="hello")["status"], "error")
                        self.assertEqual(db.audits, [])

    async def test_approval_revoked_before_and_during_decision(self):
        row = dict(id="server", user_id=ALICE, scope="personal", is_enabled=True,
                   transport="http", endpoint_url=URL, auth_mode="none", updated_at="v1")
        db = MagicMock()
        db.rpc.return_value.execute.return_value = SimpleNamespace(data=True)
        with patch.dict(os.environ, ENV), patch.object(mcp_approval.mcp_gateway, "execute", AsyncMock()) as execute:
            with patch.dict(os.environ, {"MCP_PILOT_ALLOWED_USER_IDS": BOB}):
                with self.assertRaises(HTTPException) as exc:
                    await mcp_approval.decide(db, ALICE, row, "echo", {"message": "hi"}, "id", True)
                self.assertEqual(exc.exception.status_code, 403)
                db.rpc.assert_not_called()

            def revoke(**kwargs):
                os.environ["MCP_PILOT_ALLOWED_USER_IDS"] = BOB
                return SimpleNamespace(data=True)
            db.rpc.return_value.execute.side_effect = revoke
            with self.assertRaises(HTTPException) as exc:
                await mcp_approval.decide(db, ALICE, row, "echo", {"message": "hi"}, "id", True)
            self.assertEqual(exc.exception.status_code, 403)
            execute.assert_not_awaited()