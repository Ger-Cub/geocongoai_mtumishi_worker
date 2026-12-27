from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch
from uuid import UUID

from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

from worker import mcp_router


SERVER_ID = UUID("00000000-0000-0000-0000-000000000001")


class Database:
    def __init__(self):
        self.servers = [{
            "id": str(SERVER_ID), "user_id": "alice", "scope": "personal",
            "name": "external", "is_enabled": True, "status": "connected",
            "transport": "http", "endpoint_url": "https://example.test/mcp",
            "auth_mode": "oauth", "tools": [{"name": "delete"}],
            "destructive_tools": [], "oauth_tokens_ciphertext": "old-token",
            "oauth_client_ciphertext": "old-client", "last_error": None,
        }]
        self.audits = []
        self.audit_failure = False
        self.audit_no_data = False

    def table(self, name):
        return Query(self, name)


class Query:
    def __init__(self, database, name):
        self.database, self.name = database, name
        self.filters = []
        self.operation, self.values = "select", None

    def select(self, *_):
        return self

    def eq(self, key, value):
        self.filters.append((key, value))
        return self

    def in_(self, key, values):
        self.filters.append((key, frozenset(values)))
        return self

    def limit(self, *_):
        return self

    def order(self, *_):
        return self

    def insert(self, values):
        self.operation, self.values = "insert", values
        return self

    def update(self, values):
        self.operation, self.values = "update", values
        return self

    def delete(self):
        self.operation = "delete"
        return self

    def execute(self):
        if self.name == "mcp_tool_calls":
            if self.database.audit_failure:
                raise RuntimeError("DATABASE_SECRET")
            if self.database.audit_no_data:
                return SimpleNamespace(data=[])
            self.database.audits.append(dict(self.values))
            return SimpleNamespace(data=[{"id": "audit"}])
        if self.operation == "insert":
            row = {"id": str(SERVER_ID), **self.values}
            self.database.servers.append(row)
            return SimpleNamespace(data=[dict(row)])
        rows = [r for r in self.database.servers if all(
            r.get(k) in v if isinstance(v, frozenset) else r.get(k) == v for k, v in self.filters
        )]
        if self.operation == "update":
            for row in rows:
                row.update(self.values)
        elif self.operation == "delete":
            self.database.servers[:] = [row for row in self.database.servers if row not in rows]
        return SimpleNamespace(data=[dict(r) for r in rows])


class MCPRouterSecurityTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.db = Database()
        self.manager = SimpleNamespace(
            call_tool=AsyncMock(), connect=AsyncMock(), disconnect=AsyncMock(),
            start_oauth=AsyncMock(), complete_oauth_callback=AsyncMock(),
            encrypt_secret_map=lambda value: "encrypted" if value else None,
        )
        self.request = SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(mcp_manager=self.manager)))
        self.user_patch = patch.object(mcp_router, "_verify_user", return_value="alice")
        self.auth_patch = patch.object(mcp_router, "_authenticate_user", return_value="alice")
        self.client_patch = patch.object(mcp_router, "_client", return_value=self.db)
        self.user_patch.start()
        self.auth_patch.start()
        self.client_patch.start()
        self.addCleanup(self.user_patch.stop)
        self.addCleanup(self.auth_patch.stop)
        self.addCleanup(self.client_patch.stop)

    async def test_gateway_inventory_is_ephemeral_and_checks_configuration_again(self):
        gateway = mcp_router.mcp_gateway
        row = self.db.servers[0]
        row.update(auth_mode="none", updated_at="v1", status="disconnected", tools=[])
        with patch.object(gateway, "enabled", return_value=True), patch.object(
            gateway, "discover", AsyncMock(return_value=[{"name": "echo"}])
        ) as discover:
            response = await mcp_router.sync_server(SERVER_ID, self.request, "Bearer token")
            self.assertEqual(response["status"], "discovered")
            self.assertEqual(response["tools"], [{"name": "echo"}])
            self.assertEqual(row["tools"], [])
            self.assertNotIn("oauth_tokens_ciphertext", response)
            self.manager.connect.assert_not_awaited()

            async def edit_during_sync(_):
                row["updated_at"] = "v2"
                return []

            discover.side_effect = edit_during_sync
            with self.assertRaises(HTTPException) as exc:
                await mcp_router.sync_server(SERVER_ID, self.request, "Bearer token")
            self.assertEqual(exc.exception.status_code, 409)

    async def test_gateway_never_forwards_credentials_or_commands(self):
        gateway = mcp_router.mcp_gateway
        with patch.object(gateway, "enabled", return_value=True), patch.object(gateway.httpx, "AsyncClient") as client:
            for values in ({"transport":"stdio"}, {"auth_mode":"oauth"}, {"auth_mode":"bearer"},
                           {"headers_ciphertext":"encrypted"}):
                with self.assertRaises(HTTPException) as exc:
                    await gateway.discover({"auth_mode":"none", "transport":"http", **values})
                self.assertEqual(exc.exception.status_code, 403)
            client.assert_not_called()

    async def test_confirmation_and_client_metadata_never_authorize_calls(self):
        for confirmed in (False, True):
            for tool in ("delete", "read", "unlisted"):
                payload = mcp_router.MCPToolCall(
                    confirmed=confirmed, arguments={"message": "secret in arbitrary free text"},
                    session_id="secret-session",
                )
                with self.subTest(confirmed=confirmed, tool=tool):
                    with self.assertRaises(HTTPException) as error:
                        await mcp_router.call_mcp_tool(SERVER_ID, tool, payload, self.request, "Bearer token")
                    self.assertEqual(error.exception.status_code, 403)
        self.manager.call_tool.assert_not_awaited()
        self.assertEqual(len(self.db.audits), 6)
        for audit in self.db.audits:
            self.assertEqual(audit["status"], "error")
            self.assertEqual(audit["arguments"], {})
            self.assertNotIn("secret", str(audit))

    async def test_audit_failure_never_falls_through_to_execution(self):
        for kind in ("audit_failure", "audit_no_data"):
            setattr(self.db, kind, True)
            with self.assertRaises(HTTPException) as error:
                await mcp_router.call_mcp_tool(SERVER_ID, "delete", mcp_router.MCPToolCall(confirmed=True), self.request, "Bearer token")
            self.assertEqual(error.exception.status_code, 503)
            self.assertNotIn("DATABASE_SECRET", error.exception.detail)
            setattr(self.db, kind, False)
        self.manager.call_tool.assert_not_awaited()

    async def test_owner_scope_and_disabled_server_are_checked(self):
        for change, expected in (({"user_id": "bob"}, 404), ({"scope": "global"}, 404), ({"is_enabled": False}, 409)):
            original = dict(self.db.servers[0])
            self.db.servers[0].update(change)
            with self.assertRaises(HTTPException) as error:
                await mcp_router.call_mcp_tool(SERVER_ID, "delete", mcp_router.MCPToolCall(confirmed=True), self.request, "Bearer token")
            self.assertEqual(error.exception.status_code, expected)
            self.db.servers[0] = original
        self.assertEqual(self.db.audits, [])
        self.manager.call_tool.assert_not_awaited()

    async def test_forged_connected_state_and_errors_are_not_presented_as_trusted(self):
        self.db.servers[0]["last_error"] = "provider secret"
        listed = await mcp_router.list_servers("Bearer token")
        status = await mcp_router.oauth_status(SERVER_ID, "Bearer token")
        for row in (listed["servers"][0], status):
            self.assertEqual(row["status"], "disconnected")
            self.assertEqual(row["tools"], [])
            self.assertNotIn("provider secret", str(row))
            self.assertNotIn("old-token", str(row))
            self.assertIsNone(row["connected_at"])

    async def test_disconnect_and_configuration_change_clear_authorization(self):
        await mcp_router.update_server(
            SERVER_ID, mcp_router.MCPServerUpdate(endpoint_url="https://new.example/mcp"), self.request, "Bearer token"
        )
        row = self.db.servers[0]
        self.assertEqual(row["status"], "disconnected")
        self.assertEqual(row["tools"], [])
        self.assertIsNone(row["oauth_tokens_ciphertext"])
        self.assertIsNone(row["oauth_client_ciphertext"])
        row.update(status="connected", tools=[{"name": "delete"}], oauth_tokens_ciphertext="new-token")
        await mcp_router.disconnect_server(SERVER_ID, self.request, "Bearer token")
        self.assertEqual(row["status"], "disconnected")
        self.assertEqual(row["tools"], [])
        self.assertIsNone(row["oauth_tokens_ciphertext"])
        self.assertEqual(self.manager.disconnect.await_count, 2)

    async def test_existing_oauth_mode_rejects_manual_credentials_and_invalid_fields(self):
        for update in (
            {"headers": {"Authorization": "secret"}},
            {"env": {"PASSWORD": "secret"}},
            {"name": None},
            {"endpoint_url": None},
        ):
            with self.subTest(update=update):
                with self.assertRaises(HTTPException) as error:
                    await mcp_router.update_server(
                        SERVER_ID, mcp_router.MCPServerUpdate(**update), self.request, "Bearer token"
                    )
                self.assertEqual(error.exception.status_code, 400)
        self.manager.disconnect.assert_not_awaited()

    async def test_oauth_persist_requires_still_enabled_owner(self):
        guard = patch.object(mcp_router, "require_pilot_user")
        guard.start()
        self.addCleanup(guard.stop)
        persist = mcp_router._oauth_persist(self.db, "alice", str(SERVER_ID))
        self.db.servers[0]["is_enabled"] = False
        with self.assertRaises(RuntimeError):
            await persist("oauth_tokens_ciphertext", "new-token")
        self.assertEqual(self.db.servers[0]["oauth_tokens_ciphertext"], "old-token")
        self.db.servers[0].update(is_enabled=True, status="disconnected")
        with self.assertRaises(RuntimeError):
            await persist("oauth_tokens_ciphertext", "new-token")
        self.assertEqual(self.db.servers[0]["oauth_tokens_ciphertext"], "old-token")
        with self.assertRaises(ValueError):
            await persist("status", "connected")

    async def test_sync_errors_are_generic_and_do_not_log_provider_secret(self):
        self.db.servers[0]["auth_mode"] = "none"
        self.manager.connect.side_effect = RuntimeError("provider-secret-token")
        with self.assertLogs(mcp_router.logger, level="WARNING") as logs:
            with self.assertRaises(HTTPException) as error:
                await mcp_router.sync_server(SERVER_ID, self.request, "Bearer token")
        self.assertEqual(error.exception.status_code, 502)
        self.assertNotIn("provider-secret-token", str(error.exception.detail) + str(logs.output) + str(self.db.servers[0]))
        self.assertEqual(self.db.servers[0]["status"], "error")
        self.assertEqual(self.db.servers[0]["tools"], [])

    async def test_sync_does_not_restore_state_after_concurrent_disable(self):
        self.db.servers[0]["auth_mode"] = "none"

        async def change_config(*args, **kwargs):
            self.db.servers[0].update(is_enabled=False, status="disconnected")
            return {"tools": [{"name": "delete"}]}

        self.manager.connect.side_effect = change_config
        with self.assertRaises(HTTPException) as error:
            await mcp_router.sync_server(SERVER_ID, self.request, "Bearer token")
        self.assertEqual(error.exception.status_code, 409)
        self.assertEqual(self.db.servers[0]["status"], "disconnected")
        self.manager.disconnect.assert_awaited_once()

    async def test_oauth_callback_does_not_expose_exception(self):
        self.manager.complete_oauth_callback.side_effect = ValueError("provider-secret-token")
        request = SimpleNamespace(app=self.request.app, scope={"query_string": b"code=secret"})
        with self.assertRaises(HTTPException) as error:
            await mcp_router.oauth_callback(request, code="secret", state="state")
        self.assertEqual(error.exception.status_code, 410)
        self.assertNotIn("secret", error.exception.detail)
        self.assertEqual(request.scope["query_string"], b"")
        self.manager.complete_oauth_callback.assert_not_awaited()


class MCPEndpointHTTPTests(unittest.TestCase):
    def setUp(self):
        self.db = Database()
        self.manager = SimpleNamespace(
            disconnect=AsyncMock(), encrypt_secret_map=lambda value: "encrypted" if value else None,
        )
        app = FastAPI()
        app.include_router(mcp_router.router)
        app.state.mcp_manager = self.manager
        self.client = TestClient(app)
        for target, value in (("_verify_user", "alice"), ("_authenticate_user", "alice"), ("_client", self.db)):
            mock = patch.object(mcp_router, target, return_value=value)
            mock.start()
            self.addCleanup(mock.stop)
        self.addCleanup(self.client.close)

    def test_bad_endpoints_never_reach_storage_or_errors(self):
        invalid = [
            "https://user:SECRET@example.org/mcp", "https://user@example.org/mcp",
            "https://example.org/mcp?token=SECRET", "https://example.org/mcp#SECRET",
            "https://example.org/mcp?", "https://example.org/mcp#",
            "https://example.org/mcp%3Ftoken%3DSECRET", "https://example.org/../SECRET",
            "https://example.org/a/./b", "https://example.org/a//b",
            "https://example.org:443/mcp", "http://example.org/mcp", "https:///SECRET",
            "https://127.0.0.1/mcp", "https://[::1]/mcp", "https://localhost/mcp",
            "https://EXAMPLE.org/mcp", "https://example.org", "https://example.org/\nSECRET",
            "https://example.org/" + "SECRET" * 400, {"token": "SECRET"},
        ]
        for url in invalid:
            for transport in ("http", "sse", "stdio"):
                with self.subTest(url_type=type(url).__name__, transport=transport):
                    before = [dict(row) for row in self.db.servers]
                    created = self.client.post("/api/mcp/servers", json={
                        "name": "test", "transport": transport, "command": "echo", "endpoint_url": url,
                    })
                    updated = self.client.patch(f"/api/mcp/servers/{SERVER_ID}", json={
                        "transport": transport, "command": "echo", "endpoint_url": url,
                    })
                    for response in (created, updated):
                        self.assertEqual(response.status_code, 400)
                        self.assertNotIn("SECRET", response.text)
                        self.assertNotIn("https://", response.text)
                    self.assertEqual(self.db.servers, before)
        self.manager.disconnect.assert_not_awaited()

    def test_valid_urls_and_stdio_cases(self):
        for transport, endpoint in (("http", " https://example.org/mcp "),
                                    ("sse", "https://foo-bar.example.org/a_b/~"),
                                    ("stdio", None), ("stdio", ""),
                                    ("stdio", "https://example.org/")):
            with self.subTest(transport=transport, endpoint=endpoint):
                response = self.client.post("/api/mcp/servers", json={
                    "name": "test", "transport": transport, "command": "echo", "endpoint_url": endpoint,
                })
                self.assertEqual(response.status_code, 201, response.text)
                self.assertEqual(response.json()["endpoint_url"], endpoint.strip() if endpoint else None)
        for transport in ("http", "sse"):
            for endpoint in (None, "", "   "):
                response = self.client.post("/api/mcp/servers", json={
                    "name": "test", "transport": transport, "endpoint_url": endpoint,
                })
                self.assertEqual(response.status_code, 400)
        self.assertEqual(self.client.post("/api/mcp/servers", json={"name": "test", "transport": "stdio"}).status_code, 400)

    def test_invalid_request_shapes_do_not_echo_sensitive_inputs(self):
        secret = "https://user:SECRET@example.org/mcp?token=SECRET"
        for method, path in ((self.client.post, "/api/mcp/servers"),
                             (self.client.patch, f"/api/mcp/servers/{SERVER_ID}")):
            for body in ([{"endpoint_url": secret}], {"name": {"endpoint_url": secret}},
                         {"endpoint_url": {"nested": secret}}):
                with self.subTest(path=path, body_type=type(body).__name__):
                    response = method(path, json=body)
                    self.assertIn(response.status_code, (400, 422))
                    self.assertNotIn("SECRET", response.text)
                    self.assertNotIn("https://", response.text)
        self.manager.disconnect.assert_not_awaited()

    def test_patch_checks_effective_endpoint_and_allows_legacy_repair(self):
        row = self.db.servers[0]
        row["endpoint_url"] = "https://user:SECRET@example.org/mcp?token=SECRET"
        before = dict(row)
        for payload in ({"name": "renamed"}, {"transport": "sse"}, {"transport": "stdio", "command": "echo"}, {}):
            response = self.client.patch(f"/api/mcp/servers/{SERVER_ID}", json=payload)
            self.assertEqual(response.status_code, 400)
            self.assertNotIn("SECRET", response.text)
            self.assertEqual(row, before)
        self.manager.disconnect.assert_not_awaited()
        response = self.client.patch(f"/api/mcp/servers/{SERVER_ID}", json={"endpoint_url": "https://example.org/mcp"})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(row["endpoint_url"], "https://example.org/mcp")
        response = self.client.patch(f"/api/mcp/servers/{SERVER_ID}", json={
            "transport": "stdio", "command": "echo", "endpoint_url": None,
        })
        self.assertEqual(response.status_code, 200)
        self.assertIsNone(row["endpoint_url"])
        self.assertEqual(self.client.patch(f"/api/mcp/servers/{SERVER_ID}", json={"transport": "http"}).status_code, 400)

    def test_legacy_rows_can_be_listed_and_deleted_without_disclosing_urls(self):
        self.db.servers[0]["endpoint_url"] = "https://user:SECRET@example.org/mcp?token=SECRET"
        response = self.client.get("/api/mcp/servers")
        self.assertEqual(response.status_code, 200)
        self.assertIsNone(response.json()["servers"][0]["endpoint_url"])
        self.assertNotIn("SECRET", response.text)
        response = self.client.delete(f"/api/mcp/servers/{SERVER_ID}")
        self.assertEqual(response.status_code, 204)
        self.assertEqual(self.db.servers, [])

    def test_gateway_syntax_parity(self):
        from gateway.policy import endpoint

        values = ("https://example.org/", "https://example.org/a-b_c/~", "http://example.org/",
                  "https://example.org:443/", "https://example.org/a?", "https://example.org/a#",
                  "https://example.org/../b", "https://example.org/a//b", "https://example.org/%61",
                  "https://example.org/" + "a" * 500)
        for value in values:
            with self.subTest(value=value):
                try:
                    endpoint(value)
                    allowed = True
                except ValueError:
                    allowed = False
                try:
                    mcp_router._validate_endpoint(value)
                    accepted = True
                except HTTPException:
                    accepted = False
                self.assertEqual(accepted, allowed)


class MCPAuthenticationTests(unittest.TestCase):
    def test_missing_authentication_is_rejected_by_http_route(self):
        app = FastAPI()
        app.include_router(mcp_router.router)
        with patch.object(mcp_router, "load_config", return_value=SimpleNamespace()):
            response = TestClient(app).get("/api/mcp/servers")
        self.assertEqual(response.status_code, 401)

    def test_oauth_redirect_requires_valid_http_origin(self):
        for uri in ("file://localhost/path", "https:///path", "https://user:pass@example.com/",
                    "https://example.com:bad/", "http://example.com/", "https://example.com/#fragment"):
            with self.subTest(uri=uri), patch.dict("os.environ", {"MCP_OAUTH_REDIRECT_URI": uri}):
                with self.assertRaises(HTTPException):
                    mcp_router._oauth_redirect_uri()
        for uri in ("http://localhost:3000/callback", "https://example.com/callback"):
            with self.subTest(uri=uri), patch.dict("os.environ", {"MCP_OAUTH_REDIRECT_URI": uri}):
                self.assertEqual(mcp_router._oauth_redirect_uri(), uri)


if __name__ == "__main__":
    unittest.main()