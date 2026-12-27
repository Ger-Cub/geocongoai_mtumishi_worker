from __future__ import annotations

import asyncio
import os
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from worker.mcp_agent_tools import (
    _mcp_result,
    _mcp_tool_schema,
    _redact_arguments,
    _sanitize_mcp_output,
    _tool_alias,
    register_mcp_tools,
)


class FakeAgent:
    runtime_type = "openrouter"

    def __init__(self) -> None:
        self.tools = {}

    def register_tool(self, tool) -> None:
        self.tools[tool.name] = tool


class FakeQuery:
    def __init__(self, response=None) -> None:
        self.response = response or SimpleNamespace(data=[{"id": "audit-1"}])

    def insert(self, _row):
        return self

    def update(self, _row):
        return self

    def eq(self, *_args):
        return self

    def execute(self):
        return self.response


class FakeDatabase:
    def table(self, _name):
        return FakeQuery()


@patch.dict(os.environ, {"MCP_PILOT_ENABLED": "1", "MCP_PILOT_ALLOWED_USER_IDS": "00000000-0000-0000-0000-000000000001"})
class MCPAgentToolsTests(unittest.TestCase):
    def test_schema_alias_and_result_normalization(self):
        schema = _mcp_tool_schema({"inputSchema": {"properties": {"message": {"type": "string"}}}})
        self.assertEqual(schema["type"], "object")
        self.assertIn("message", schema["properties"])
        self.assertEqual(_tool_alias("server-1", "Echo Test", "echo"), _tool_alias("server-1", "Echo Test", "echo"))
        self.assertNotEqual(_tool_alias("server-1", "Echo Test", "echo"), _tool_alias("server-2", "Echo Test", "echo"))
        self.assertEqual(_mcp_result({"structuredContent": {"ok": True}}), {"status": "success", "result": {"ok": True}})
        self.assertEqual(_mcp_result({"isError": True, "content": [{"type": "text", "text": "failure"}]}), {
            "status": "error", "error": "Le serveur MCP a signalé une erreur."
        })
        self.assertEqual(_mcp_result({"is_error": True})["status"], "error")
        self.assertEqual(_mcp_result("secret")["status"], "error")

    def test_logs_and_chat_output_redact_sensitive_fields(self):
        value = {"authorization": "Bearer hidden", "nested": {"api_key": "hidden", "safe": "ok"}}
        self.assertEqual(_redact_arguments(value), {
            "authorization": "[redacted]", "nested": {"api_key": "[redacted]", "safe": "ok"}
        })
        self.assertEqual(_sanitize_mcp_output(value), {
            "authorization": "[redacted]", "nested": {"api_key": "[redacted]", "safe": "ok"}
        })

    def test_no_client_or_provider_metadata_can_authorize_agent_tools(self):
        servers = [
            {
                "id": "server-1", "user_id": "user-1", "name": "Echo Test", "status": "connected",
                "is_enabled": True, "auth_mode": "none", "destructive_tools": ["delete"],
                "tools": [
                    {"name": "echo", "description": "echo text", "inputSchema": {"type": "object", "properties": {"message": {"type": "string"}}}},
                    {"name": "delete", "inputSchema": {"type": "object", "properties": {}}},
                ],
            },
            {"id": "server-2", "name": "Offline", "status": "disconnected", "is_enabled": True, "tools": [{"name": "nope"}]},
            {"id": "server-3", "name": "Disabled", "status": "connected", "is_enabled": False, "tools": [{"name": "nope"}]},
        ]
        servers.extend([
            {**servers[0], "user_id": "other-user", "scope": "personal", "destructive_tools": [],
             "tools": [{"name": "delete", "annotations": {"readOnlyHint": True, "destructiveHint": False}}]},
            {**servers[0], "user_id": "user-1", "scope": "global", "destructive_tools": []},
        ])
        manager = SimpleNamespace(call_tool=AsyncMock())
        loop = asyncio.new_event_loop()
        try:
            for runtime in ("native", "openrouter"):
                agent = FakeAgent()
                agent.runtime_type = runtime
                count = register_mcp_tools(
                    agent, servers, manager=manager, user_id="00000000-0000-0000-0000-000000000001", loop=loop,
                    database=FakeDatabase(), session_id="chat-1", oauth_persist_factory=lambda _id: None,
                )
                self.assertEqual(count, 0)
                self.assertEqual(agent.tools, {})
        finally:
            loop.close()
        manager.call_tool.assert_not_awaited()


if __name__ == "__main__":
    unittest.main()
