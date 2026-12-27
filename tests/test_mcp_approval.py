import json
import os
from types import SimpleNamespace
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, MagicMock, patch

from fastapi import HTTPException

from worker import mcp_approval as approval
from worker.mcp_agent_tools import register_mcp_tools

URL = "https://echo.example.org/mcp"
POLICY = {URL: {"echo": {"risk":"read","fields":{"message":"string"}}}}
USER = "00000000-0000-0000-0000-000000000001"
ENV = dict(MCP_CALLS_ENABLED="1", MCP_DISCOVERY_ENABLED="1", MCP_APPROVAL_KEY="a"*40,
           MCP_GATEWAY_TOKEN="b"*40, MCP_TOOL_POLICY=json.dumps(POLICY),
           MCP_PILOT_ENABLED="1", MCP_PILOT_ALLOWED_USER_IDS=USER)


@patch.dict(os.environ, ENV)
class ApprovalTests(IsolatedAsyncioTestCase):
    def setUp(self):
        self.db = MagicMock()
        self.row = dict(id="server", user_id=USER, scope="personal", is_enabled=True,
                        transport="http", endpoint_url=URL, auth_mode="none", updated_at="now")
        self.args = {"message":"private content"}
        self.rpc = self.db.rpc.return_value.execute

    def test_approval_binding(self):
        tag = approval.bind(self.row,USER,"echo",self.args,"id")
        for row,args,identifier in [(self.row,{"message":"changed"},"id"), (self.row,self.args,"other"),
                                     ({**self.row,"updated_at":"new"},self.args,"id"),
                                     ({**self.row,"id":"other"},self.args,"id")]:
            self.assertNotEqual(tag,approval.bind(row,USER,"echo",args,identifier))
        for user,name,args in [("bob","echo",self.args),(USER,"remove",{}),(USER,"echo",{"message":1}),
                               (USER,"echo",{**self.args,"extra":True})]:
            with self.assertRaises(HTTPException):
                approval.bind(self.row,user,name,args,"id")
        with patch.dict(os.environ, MCP_CALLS_ENABLED="0"):
            self.assertEqual(approval.rules(self.row),{})

    async def test_decline_replay_and_audit_failure(self):
        with patch.object(approval.mcp_gateway, "execute", AsyncMock(return_value="ok")) as run:
            self.rpc.side_effect = [SimpleNamespace(data=True),SimpleNamespace(data=False),RuntimeError()]
            await approval.decide(self.db,USER,self.row,"echo",self.args,"id",False)
            for code in [409,503]:
                with self.assertRaises(HTTPException) as e:
                    await approval.decide(self.db,USER,self.row,"echo",self.args,"id",True)
                self.assertEqual(e.exception.status_code,code)
            run.assert_not_awaited()

    async def test_agent_only_proposes(self):
        questions = []
        agent = MagicMock()
        with patch.object(approval.mcp_gateway, "execute", AsyncMock(return_value="ok")) as run:
            count = register_mcp_tools(agent, [self.row], manager=None, user_id=USER, loop=None,
                                       database=self.db, session_id="chat", oauth_persist_factory=None,
                                       pending_questions=questions)
            self.assertEqual(count,1)
            tool = agent.register_tool.call_args.args[0]
            response = tool.handler(**self.args)
            self.assertNotIn("private",str(response))
            run.assert_not_awaited()
            review = questions[0]["mcp_review"]
            self.assertEqual(review["arguments"],self.args)
            self.rpc.return_value = SimpleNamespace(data=True)
            result = await approval.decide(self.db,USER,self.row,"echo",self.args,review["approval_id"],True)
            self.assertEqual(result["result"],"ok")
            run.assert_awaited_once_with(self.row,"echo",self.args)
            self.assertNotIn("private",str(self.db.mock_calls))
