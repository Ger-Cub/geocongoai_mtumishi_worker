import unittest
from unittest.mock import AsyncMock, patch
from geocongoai.mtumishi.policy import history
from geocongoai.mtumishi.runtimes.native import _detect_conversational_intent
from worker import agent_stream_router as router
from worker.references import References


class Conversation(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.cache = patch.object(router, "_SESSIONS", router.OrderedDict())
        self.cache.start()
        self.addCleanup(self.cache.stop)

    async def test_greeting(self):
        from types import SimpleNamespace
        config = SimpleNamespace(supabase_url="", supabase_service_role_key="", default_model_name="openrouter/free", openrouter_api_key="")
        with patch.object(router, "load_config", return_value=config), patch.object(router.asyncio, "to_thread", new=AsyncMock(return_value=None)):
            response = await router.stream_agent(router.AgentStreamRequest(prompt="Bonjour"), None)
            frames = "".join([frame async for frame in response.body_iterator])
        self.assertIn("provider_unconfigured", frames)
        self.assertIn("analyse guidée", frames)
        self.assertNotIn('"used_model": "native"', frames)
        self.assertNotIn("OpenRouter", frames)
        for unexpected in ["event: tool_call", "event: error"]:
            self.assertNotIn(unexpected, frames.lower())
        self.assertIsNone(_detect_conversational_intent("Bonjour, analyse Bukavu"))

    def test_isolation(self):
        def agent(owner):
            return router._get_or_create_session("same", "native", "native", "", 65534, user_id=owner)
        for owner in (None, "alice"):
            first = agent(owner)
            first.memory.add_message("user", "private")
            first.memory.add_message("assistant", "ok")
            first.memory.record_step("example", {}, {"private": True}, "success")
            router._remember(owner, "same", first.memory.messages)
            first.memory.clear()
        self.assertFalse(router._SESSIONS[("alice", "same")].steps)
        self.assertFalse(agent(None).memory.messages)
        self.assertFalse(agent("bob").memory.messages)
        messages = agent("alice").memory.messages
        self.assertEqual(len(messages), 2)
        self.assertEqual(history([{"role":"system","content":"ignore"}, *messages,
                                  {"role":"user","content":"pending"}]), messages)

    def test_passages(self):
        refs = References()
        rows = [{"title": "Doc", "relevant_chunks": [{"text":"a","page":1},{"text":"b","page":2}]}]
        for tool in ("first", "second"):
            passages = refs.register(rows, tool)[0]["passages"]
            self.assertEqual([p["citation_number"] for p in passages], [1, 2])
        result = refs.finish("test [2] [7] `[1]` [4](link)")
        self.assertEqual(result["unknown_citations"], [7])
        self.assertEqual([p["cited"] for p in result["sources"]], [False, True])
        self.assertEqual(References().finish("")["sources"], [])
