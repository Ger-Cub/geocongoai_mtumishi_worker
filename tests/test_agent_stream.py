import asyncio
import unittest
from contextlib import aclosing
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from geocongoai.mtumishi.events import GeoTraceEvent
from worker import agent_stream_router as router


class AgentStreamTests(unittest.IsolatedAsyncioTestCase):
    async def run_stream(self, primary, fallback=None):
        models = []

        def create_agent(_session, _runtime, model, *_args, **_kwargs):
            models.append(model)
            return SimpleNamespace(runtime_type=model, memory=SimpleNamespace(steps=[]),
                                   events=primary if model == "openrouter/free" else fallback)

        async def stream(agent, _prompt, _context):
            async with aclosing(agent.events()) as events:
                async for event in events:
                    yield event

        config = SimpleNamespace(supabase_url="", supabase_service_role_key="", gemini_api_key="",
                                 qgis_rpc_port=65534, openrouter_api_key="", default_model_name="openrouter/free")
        with patch.object(router, "load_config", return_value=config), \
             patch.object(router.asyncio, "to_thread", new=AsyncMock(return_value=None)), \
             patch.object(router, "_get_or_create_session", side_effect=create_agent), \
             patch.object(router, "_register_web_tools"), \
             patch.object(router, "_stream_with_tool_results", side_effect=stream):
            response = await router.stream_agent(router.AgentStreamRequest(prompt="Analyse Kolwezi"), None)
            frames = [frame async for frame in response.body_iterator]
        return models, "".join(frames)

    async def test_router_failure_before_tools_uses_standard(self):
        async def primary():
            yield GeoTraceEvent.error("Routeur indisponible")

        async def fallback():
            yield GeoTraceEvent.text("Réponse du secours")

        models, frames = await self.run_stream(primary, fallback)
        self.assertEqual(models, ["openrouter/free", "gemini-2.5-flash"])
        self.assertIn("Réponse du secours", frames)
        self.assertIn('"fallback": true', frames)
        self.assertNotIn("event: error", frames)

    async def test_timeout_after_tool_calls_keeps_deliverables_and_does_not_retry(self):
        closed = asyncio.Event()

        async def primary():
            try:
                yield GeoTraceEvent.tool_call("gundua_analyze", {})
                yield GeoTraceEvent.tool_result("gundua_analyze", {
                    "deliverables": [{"kind": "raster_image", "url": "https://example.test/preview.png"}],
                })
                yield GeoTraceEvent.tool_call("pekua_ask_rag", {})
                await asyncio.Event().wait()
            finally:
                closed.set()

        with patch.object(router, "_HEARTBEAT_SECONDS", 0.01), \
             patch.object(router, "_PROGRESS_TIMEOUT_SECONDS", 0.08):
            models, frames = await self.run_stream(primary)
        self.assertEqual(models, ["openrouter/free"])
        self.assertIn('event: layer\ndata: {"kind": "raster_image", "url": "https://example.test/preview.png"}', frames)
        self.assertIn("event: heartbeat", frames)
        self.assertIn("délai d’exécution", frames)
        self.assertIn("event: done", frames)
        self.assertTrue(closed.is_set())
