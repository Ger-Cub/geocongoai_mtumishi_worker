import asyncio
import json
import unittest
import httpx
from worker.openrouter_client import _read_turn
from worker.agent_stream_router import chat_block
from types import SimpleNamespace


class Live(unittest.IsolatedAsyncioTestCase):
    async def test_fragmented(self):
        ready = asyncio.Event()
        class Body(httpx.AsyncByteStream):
            async def __aiter__(self):
                def frame(delta, finish=None):
                    return ("data: " + json.dumps({"choices": [{"delta": delta, "finish_reason": finish}]}) + "\n\n").encode()
                yield frame({"content": "Bonjour<th"})
                await asyncio.wait_for(ready.wait(), 2)
                yield frame({"content": "ink>privé</think>", "reasoning": "privé"})
                yield frame({"tool_calls": [{"index": 0, "id": "a", "function": {"name":"map", "arguments":'{"x":'}}]})
                yield frame({"tool_calls": [{"index": 0, "function": {"arguments":"2}"}}]}, "tool_calls")
        events = []
        def emit(e):
            events.append(e.content)
            if e.content == "Bonjour":
                ready.set()
        async with httpx.AsyncClient(transport=httpx.MockTransport(lambda r: httpx.Response(200, stream=Body()))) as c:
            turn = await _read_turn(c, {}, "offline", emit)
        self.assertNotIn("privé", str(events))
        self.assertEqual(turn["message"]["tool_calls"][0]["function"]["arguments"], '{"x":2}')

    def test_block(self):
        self.assertEqual(chat_block("openrouter/free", SimpleNamespace())[0], "provider_unconfigured")
        self.assertEqual(chat_block("x/paid", SimpleNamespace(openrouter_api_key="offline"))[0], "payment_required")

    async def test_consent_metering_and_cancel(self):
        from worker.chat_billing import ChatBilling
        from unittest.mock import AsyncMock, patch
        from decimal import Decimal
        import uuid
        config = SimpleNamespace(supabase_url="http://127.0.0.1", supabase_service_role_key="offline")
        req = SimpleNamespace(payment_id=uuid.uuid4(), approved_units=100, model_name="fixture/paid")
        with patch.dict("os.environ", MTUMISHI_APPROVED_USD_PER_MILLION='{"fixture/paid":{"input":2,"output":3}}'):
            self.assertIsNone(ChatBilling.from_request(config, None, req, req.model_name))
            self.assertIsNone(ChatBilling.from_request(config, "user", req, "other/paid"))
            meter = ChatBilling.from_request(config, "user", req, req.model_name)
        meter.rpc = AsyncMock(side_effect=[3,20])
        async def execute():
            self.assertFalse(meter.allowed({"max_tokens":1000000}))
            meter.record({"prompt_tokens":10000,"completion_tokens":10000})
            raise asyncio.CancelledError()
        with self.assertRaises(asyncio.CancelledError):
            await meter.run(execute)
        self.assertEqual(meter.charged,20)
        self.assertEqual(meter.rpc.await_count,2)
        self.assertEqual(Decimal(meter.rpc.await_args.kwargs["p_input_usd"]),Decimal("0.02"))
        self.assertEqual(Decimal(meter.rpc.await_args.kwargs["p_output_usd"]),Decimal("0.03"))

class ForestRun(unittest.IsolatedAsyncioTestCase):
    async def test_kolwezi_single_turn_with_real_output_names(self):
        from unittest.mock import patch, AsyncMock
        from worker.openrouter_client import OpenRouterRuntime
        runtime = OpenRouterRuntime(api_key="offline")
        name = "sentinel2_forest_change"
        tools = [SimpleNamespace(name=n, description=n, parameters={}) for n in (name, "carto_render_raster", "qgis_export_map")]
        result = dict(before_year=2020, after_year=2024, valid_pixels=9362, region_pixels=9972,
                      candidate_ha=0.44, candidate_count=5, forest_outputs=["raster_image","raster_geotiff","vector_geojson"])
        prompt = "Zone sélectionnée : [25,-11,26,-10]. Type d'analyse: deforestation. Kolwezi 2020 et 2024"
        events = []
        async def turn(client, payload, key, emit, billing):
            self.assertEqual([t["function"]["name"] for t in payload["tools"]], [name])
            emit(SimpleNamespace(type=SimpleNamespace(value="text"), content="déforestation confirmée"))
            return {"ok":True,"message":{"tool_calls":[{"id":"1","function":{"name":name,"arguments":"{}"}}]}}
        with patch("worker.openrouter_client._read_turn", side_effect=turn) as model, patch.object(runtime,"_execute_tool",new=AsyncMock(return_value=result)) as tool:
            response = await runtime._run_candidate(None,"offline",[{"content":[{"text":prompt}]}],tools,None,None,[],events.append)
        model.assert_awaited_once()
        self.assertEqual(json.loads(tool.await_args.args[2]), {"before_year":2020,"after_year":2024})
        text = response["content"]
        for value in ("0,44","93,88","5 zones","GeoTIFF","GeoJSON","PNG","ne confirme pas"):
            self.assertIn(value,text)
        self.assertEqual([e.content for e in events if e.type.value=="text"],[text])
