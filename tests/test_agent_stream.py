import asyncio
import json
import unittest
from contextlib import aclosing
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from geocongoai.mtumishi.events import GeoTraceEvent
from worker import agent_stream_router as router


class AgentStreamTests(unittest.IsolatedAsyncioTestCase):
    async def run_stream(self, primary, fallback=None, *, request=None, check=None):
        models = []

        def create_agent(_session, _runtime, model, *_args, **_kwargs):
            models.append(model)
            return SimpleNamespace(runtime_type=model, memory=SimpleNamespace(steps=[]),
                                   registry=SimpleNamespace(names={"gundua_planifier"}),
                                   events=primary if model == "openrouter/free" else fallback)

        async def stream(agent, _prompt, _context):
            if check:
                check(agent, _context)
            async with aclosing(agent.events()) as events:
                async for event in events:
                    yield event

        config = SimpleNamespace(supabase_url="", supabase_service_role_key="", gemini_api_key="",
                                 qgis_rpc_port=65534, openrouter_api_key="offline", default_model_name="openrouter/free")
        with patch.object(router, "load_config", return_value=config), \
             patch.object(router.asyncio, "to_thread", new=AsyncMock(return_value=None)), \
             patch.object(router, "_get_or_create_session", side_effect=create_agent), \
             patch.object(router, "_register_web_tools"), \
             patch.object(router, "_stream_with_tool_results", side_effect=stream):
            response = await router.stream_agent(request or router.AgentStreamRequest(prompt="Analyse Kolwezi"), None)
            frames = [frame async for frame in response.body_iterator]
        return models, "".join(frames)

    async def test_router_failure_before_tools_pauses_without_paid_or_native_fallback(self):
        async def primary():
            yield GeoTraceEvent.error("Routeur indisponible")

        async def fallback():
            yield GeoTraceEvent.text("Réponse du secours")

        models, frames = await self.run_stream(primary, fallback)
        self.assertEqual(models, ["openrouter/free"])
        self.assertNotIn("Réponse du secours", frames)
        self.assertIn("awaiting_input", frames)
        self.assertIn('"fallback": false', frames)
        self.assertNotIn("event: error", frames)

    async def test_geocode_only_is_not_a_completed_analysis(self):
        async def primary():
            yield GeoTraceEvent.tool_call("geocode_place", {"query":"Kolwezi"})
            yield GeoTraceEvent.tool_result("geocode_place", {"status":"success"})
            yield GeoTraceEvent.error("interruption")
        _, frames = await self.run_stream(primary)
        self.assertIn("La localisation a réussi", frames)
        self.assertIn('"status": "partial"', frames)

    async def test_progress_arrives_before_tool_finishes(self):
        queue = asyncio.Queue()
        gate = asyncio.Event()
        async def source():
            yield "started"
            loop = asyncio.get_running_loop()
            await asyncio.to_thread(loop.call_soon_threadsafe, queue.put_nowait, (1, 4))
            await gate.wait()
            yield "result"
        stream = router._with_heartbeats(source(), queue)
        self.assertEqual(await anext(stream), "started")
        self.assertEqual(await asyncio.wait_for(anext(stream), 2), (1, 4))
        gate.set()
        self.assertEqual(await anext(stream), "result")
        await stream.aclose()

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

    async def test_kolwezi_grid_limit_pauses_before_unverified_conclusions(self):
        async def primary():
            yield GeoTraceEvent.tool_result("stac_calc_indices", {"indices": {"IRON_OXIDE": {"stats": {"mean": 1.324}}}})
            yield GeoTraceEvent.tool_call("gundua_analyse_deterministe", {"analysis_type": "mineral_detection"})
            yield GeoTraceEvent.tool_result("gundua_analyse_deterministe", {
                "error": "Emprise incompatible avec le calcul local (2 millions de cellules maximum)"
            })
            yield GeoTraceEvent.text("Cibles confirmées")

        models, frames = await self.run_stream(primary)
        self.assertEqual(models, ["openrouter/free"])
        self.assertEqual(frames.count("event: question"), 1)
        self.assertIn("indices spectraux a abouti", frames)
        self.assertIn("2 millions", frames)
        self.assertIn("zone réduite", frames)
        self.assertNotIn("Cibles confirmées", frames)
        self.assertLess(frames.index("event: tool_result"), frames.index("event: question"))
        self.assertLess(frames.index("event: question"), frames.index("event: done"))

    async def test_failure_can_be_discussed_without_echoing_internal_details_in_question(self):
        async def primary():
            yield GeoTraceEvent.tool_result("stac_calc_indices", "private diagnostic", status="failed")
        _, frames = await self.run_stream(primary)
        question = frames.split("event: question")[1]
        self.assertIn("satellitaire", question)
        self.assertNotIn("private diagnostic", question)

    async def test_summary_keeps_previous_observations_without_running_tools(self):
        async def primary():
            yield GeoTraceEvent.text("Indices disponibles, aucune cible confirmée.")

        steps = [{"tool": "stac_calc_indices", "stats": {"IRON_OXIDE": {"mean": 1.324}}}]
        request = router.AgentStreamRequest(prompt=router.SUMMARY_ONLY, context={
            "user_question": "Comment poursuivre ?", "original_prompt": "Analyse Kolwezi",
            "previous_steps": steps,
        })

        def check(agent, context):
            self.assertFalse(agent.registry.names)
            self.assertEqual(context.metadata["previous_steps"], steps)

        _, frames = await self.run_stream(primary, request=request, check=check)
        self.assertIn("aucune cible confirmée", frames)
        self.assertNotIn("event: tool_call", frames)

    async def test_cloud_limit_reports_actual_period_and_concrete_alternative(self):
        async def primary():
            yield GeoTraceEvent.tool_result("gundua_analyse_deterministe", {
                "error": "Aucune acquisition Sentinel-2 sous 20 % de nuages",
                "period": "2026-05-01/2026-05-31",
            })
            yield GeoTraceEvent.text("Seuil supposé de 15 %")
        _, frames = await self.run_stream(primary)
        question = frames.split("event: question")[1]
        self.assertIn("20 %", question)
        self.assertIn("2026-03-31/2026-04-30", question)
        self.assertNotIn("15 %", frames)

    async def test_adjusted_call_can_succeed_without_a_question(self):
        async def primary():
            yield GeoTraceEvent.tool_result("stac_calc_indices", "Argument invalide", status="error")
            yield GeoTraceEvent.tool_call("stac_calc_indices", {"indices": ["NDVI"]})
            yield GeoTraceEvent.tool_result("stac_calc_indices", {"status": "success"})
            yield GeoTraceEvent.text("Calcul terminé.")
        _, frames = await self.run_stream(primary)
        self.assertNotIn("event: question", frames)
        self.assertIn("Calcul terminé", frames)

    async def test_openrouter_reuses_error_until_arguments_change(self):
        import httpx
        from geocongoai.mtumishi.context import GeoSpatialContext
        from geocongoai.mtumishi.memory import MtumishiMemory
        from unittest.mock import Mock
        handler = Mock(side_effect=[{"error":"Paramètre invalide"}, {"status":"success"}])
        tool = router.GeoTool(name="test", description="test", parameters={"type":"object"}, handler=handler)
        def reply(value):
            msg = {"content":"OK"} if not value else {"tool_calls":[{"id":"id", "function":{
                "name":"test","arguments":'{"value":'+str(value)+'}'}}]}
            return httpx.Response(200, json={"choices":[{"message":msg}]})
        client = SimpleNamespace(post=AsyncMock(side_effect=[reply(i) for i in (1,1,2,None)]))
        steps = []
        async def inline(fn, **kwargs):
            return fn(**kwargs)
        with patch.object(asyncio, "to_thread", inline):
            from worker.openrouter_client import OpenRouterRuntime
            result = await OpenRouterRuntime(api_key="dummy")._run_candidate(
                client, "test", [], [tool], GeoSpatialContext(), MtumishiMemory(), steps)
        self.assertTrue(result["ok"])
        self.assertEqual([c.kwargs["value"] for c in handler.call_args_list], [1,2])
        self.assertEqual([s["status"] for s in steps], ["error","success"])


class NativeStatusTests(unittest.IsolatedAsyncioTestCase):
    async def test_contract(self):
        import json
        config = SimpleNamespace(supabase_url="", supabase_service_role_key="", gemini_api_key="",
                                 qgis_rpc_port=65534, openrouter_api_key="", default_model_name="native")
        examples = [
            ("Bonjour", "success"),
            ("Analyse la perte forestière à Kolwezi en hectares", "awaiting_input"),
            ("Recherche des documents sur le cuivre de Kolwezi", "auth_required"),
            ("Analyse mes forages en 3D avec Chimbua et le clustering DBSCAN", "awaiting_input"),
            ("Calcule le NDVI à Kolwezi", "awaiting_input"),
        ]
        with patch.object(router, "load_config", return_value=config):
            for prompt, status in examples:
                response = await router.stream_agent(router.AgentStreamRequest(prompt=prompt), None)
                frames = [frame async for frame in response.body_iterator]
                self.assertEqual(sum(f.startswith("event: done") for f in frames), 1)
                data = [json.loads(f.split("data: ", 1)[1]) for f in frames]
                self.assertEqual(data[-1]["status"], status)
                self.assertEqual(len({event["run_id"] for event in data}), 1)
                if status == "auth_required":
                    ids = [e["call_id"] for e in data if e.get("call_id")]
                    self.assertTrue(ids and ids == [ids[0]] * 2)

    async def test_dbscan_without_pekua(self):
        import json
        config = SimpleNamespace(supabase_url="", supabase_service_role_key="", gemini_api_key="",
                                 qgis_rpc_port=65534, openrouter_api_key="", default_model_name="native")
        metadata = dict(crs="EPSG:32735", horizontal_unit="m", vertical_unit="m",
                        collars=[dict(hole_id="DH_A", x=500000, y=9200000, z=1200, dip=-90, azimuth=0)],
                        assays=[dict(hole_id="DH_A", from_m=i, to_m=i+2, cu_pct=1.2) for i in range(0, 8, 2)])
        req = router.AgentStreamRequest(prompt="Analyse mes forages en 3D avec Chimbua et le clustering DBSCAN",
                                        context={"metadata": metadata})
        with patch.object(router, "load_config", return_value=config):
            response = await router.stream_agent(req, None)
            frames = [frame async for frame in response.body_iterator]
        self.assertNotIn("pekua_", "".join(frames))
        result, = [json.loads(f.split("data: ", 1)[1])["result"] for f in frames if f.startswith("event: tool_result")]
        self.assertEqual(result["clustering_summary"]["cluster_count"], 1)
        self.assertEqual(result["clustering_summary"]["crs"], "EPSG:32735")
        self.assertEqual(json.loads(frames[-1].split("data: ", 1)[1])["status"], "success")

    async def test_guest_pekua_tools(self):
        agent = router._get_or_create_session("guest", "native", "native", "", 1)
        router.register_pekua_tools(agent)
        for name in ("pekua_search_researchers", "pekua_check_regulatory_compliance",
                     "pekua_search_documents", "pekua_ask_rag", "pekua_search_catalog"):
            self.assertEqual(agent.registry.get_tool(name).execute(query="cuivre")["status"], "auth_required")

    def test_missing_zone_before_model_or_tools(self):
        from fastapi.testclient import TestClient
        from worker.app import app
        for prompt in ("Réalise une étude de prospectivité minérale sur cette zone", "Quelle est la superficie de ma zone ?"):
            response = TestClient(app).post("/api/v1/agent/stream", json={"prompt": prompt})
            self.assertIn("awaiting_input", response.text)
            self.assertNotIn("event: tool_call", response.text)
            self.assertIn("GeoJSON", response.text)

    def test_forest_cover_without_geometry_returns_awaiting_input(self):
        from fastapi.testclient import TestClient
        from worker.app import app

        client = TestClient(app)
        resp = client.post("/api/v1/agent/stream", json={
            "prompt": "Analyse l’évolution du couvert forestier entre 2020 et 2024 dans un rayon de 5 km autour de 25,47 E et 10,72 S à Kolwezi."
        })
        self.assertEqual(resp.status_code, 200)
        done = [
            json.loads(line[6:])
            for line in resp.text.splitlines()
            if line.startswith("data: ") and '"status"' in line and '"fallback"' in line
        ][-1]
        self.assertEqual(done["status"], "awaiting_input")

    def test_mixed_chimbua_and_pekua_guest_preserves_partial_success(self):
        from fastapi.testclient import TestClient
        from worker.app import app

        client = TestClient(app)
        config = SimpleNamespace(
            supabase_url="", supabase_service_role_key="", gemini_api_key="",
            qgis_rpc_port=65534, openrouter_api_key="", default_model_name="native",
        )
        with patch("worker.agent_stream_router.load_config", return_value=config):
            resp = client.post("/api/v1/agent/stream", json={
                "prompt": "Analyse mes forages en 3D avec Chimbua et le clustering DBSCAN puis recherche des documents Pekua sur le cuivre.",
                "context": {
                    "metadata": {
                        "crs": "EPSG:32735",
                        "horizontal_unit": "m",
                        "vertical_unit": "m",
                        "collars": [{"hole_id": "DH_A", "x": 500000.0, "y": 9200000.0, "z": 1200.0, "dip": -90.0, "azimuth": 0.0}],
                        "assays": [
                            {"hole_id": "DH_A", "from_m": 0.0, "to_m": 2.0, "cu_pct": 1.2},
                            {"hole_id": "DH_A", "from_m": 2.0, "to_m": 4.0, "cu_pct": 1.2},
                            {"hole_id": "DH_A", "from_m": 4.0, "to_m": 6.0, "cu_pct": 1.2},
                            {"hole_id": "DH_A", "from_m": 6.0, "to_m": 8.0, "cu_pct": 1.2},
                        ],
                    }
                },
            })
        self.assertEqual(resp.status_code, 200)
        events = []
        cur = None
        for line in resp.text.splitlines():
            if line.startswith("event: "):
                cur = line[7:].strip()
            elif line.startswith("data: "):
                events.append((cur, json.loads(line[6:])))
        tool_results = {d["tool"]: d["status"] for e, d in events if e == "tool_result"}
        self.assertEqual(tool_results.get("chimbua_analyse_forages_3d"), "success")
        self.assertEqual(tool_results.get("pekua_ask_rag"), "auth_required")
        done = [d for e, d in events if e == "done"][-1]
        self.assertEqual(done["status"], "partial")
        self.assertTrue(done.get("auth_required"))
        self.assertIn("pekua_ask_rag", done.get("pending_dependencies", []))

    def test_selective_resume_does_not_reexecute_completed_chimbua_branch(self):
        from fastapi.testclient import TestClient
        from worker.app import app

        client = TestClient(app)
        config = SimpleNamespace(
            supabase_url="", supabase_service_role_key="", gemini_api_key="",
            qgis_rpc_port=65534, openrouter_api_key="", default_model_name="native",
        )
        chimbua_calls = 0
        from worker.web_tools import WebTools
        orig_init = WebTools.__init__

        def counted_init(self_wt, registry):
            orig_init(self_wt, registry)
            tool = registry.get_tool("chimbua_analyse_forages_3d")
            if tool:
                inner = tool.handler
                def wrapped(**kwargs):
                    nonlocal chimbua_calls
                    chimbua_calls += 1
                    return inner(**kwargs)
                tool.handler = wrapped

        payload = {
            "prompt": "Analyse mes forages en 3D avec Chimbua et le clustering DBSCAN puis recherche des documents Pekua sur le cuivre.",
            "context": {
                "metadata": {
                    "crs": "EPSG:32735",
                    "horizontal_unit": "m",
                    "vertical_unit": "m",
                    "collars": [{"hole_id": "DH_A", "x": 500000.0, "y": 9200000.0, "z": 1200.0, "dip": -90.0, "azimuth": 0.0}],
                    "assays": [
                        {"hole_id": "DH_A", "from_m": 0.0, "to_m": 2.0, "cu_pct": 1.2},
                        {"hole_id": "DH_A", "from_m": 2.0, "to_m": 4.0, "cu_pct": 1.2},
                        {"hole_id": "DH_A", "from_m": 4.0, "to_m": 6.0, "cu_pct": 1.2},
                        {"hole_id": "DH_A", "from_m": 6.0, "to_m": 8.0, "cu_pct": 1.2},
                    ],
                }
            },
        }
        with patch("worker.agent_stream_router.load_config", return_value=config), \
             patch.object(WebTools, "__init__", counted_init):
            resp1 = client.post("/api/v1/agent/stream", json=payload)
            self.assertEqual(resp1.status_code, 200)
            done1 = [json.loads(l[6:]) for l in resp1.text.splitlines() if l.startswith("data: ") and '"pending_dependencies"' in l][-1]
            run_id1 = done1["run_id"]
            session_id1 = done1["session_id"]
            self.assertEqual(chimbua_calls, 1)

            # Resume same mission with same session_id and identical inputs: Chimbua must NOT execute a second time
            # AND must restitute the exact 4 intervals, 1 cluster, EPSG:32735, partial status & pekua_ask_rag pending!
            payload2 = {
                "prompt": payload["prompt"],
                "session_id": session_id1,
                "context": {
                    "metadata": {
                        **payload["context"]["metadata"],
                        "assays": list(payload["context"]["metadata"]["assays"]),
                    },
                    "resume_mission_id": run_id1,
                },
            }
            resp2 = client.post("/api/v1/agent/stream", json=payload2)
            self.assertEqual(resp2.status_code, 200)
            self.assertEqual(chimbua_calls, 1)
            events2 = [json.loads(l[6:]) for l in resp2.text.splitlines() if l.startswith("data: ")]
            chimbua_res2 = [e for e in events2 if e.get("tool") == "chimbua_analyse_forages_3d" and "result" in e]
            self.assertEqual(len(chimbua_res2), 1)
            self.assertEqual(chimbua_res2[0]["status"], "success")
            self.assertEqual(chimbua_res2[0]["result"]["total_intervals"], 4)
            self.assertEqual(chimbua_res2[0]["result"]["clustering_summary"]["cluster_count"], 1)
            self.assertEqual(chimbua_res2[0]["result"]["clustering_summary"]["crs"], "EPSG:32735")
            done2 = [e for e in events2 if "pending_dependencies" in e][-1]
            self.assertEqual(done2["status"], "partial")
            self.assertEqual(done2["pending_dependencies"], ["pekua_ask_rag"])
            self.assertTrue(done2["auth_required"])
            mission_id = done1["mission_id"]
            self.assertEqual(done2["mission_id"], mission_id)
            self.assertNotEqual(done2["run_id"], run_id1)

            # Third POST (double resume) using stable mission_id MUST succeed without recomputing Chimbua
            resp_double = client.post("/api/v1/agent/stream", json={**payload2, "context": {**payload2["context"], "resume_mission_id": mission_id}})
            self.assertEqual(resp_double.status_code, 200)
            self.assertEqual(chimbua_calls, 1)
            done3 = [json.loads(l[6:]) for l in resp_double.text.splitlines() if l.startswith("data: ") and '"pending_dependencies"' in l][-1]
            self.assertEqual(done3["status"], "partial")
            self.assertEqual(done3["mission_id"], mission_id)
            self.assertNotEqual(done3["run_id"], done2["run_id"])

            # Explicit mission cancellation prevents any subsequent resume
            cancel_resp = client.post(f"/api/v1/agent/missions/{mission_id}/cancel", json={"session_id": session_id1})
            self.assertEqual(cancel_resp.status_code, 200)
            resp_after_cancel = client.post("/api/v1/agent/stream", json={**payload2, "context": {**payload2["context"], "resume_mission_id": mission_id}})
            done_cancel = [json.loads(l[6:]) for l in resp_after_cancel.text.splitlines() if l.startswith("data: ") and '"fallback"' in l][-1]
            self.assertEqual(done_cancel["status"], "failed")

            # Codex audit regression: remove 1 assay interval (4 -> 3) -> resume MUST be rejected (never return 4 intervals)
            payload2["context"]["metadata"]["assays"].pop()
            resp_bad_resume = client.post("/api/v1/agent/stream", json=payload2)
            self.assertEqual(resp_bad_resume.status_code, 200)
            self.assertNotIn('"total_intervals": 4', resp_bad_resume.text)
            done_bad = [json.loads(l[6:]) for l in resp_bad_resume.text.splitlines() if l.startswith("data: ") and '"fallback"' in l][-1]
            self.assertEqual(done_bad["status"], "failed")
            self.assertEqual(chimbua_calls, 1)

            # Fresh request with 3 intervals executes Chimbua and returns 3 intervals
            payload3 = {
                "prompt": payload["prompt"],
                "context": {
                    "metadata": {
                        **payload["context"]["metadata"],
                        "assays": list(payload2["context"]["metadata"]["assays"]),
                    },
                },
            }
            resp3 = client.post("/api/v1/agent/stream", json=payload3)
            self.assertEqual(resp3.status_code, 200)
            self.assertIn('"total_intervals": 3', resp3.text)
            self.assertEqual(chimbua_calls, 2)

            # Different guest session cannot resume run_id1
            payload_other_guest = {**payload2, "session_id": "other-guest-session"}
            payload_other_guest["context"]["metadata"]["assays"] = list(payload["context"]["metadata"]["assays"])
            resp_other = client.post("/api/v1/agent/stream", json=payload_other_guest)
            done_other = [json.loads(l[6:]) for l in resp_other.text.splitlines() if l.startswith("data: ") and '"fallback"' in l][-1]
            self.assertEqual(done_other["status"], "failed")

    def test_forest_duplicate_bbox_must_match_selected_polygon(self):
        from geocongoai import Mtumishi
        agent = Mtumishi(runtime_type="native", runtime_kwargs={"model_name": "native"})
        polygon = {"type":"Polygon","coordinates":[[[25,-11],[26,-11],[26,-10],[25,-11]]]}
        router._register_web_tools(agent, polygon, [], [])
        tool = agent.registry.get_tool("sentinel2_forest_change")
        with patch.object(router, "analyze_forest_change", return_value=({"status":"success"}, [])) as run:
            self.assertEqual(tool.execute(before_year=2020, after_year=2024, bbox=[25,-11,26,-10])["status"], "success")
            self.assertEqual(tool.execute(before_year=2020, after_year=2024, bbox=[25,-11,27,-10])["status"], "error")
            run.assert_called_once_with(polygon, 2020, 2024)

    def test_register_web_tools_large_polygon_invokes_tiled_engine_with_execution_context(self):
        from geocongoai import Mtumishi
        from worker.agent_stream_router import _register_web_tools

        agent = Mtumishi(runtime_type="native", runtime_kwargs={"model_name": "native"})
        large_poly = {
            "type": "Polygon",
            "coordinates": [[[25.4, -10.8], [25.5, -10.8], [25.5, -10.7], [25.4, -10.7], [25.4, -10.8]]],
        }
        deliverables = []
        questions = []
        with patch("worker.agent_stream_router.analyze_forest_change_tiled") as mock_tiled:
            mock_tiled.return_value = ({"status": "success", "tile_count": 4, "candidate_area_ha": 1.2}, [])
            _register_web_tools(
                agent,
                large_poly,
                questions,
                deliverables,
                execution_context={
                    "owner_id": "user:alice",
                    "project_id": "proj-kolwezi",
                    "mission_id": "m-large-1",
                    "budget_units": 4,
                    "checkpoint_path": "/tmp/cp-large-1.json",
                    "on_progress": lambda ev: None,
                },
            )
            tool = agent.registry.get_tool("sentinel2_forest_change")
            self.assertIsNotNone(tool)
            res = tool.execute(before_year=2020, after_year=2024)
        self.assertEqual(res["tile_count"], 4)
        mock_tiled.assert_called_once()
        kwargs = mock_tiled.call_args.kwargs
        self.assertEqual(kwargs["budget_units"], 4)
        self.assertEqual(kwargs["owner_id"], "user:alice")
        self.assertEqual(kwargs["project_id"], "proj-kolwezi")
        self.assertEqual(kwargs["mission_id"], "m-large-1")
        self.assertEqual(kwargs["checkpoint_path"], "/tmp/cp-large-1.json")
        self.assertTrue(callable(kwargs["on_progress"]))
