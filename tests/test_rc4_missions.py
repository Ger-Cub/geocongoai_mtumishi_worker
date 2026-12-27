import os
import tempfile
import unittest
from unittest.mock import patch
from concurrent.futures import ThreadPoolExecutor

from fastapi import HTTPException
from worker.scientific_missions import Plan, checkpoint
from worker.agent_stream_router import _get_or_create_session


class MissionTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.user = (tmp.name + "/db", "alice")
        self.op = dict(tool="scientific_temporal_coverage_check", arguments={
            "start_date": "2020-01-01", "end_date": "2020-12-31", "observation_dates": ["2020-04-15"]})

    def mission(self, action, **kwargs):
        return checkpoint(self.user, "a", action, **kwargs)

    def test_budget(self):
        self.mission("create", plan=Plan(budget=1, operations=[self.op]*2))
        result = self.mission("resume", expected=0)
        self.assertEqual(result["status"], "budget_exhausted", result)
        self.assertEqual(self.mission("resume", expected=1), result)
        with self.assertRaises(HTTPException):
            checkpoint((self.user[0], "bob"), "a", "read")

    def test_race(self):
        self.mission("create", plan=Plan(budget=2, operations=[self.op]*2))
        with ThreadPoolExecutor(2) as pool:
            jobs = [pool.submit(self.mission, "resume", expected=0) for _ in range(2)]
        self.assertEqual([j.exception().status_code for j in jobs if j.exception()], [409])
        self.assertEqual(self.mission("read")["checkpoint"], 1)
        self.assertEqual(self.mission("resume", expected=1)["status"], "completed")

    def test_cancel(self):
        self.mission("create", plan=Plan(budget=2, operations=[self.op]*2))
        self.mission("cancel")
        self.assertEqual(self.mission("resume", expected=0)["remaining"], 2)

    @patch.dict(os.environ, MTUMISHI_MULTI_AGENT="1", MTUMISHI_MULTI_AGENT_USERS="alice")
    def test_pilot(self):
        for owner, enabled in [(None, False), ("alice", True), ("bob", False)]:
            agent = _get_or_create_session("s", "antigravity", "gemini", "", 1, user_id=owner)
            self.assertEqual(agent.multi_agent_enabled, enabled)
            self.assertIsNone(agent.registry.get_tool("dev_write_file"))
            with self.assertRaises(ValueError):
                agent.registry.get_tool("chimbua_analyse_forages_3d").handler(output_html_path="/tmp/test")


class MissionHTTPTests(unittest.TestCase):
    def test_restart_and_ownership(self):
        from fastapi import FastAPI
        from fastapi.testclient import TestClient
        from worker import scientific_missions as api
        from types import SimpleNamespace
        from uuid import uuid4

        def server():
            app = FastAPI()
            app.include_router(api.router)
            return TestClient(app)

        url = f"/api/v1/scientific-missions/{uuid4()}"
        alice = {"Authorization": "Bearer alice"}
        bob = {"Authorization": "Bearer bob"}
        op = dict(tool="scientific_temporal_coverage_check", arguments={
            "start_date": "2020-01-01", "end_date": "2020-12-31", "observation_dates": ["2020-06-01"]})
        plan = dict(budget=2, operations=[op, op])
        cfg = SimpleNamespace(supabase_url="", supabase_service_role_key="")
        with tempfile.TemporaryDirectory() as d, patch.dict(os.environ, MTUMISHI_MISSION_DB=d+"/db",
                MTUMISHI_MISSION_LIMIT="2"), patch.object(api, "load_config", return_value=cfg), \
                patch.object(api, "_verify_supabase_jwt", side_effect=lambda header, *_:
                             {"Bearer alice": "alice", "Bearer bob": "bob"}.get(header)):
            with server() as client:
                self.assertEqual(client.get(url).status_code, 401)
                self.assertEqual(client.put(url, headers=alice, json={**plan, "budget": 3}).status_code, 422)
                self.assertEqual(client.put(url, headers=alice, json=plan).json()["remaining"], 2)
                first = client.post(url + "/resume?expected=0", headers=alice).json()
                self.assertEqual(first["remaining"], 1)
            with server() as client:
                self.assertEqual(client.get(url, headers=bob).status_code, 404)
                self.assertEqual(client.get(url, headers=alice).json(), first)
                self.assertEqual(client.put(url, headers=alice, json=plan).json(), first)
                self.assertEqual(client.post(url + "/resume?expected=0", headers=alice).status_code, 409)
                final = client.post(url + "/resume?expected=1", headers=alice).json()
                self.assertEqual(final["status"], "completed")
                self.assertEqual(final["remaining"], 0)
                self.assertEqual(client.post(url + "/cancel", headers=alice).json(), final)
