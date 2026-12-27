"""Tests for direct Gundua workflows: zero AI, idempotency, budget ledger, persistent cancellation, and resume."""
import os
import tempfile
import threading
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from fastapi import HTTPException
from fastapi.testclient import TestClient

from worker.app import app
from worker.config import load_config
from worker.workflows_store import (
    MissionCancelledError,
    finalize_mission,
    get_ledger_entries,
    get_user_budget_snapshot,
    set_user_budget,
)


class DirectWorkflowTests(TestCase):
    def setUp(self):
        self._tmpdir = tempfile.TemporaryDirectory()
        self._db_path = str(Path(self._tmpdir.name) / "wf_test.db")
        self._env_patch = patch.dict(os.environ, {"MTUMISHI_WORKFLOW_DB": self._db_path})
        self._env_patch.start()

    def tearDown(self):
        self._env_patch.stop()
        self._tmpdir.cleanup()

    def _valid_payload(self, study="deforestation", key="idem-direct-1234", after_year=2024):
        return {
            "workflow_id": study,
            "workflow_version": "1.0",
            "mode": "direct",
            "project_id": "proj-kolwezi",
            "geometry": {
                "type": "Polygon",
                "coordinates": [[[25.46, -10.73], [25.48, -10.73], [25.48, -10.71], [25.46, -10.71], [25.46, -10.73]]],
            },
            "crs": "EPSG:4326",
            "zone_origin": "polygon",
            "params": {"before_year": 2020, "after_year": after_year},
            "outputs": ["raster_image", "raster_geotiff", "vector_geojson", "stats"],
            "idempotency_key": key,
        }

    def test_load_config_and_execute_succeed_without_ai_keys(self):
        with patch.dict(
            os.environ,
            {
                "SUPABASE_URL": "http://127.0.0.1:54321",
                "SUPABASE_SERVICE_ROLE_KEY": "test-service-key",
            },
            clear=False,
        ):
            os.environ.pop("GEMINI_API_KEY", None)
            os.environ.pop("OPENROUTER_API_KEY", None)
            with patch("worker.config._load_dotenv", return_value=None):
                cfg = load_config()
                self.assertIsNone(cfg.gemini_api_key)
                self.assertIsNone(cfg.openrouter_api_key)

                client = TestClient(app)
                fake_stats = {"before_year": 2020, "after_year": 2024, "coverage_percent": 94.0, "candidate_count": 2, "candidate_ha": 0.16}
                with patch("worker.workflows_router._verify_supabase_jwt", return_value="alice"), \
                     patch("worker.workflows_router.analyze_forest_change", return_value=(fake_stats, [])):
                    resp = client.post(
                        "/api/v1/workflows/execute",
                        headers={"Authorization": "Bearer test-token"},
                        json=self._valid_payload(key="idem-no-ai-key-01"),
                    )
                self.assertEqual(resp.status_code, 200)
                self.assertFalse(resp.json()["ai_used"])

    def test_agentic_route_handles_missing_gemini_key_explicitly(self):
        client = TestClient(app)
        cfg = SimpleNamespace(
            supabase_url="http://127.0.0.1:54321",
            supabase_service_role_key="k",
            gemini_api_key=None,
            openrouter_api_key=None,
            qgis_rpc_port=65534,
            default_reserved_units=4,
            default_runtime="antigravity",
            default_model_name="gemini-2.5-flash",
        )
        with patch("worker.agent_stream_router.load_config", return_value=cfg), \
             patch("worker.agent_stream_router._verify_supabase_jwt", return_value="alice"):
            resp = client.post(
                "/api/v1/agent/stream",
                headers={"Authorization": "Bearer test-token"},
                json={"prompt": "Analyse Kolwezi", "runtime": "antigravity", "model_name": "gemini-2.5-flash"},
            )
        self.assertEqual(resp.status_code, 200)
        self.assertIn('"fallback": false', resp.text)
        self.assertIn('"reason": "provider_unconfigured"', resp.text)
        self.assertIn('"status": "awaiting_input"', resp.text)

    def test_requires_auth_and_rejects_unqualified_studies_and_invalid_params(self):
        client = TestClient(app)
        cfg = SimpleNamespace(supabase_url="http://127.0.0.1:54321", supabase_service_role_key="k", default_reserved_units=4)
        with patch("worker.workflows_router.load_config", return_value=cfg), \
             patch("worker.workflows_router._verify_supabase_jwt", return_value=None):
            r401 = client.post("/api/v1/workflows/execute", json=self._valid_payload())
        self.assertEqual(r401.status_code, 401)

        with patch("worker.workflows_router.load_config", return_value=cfg), \
             patch("worker.workflows_router._verify_supabase_jwt", return_value="alice"):
            r400 = client.post("/api/v1/workflows/execute", json=self._valid_payload("greenfield"))
            bad_years = self._valid_payload(key="idem-bad-years-01", after_year=2019)
            r422_years = client.post("/api/v1/workflows/execute", json=bad_years)
            bad_param = self._valid_payload(key="idem-bad-param-01")
            bad_param["params"]["unknown_option"] = True
            r422_param = client.post("/api/v1/workflows/execute", json=bad_param)
        self.assertEqual(r400.status_code, 400)
        self.assertEqual(r422_years.status_code, 422)
        self.assertEqual(r422_param.status_code, 422)
        self.assertEqual(get_ledger_entries(), [])

    def test_idempotency_sequential_and_simultaneous_single_reservation_and_finalization(self):
        client = TestClient(app)
        cfg = SimpleNamespace(supabase_url="http://127.0.0.1:54321", supabase_service_role_key="k", default_reserved_units=5)
        fake_stats = {"before_year": 2020, "after_year": 2024, "coverage_percent": 94.0, "candidate_count": 2, "candidate_ha": 0.16}
        barrier = threading.Barrier(2)
        call_counter = {"n": 0}
        counter_lock = threading.Lock()

        def slow_calc(*_args, **_kwargs):
            with counter_lock:
                call_counter["n"] += 1
            import time
            time.sleep(0.05)
            return fake_stats, []

        payload = self._valid_payload(key="idem-concurrent-01")
        results = []
        results_lock = threading.Lock()

        def post_once():
            local_client = TestClient(app)
            barrier.wait(timeout=5)
            resp = local_client.post("/api/v1/workflows/execute", headers={"Authorization": "Bearer t"}, json=payload)
            with results_lock:
                results.append((resp.status_code, resp.json()))

        with patch("worker.workflows_router.load_config", return_value=cfg), \
             patch("worker.workflows_router._verify_supabase_jwt", return_value="alice"), \
             patch("geocongoai.Mtumishi", side_effect=AssertionError("Mtumishi forbidden")), \
             patch("worker.workflows_router.analyze_forest_change", side_effect=slow_calc):
            t1 = threading.Thread(target=post_once)
            t2 = threading.Thread(target=post_once)
            t1.start()
            t2.start()
            t1.join(timeout=10)
            t2.join(timeout=10)
            seq_resp = client.post("/api/v1/workflows/execute", headers={"Authorization": "Bearer t"}, json=payload)

        self.assertEqual([r[0] for r in results], [200, 200])
        self.assertEqual(seq_resp.status_code, 200)
        mission_ids = {r[1]["mission_id"] for r in results} | {seq_resp.json()["mission_id"]}
        self.assertEqual(len(mission_ids), 1)
        self.assertEqual(call_counter["n"], 1)

        mission_id = next(iter(mission_ids))
        ledger = get_ledger_entries(mission_id)
        self.assertEqual([e["action"] for e in ledger], ["reserve", "finalize"])

    def test_idempotency_conflict_on_modified_inputs_returns_409(self):
        client = TestClient(app)
        cfg = SimpleNamespace(supabase_url="http://127.0.0.1:54321", supabase_service_role_key="k", default_reserved_units=5)
        fake_stats = {"before_year": 2020, "after_year": 2024, "coverage_percent": 94.0, "candidate_count": 1, "candidate_ha": 0.04}
        with patch("worker.workflows_router.load_config", return_value=cfg), \
             patch("worker.workflows_router._verify_supabase_jwt", return_value="alice"), \
             patch("worker.workflows_router.analyze_forest_change", return_value=(fake_stats, [])):
            r1 = client.post("/api/v1/workflows/execute", json=self._valid_payload(key="idem-conflict-01", after_year=2024))
            r2 = client.post("/api/v1/workflows/execute", json=self._valid_payload(key="idem-conflict-01", after_year=2023))
        self.assertEqual(r1.status_code, 200)
        self.assertEqual(r2.status_code, 409)

    def test_budget_accounting_and_insufficient_budget(self):
        set_user_budget("alice", 1, db_path=self._db_path)
        client = TestClient(app)
        cfg = SimpleNamespace(supabase_url="http://127.0.0.1:54321", supabase_service_role_key="k", default_reserved_units=1)
        fake_stats = {"before_year": 2020, "after_year": 2024, "coverage_percent": 90.0, "candidate_count": 1, "candidate_ha": 0.04}
        with patch("worker.workflows_router.load_config", return_value=cfg), \
             patch("worker.workflows_router._verify_supabase_jwt", return_value="alice"), \
             patch("worker.workflows_router.analyze_forest_change", return_value=(fake_stats, [])):
            r1 = client.post("/api/v1/workflows/execute", json=self._valid_payload(key="idem-budget-01"))
            r2 = client.post("/api/v1/workflows/execute", json=self._valid_payload(key="idem-budget-02"))
        self.assertEqual(r1.status_code, 200)
        self.assertEqual(r1.json()["budget"]["consumed_units"], 1)
        self.assertEqual(r1.json()["budget"]["remaining_units"], 0)
        self.assertEqual(r2.status_code, 422)
        snap = get_user_budget_snapshot("alice", db_path=self._db_path)
        self.assertEqual(snap["consumed_units"], 1)

    def test_audit_s0_budget_reproduction_fixed(self):
        """Permanent regression for audit_s0_budget.py: P0.5 double release & P0.6 double resume."""
        from worker.workflows_store import (
            cancel_workflow_mission,
            fail_mission,
            prepare_mission_resume,
            reserve_or_get_mission,
        )
        def _reserve(key):
            return reserve_or_get_mission(
                user_id="u", project_id="p", idempotency_key=key, input_fingerprint=key,
                workflow_id="deforestation", estimated_units=4, default_budget=100, db_path=self._db_path,
            )[1]["mission_id"]

        a, b = _reserve("a"), _reserve("b")
        fail_mission(a, "test", db_path=self._db_path)
        self.assertEqual(get_user_budget_snapshot("u", db_path=self._db_path)["reserved_units"], 4)
        cancel_workflow_mission("u", a, db_path=self._db_path)
        self.assertEqual(get_user_budget_snapshot("u", db_path=self._db_path)["reserved_units"], 4)

        c = _reserve("c")
        fail_mission(c, "test", db_path=self._db_path)
        act1, _ = prepare_mission_resume("u", c, 100, db_path=self._db_path)
        self.assertEqual(act1, "execute")
        self.assertEqual(get_user_budget_snapshot("u", db_path=self._db_path)["reserved_units"], 8)
        act2, _ = prepare_mission_resume("u", c, 100, db_path=self._db_path)
        self.assertEqual(act2, "in_flight")
        self.assertEqual(get_user_budget_snapshot("u", db_path=self._db_path)["reserved_units"], 8)

    def test_repeated_cancellations_and_ledger_reconciliation(self):
        """Repeated cancellations are idempotent and ledger totals reconcile with user budget."""
        from worker.workflows_store import cancel_workflow_mission, fail_mission, reserve_or_get_mission
        _, m1 = reserve_or_get_mission(
            user_id="alice", project_id="p1", idempotency_key="k1", input_fingerprint="fp1",
            workflow_id="deforestation", estimated_units=3, default_budget=20, db_path=self._db_path,
        )
        _, m2 = reserve_or_get_mission(
            user_id="alice", project_id="p1", idempotency_key="k2", input_fingerprint="fp2",
            workflow_id="deforestation", estimated_units=5, default_budget=20, db_path=self._db_path,
        )
        fail_mission(m1["mission_id"], "err", db_path=self._db_path)
        c1 = cancel_workflow_mission("alice", m1["mission_id"], db_path=self._db_path)
        c2 = cancel_workflow_mission("alice", m1["mission_id"], db_path=self._db_path)
        self.assertEqual(c1["status"], "cancelled")
        self.assertEqual(c2["status"], "cancelled")
        self.assertEqual(get_user_budget_snapshot("alice", db_path=self._db_path)["reserved_units"], 5)

        cancel_workflow_mission("alice", m2["mission_id"], db_path=self._db_path)
        self.assertEqual(get_user_budget_snapshot("alice", db_path=self._db_path)["reserved_units"], 0)
        ledger = get_ledger_entries(db_path=self._db_path)
        reserved = sum(e["units"] for e in ledger if e["action"] == "reserve")
        settled = sum(e["units"] for e in ledger if e["action"] in ("finalize", "refund", "cancel_refund"))
        self.assertEqual(reserved, 8)
        self.assertEqual(settled, 8)

    def test_concurrent_resumes_and_stale_run_id_fencing(self):
        """Concurrent /resume allows only one active resume; old run_id cannot finalize."""
        from worker.workflows_store import StaleRunError, canonical_workflow_fingerprint, fail_mission, prepare_mission_resume, reserve_or_get_mission
        req = self._valid_payload(key="k-stale-01")
        _, m = reserve_or_get_mission(
            user_id="alice", project_id="proj-kolwezi", idempotency_key="k-stale-01",
            input_fingerprint=canonical_workflow_fingerprint(req),
            workflow_id="deforestation", estimated_units=2, default_budget=10, db_path=self._db_path,
        )
        old_run_id = m["run_id"]
        fail_mission(m["mission_id"], "err", run_id=old_run_id, db_path=self._db_path)

        client = TestClient(app)
        cfg = SimpleNamespace(supabase_url="http://127.0.0.1:54321", supabase_service_role_key="k", default_reserved_units=10)
        barrier = threading.Barrier(2)
        statuses = []
        lock = threading.Lock()

        def slow_resume(*_args, **_kwargs):
            import time
            time.sleep(0.1)
            return {"coverage_percent": 90, "candidate_count": 1, "candidate_ha": 0.04}, []

        def call_resume():
            local_client = TestClient(app)
            barrier.wait(timeout=5)
            r = local_client.post(f"/api/v1/workflows/missions/{m['mission_id']}/resume", json=req)
            with lock:
                statuses.append(r.status_code)

        with patch("worker.workflows_router.load_config", return_value=cfg), \
             patch("worker.workflows_router._verify_supabase_jwt", return_value="alice"), \
             patch("worker.workflows_router.analyze_forest_change", side_effect=slow_resume):
            t1 = threading.Thread(target=call_resume)
            t2 = threading.Thread(target=call_resume)
            t1.start()
            t2.start()
            t1.join(timeout=10)
            t2.join(timeout=10)

        self.assertEqual(sorted(statuses), [200, 409])
        with self.assertRaises(StaleRunError):
            finalize_mission(
                mission_id=m["mission_id"],
                consumed_units=1,
                result_payload={"status": "completed"},
                run_id=old_run_id,
                db_path=self._db_path,
            )

    def test_interrupted_process_recovery_without_double_reservation(self):
        """Recovering an interrupted running mission releases its stale reservation before reserving again."""
        from worker.workflows_store import mark_mission_running, prepare_mission_resume, reserve_or_get_mission
        _, m = reserve_or_get_mission(
            user_id="alice", project_id="p1", idempotency_key="k-crash", input_fingerprint="fp",
            workflow_id="deforestation", estimated_units=3, default_budget=10, db_path=self._db_path,
        )
        self.assertTrue(mark_mission_running(m["mission_id"], run_id=m["run_id"], db_path=self._db_path))
        self.assertEqual(get_user_budget_snapshot("alice", db_path=self._db_path)["reserved_units"], 3)

        # Simulate lease expiration after process crash before recovering interrupted mission
        from worker.workflows_store import _connect
        with _connect(self._db_path) as conn, conn:
            conn.execute("UPDATE workflow_attempts SET lease_expires_at = '2000-01-01T00:00:00+00:00' WHERE run_id = ?", (m["run_id"],))
        action, resumed = prepare_mission_resume("alice", m["mission_id"], 10, db_path=self._db_path)
        self.assertEqual(action, "execute")
        self.assertNotEqual(resumed["run_id"], m["run_id"])
        self.assertEqual(get_user_budget_snapshot("alice", db_path=self._db_path)["reserved_units"], 3)

        finalize_mission(
            mission_id=m["mission_id"],
            consumed_units=2,
            result_payload={"status": "completed"},
            run_id=resumed["run_id"],
            db_path=self._db_path,
        )
        snap = get_user_budget_snapshot("alice", db_path=self._db_path)
        self.assertEqual(snap["reserved_units"], 0)
        self.assertEqual(snap["consumed_units"], 2)
        self.assertEqual(snap["remaining_units"], 8)

    def test_resume_rejects_incompatible_inputs_with_409_without_charging(self):
        """P0.8: /resume rejects any modified project, workflow, geometry, years, params, or checkpoint with 409."""
        from worker.workflows_store import _connect
        client = TestClient(app)
        cfg = SimpleNamespace(supabase_url="http://127.0.0.1:54321", supabase_service_role_key="k", default_reserved_units=10)
        orig = self._valid_payload(key="idem-p08-01")

        with patch("worker.workflows_router.load_config", return_value=cfg), \
             patch("worker.workflows_router._verify_supabase_jwt", return_value="alice"), \
             patch("worker.workflows_router.analyze_forest_change", side_effect=RuntimeError("transient")):
            r_fail = client.post("/api/v1/workflows/execute", json=orig)
        self.assertEqual(r_fail.status_code, 500)

        with _connect(self._db_path) as conn:
            row = conn.execute("SELECT mission_id FROM workflow_missions WHERE idempotency_key='idem-p08-01'").fetchone()
            mission_id = row["mission_id"]

        snap_before = get_user_budget_snapshot("alice", db_path=self._db_path)
        ledger_before = len(get_ledger_entries(mission_id, db_path=self._db_path))

        variants = []
        # 1. Modified project
        v_proj = self._valid_payload(key="idem-p08-01")
        v_proj["project_id"] = "other-project"
        variants.append(v_proj)
        # 2. Modified workflow_id
        v_wf = self._valid_payload(study="greenfield", key="idem-p08-01")
        variants.append(v_wf)
        # 3. Modified geometry
        v_geom = self._valid_payload(key="idem-p08-01")
        v_geom["geometry"]["coordinates"] = [[[25.47, -10.73], [25.49, -10.73], [25.49, -10.71], [25.47, -10.71], [25.47, -10.73]]]
        variants.append(v_geom)
        # 4. Modified years
        v_yr = self._valid_payload(key="idem-p08-01", after_year=2023)
        variants.append(v_yr)
        # 5. Modified params
        v_par = self._valid_payload(key="idem-p08-01")
        v_par["params"]["sensor"] = "sentinel-2-l2a"
        variants.append(v_par)

        with patch("worker.workflows_router.load_config", return_value=cfg), \
             patch("worker.workflows_router._verify_supabase_jwt", return_value="alice"), \
             patch("worker.workflows_router.analyze_forest_change", side_effect=AssertionError("Must not run on 409")):
            for variant in variants:
                resp = client.post(f"/api/v1/workflows/missions/{mission_id}/resume", json=variant)
                self.assertEqual(resp.status_code, 409, f"Expected 409 for {variant}")

        # 6. Incompatible checkpoint on disk
        import hashlib, json as _json
        cp_dir = Path(tempfile.gettempdir()) / "mtumishi_workflow_checkpoints"
        cp_dir.mkdir(parents=True, exist_ok=True)
        cp_digest = hashlib.sha256(f"user:alice:{orig['project_id']}:{mission_id}".encode("utf-8")).hexdigest()[:24]
        cp_file = cp_dir / f"{cp_digest}.json"
        cp_file.write_text(_json.dumps({"mission_id": "different-mission-id"}), encoding="utf-8")
        try:
            with patch("worker.workflows_router.load_config", return_value=cfg), \
                 patch("worker.workflows_router._verify_supabase_jwt", return_value="alice"):
                r_cp = client.post(f"/api/v1/workflows/missions/{mission_id}/resume", json=orig)
            self.assertEqual(r_cp.status_code, 409)
        finally:
            cp_file.unlink(missing_ok=True)

        self.assertEqual(get_user_budget_snapshot("alice", db_path=self._db_path), snap_before)
        self.assertEqual(len(get_ledger_entries(mission_id, db_path=self._db_path)), ledger_before)

    def test_two_process_crash_and_lease_recovery(self):
        """P0.9: Active lease blocks takeover (409); expired lease from crashed worker 1 recovers in worker 2."""
        import subprocess, sys, time
        from worker.workflows_store import _connect, renew_attempt_lease

        req = self._valid_payload(key="idem-2proc-01")
        # Worker 1 (subprocess) reserves & marks running with a short 1s lease, then exits (crash) without finalizing
        worker1_code = (
            "import os; "
            "from worker.workflows_store import canonical_workflow_fingerprint, reserve_or_get_mission, mark_mission_running; "
            f"req = {repr(req)}; "
            "_, m = reserve_or_get_mission(user_id='alice', project_id=req['project_id'], idempotency_key=req['idempotency_key'], "
            "input_fingerprint=canonical_workflow_fingerprint(req), workflow_id='deforestation', estimated_units=3, default_budget=10, lease_seconds=1); "
            "mark_mission_running(m['mission_id'], run_id=m['run_id'], lease_seconds=1); "
            "print(m['mission_id'], m['run_id'])"
        )
        env = dict(os.environ, MTUMISHI_WORKFLOW_DB=self._db_path, MTUMISHI_TILED_MAX_WORKERS="1")
        proc = subprocess.run([sys.executable, "-c", worker1_code], capture_output=True, text=True, env=env, check=True)
        mission_id, crashed_run_id = proc.stdout.strip().split()

        # Renew lease while active: takeover must be refused with 409
        self.assertTrue(renew_attempt_lease(mission_id, crashed_run_id, lease_seconds=10, db_path=self._db_path))
        client = TestClient(app)
        cfg = SimpleNamespace(supabase_url="http://127.0.0.1:54321", supabase_service_role_key="k", default_reserved_units=10)
        with patch("worker.workflows_router.load_config", return_value=cfg), \
             patch("worker.workflows_router._verify_supabase_jwt", return_value="alice"):
            r_active = client.post(f"/api/v1/workflows/missions/{mission_id}/resume", json=req)
        self.assertEqual(r_active.status_code, 409)

        # Force lease expiration to simulate abandoned worker 1, then Worker 2 resumes via HTTP without any client override
        with _connect(self._db_path) as conn, conn:
            conn.execute("UPDATE workflow_attempts SET lease_expires_at = '2000-01-01T00:00:00+00:00' WHERE run_id = ?", (crashed_run_id,))

        fake_stats = {"before_year": 2020, "after_year": 2024, "coverage_percent": 95.0, "candidate_count": 1, "candidate_ha": 0.04}
        with patch("worker.workflows_router.load_config", return_value=cfg), \
             patch("worker.workflows_router._verify_supabase_jwt", return_value="alice"), \
             patch("worker.workflows_router.analyze_forest_change", return_value=(fake_stats, [])):
            r_recovered = client.post(f"/api/v1/workflows/missions/{mission_id}/resume", json=req)
        self.assertEqual(r_recovered.status_code, 200)
        body = r_recovered.json()
        self.assertEqual(body["mission_id"], mission_id)
        self.assertNotEqual(body["run_id"], crashed_run_id)
        snap = get_user_budget_snapshot("alice", db_path=self._db_path)
        self.assertEqual(snap["reserved_units"], 0)
        self.assertEqual(snap["consumed_units"], 1)
        self.assertEqual(snap["remaining_units"], 9)

    def test_no_duplicate_test_methods_in_workflow_suite(self):
        """P0.10: Ensure no test class in tests/ declares duplicate method names."""
        import ast
        for py_file in Path(__file__).parent.glob("test_*.py"):
            tree = ast.parse(py_file.read_text(encoding="utf-8"))
            for node in tree.body:
                if isinstance(node, ast.ClassDef):
                    names = [n.name for n in node.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
                    dups = sorted({name for name in names if names.count(name) > 1})
                    self.assertEqual(dups, [], f"Duplicate test methods in {py_file.name}:{node.name}: {dups}")

    def test_sqlite_concurrency_30x_fresh_and_existing_and_multiprocess(self):
        """P0.11: 30 concurrent threads on fresh DB, 30 on existing DB, plus multi-process, surfacing all thread errors."""
        import subprocess, sys
        from worker.workflows_store import canonical_workflow_fingerprint, reserve_or_get_mission

        def run_30_threads(db_file: str, key: str):
            barrier = threading.Barrier(30)
            errors = []
            actions = []
            lock = threading.Lock()
            fp = canonical_workflow_fingerprint(self._valid_payload(key=key))

            def worker():
                try:
                    barrier.wait(timeout=10)
                    act, row = reserve_or_get_mission(
                        user_id="alice",
                        project_id="proj-kolwezi",
                        idempotency_key=key,
                        input_fingerprint=fp,
                        workflow_id="deforestation",
                        estimated_units=1,
                        default_budget=50,
                        db_path=db_file,
                    )
                    with lock:
                        actions.append((act, row["mission_id"]))
                except BaseException as exc:
                    with lock:
                        errors.append(exc)

            threads = [threading.Thread(target=worker) for _ in range(30)]
            for t in threads:
                t.start()
            for t in threads:
                t.join(timeout=20)
            if errors:
                raise errors[0]
            self.assertEqual(len(actions), 30)
            self.assertEqual(sum(1 for a, _ in actions if a == "execute"), 1)
            self.assertEqual(len({mid for _, mid in actions}), 1)

        fresh_db = str(Path(self._tmpdir.name) / "fresh_30x.db")
        # 1) 30 threads on a brand new DB
        run_30_threads(fresh_db, "idem-30x-fresh-01")
        # 2) 30 threads on an already-initialized DB
        run_30_threads(fresh_db, "idem-30x-exist-01")

        # 3) Multi-process concurrent reservations on the same DB
        mp_code = (
            "from worker.workflows_store import reserve_or_get_mission; "
            f"act, row = reserve_or_get_mission(user_id='alice', project_id='proj-kolwezi', "
            f"idempotency_key='idem-mp-01', input_fingerprint='fp-mp', workflow_id='deforestation', "
            f"estimated_units=1, default_budget=50, db_path={repr(fresh_db)}); "
            "print(act, row['mission_id'])"
        )
        procs = [subprocess.Popen([sys.executable, "-c", mp_code], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) for _ in range(6)]
        outs = []
        for p in procs:
            out, err = p.communicate(timeout=15)
            self.assertEqual(p.returncode, 0, f"Subprocess failed: {err}")
            outs.append(out.strip().split())
        self.assertEqual(sum(1 for a, _ in outs if a == "execute"), 1)
        self.assertEqual(len({mid for _, mid in outs}), 1)

    def test_heartbeat_keeps_lease_alive_over_three_periods_and_protects_from_takeover(self):
        """P0.12: Periodic lease heartbeat keeps active run alive > 3x lease periods without progress events."""
        import time
        from worker.workflows_store import _connect, set_user_budget

        set_user_budget("alice", 10, db_path=self._db_path)
        cfg = SimpleNamespace(supabase_url="http://127.0.0.1:54321", supabase_service_role_key="k", default_reserved_units=10)
        req = self._valid_payload(key="idem-hb-3x-01")
        fake_stats = {"before_year": 2020, "after_year": 2024, "coverage_percent": 94.0, "candidate_count": 1, "candidate_ha": 0.04}

        takeover_status = {"code": None}
        exec_started = threading.Event()

        def long_calc(*_args, **_kwargs):
            exec_started.set()
            time.sleep(1.0)  # > 3x lease period (0.3s) with zero progress events
            return fake_stats, []

        def run_worker1():
            local_client = TestClient(app)
            return local_client.post("/api/v1/workflows/execute", headers={"Authorization": "Bearer t"}, json=req)

        with patch.dict(os.environ, {"MTUMISHI_WORKFLOW_LEASE_SECONDS": "0.3"}), \
             patch("worker.workflows_router.load_config", return_value=cfg), \
             patch("worker.workflows_router._verify_supabase_jwt", return_value="alice"), \
             patch("worker.workflows_router.analyze_forest_change", side_effect=long_calc):
            res_holder = {}
            t1 = threading.Thread(target=lambda: res_holder.update({"resp": run_worker1()}))
            t1.start()
            self.assertTrue(exec_started.wait(timeout=5))
            # Wait > 1.5x initial lease (0.5s): without heartbeat, lease would already be expired!
            time.sleep(0.5)
            with _connect(self._db_path) as conn:
                mid = conn.execute("SELECT mission_id FROM workflow_missions WHERE idempotency_key='idem-hb-3x-01'").fetchone()["mission_id"]
            r_takeover = TestClient(app).post(f"/api/v1/workflows/missions/{mid}/resume", json=req)
            takeover_status["code"] = r_takeover.status_code
            t1.join(timeout=10)

        self.assertEqual(takeover_status["code"], 409)
        self.assertEqual(res_holder["resp"].status_code, 200)
        snap = get_user_budget_snapshot("alice", db_path=self._db_path)
        self.assertEqual(snap["consumed_units"], 1)
        self.assertEqual(snap["remaining_units"], 9)

    def test_checkpoint_integrity_rejects_corrupted_and_incompatible_without_charging(self):
        """P0.13: Corrupted or incompatible checkpoint files are rejected with 409 without any reservation or debit."""
        import hashlib, json as _json
        from worker.workflows_store import _connect

        client = TestClient(app)
        cfg = SimpleNamespace(supabase_url="http://127.0.0.1:54321", supabase_service_role_key="k", default_reserved_units=10)
        req = self._valid_payload(key="idem-cp-p013-01")

        with patch("worker.workflows_router.load_config", return_value=cfg), \
             patch("worker.workflows_router._verify_supabase_jwt", return_value="alice"), \
             patch("worker.workflows_router.analyze_forest_change", side_effect=RuntimeError("transient")):
            r_fail = client.post("/api/v1/workflows/execute", json=req)
        self.assertEqual(r_fail.status_code, 500)

        with _connect(self._db_path) as conn:
            mid = conn.execute("SELECT mission_id FROM workflow_missions WHERE idempotency_key='idem-cp-p013-01'").fetchone()["mission_id"]

        snap_before = get_user_budget_snapshot("alice", db_path=self._db_path)
        ledger_before = len(get_ledger_entries(mid, db_path=self._db_path))

        cp_dir = Path(tempfile.gettempdir()) / "mtumishi_workflow_checkpoints"
        cp_dir.mkdir(parents=True, exist_ok=True)
        cp_digest = hashlib.sha256(f"user:alice:{req['project_id']}:{mid}".encode("utf-8")).hexdigest()[:24]
        cp_file = cp_dir / f"{cp_digest}.json"

        bad_payloads = [
            "{corrupted-json",
            _json.dumps(["not-a-dict"]),
            _json.dumps({"owner_id": "user:bob", "mission_id": mid}),
            _json.dumps({"project_id": "other-proj", "mission_id": mid}),
            _json.dumps({"input_fingerprint": "wrong-fp", "mission_id": mid}),
            _json.dumps({"mission_id": mid, "tiles": "bad-type"}),
            _json.dumps({"mission_id": mid, "artifact_refs": ["../secret.tif"]}),
        ]

        try:
            with patch("worker.workflows_router.load_config", return_value=cfg), \
                 patch("worker.workflows_router._verify_supabase_jwt", return_value="alice"), \
                 patch("worker.workflows_router.analyze_forest_change", side_effect=AssertionError("Must not execute")):
                for content in bad_payloads:
                    cp_file.write_text(content, encoding="utf-8")
                    r = client.post(f"/api/v1/workflows/missions/{mid}/resume", json=req)
                    self.assertEqual(r.status_code, 409)
        finally:
            cp_file.unlink(missing_ok=True)

        self.assertEqual(get_user_budget_snapshot("alice", db_path=self._db_path), snap_before)
        self.assertEqual(len(get_ledger_entries(mid, db_path=self._db_path)), ledger_before)

    def test_vertical_tiled_4_tile_interrupt_resume_and_negative_variants(self):
        """P0.14-P0.16: Real 4-tile engine with local GeoTIFFs, crash after 2 tiles, HTTP /resume, budget & negative checks."""
        import hashlib, json as _json, subprocess, sys
        from datetime import datetime, timezone
        import numpy as np
        import rasterio as rio
        from rasterio.transform import from_origin
        from worker.gundua_tiled import plan_tiled_grid
        from worker.workflows_store import _connect, set_user_budget

        geom = {
            "type": "Polygon",
            "coordinates": [[[25.44, -10.75], [25.50, -10.75], [25.50, -10.70], [25.44, -10.70], [25.44, -10.75]]],
        }
        plan = plan_tiled_grid(geom)
        self.assertEqual(len(plan["tiles"]), 4)
        w, h, crs, grid = plan["width"], plan["height"], plan["crs"], plan["grid"]
        t_dir = Path(self._tmpdir.name) / "stac_tifs"
        t_dir.mkdir(parents=True, exist_ok=True)

        def write_tif(name: str, arr: np.ndarray) -> str:
            p = t_dir / name
            with rio.open(
                p, "w", driver="GTiff", height=h, width=w, count=1,
                dtype=arr.dtype, crs=crs, transform=grid,
            ) as dst:
                dst.write(arr, 1)
            return str(p)

        scl = np.full((h, w), 4, dtype="uint16")
        red_2020 = np.full((h, w), 500, dtype="uint16")
        nir_2020 = np.full((h, w), 4500, dtype="uint16")   # NDVI = 0.80 (>= 0.65)
        swir_2020 = np.full((h, w), 1000, dtype="uint16")  # NBR = 0.636

        red_2024 = np.full((h, w), 500, dtype="uint16")
        nir_2024 = np.full((h, w), 4500, dtype="uint16")
        swir_2024 = np.full((h, w), 1000, dtype="uint16")
        # Inject deterministic forest loss across all 4 tiles (around center)
        red_2024[120:160, 140:190] = 2500
        nir_2024[120:160, 140:190] = 3000   # NDVI drops to 0.09 (loss 0.71 >= 0.20)
        swir_2024[120:160, 140:190] = 2800  # NBR drops to 0.03 (loss 0.60 >= 0.20)

        assets_2020 = {
            "scl": write_tif("2020_scl.tif", scl),
            "red": write_tif("2020_red.tif", red_2020),
            "nir": write_tif("2020_nir.tif", nir_2020),
            "swir22": write_tif("2020_swir.tif", swir_2020),
        }
        assets_2024 = {
            "scl": write_tif("2024_scl.tif", scl),
            "red": write_tif("2024_red.tif", red_2024),
            "nir": write_tif("2024_nir.tif", nir_2024),
            "swir22": write_tif("2024_swir.tif", swir_2024),
        }
        stac_cfg_path = t_dir / "stac_assets.json"
        stac_cfg_path.write_text(_json.dumps({"2020": assets_2020, "2024": assets_2024}), encoding="utf-8")

        def make_fake_client(*_a, **_k):
            class _Asset:
                def __init__(self, href):
                    self.href = href
                    self.extra_fields = {"raster:bands": [{"scale": 0.0001, "offset": 0}]}
            class _Item:
                def __init__(self, item_id, dt, amap):
                    self.id = item_id
                    self.datetime = dt
                    self.bbox = [-180, -80, 180, 84]
                    self.properties = {"eo:cloud_cover": 5, "earthsearch:boa_offset_applied": True}
                    self.assets = {k: _Asset(v) for k, v in amap.items()}
            class _Search:
                def __init__(self, items_list):
                    self._items = items_list
                def items(self):
                    return iter(self._items)
            class _Client:
                def search(self, *, datetime: str, **_kw):
                    year = datetime[:4]
                    amap = assets_2020 if year == "2020" else assets_2024
                    return _Search([
                        _Item(f"S2_{year}_01", globals()["datetime"](int(year), 8, 10, tzinfo=timezone.utc) if "datetime" in globals() else __import__("datetime").datetime(int(year), 8, 10, tzinfo=timezone.utc), amap),
                        _Item(f"S2_{year}_02", __import__("datetime").datetime(int(year), 8, 20, tzinfo=timezone.utc), amap),
                    ])
            return _Client()

        set_user_budget("alice", 20, db_path=self._db_path)
        cfg = SimpleNamespace(supabase_url="http://127.0.0.1:54321", supabase_service_role_key="k", default_reserved_units=20)
        ref_payload = self._valid_payload(key="idem-vert-ref-01")
        ref_payload["geometry"] = geom

        # 1. Uninterrupted 4-tile reference run (real tiled engine)
        with patch("worker.workflows_router.load_config", return_value=cfg), \
             patch("worker.workflows_router._verify_supabase_jwt", return_value="alice"), \
             patch("pystac_client.Client.open", side_effect=make_fake_client):
            r_ref = TestClient(app).post("/api/v1/workflows/execute", json=ref_payload)
        self.assertEqual(r_ref.status_code, 200)
        ref_stats = r_ref.json()["stats"]
        self.assertTrue(ref_stats["tiled"])
        self.assertEqual(ref_stats["tile_count"], 4)
        self.assertEqual(ref_stats["tiles_computed_now"], 4)
        self.assertGreater(ref_stats["candidate_count"], 0)

        # 2. Worker 1 subprocess: real HTTP /execute interrupted after 2 tiles
        resume_payload = self._valid_payload(key="idem-vert-res-01")
        resume_payload["geometry"] = geom
        worker1_script = f"""
import json, os
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import patch
from fastapi.testclient import TestClient
from worker.app import app
import worker.workflows_store as ws

assets = json.loads(open({repr(str(stac_cfg_path))}).read())
def make_client(*_a, **_k):
    class _Asset:
        def __init__(self, href):
            self.href = href
            self.extra_fields = {{"raster:bands": [{{"scale": 0.0001, "offset": 0}}]}}
    class _Item:
        def __init__(self, iid, dt, amap):
            self.id, self.datetime, self.bbox = iid, dt, [-180, -80, 180, 84]
            self.properties = {{"eo:cloud_cover": 5, "earthsearch:boa_offset_applied": True}}
            self.assets = {{k: _Asset(v) for k, v in amap.items()}}
    class _Search:
        def __init__(self, it): self._it = it
        def items(self): return iter(self._it)
    class _Client:
        def search(self, *, datetime, **_kw):
            y = datetime[:4]
            amap = assets[y]
            return _Search([
                _Item(f"S2_{{y}}_01", datetime_cls(int(y), 8, 10, tzinfo=timezone.utc), amap),
                _Item(f"S2_{{y}}_02", datetime_cls(int(y), 8, 20, tzinfo=timezone.utc), amap),
            ])
    datetime_cls = datetime
    return _Client()

orig_rec = ws.record_mission_progress
def crash_after_2(mission_id, **kwargs):
    res = orig_rec(mission_id, **kwargs)
    if kwargs.get("checkpoints_completed") == 2:
        os._exit(42)
    return res

cfg = SimpleNamespace(supabase_url="http://127.0.0.1:54321", supabase_service_role_key="k", default_reserved_units=20)
with patch("worker.workflows_router.load_config", return_value=cfg), \\
     patch("worker.workflows_router._verify_supabase_jwt", return_value="alice"), \\
     patch("worker.workflows_router.record_mission_progress", side_effect=crash_after_2), \\
     patch("pystac_client.Client.open", side_effect=make_client):
    TestClient(app).post("/api/v1/workflows/execute", json={repr(resume_payload)})
"""
        env = dict(os.environ, MTUMISHI_WORKFLOW_DB=self._db_path, MTUMISHI_TILED_MAX_WORKERS="1")
        proc = subprocess.run([sys.executable, "-c", worker1_script], env=env, capture_output=True, text=True)
        self.assertEqual(proc.returncode, 42, f"Worker 1 did not interrupt cleanly at 2 tiles: {proc.stderr}")

        with _connect(self._db_path) as conn:
            row = conn.execute("SELECT mission_id, run_id, checkpoints_completed FROM workflow_missions WHERE idempotency_key='idem-vert-res-01'").fetchone()
            mission_id, crashed_run_id = row["mission_id"], row["run_id"]
            self.assertEqual(row["checkpoints_completed"], 2)

        cp_dir = Path(tempfile.gettempdir()) / "mtumishi_workflow_checkpoints"
        cp_digest = hashlib.sha256(f"user:alice:{resume_payload['project_id']}:{mission_id}".encode("utf-8")).hexdigest()[:24]
        cp_file = cp_dir / f"{cp_digest}.json"
        self.assertTrue(cp_file.is_file())
        real_cp_bytes = cp_file.read_bytes()
        real_cp = _json.loads(real_cp_bytes)
        self.assertEqual(real_cp["schema_version"], "1.0")
        self.assertEqual(len(real_cp["completed_tiles"]), 2)

        # Expire crashed lease
        with _connect(self._db_path) as conn, conn:
            conn.execute("UPDATE workflow_attempts SET lease_expires_at = '2000-01-01T00:00:00+00:00' WHERE run_id = ?", (crashed_run_id,))

        # 3. Negative variants before valid resume (must all return 409 without touching budget)
        snap_before_neg = get_user_budget_snapshot("alice", db_path=self._db_path)
        try:
            with patch("worker.workflows_router.load_config", return_value=cfg), \
                 patch("worker.workflows_router._verify_supabase_jwt", return_value="alice"):
                # Empty checkpoint {}
                cp_file.write_text("{}", encoding="utf-8")
                self.assertEqual(TestClient(app).post(f"/api/v1/workflows/missions/{mission_id}/resume", json=resume_payload).status_code, 409)
                # Corrupted JSON
                cp_file.write_text("{broken", encoding="utf-8")
                self.assertEqual(TestClient(app).post(f"/api/v1/workflows/missions/{mission_id}/resume", json=resume_payload).status_code, 409)
                # Incompatible scientific fingerprint
                bad_fp = dict(real_cp, scientific_fingerprint="0" * 64)
                cp_file.write_text(_json.dumps(bad_fp), encoding="utf-8")
                self.assertEqual(TestClient(app).post(f"/api/v1/workflows/missions/{mission_id}/resume", json=resume_payload).status_code, 409)
                # Other owner
                bad_owner = dict(real_cp, owner_id="user:bob")
                cp_file.write_text(_json.dumps(bad_owner), encoding="utf-8")
                self.assertEqual(TestClient(app).post(f"/api/v1/workflows/missions/{mission_id}/resume", json=resume_payload).status_code, 409)
                # Other project
                bad_proj = dict(real_cp, project_id="other-proj")
                cp_file.write_text(_json.dumps(bad_proj), encoding="utf-8")
                self.assertEqual(TestClient(app).post(f"/api/v1/workflows/missions/{mission_id}/resume", json=resume_payload).status_code, 409)
                # Restore real checkpoint and test modified params
                cp_file.write_bytes(real_cp_bytes)
                mod_payload = _json.loads(_json.dumps(resume_payload))
                mod_payload["params"]["after_year"] = 2023
                self.assertEqual(TestClient(app).post(f"/api/v1/workflows/missions/{mission_id}/resume", json=mod_payload).status_code, 409)
        finally:
            cp_file.write_bytes(real_cp_bytes)

        self.assertEqual(get_user_budget_snapshot("alice", db_path=self._db_path), snap_before_neg)

        # 4. Worker 2 resumes via real HTTP /resume and reuses the 2 checkpointed tiles
        with patch("worker.workflows_router.load_config", return_value=cfg), \
             patch("worker.workflows_router._verify_supabase_jwt", return_value="alice"), \
             patch("pystac_client.Client.open", side_effect=make_fake_client):
            r_resumed = TestClient(app).post(f"/api/v1/workflows/missions/{mission_id}/resume", json=resume_payload)
        self.assertEqual(r_resumed.status_code, 200)
        res_body = r_resumed.json()
        res_stats = res_body["stats"]
        self.assertEqual(res_stats["tiles_from_checkpoint"], 2)
        self.assertEqual(res_stats["tiles_computed_now"], 2)
        self.assertEqual(res_stats["candidate_count"], ref_stats["candidate_count"])
        self.assertEqual(res_stats["candidate_ha"], ref_stats["candidate_ha"])
        self.assertEqual(res_stats["valid_pixels"], ref_stats["valid_pixels"])
        self.assertEqual(res_stats["coverage_percent"], ref_stats["coverage_percent"])

        snap_final = get_user_budget_snapshot("alice", db_path=self._db_path)
        self.assertEqual(snap_final["reserved_units"], 0)
        # S1.1: 4 units (reference) + 2 units (validated before crash) + 2 units (computed after resume) + 0 (reused) = 8
        self.assertEqual(snap_final["consumed_units"], 8)
        ledger = get_ledger_entries(db_path=self._db_path)
        reserved_total = sum(e["units"] for e in ledger if e["action"] == "reserve")
        settled_total = sum(e["units"] for e in ledger if e["action"] in ("consume_unit", "finalize", "refund", "cancel_refund"))
        self.assertEqual(reserved_total, settled_total)
        cp_file.unlink(missing_ok=True)

    def test_s11_interruption_points_and_successive_resumes(self):
        """S1.1.1: 5 interruption points (before cp, after cp before consume, after consume before progress, after progress before finalize, successive resumes)."""
        import hashlib, json as _json, subprocess, sys
        from datetime import datetime, timezone
        import numpy as np
        import rasterio as rio
        from worker.gundua_tiled import plan_tiled_grid
        from worker.workflows_store import _connect, set_user_budget

        geom = {
            "type": "Polygon",
            "coordinates": [[[25.44, -10.75], [25.50, -10.75], [25.50, -10.70], [25.44, -10.70], [25.44, -10.75]]],
        }
        plan = plan_tiled_grid(geom)
        w, h, crs, grid = plan["width"], plan["height"], plan["crs"], plan["grid"]
        t_dir = Path(self._tmpdir.name) / "s11_tifs"
        t_dir.mkdir(parents=True, exist_ok=True)

        def write_tif(name: str, arr: np.ndarray) -> str:
            p = t_dir / name
            with rio.open(p, "w", driver="GTiff", height=h, width=w, count=1, dtype=arr.dtype, crs=crs, transform=grid) as dst:
                dst.write(arr, 1)
            return str(p)

        scl = np.full((h, w), 4, dtype="uint16")
        r20, n20, s20 = np.full((h, w), 500, dtype="uint16"), np.full((h, w), 4500, dtype="uint16"), np.full((h, w), 1000, dtype="uint16")
        r24, n24, s24 = np.full((h, w), 500, dtype="uint16"), np.full((h, w), 4500, dtype="uint16"), np.full((h, w), 1000, dtype="uint16")
        r24[120:160, 140:190], n24[120:160, 140:190], s24[120:160, 140:190] = 2500, 3000, 2800
        assets = {
            "2020": {"scl": write_tif("20_s.tif", scl), "red": write_tif("20_r.tif", r20), "nir": write_tif("20_n.tif", n20), "swir22": write_tif("20_w.tif", s20)},
            "2024": {"scl": write_tif("24_s.tif", scl), "red": write_tif("24_r.tif", r24), "nir": write_tif("24_n.tif", n24), "swir22": write_tif("24_w.tif", s24)},
        }
        stac_cfg_path = t_dir / "stac.json"
        stac_cfg_path.write_text(_json.dumps(assets), encoding="utf-8")

        def make_fake_client(*_a, **_k):
            class _Asset:
                def __init__(self, href):
                    self.href = href
                    self.extra_fields = {"raster:bands": [{"scale": 0.0001, "offset": 0}]}
            class _Item:
                def __init__(self, iid, dt, amap):
                    self.id, self.datetime, self.bbox = iid, dt, [-180, -80, 180, 84]
                    self.properties = {"eo:cloud_cover": 5, "earthsearch:boa_offset_applied": True}
                    self.assets = {k: _Asset(v) for k, v in amap.items()}
            class _Search:
                def __init__(self, it): self._it = it
                def items(self): return iter(self._it)
            class _Client:
                def search(self, *, datetime, **_kw):
                    y = datetime[:4]
                    return _Search([
                        _Item(f"S2_{y}_01", __import__("datetime").datetime(int(y), 8, 10, tzinfo=timezone.utc), assets[y]),
                        _Item(f"S2_{y}_02", __import__("datetime").datetime(int(y), 8, 20, tzinfo=timezone.utc), assets[y]),
                    ])
            return _Client()

        def run_crash_sub(mode: str, req_payload: dict, mission_id_for_resume: str | None = None):
            script = f"""
import json, os
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import patch
from fastapi.testclient import TestClient
from worker.app import app
import worker.workflows_store as ws

assets = json.loads(open({repr(str(stac_cfg_path))}).read())
def make_client(*_a, **_k):
    class _Asset:
        def __init__(self, href):
            self.href = href
            self.extra_fields = {{"raster:bands": [{{"scale": 0.0001, "offset": 0}}]}}
    class _Item:
        def __init__(self, iid, dt, amap):
            self.id, self.datetime, self.bbox = iid, dt, [-180, -80, 180, 84]
            self.properties = {{"eo:cloud_cover": 5, "earthsearch:boa_offset_applied": True}}
            self.assets = {{k: _Asset(v) for k, v in amap.items()}}
    class _Search:
        def __init__(self, it): self._it = it
        def items(self): return iter(self._it)
    class _Client:
        def search(self, *, datetime, **_kw):
            y = datetime[:4]
            return _Search([
                _Item(f"S2_{{y}}_01", datetime_cls(int(y), 8, 10, tzinfo=timezone.utc), assets[y]),
                _Item(f"S2_{{y}}_02", datetime_cls(int(y), 8, 20, tzinfo=timezone.utc), assets[y]),
            ])
    datetime_cls = datetime
    return _Client()

mode = {repr(mode)}
consume_cnt = []
prog_cnt = []
orig_consume = ws.consume_validated_unit
orig_prog = ws.record_mission_progress
orig_fin = ws.finalize_mission

def hooked_consume(*a, **kw):
    consume_cnt.append(1)
    if mode == "after_cp_before_consume_2" and len(consume_cnt) == 2:
        os._exit(42)
    res = orig_consume(*a, **kw)
    if mode == "before_cp_2" and len(consume_cnt) == 1:
        # Crash right after tile 1 completes (before tile 2 checkpoint)
        os._exit(42)
    return res

def hooked_prog(*a, **kw):
    prog_cnt.append(1)
    if mode == "after_consume_before_prog_2" and len(prog_cnt) == 2:
        os._exit(42)
    res = orig_prog(*a, **kw)
    if mode == "succ_1" and kw.get("checkpoints_completed") == 1:
        os._exit(42)
    if mode == "succ_3" and kw.get("checkpoints_completed") == 3:
        os._exit(42)
    return res

def hooked_fin(*a, **kw):
    if mode == "after_prog_before_finalize":
        os._exit(42)
    return orig_fin(*a, **kw)

cfg = SimpleNamespace(supabase_url="http://127.0.0.1:54321", supabase_service_role_key="k", default_reserved_units=50)
with patch("worker.workflows_router.load_config", return_value=cfg), \\
     patch("worker.workflows_router._verify_supabase_jwt", return_value="alice"), \\
     patch("worker.workflows_router.consume_validated_unit", side_effect=hooked_consume), \\
     patch("worker.workflows_router.record_mission_progress", side_effect=hooked_prog), \\
     patch("worker.workflows_router.finalize_mission", side_effect=hooked_fin), \\
     patch("pystac_client.Client.open", side_effect=make_client):
    mid = {repr(mission_id_for_resume)}
    if mid:
        TestClient(app).post(f"/api/v1/workflows/missions/{{mid}}/resume", json={repr(req_payload)})
    else:
        TestClient(app).post("/api/v1/workflows/execute", json={repr(req_payload)})
"""
            env = dict(os.environ, MTUMISHI_WORKFLOW_DB=self._db_path, MTUMISHI_TILED_MAX_WORKERS="1")
            proc = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True)
            self.assertEqual(proc.returncode, 42, f"Crash mode {mode} failed: {proc.stderr}")

        cfg = SimpleNamespace(supabase_url="http://127.0.0.1:54321", supabase_service_role_key="k", default_reserved_units=50)

        for idx, mode in enumerate(["before_cp_2", "after_cp_before_consume_2", "after_consume_before_prog_2", "after_prog_before_finalize"], 1):
            db_i = str(Path(self._tmpdir.name) / f"s11_{idx}.db")
            with patch.dict(os.environ, {"MTUMISHI_WORKFLOW_DB": db_i}):
                self._db_path = db_i
                set_user_budget("alice", 50, db_path=db_i)
                req_p = self._valid_payload(key=f"idem-s11-mode-{idx}")
                req_p["geometry"] = geom
                run_crash_sub(mode, req_p)
                with _connect(db_i) as conn:
                    r = conn.execute("SELECT mission_id, run_id FROM workflow_missions WHERE idempotency_key=?", (req_p["idempotency_key"],)).fetchone()
                    mid, crashed_rid = r["mission_id"], r["run_id"]
                with _connect(db_i) as conn, conn:
                    conn.execute("UPDATE workflow_attempts SET lease_expires_at = '2000-01-01T00:00:00+00:00' WHERE run_id = ?", (crashed_rid,))
                with patch("worker.workflows_router.load_config", return_value=cfg), \
                     patch("worker.workflows_router._verify_supabase_jwt", return_value="alice"), \
                     patch("pystac_client.Client.open", side_effect=make_fake_client):
                    resp = TestClient(app).post(f"/api/v1/workflows/missions/{mid}/resume", json=req_p)
                self.assertEqual(resp.status_code, 200, f"Resume failed for {mode}: {resp.text}")
                snap = get_user_budget_snapshot("alice", db_path=db_i)
                self.assertEqual(snap["consumed_units"], 4, f"Expected 4 units for {mode}, got {snap}")
                self.assertEqual(snap["reserved_units"], 0)
                ledger = get_ledger_entries(mid, db_path=db_i)
                self.assertEqual(
                    sum(e["units"] for e in ledger if e["action"] == "reserve"),
                    sum(e["units"] for e in ledger if e["action"] in ("consume_unit", "finalize", "refund", "cancel_refund")),
                )

        # 5. Successive resumes: crash at tile 1 -> resume & crash at tile 3 -> resume & finish = 4 units total
        db_5 = str(Path(self._tmpdir.name) / "s11_succ.db")
        with patch.dict(os.environ, {"MTUMISHI_WORKFLOW_DB": db_5}):
            self._db_path = db_5
            set_user_budget("alice", 50, db_path=db_5)
            req_5 = self._valid_payload(key="idem-s11-succ-01")
            req_5["geometry"] = geom
            run_crash_sub("succ_1", req_5)
            with _connect(db_5) as conn:
                r = conn.execute("SELECT mission_id, run_id FROM workflow_missions WHERE idempotency_key='idem-s11-succ-01'").fetchone()
                mid5, rid1 = r["mission_id"], r["run_id"]
            with _connect(db_5) as conn, conn:
                conn.execute("UPDATE workflow_attempts SET lease_expires_at = '2000-01-01T00:00:00+00:00' WHERE run_id = ?", (rid1,))
            run_crash_sub("succ_3", req_5, mission_id_for_resume=mid5)
            # The tile thread can persist tile four before the progress callback exits.
            # Compare with the actual durable state before restarting the worker.
            digest = hashlib.sha256(f"user:alice:{req_5['project_id']}:{mid5}".encode()).hexdigest()[:24]
            saved = Path(tempfile.gettempdir()) / "mtumishi_workflow_checkpoints" / f"{digest}.json"
            persisted = len(_json.loads(saved.read_bytes())["completed_tiles"])
            self.assertIn(persisted, (3, 4))
            with _connect(db_5) as conn:
                r = conn.execute("SELECT run_id FROM workflow_missions WHERE mission_id=?", (mid5,)).fetchone()
                rid2 = r["run_id"]
            with _connect(db_5) as conn, conn:
                conn.execute("UPDATE workflow_attempts SET lease_expires_at = '2000-01-01T00:00:00+00:00' WHERE run_id = ?", (rid2,))
            with patch("worker.workflows_router.load_config", return_value=cfg), \
                 patch("worker.workflows_router._verify_supabase_jwt", return_value="alice"), \
                 patch("pystac_client.Client.open", side_effect=make_fake_client):
                resp5 = TestClient(app).post(f"/api/v1/workflows/missions/{mid5}/resume", json=req_5)
            self.assertEqual(resp5.status_code, 200)
            snap5 = get_user_budget_snapshot("alice", db_path=db_5)
            self.assertEqual(snap5["consumed_units"], 4)
            self.assertEqual(snap5["reserved_units"], 0)
            self.assertEqual(resp5.json()["stats"]["tiles_from_checkpoint"], persisted)
            self.assertEqual(resp5.json()["stats"]["tiles_computed_now"], 4 - persisted)

    def test_zero_balance_resume_after_full_consumption_and_missing_checkpoint(self):
        """S1.1.2: Exact 4 units for 4 tiles, crash before finalization, resume with 0 remaining balance; missing/corrupted checkpoint rejected."""
        import hashlib, json as _json, subprocess, sys
        from datetime import datetime, timezone
        import numpy as np
        import rasterio as rio
        from worker.gundua_tiled import plan_tiled_grid
        from worker.workflows_store import _connect, set_user_budget

        geom = {
            "type": "Polygon",
            "coordinates": [[[25.44, -10.75], [25.50, -10.75], [25.50, -10.70], [25.44, -10.70], [25.44, -10.75]]],
        }
        plan = plan_tiled_grid(geom)
        w, h, crs, grid = plan["width"], plan["height"], plan["crs"], plan["grid"]
        t_dir = Path(self._tmpdir.name) / "s112_tifs"
        t_dir.mkdir(parents=True, exist_ok=True)

        def write_tif(name: str, arr: np.ndarray) -> str:
            p = t_dir / name
            with rio.open(p, "w", driver="GTiff", height=h, width=w, count=1, dtype=arr.dtype, crs=crs, transform=grid) as dst:
                dst.write(arr, 1)
            return str(p)

        scl = np.full((h, w), 4, dtype="uint16")
        r20, n20, s20 = np.full((h, w), 500, dtype="uint16"), np.full((h, w), 4500, dtype="uint16"), np.full((h, w), 1000, dtype="uint16")
        r24, n24, s24 = np.full((h, w), 500, dtype="uint16"), np.full((h, w), 4500, dtype="uint16"), np.full((h, w), 1000, dtype="uint16")
        r24[120:160, 140:190], n24[120:160, 140:190], s24[120:160, 140:190] = 2500, 3000, 2800
        assets = {
            "2020": {"scl": write_tif("20_s.tif", scl), "red": write_tif("20_r.tif", r20), "nir": write_tif("20_n.tif", n20), "swir22": write_tif("20_w.tif", s20)},
            "2024": {"scl": write_tif("24_s.tif", scl), "red": write_tif("24_r.tif", r24), "nir": write_tif("24_n.tif", n24), "swir22": write_tif("24_w.tif", s24)},
        }
        stac_cfg_path = t_dir / "stac.json"
        stac_cfg_path.write_text(_json.dumps(assets), encoding="utf-8")

        def make_fake_client(*_a, **_k):
            class _Asset:
                def __init__(self, href):
                    self.href = href
                    self.extra_fields = {"raster:bands": [{"scale": 0.0001, "offset": 0}]}
            class _Item:
                def __init__(self, iid, dt, amap):
                    self.id, self.datetime, self.bbox = iid, dt, [-180, -80, 180, 84]
                    self.properties = {"eo:cloud_cover": 5, "earthsearch:boa_offset_applied": True}
                    self.assets = {k: _Asset(v) for k, v in amap.items()}
            class _Search:
                def __init__(self, it): self._it = it
                def items(self): return iter(self._it)
            class _Client:
                def search(self, *, datetime, **_kw):
                    y = datetime[:4]
                    return _Search([
                        _Item(f"S2_{y}_01", __import__("datetime").datetime(int(y), 8, 10, tzinfo=timezone.utc), assets[y]),
                        _Item(f"S2_{y}_02", __import__("datetime").datetime(int(y), 8, 20, tzinfo=timezone.utc), assets[y]),
                    ])
            return _Client()

        set_user_budget("alice", 4, db_path=self._db_path)
        req_p = self._valid_payload(key="idem-s112-exact-4")
        req_p["geometry"] = geom

        crash_script = f"""
import json, os
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import patch
from fastapi.testclient import TestClient
from worker.app import app

assets = json.loads(open({repr(str(stac_cfg_path))}).read())
def make_client(*_a, **_k):
    class _Asset:
        def __init__(self, href):
            self.href = href
            self.extra_fields = {{"raster:bands": [{{"scale": 0.0001, "offset": 0}}]}}
    class _Item:
        def __init__(self, iid, dt, amap):
            self.id, self.datetime, self.bbox = iid, dt, [-180, -80, 180, 84]
            self.properties = {{"eo:cloud_cover": 5, "earthsearch:boa_offset_applied": True}}
            self.assets = {{k: _Asset(v) for k, v in amap.items()}}
    class _Search:
        def __init__(self, it): self._it = it
        def items(self): return iter(self._it)
    class _Client:
        def search(self, *, datetime, **_kw):
            y = datetime[:4]
            return _Search([
                _Item(f"S2_{{y}}_01", datetime_cls(int(y), 8, 10, tzinfo=timezone.utc), assets[y]),
                _Item(f"S2_{{y}}_02", datetime_cls(int(y), 8, 20, tzinfo=timezone.utc), assets[y]),
            ])
    datetime_cls = datetime
    return _Client()

cfg = SimpleNamespace(supabase_url="http://127.0.0.1:54321", supabase_service_role_key="k", default_reserved_units=4)
with patch("worker.workflows_router.load_config", return_value=cfg), \\
     patch("worker.workflows_router._verify_supabase_jwt", return_value="alice"), \\
     patch("worker.workflows_router.finalize_mission", side_effect=lambda **_kw: os._exit(42)), \\
     patch("pystac_client.Client.open", side_effect=make_client):
    TestClient(app).post("/api/v1/workflows/execute", json={repr(req_p)})
"""
        env = dict(os.environ, MTUMISHI_WORKFLOW_DB=self._db_path, MTUMISHI_TILED_MAX_WORKERS="1")
        proc = subprocess.run([sys.executable, "-c", crash_script], env=env, capture_output=True, text=True)
        self.assertEqual(proc.returncode, 42, f"Crash before finalize failed: {proc.stderr}")

        with _connect(self._db_path) as conn:
            r = conn.execute("SELECT mission_id, run_id FROM workflow_missions WHERE idempotency_key='idem-s112-exact-4'").fetchone()
            mid, crashed_rid = r["mission_id"], r["run_id"]
        with _connect(self._db_path) as conn, conn:
            conn.execute("UPDATE workflow_attempts SET lease_expires_at = '2000-01-01T00:00:00+00:00' WHERE run_id = ?", (crashed_rid,))

        snap_zero = get_user_budget_snapshot("alice", db_path=self._db_path)
        self.assertEqual(snap_zero, {"authorized_units": 4, "reserved_units": 0, "consumed_units": 4, "remaining_units": 0})

        cp_dir = Path(tempfile.gettempdir()) / "mtumishi_workflow_checkpoints"
        cp_digest = hashlib.sha256(f"user:alice:{req_p['project_id']}:{mid}".encode("utf-8")).hexdigest()[:24]
        cp_file = cp_dir / f"{cp_digest}.json"
        real_cp_bytes = cp_file.read_bytes()

        cfg = SimpleNamespace(supabase_url="http://127.0.0.1:54321", supabase_service_role_key="k", default_reserved_units=4)
        try:
            with patch("worker.workflows_router.load_config", return_value=cfg), \
                 patch("worker.workflows_router._verify_supabase_jwt", return_value="alice"):
                # Corrupted checkpoint -> 409
                cp_file.write_text("{corrupt", encoding="utf-8")
                self.assertEqual(TestClient(app).post(f"/api/v1/workflows/missions/{mid}/resume", json=req_p).status_code, 409)
                # Missing checkpoint -> 409
                cp_file.unlink()
                self.assertEqual(TestClient(app).post(f"/api/v1/workflows/missions/{mid}/resume", json=req_p).status_code, 409)
        finally:
            cp_file.write_bytes(real_cp_bytes)

        with patch("worker.workflows_router.load_config", return_value=cfg), \
             patch("worker.workflows_router._verify_supabase_jwt", return_value="alice"), \
             patch("pystac_client.Client.open", side_effect=make_fake_client):
            r_ok = TestClient(app).post(f"/api/v1/workflows/missions/{mid}/resume", json=req_p)
        self.assertEqual(r_ok.status_code, 200)
        body = r_ok.json()
        self.assertEqual(body["stats"]["tiles_from_checkpoint"], 4)
        self.assertEqual(body["stats"]["tiles_computed_now"], 0)
        snap_final = get_user_budget_snapshot("alice", db_path=self._db_path)
        self.assertEqual(snap_final, {"authorized_units": 4, "reserved_units": 0, "consumed_units": 4, "remaining_units": 0})
        ledger = get_ledger_entries(mid, db_path=self._db_path)
        self.assertEqual(
            sum(e["units"] for e in ledger if e["action"] == "reserve"),
            sum(e["units"] for e in ledger if e["action"] in ("consume_unit", "finalize", "refund", "cancel_refund")),
        )
        cp_file.unlink(missing_ok=True)
