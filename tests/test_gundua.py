"""Worker delivery contract and optional replay of the Bukavu field of view."""
from base64 import b64decode
import json
import os
from pathlib import Path
from unittest import TestCase, skipUnless
from unittest.mock import patch

from geocongoai import Mtumishi, gundua_engine
from worker.gundua import register_gundua


class GunduaDelivery(TestCase):
    def setUp(self):
        agent = Mtumishi(runtime_type="native")
        self.files = []
        register_gundua(agent, self.files)
        self.tool = agent.registry.get_tool("gundua_analyse_deterministe")
        self.assertIsNone(agent.registry.get_tool("ia_prithvi_predict"))

    def test_missing_output(self):
        with patch.object(gundua_engine, "analyze_local", return_value={
            "directory": ".", "files": [], "analysis_type": "landcover",
            "study": "LULC-land_cover", "valid": 1, "status": "success",
        }), self.assertRaises(ValueError):
            self.tool.execute(analysis_type="landcover", bbox=[28, -3, 29, -2])
        self.assertFalse(self.files)

    def test_pending_result_cannot_generate_artifacts(self):
        with patch.object(gundua_engine, "analyze_local", return_value={"status": "accepted"}), self.assertRaises(ValueError):
            self.tool.execute(analysis_type="landcover", bbox=[28, -3, 29, -2])
        self.assertFalse(self.files)

    @skipUnless(os.getenv("BUKAVU_CACHE"), "Requires the Bukavu STAC cache")
    def test_bukavu(self):
        import numpy as np
        import rasterio
        import sys
        from geocongoai.gundua_engine import sources
        sdk = Path(gundua_engine.__file__).resolve().parents[3]
        sys.path.insert(0, str(sdk / "scripts"))
        import bukavu
        cache = Path(os.environ["BUKAVU_CACHE"])
        reference = Path(__file__).resolve().parents[2] / "docs/validation/bukavu"
        features = sorted(json.loads((cache/"catalog.json").read_text())["features"],
                          key=lambda f: f["properties"]["eo:cloud_cover"])

        def scenes(bbox, period, names):
            selected = {k: v for v, k in sources.NAMES.items() if v in names or v == "SCL"}
            with patch.dict(bukavu.BANDS, selected, clear=True):
                return [bukavu.local_item(f, cache) for f in features]

        def terrain(bbox, grid):
            dem = np.load(cache/f"dem{round(grid.transform.a)}.npy")
            return dem, {"Copernicus_DSM_COG_10_S03_00_E028_00_DEM": dem.size}

        with patch.object(sources, "observations", scenes), patch.object(sources, "elevation", terrain):
            for kind in gundua_engine.RULES:
                with self.subTest(kind=kind):
                    self.files.clear()
                    report = self.tool.execute(analysis_type=kind, bbox=bukavu.BBOX, datetime=bukavu.DATE)
                    files = {a["fileName"]: (a["geojson"] if a["kind"] == "vector_geojson"
                                             else b64decode(a["contentBase64"])) for a in self.files}
                    vector = files[kind + ".geojson"]
                    self.assertEqual(vector["type"], "FeatureCollection")
                    self.assertEqual(len(vector["features"]), report["vector"]["count"])
                    print("vecteurs", kind, len(vector["features"]), flush=True)
                    for feature in vector["features"]:
                        from shapely.geometry import shape
                        geom = shape(feature["geometry"])
                        self.assertTrue(geom.is_valid and not geom.is_empty)
                        self.assertIn(geom.geom_type, ["LineString"] if kind == "lineaments" else ["Polygon", "MultiPolygon"])
                    if kind != "lineaments":
                        self.assertIn("sentinel-rgb.png", files)
                    self.assertEqual(set(files), set(report["files"]))
                    self.assertEqual(json.loads(files["manifest.json"])["valid"], report["valid"])
                    self.assertNotIn("directory", report)
                    self.assertGreater(report["valid"], 0)
                    print(kind, report["valid"], report["pixels"], len(files), flush=True)
                    if kind != "landcover":
                        continue
                    self.assertEqual(report["valid"], 307849)
                    self.assertEqual([r["pixels"] for r in report["legend"]],
                                     [1798, 53310, 76635, 94646, 82825, 433])
                    for name in ("landcover", "NDVI", "NDBI", "NDWI", "BSI"):
                        ref = "occupation-sol" if name == "landcover" else name
                        with rasterio.MemoryFile(files[name+".tif"]) as mem, mem.open() as actual, \
                                rasterio.open(reference/(ref+".tif")) as expected:
                            self.assertEqual(actual.transform, expected.transform)
                            self.assertEqual(actual.crs, expected.crs)
                            np.testing.assert_allclose(actual.read(1), expected.read(1), atol=1e-6)


class CollaborativePlanning(TestCase):
    def test_large_request_has_options_and_no_download(self):
        agent = Mtumishi(runtime_type="native")
        questions = []
        register_gundua(agent, [], pending_questions=questions)
        args = dict(analysis_type="mineral_detection", bbox=[25.3069918, -10.8769952, 25.6269918, -10.5569952])
        with patch.object(gundua_engine, "analyze_local") as compute:
            result = agent.registry.get_tool("gundua_analyse_deterministe").execute(**args)
            self.assertEqual(result["status"], "awaiting_user_response")
            self.assertIn("3 131 040", questions[0]["question"])
            self.assertIn(str(result["tiles"][0]), questions[0]["options"][0])
            agent.registry.get_tool("gundua_planifier").execute(**args)
            self.assertEqual(len(questions), 1)
            compute.assert_not_called()

    def test_accepted_tile_validates_without_network(self):
        agent = Mtumishi(runtime_type="native")
        questions = []
        register_gundua(agent, [], pending_questions=questions)
        check = agent.registry.get_tool("gundua_planifier")
        result = check.execute(analysis_type="mineral_detection", bbox=[25.31,-10.87,25.62,-10.72])
        self.assertTrue(result["fits"])
        self.assertEqual(questions, [])

    def test_reversed_dates_corrected_once_and_cloud_failure_kept(self):
        from worker.tool_recovery import analyze_with_diagnostics, NO_SCENE
        from unittest.mock import Mock
        analyze = Mock(side_effect=[ValueError("Dates inversées"),ValueError(NO_SCENE)])
        result = analyze_with_diagnostics(analyze, "mineral_detection", [10.4,-11,10.6,-10.8],
                                          "2026-05-31/2026-05-01", 3, "/tmp")
        self.assertEqual(analyze.call_count, 2)
        self.assertEqual(analyze.call_args.args[2], "2026-05-01/2026-05-31")
        self.assertEqual(result["error"], NO_SCENE)
        self.assertEqual(result["period"], "2026-05-01/2026-05-31")
