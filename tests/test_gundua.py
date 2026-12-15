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
