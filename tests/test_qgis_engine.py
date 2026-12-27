"""Tests for Phase 12 bis headless PyQGIS processing and cartographic engine."""
from __future__ import annotations

import subprocess
from unittest import TestCase, skipUnless

from geocongoai.mtumishi import Mtumishi

from worker.qgis_engine import register_qgis_engine_tools
from worker.qgis_engine.executor import execute_qgis_operation
from worker.qgis_engine.geometry import suggest_utm_epsg, validate_geojson_geometry
from worker.qgis_engine.symbology import PALETTES, get_legend_definition

try:
    HAS_SYSTEM_PYQGIS = subprocess.run(
        ["/usr/bin/python3", "-I", "-c", "from qgis.core import QgsApplication"],
        capture_output=True, timeout=20,
    ).returncode == 0
except (OSError, subprocess.TimeoutExpired):
    HAS_SYSTEM_PYQGIS = False

POLYGON_A = {
    "type": "Polygon",
    "coordinates": [[[28.84, -2.51], [28.85, -2.51], [28.85, -2.50], [28.84, -2.50], [28.84, -2.51]]],
}
POLYGON_WITH_HOLE = {
    "type": "Polygon",
    "coordinates": [
        [[28.84, -2.51], [28.86, -2.51], [28.86, -2.49], [28.84, -2.49], [28.84, -2.51]],
        [[28.845, -2.505], [28.855, -2.505], [28.855, -2.495], [28.845, -2.495], [28.845, -2.505]],
    ],
}
BOWTIE_POLYGON = {
    "type": "Polygon",
    "coordinates": [[[28.84, -2.51], [28.85, -2.50], [28.85, -2.51], [28.84, -2.50], [28.84, -2.51]]],
}
LINE_A = {"type": "LineString", "coordinates": [[28.84, -2.51], [28.85, -2.50]]}


class QgisEngineContractTests(TestCase):
    def test_rejects_disallowed_operation(self):
        res = execute_qgis_operation("arbitrary_shell", {})
        self.assertEqual(res.get("status"), "error")

    def test_suggest_utm_epsg_drc(self):
        self.assertEqual(suggest_utm_epsg(28.85, -2.50), "EPSG:32735")
        self.assertEqual(suggest_utm_epsg(27.42, -7.30), "EPSG:32735")
        self.assertEqual(suggest_utm_epsg(15.30, -4.32), "EPSG:32733")

    def test_rejects_non_finite_coordinates(self):
        with self.assertRaises(ValueError):
            validate_geojson_geometry({"type": "Point", "coordinates": [float("nan"), -2.5]})

    def test_shared_palettes_defined(self):
        for name in ("landcover", "ndvi", "ndwi", "greenfield", "landslide", "hydrothermal", "flood"):
            self.assertIn("classes", get_legend_definition(name))
        self.assertEqual(len(PALETTES), 7)

    def test_register_eight_tools_on_mtumishi(self):
        mtumishi = Mtumishi(runtime_type="native", qgis_rpc_port=65534, runtime_kwargs={"model_name": "openrouter/free"})
        register_qgis_engine_tools(mtumishi, [], default_geometry=POLYGON_A)
        expected = {
            "qgis_measure_geometry",
            "qgis_validate_geometry",
            "qgis_clip_layer",
            "qgis_reproject_layer",
            "qgis_apply_style",
            "qgis_export_map",
            "qgis_create_project",
            "qgis_generate_atlas",
        }
        registered = set(mtumishi.registry._tools.keys())
        self.assertTrue(expected.issubset(registered))


@skipUnless(HAS_SYSTEM_PYQGIS, "System PyQGIS is not installed")
class QgisEngineHeadlessTests(TestCase):
    def test_measure_polygon_hole_line_and_distance(self):
        res = execute_qgis_operation("measure", {
            "geojson": {
                "type": "FeatureCollection",
                "features": [
                    {"type": "Feature", "geometry": POLYGON_WITH_HOLE, "properties": {"id": 1}},
                    {"type": "Feature", "geometry": LINE_A, "properties": {"id": 2}},
                ],
            }
        })
        self.assertEqual(res["feature_count"], 2)
        self.assertGreater(res["total_area_km2"], 3.5)
        self.assertGreater(res["total_length_km"], 1.0)
        self.assertEqual(len(res["distances"]), 1)

    def test_validate_and_repair_copy(self):
        res = execute_qgis_operation("validate", {"geometry": BOWTIE_POLYGON, "repair": True})
        self.assertEqual(res["invalid_count"], 1)
        self.assertEqual(res["repaired_count"], 1)
        self.assertTrue(res["repaired_geojson"]["features"][0]["properties"]["_repaired"])

    def test_clip_layer_recalculates_area_and_writes_gpkg(self):
        mask = {
            "type": "Polygon",
            "coordinates": [[[28.845, -2.51], [28.855, -2.51], [28.855, -2.50], [28.845, -2.50], [28.845, -2.51]]],
        }
        res = execute_qgis_operation("clip", {"layer": POLYGON_A, "mask": mask})
        self.assertEqual(res["clipped_count"], 1)
        self.assertGreater(res["total_clip_ha"], 50.0)
        self.assertLess(res["total_clip_ha"], 70.0)
        self.assertIn("gpkg_meta", res)
        self.assertEqual(len(res["gpkg_meta"]["sha256"]), 64)

    def test_reproject_to_utm35s(self):
        res = execute_qgis_operation("reproject", {"geojson": POLYGON_A, "source_crs": "EPSG:4326"})
        self.assertEqual(res["target_crs"], "EPSG:32735")
        self.assertEqual(res["feature_count"], 1)
        self.assertIn("gpkg_meta", res)

    def test_apply_style_generates_and_reloads_qml(self):
        res = execute_qgis_operation("apply_style", {
            "geojson": {
                "type": "FeatureCollection",
                "features": [{"type": "Feature", "geometry": POLYGON_A, "properties": {"score_moyen": 0.72}}],
            },
            "style_name": "greenfield",
        })
        self.assertIn("qgis", res["qml_content"])
        self.assertIn("qml_meta", res)

    def test_export_map_a4_pdf_and_png(self):
        import base64
        import hashlib
        files = []
        agent = Mtumishi(runtime_type="native", qgis_rpc_port=65534, runtime_kwargs={"model_name": "openrouter/free"})
        register_qgis_engine_tools(agent, files, default_geometry=POLYGON_A)
        res = agent.registry._tools["qgis_export_map"].handler(**{
            "geojson": POLYGON_A,
            "title": "Test Bukavu",
            "page_format": "A4",
            "style_name": "greenfield",
        })
        self.assertNotIn("contentBase64", str(res))
        self.assertNotIn("_artifact", str(res))
        self.assertCountEqual(res["attached_files"], ["carte.png", "carte.pdf", "greenfield.qml"])
        self.assertEqual(len(files), 3)
        for item in files:
            ext = item["fileName"].split(".")[-1]
            data = base64.b64decode(item["contentBase64"], validate=True)
            self.assertEqual(hashlib.sha256(data).hexdigest(), res[ext + "_meta"]["sha256"])
            self.assertIn({"png": b"\x89PNG", "pdf": b"%PDF", "qml": b"<qgis"}[ext], data[:512])
        self.assertEqual(res["page_format"], "A4")
        self.assertGreater(res["pdf_meta"]["size_bytes"], 1000)
        self.assertGreater(res["png_meta"]["size_bytes"], 1000)

    def test_create_portable_project_and_zip(self):
        res = execute_qgis_operation("create_project", {
            "geojson": POLYGON_A,
            "project_name": "Etude_Test",
            "style_name": "greenfield",
        })
        self.assertEqual(res["qgz_meta"]["name"], "Etude_Test.qgz")
        self.assertEqual(res["zip_meta"]["name"], "Etude_Test.zip")
        self.assertGreater(res["zip_meta"]["size_bytes"], 1000)

    def test_generate_atlas_multipage(self):
        fc = {
            "type": "FeatureCollection",
            "features": [
                {"type": "Feature", "geometry": POLYGON_A, "properties": {"target_id": "V001", "score_moyen": 0.6}},
                {"type": "Feature", "geometry": POLYGON_A, "properties": {"target_id": "V002", "score_moyen": 0.8}},
                {"type": "Feature", "geometry": POLYGON_A, "properties": {"target_id": "V003", "score_moyen": 0.9}},
            ],
        }
        res = execute_qgis_operation("generate_atlas", {
            "geojson": fc,
            "title": "Atlas Test",
            "sort_field": "target_id",
            "max_pages": 3,
        })
        self.assertEqual(res["page_count"], 3)
        self.assertGreater(res["atlas_pdf_meta"]["size_bytes"], 1000)

class WebCartographyTests(TestCase):
    def test_profile_and_qgis_palette(self):
        from unittest.mock import patch
        from worker.web_tools import WebTools
        from tempfile import TemporaryDirectory
        import numpy as np
        import rasterio
        import base64
        agent = Mtumishi(runtime_type="native", runtime_kwargs={"model_name":"native"})
        web = WebTools(agent.registry)
        tool = web.get_tool("carto_render_raster")
        self.assertIsNotNone(tool)
        with TemporaryDirectory() as tmp:
            path = tmp + "/test.tif"
            with rasterio.open(path, "w", driver="GTiff", width=2, height=2, count=1,
                               dtype="float32", crs="EPSG:32735",
                               transform=rasterio.transform.from_origin(330000,8800000,20,20)) as ds:
                ds.write(np.array([[0,0.1],[0.2,0.4]], dtype="float32"),1)
            result = tool.handler(geotiff_path=path, profile="forest.deforestation")
            self.assertEqual(result["palette"], "geocongoai_forest")
            self.assertTrue(base64.b64decode(result["raster_overlay"]["contentBase64"]).startswith(b"\x89PNG"))
        register_qgis_engine_tools(agent)
        with patch("worker.qgis_engine.execute_qgis_operation", return_value={}) as execute:
            agent.registry.get_tool("qgis_export_map").handler(style_name="mining.prospectivity")
            self.assertEqual(execute.call_args.args[1]["style_name"], "greenfield")
