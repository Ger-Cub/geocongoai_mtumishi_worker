import unittest
from unittest.mock import patch
from types import SimpleNamespace
import numpy as np
from worker.terrain import derivatives, terrain, register_terrain, summarize
from worker.web_tools import WebTools


class Terrain(unittest.TestCase):
    def test_angles(self):
        rows, cols = np.indices((5,5))
        for plane, direction in ((cols,270),(-cols,90),(rows,0),(-rows,180)):
            slope, aspect, shade = derivatives(plane*30)
            np.testing.assert_allclose(slope,45)
            np.testing.assert_allclose(aspect, direction)
            self.assertTrue(((shade>=0)&(shade<=1)).all())
        self.assertTrue(np.isnan(derivatives(cols*0)[1]).all())

    def test_search(self):
        from unittest.mock import Mock
        search=SimpleNamespace(handler=Mock(),parameters={"required":["bbox","datetime"]})
        registry=SimpleNamespace(get_tool=lambda k: search if k=="stac_search_scenes" else None,
                                 list_tools_catalog=lambda **kw: [])
        original = search.handler
        WebTools(registry)
        search.handler(bbox=[1,2,3,4],datetime="2024",collection="cop-dem-glo-30")
        self.assertIsNone(original.call_args.kwargs["datetime"])
        search.handler(bbox=[1,2,3,4],datetime="2024",collection="sentinel-2-l2a")
        self.assertEqual(original.call_args.kwargs["datetime"],"2024")

    def test_missing_relief_preserves_results(self):
        files=[]
        tools={}
        agent=SimpleNamespace(register_tool=lambda tool:tools.update({tool.name:tool}))
        def run(*args):
            files.append({"fileName":"score.tif"})
            return {"status":"success"}
        register_terrain(agent,run,files,None)
        with patch("worker.terrain.terrain",side_effect=ValueError("DEM")),self.assertLogs("worker.terrain",level="ERROR"):
            result=tools["gundua_prospection_relief"].handler([1,2,3,4],"2024-01-01/2024-02-01")
        self.assertEqual(result["status"],"partial")
        self.assertIn("GeoTIFF",summarize(result))
        self.assertEqual(len(files),1)

    def test_surface(self):
        from rasterio.io import MemoryFile
        from base64 import b64decode
        def elevation(bbox,grid):
            return np.ones((grid.height,grid.width))*605,{"tile":1}
        with patch("geocongoai.gundua_engine.sources.elevation",side_effect=elevation):
            stats,files=terrain([27.41,-7.31,27.43,-7.29])
        self.assertEqual(stats["slope_median"],0)
        for item in files[:4]:
            with MemoryFile(b64decode(item["contentBase64"])) as f, f.open() as ds:
                self.assertEqual(ds.crs.to_epsg(),32735)
                self.assertEqual(ds.res,(30,30))

    def test_missing_dates(self):
        tools = []
        register_terrain(SimpleNamespace(register_tool=tools.append), None, [], None)
        self.assertEqual(tools[-1].handler([27,-8,28,-7])["status"], "awaiting_user_response")
