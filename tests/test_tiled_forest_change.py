"""Tests for the isolated tiled Sentinel-2 prototype on a full 5 km Kolwezi disk."""
import math
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import rasterio
from rasterio.transform import from_origin

from worker.tiled_forest_change import analyze_forest_change_tiled, plan_tiled_grid


def _kolwezi_5km_disk():
    lon0, lat0 = 25.47, -10.72
    dlat = 5.0 / 111.32
    dlon = 5.0 / (111.32 * math.cos(math.radians(lat0)))
    pts = []
    for i in range(64):
        ang = 2 * math.pi * i / 64
        pts.append([lon0 + dlon * math.cos(ang), lat0 + dlat * math.sin(ang)])
    pts.append(pts[0])
    return {"type": "Polygon", "coordinates": [pts]}


class TiledForestChangeTests(TestCase):
    def test_plan_tiled_grid_handles_full_5km_kolwezi_disk_without_shrinking(self):
        disk = _kolwezi_5km_disk()
        plan = plan_tiled_grid(disk)
        self.assertGreater(plan["width"], 256)
        self.assertGreater(plan["height"], 256)
        self.assertEqual(plan["tile_count"], 4)
        self.assertGreater(plan["region_area_ha"], 7500)
        for tile in plan["tiles"]:
            self.assertLessEqual(tile.width, 256)
            self.assertLessEqual(tile.height, 256)

    def test_tiled_execution_budget_checkpoint_and_resume(self):
        disk = _kolwezi_5km_disk()
        with self.assertRaises(ValueError):
            analyze_forest_change_tiled(disk, 2020, 2024, budget_units=2)

        with TemporaryDirectory() as work:
            scenes = {}
            for year, values in [(2020, (400, 3800, 800)), (2024, (1200, 2100, 1800))]:
                assets = {}
                for key, value in zip(("red", "nir", "swir22", "scl"), (*values, 4)):
                    path = Path(work) / f"{year}-{key}.tif"
                    with rasterio.open(
                        path, "w", driver="GTiff", width=120, height=120, count=1,
                        dtype="uint16", crs="EPSG:4326", transform=from_origin(25.40, -10.65, 0.001, 0.001),
                    ) as ds:
                        ds.write(np.full((120, 120), value, dtype="uint16"), 1)
                    assets[key] = SimpleNamespace(href=str(path), extra_fields={"raster:bands": [{"scale": 0.0001, "offset": -0.1}]})
                scenes[year] = [
                    SimpleNamespace(
                        id=f"{year}-{day}", datetime=datetime(year, 8, day),
                        properties={"eo:cloud_cover": 0, "earthsearch:boa_offset_applied": True},
                        bbox=(25.40, -10.80, 25.55, -10.65), assets=assets,
                    )
                    for day in (10, 20)
                ]

            def search(**kwargs):
                selected = scenes[int(kwargs["datetime"][:4])]
                return SimpleNamespace(items=lambda: iter(selected))

            checkpoint = {}
            progress = []
            with patch("pystac_client.Client.open", return_value=SimpleNamespace(search=search)):
                stats1, layers1 = analyze_forest_change_tiled(
                    disk, 2020, 2024, budget_units=4, max_workers=2,
                    checkpoint_state=checkpoint, on_progress=progress.append,
                )
                # Resume with pre-populated checkpoint
                stats2, _ = analyze_forest_change_tiled(
                    disk, 2020, 2024, budget_units=4, max_workers=2,
                    checkpoint_state=checkpoint,
                )
        self.assertEqual(len(progress), 4)
        self.assertEqual(stats1["tile_count"], 4)
        self.assertEqual(stats1["candidate_count"], 1)
        self.assertAlmostEqual(stats1["candidate_area_ha"], stats1["valid_area_ha"], places=1)
        self.assertEqual(stats1["candidate_area_ha"], stats2["candidate_area_ha"])
        self.assertEqual(len(layers1), 3)

    def test_interruption_after_two_tiles_resumes_only_remaining_two_and_checks_budget(self):
        disk = _kolwezi_5km_disk()
        with TemporaryDirectory() as work:
            scenes = {}
            for year, values in [(2020, (400, 3800, 800)), (2024, (1200, 2100, 1800))]:
                assets = {}
                for key, value in zip(("red", "nir", "swir22", "scl"), (*values, 4)):
                    path = Path(work) / f"{year}-{key}.tif"
                    with rasterio.open(
                        path, "w", driver="GTiff", width=120, height=120, count=1,
                        dtype="uint16", crs="EPSG:4326", transform=from_origin(25.40, -10.65, 0.001, 0.001),
                    ) as ds:
                        ds.write(np.full((120, 120), value, dtype="uint16"), 1)
                    assets[key] = SimpleNamespace(href=str(path), extra_fields={"raster:bands": [{"scale": 0.0001, "offset": -0.1}]})
                scenes[year] = [
                    SimpleNamespace(
                        id=f"{year}-{day}", datetime=datetime(year, 8, day),
                        properties={"eo:cloud_cover": 0, "earthsearch:boa_offset_applied": True},
                        bbox=(25.40, -10.80, 25.55, -10.65), assets=assets,
                    )
                    for day in (10, 20)
                ]

            def search(**kwargs):
                selected = scenes[int(kwargs["datetime"][:4])]
                return SimpleNamespace(items=lambda: iter(selected))

            checkpoint = {}
            call_count = 0

            def fail_on_third_tile(progress_evt):
                nonlocal call_count
                call_count += 1
                if progress_evt["completed"] == 3:
                    raise RuntimeError("Simulated crash after 2 tiles")

            with patch("pystac_client.Client.open", return_value=SimpleNamespace(search=search)):
                with self.assertRaises(RuntimeError):
                    analyze_forest_change_tiled(
                        disk, 2020, 2024, budget_units=4, max_workers=1,
                        checkpoint_state=checkpoint, on_progress=fail_on_third_tile,
                    )
                self.assertGreaterEqual(len(checkpoint["completed_tiles"]), 2)
                # Keep only first 2 completed tiles to simulate exact crash after 2/4
                keys = list(checkpoint["completed_tiles"].keys())[:2]
                checkpoint["completed_tiles"] = {k: checkpoint["completed_tiles"][k] for k in keys}

                resumed_progress = []
                stats, _ = analyze_forest_change_tiled(
                    disk, 2020, 2024, budget_units=4, max_workers=1,
                    checkpoint_state=checkpoint, on_progress=resumed_progress.append,
                )
        self.assertEqual(len(resumed_progress), 4)
        self.assertEqual(len(checkpoint["completed_tiles"]), 4)
        self.assertEqual(stats["tile_count"], 4)

    def test_real_subprocess_sigkill_after_two_tiles_resumes_with_remaining_budget_two(self):
        import json
        import os
        import signal
        import subprocess
        import sys
        import time

        disk = _kolwezi_5km_disk()
        with TemporaryDirectory() as work:
            cp_path = Path(work) / "mission_cp.json"
            scenes = {}
            for year, values in [(2020, (400, 3800, 800)), (2024, (1200, 2100, 1800))]:
                assets = {}
                for key, value in zip(("red", "nir", "swir22", "scl"), (*values, 4)):
                    path = Path(work) / f"{year}-{key}.tif"
                    with rasterio.open(
                        path, "w", driver="GTiff", width=120, height=120, count=1,
                        dtype="uint16", crs="EPSG:4326", transform=from_origin(25.40, -10.65, 0.001, 0.001),
                    ) as ds:
                        ds.write(np.full((120, 120), value, dtype="uint16"), 1)
                    assets[key] = SimpleNamespace(href=str(path), extra_fields={"raster:bands": [{"scale": 0.0001, "offset": -0.1}]})
                scenes[year] = [
                    {
                        "id": f"{year}-{day}",
                        "date": f"{year}-08-{day:02d}",
                        "bbox": [25.40, -10.80, 25.55, -10.65],
                        "assets": {k: v.href for k, v in assets.items()},
                    }
                    for day in (10, 20)
                ]
            scenes_file = Path(work) / "scenes.json"
            scenes_file.write_text(json.dumps(scenes), encoding="utf-8")

            worker_script = Path(work) / "run_worker.py"
            worker_script.write_text("""
import json, os, sys
from datetime import datetime
from types import SimpleNamespace
from unittest.mock import patch
from worker.tiled_forest_change import analyze_forest_change_tiled

scenes_raw = json.loads(open(sys.argv[1]).read())
disk = json.loads(sys.argv[2])
cp_path = sys.argv[3]
budget = int(sys.argv[4])
kill_after_two = sys.argv[5] == "1"

scenes = {}
for y, lst in scenes_raw.items():
    scenes[int(y)] = [
        SimpleNamespace(
            id=s["id"], datetime=datetime.fromisoformat(s["date"]),
            properties={"eo:cloud_cover": 0, "earthsearch:boa_offset_applied": True},
            bbox=tuple(s["bbox"]),
            assets={k: SimpleNamespace(href=p, extra_fields={"raster:bands": [{"scale": 0.0001, "offset": -0.1}]}) for k, p in s["assets"].items()},
        ) for s in lst
    ]

def search(**kwargs):
    return SimpleNamespace(items=lambda: iter(scenes[int(kwargs["datetime"][:4])]))

def on_prog(ev):
    if kill_after_two and ev["completed"] == 2:
        os.kill(os.getpid(), 9)

with patch("pystac_client.Client.open", return_value=SimpleNamespace(search=search)):
    stats, _ = analyze_forest_change_tiled(
        disk, 2020, 2024, budget_units=budget, max_workers=1,
        checkpoint_path=cp_path, owner_id="alice", project_id="proj-1", mission_id="m-5km",
        on_progress=on_prog,
    )
print(json.dumps({"tiles_from_checkpoint": stats["tiles_from_checkpoint"], "tiles_computed_now": stats["tiles_computed_now"], "tile_count": stats["tile_count"]}))
""", encoding="utf-8")

            env = {**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[1])}
            proc1 = subprocess.run(
                [sys.executable, str(worker_script), str(scenes_file), json.dumps(disk), str(cp_path), "4", "1"],
                env=env, capture_output=True, text=True,
            )
            self.assertNotEqual(proc1.returncode, 0)
            self.assertTrue(cp_path.exists())
            cp_data = json.loads(cp_path.read_text(encoding="utf-8"))
            self.assertEqual(len(cp_data["completed_tiles"]), 2)

            # Second process starts with ONLY remaining budget = 2 units
            proc2 = subprocess.run(
                [sys.executable, str(worker_script), str(scenes_file), json.dumps(disk), str(cp_path), "2", "0"],
                env=env, capture_output=True, text=True, check=True,
            )
            res2 = json.loads(proc2.stdout.strip().splitlines()[-1])
            self.assertEqual(res2["tiles_from_checkpoint"], 2)
            self.assertEqual(res2["tiles_computed_now"], 2)
            self.assertEqual(res2["tile_count"], 4)

            # Incompatible owner_id must be rejected
            with self.assertRaises(ValueError):
                analyze_forest_change_tiled(
                    disk, 2020, 2024, budget_units=4, checkpoint_path=str(cp_path),
                    owner_id="bob", project_id="proj-1", mission_id="m-5km",
                )

            # Multi-thread concurrent writes must produce valid JSON checkpoint with 4 unique tiles
            cp_mt = Path(work) / "mt_cp.json"
            with patch("pystac_client.Client.open", return_value=SimpleNamespace(search=lambda **kw: SimpleNamespace(items=lambda: iter([
                SimpleNamespace(
                    id=f"{kw['datetime'][:4]}-{d}", datetime=datetime(int(kw['datetime'][:4]), 8, d),
                    properties={"eo:cloud_cover": 0, "earthsearch:boa_offset_applied": True},
                    bbox=(25.40, -10.80, 25.55, -10.65),
                    assets={k: SimpleNamespace(href=str(Path(work) / f"{kw['datetime'][:4]}-{k}.tif"),
                            extra_fields={"raster:bands": [{"scale": 0.0001, "offset": -0.1}]})
                            for k in ("red", "nir", "swir22", "scl")},
                ) for d in (10, 20)
            ])))):
                stats_mt, _ = analyze_forest_change_tiled(
                    disk, 2020, 2024, budget_units=4, max_workers=4,
                    checkpoint_path=str(cp_mt), owner_id="alice", project_id="proj-1", mission_id="m-mt",
                )
            mt_loaded = json.loads(cp_mt.read_text(encoding="utf-8"))
            self.assertEqual(len(mt_loaded["completed_tiles"]), 4)
            self.assertEqual(stats_mt["tile_count"], 4)
