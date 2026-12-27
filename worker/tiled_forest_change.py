"""Isolated tiled Sentinel-2 change analysis prototype on a common UTM grid.

Preserves the 256x256 per-tile bound while supporting full-extent studies
(such as a 5 km radius disk around Kolwezi) with checkpointing, selective
resume, budget enforcement, and unified raster/vector assembly.
"""
from __future__ import annotations

from base64 import b64encode
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import hashlib
from io import BytesIO
import json
from math import ceil
import os
from pathlib import Path
import threading
from types import SimpleNamespace
from typing import Any, Callable, Dict, List, Optional, Tuple
import uuid


_CHECKPOINT_REGISTRY_LOCK = threading.Lock()
_CHECKPOINT_LOCKS: Dict[str, threading.Lock] = {}


def _checkpoint_lock_for(path: Path) -> threading.Lock:
    key = str(path.resolve())
    with _CHECKPOINT_REGISTRY_LOCK:
        lock = _CHECKPOINT_LOCKS.get(key)
        if lock is None:
            lock = threading.Lock()
            _CHECKPOINT_LOCKS[key] = lock
        return lock


MAX_TILE_PX = 256
MAX_TILES = 64
PIXEL_SIZE_M = 20.0
PIXEL_AREA_HA = 0.04


@dataclass(frozen=True)
class TileSpec:
    tile_id: str
    row_off: int
    col_off: int
    height: int
    width: int
    bbox_wgs84: Tuple[float, float, float, float]


def plan_tiled_grid(
    geometry: Dict[str, Any],
    *,
    max_tile_px: int = MAX_TILE_PX,
    max_tiles: int = MAX_TILES,
) -> Dict[str, Any]:
    """Validate full geometry and partition its common UTM grid into <=256x256 tiles."""
    from rasterio.features import geometry_mask
    from rasterio.transform import from_origin
    from rasterio.warp import transform_bounds, transform_geom

    rings = geometry.get("coordinates", [])
    if geometry.get("type") != "Polygon" or not rings or not rings[0]:
        raise ValueError("Dessinez un polygone sur la carte.")
    lon, lat = zip(*rings[0])
    bbox = (min(lon), min(lat), max(lon), max(lat))
    if not (-180 <= bbox[0] < bbox[2] < 180 and -80 <= bbox[1] < bbox[3] <= 84):
        raise ValueError("Emprise géographique invalide pour l’analyse Sentinel-2.")

    zone = int(((bbox[0] + bbox[2]) / 2 + 180) / 6) + 1
    crs = f"EPSG:{32600 + zone if sum(lat) >= 0 else 32700 + zone}"
    west, south, east, north = transform_bounds("EPSG:4326", crs, *bbox)
    width = ceil((east - west) / PIXEL_SIZE_M)
    height = ceil((north - south) / PIXEL_SIZE_M)
    grid = from_origin(west, north, PIXEL_SIZE_M, PIXEL_SIZE_M)
    region = geometry_mask([transform_geom("EPSG:4326", crs, geometry)], (height, width), grid, invert=True)
    if not region.any():
        raise ValueError("La zone est plus petite qu’un pixel de 20 m.")

    tiles: List[TileSpec] = []
    for r0 in range(0, height, max_tile_px):
        th = min(max_tile_px, height - r0)
        for c0 in range(0, width, max_tile_px):
            tw = min(max_tile_px, width - c0)
            tile_region = region[r0:r0 + th, c0:c0 + tw]
            if not tile_region.any():
                continue
            tx0 = west + c0 * PIXEL_SIZE_M
            tx1 = tx0 + tw * PIXEL_SIZE_M
            ty1 = north - r0 * PIXEL_SIZE_M
            ty0 = ty1 - th * PIXEL_SIZE_M
            tbbox = transform_bounds(crs, "EPSG:4326", tx0, ty0, tx1, ty1)
            tiles.append(TileSpec(
                tile_id=f"tile_r{r0}_c{c0}",
                row_off=r0,
                col_off=c0,
                height=th,
                width=tw,
                bbox_wgs84=tbbox,
            ))

    if len(tiles) > max_tiles:
        raise ValueError(f"Emprise trop vaste : {len(tiles)} tuiles requises (maximum {max_tiles}).")

    region_pixels = int(region.sum())
    return {
        "crs": crs,
        "bbox": bbox,
        "width": width,
        "height": height,
        "grid": grid,
        "region": region,
        "tiles": tiles,
        "tile_count": len(tiles),
        "grid_pixels": int(width * height),
        "region_pixels": region_pixels,
        "region_area_ha": round(region_pixels * PIXEL_AREA_HA, 2),
        "estimated_units": len(tiles),
    }


def compute_tile_input_fingerprint(
    geometry: Dict[str, Any],
    crs: str,
    width: int,
    height: int,
    before_year: int,
    after_year: int,
) -> str:
    payload = {
        "geometry": geometry,
        "crs": crs,
        "width": width,
        "height": height,
        "before_year": before_year,
        "after_year": after_year,
        "resolution_m": PIXEL_SIZE_M,
        "thresholds": {"before_ndvi": 0.65, "ndvi_loss": 0.20, "swir_loss": 0.20},
        "version": "1.0",
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()


def analyze_forest_change_tiled(
    geometry: Dict[str, Any],
    before_year: int,
    after_year: int,
    *,
    budget_units: Optional[int] = None,
    max_workers: Optional[int] = None,
    checkpoint_state: Optional[Dict[str, Any]] = None,
    checkpoint_path: Optional[str] = None,
    owner_id: Optional[str] = None,
    project_id: Optional[str] = None,
    mission_id: Optional[str] = None,
    on_progress: Optional[Callable[[Dict[str, Any]], None]] = None,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Run bounded per-tile Sentinel-2 analysis with checkpointing and unified assembly."""
    import numpy as np
    import rasterio as rio
    from PIL import Image
    from pystac_client import Client
    from pystac_client.stac_api_io import StacApiIO
    from rasterio.features import geometry_mask, geometry_window, shapes
    from rasterio.io import MemoryFile
    from rasterio.transform import from_origin
    from rasterio.vrt import WarpedVRT
    from rasterio.warp import Resampling, reproject, transform_bounds, transform_geom
    from rasterio.windows import transform as window_transform

    if not all(type(year) in (int, float) and year == int(year) for year in (before_year, after_year)):
        raise ValueError("Indiquez deux années entières.")
    before_year, after_year = int(before_year), int(after_year)
    if not 2018 <= before_year < after_year <= 2100:
        raise ValueError("Indiquez deux années croissantes à partir de 2018.")

    plan = plan_tiled_grid(geometry)
    tiles: List[TileSpec] = plan["tiles"]

    crs = plan["crs"]
    bbox = plan["bbox"]
    width = plan["width"]
    height = plan["height"]
    grid = plan["grid"]
    region = plan["region"]
    input_fingerprint = compute_tile_input_fingerprint(geometry, crs, width, height, before_year, after_year)

    cp_file = Path(checkpoint_path) if checkpoint_path else None
    if cp_file and cp_file.exists():
        loaded = json.loads(cp_file.read_text(encoding="utf-8"))
        cp_sci_fp = loaded.get("scientific_fingerprint") or loaded.get("input_fingerprint")
        if (
            cp_sci_fp != input_fingerprint
            or (owner_id is not None and loaded.get("owner_id") != owner_id)
            or (project_id is not None and loaded.get("project_id") != project_id)
            or (mission_id is not None and loaded.get("mission_id") != mission_id)
        ):
            raise ValueError("Checkpoint incompatible avec l’empreinte, le propriétaire, le projet ou la mission.")
        state = loaded
    else:
        state = checkpoint_state if checkpoint_state is not None else {}
        cp_sci_fp = state.get("scientific_fingerprint") or state.get("input_fingerprint")
        if cp_sci_fp and cp_sci_fp != input_fingerprint:
            raise ValueError("Checkpoint mémoire incompatible avec les paramètres d’entrée.")
    state["schema_version"] = "1.0"
    state["scientific_fingerprint"] = input_fingerprint
    state["input_fingerprint"] = input_fingerprint
    state["crs"] = crs
    state["width"] = width
    state["height"] = height
    state["before_year"] = before_year
    state["after_year"] = after_year
    state["tile_ids"] = [t.tile_id for t in tiles]
    if owner_id is not None:
        state["owner_id"] = owner_id
    if project_id is not None:
        state["project_id"] = project_id
    if mission_id is not None:
        state["mission_id"] = mission_id
    completed_tiles: Dict[str, Dict[str, Any]] = state.setdefault("completed_tiles", {})

    remaining_tiles = sum(1 for t in tiles if t.tile_id not in completed_tiles)
    if budget_units is not None and remaining_tiles > budget_units:
        raise ValueError(f"Budget insuffisant : {remaining_tiles} unités requises, {budget_units} autorisées.")

    def fetch_year_items(year: int):
        catalog = Client.open(
            "https://earth-search.aws.element84.com/v1",
            stac_io=StacApiIO(timeout=15, max_retries=1),
        )
        items = list(catalog.search(
            method="GET",
            collections=["sentinel-2-l2a"],
            bbox=bbox,
            datetime=f"{year}-08-01/{year}-09-30",
            max_items=100,
        ).items())

        def covers_region(item):
            if not item.bbox:
                return False
            left, bottom, right, top = item.bbox
            return left <= bbox[0] and bottom <= bbox[1] and right >= bbox[2] and top >= bbox[3]

        ordered = sorted(items, key=lambda item: (not covers_region(item), item.properties.get("eo:cloud_cover", 100)))
        selected, seen_dates = [], set()
        for item in ordered[:20]:
            d = item.datetime.date().isoformat()
            if d in seen_dates:
                continue
            seen_dates.add(d)
            selected.append(item)
            if len(selected) == 4:
                break
        if len(selected) < 2:
            raise ValueError(f"{year} : moins de deux dates exploitables.")
        return selected

    # Acquire consistent scene list once across all tiles, or verify against persisted checkpoint scenes
    items_before = fetch_year_items(before_year)
    items_after = fetch_year_items(after_year)
    scenes_before_meta = [{"id": i.id, "date": i.datetime.date().isoformat()} for i in items_before]
    scenes_after_meta = [{"id": i.id, "date": i.datetime.date().isoformat()} for i in items_after]
    if state.get("scenes_before") and state.get("scenes_before") != scenes_before_meta:
        raise ValueError("Reprise incompatible : les scènes Sentinel-2 avant ont changé.")
    if state.get("scenes_after") and state.get("scenes_after") != scenes_after_meta:
        raise ValueError("Reprise incompatible : les scènes Sentinel-2 après ont changé.")
    state["scenes_before"] = scenes_before_meta
    state["scenes_after"] = scenes_after_meta

    def read_tile_band(item, key: str, tile_grid, tw: int, th: int):
        asset = item.assets[key]
        with rio.open(asset.href) as source, WarpedVRT(
            source, crs=crs, transform=tile_grid, width=tw, height=th, resampling=Resampling.nearest,
        ) as vrt:
            raw = vrt.read(1, masked=True).astype("float32").filled(np.nan)
        if key == "scl":
            return raw
        band = asset.extra_fields["raster:bands"][0]
        offset = 0 if item.properties.get("earthsearch:boa_offset_applied") else band.get("offset", 0)
        return raw * band["scale"] + offset

    tiles_from_checkpoint = 0
    tiles_computed_now = 0

    def process_tile(tile: TileSpec) -> Tuple[str, np.ndarray, np.ndarray, np.ndarray, bool]:
        if tile.tile_id in completed_tiles:
            cached = completed_tiles[tile.tile_id]
            return (
                tile.tile_id,
                np.asarray(cached["before_ndvi"], dtype="float32"),
                np.asarray(cached["after_ndvi"], dtype="float32"),
                np.asarray(cached["loss_swir"], dtype="float32"),
                True,
            )

        tile_grid = from_origin(
            grid.c + tile.col_off * PIXEL_SIZE_M,
            grid.f - tile.row_off * PIXEL_SIZE_M,
            PIXEL_SIZE_M,
            PIXEL_SIZE_M,
        )
        tile_region = region[tile.row_off:tile.row_off + tile.height, tile.col_off:tile.col_off + tile.width]

        def tile_composite(items):
            samples = []
            for item in items:
                valid = tile_region & np.isin(read_tile_band(item, "scl", tile_grid, tile.width, tile.height), [4, 5])
                if valid.sum() < 0.70 * tile_region.sum():
                    continue
                red = read_tile_band(item, "red", tile_grid, tile.width, tile.height)
                nir = read_tile_band(item, "nir", tile_grid, tile.width, tile.height)
                swir = read_tile_band(item, "swir22", tile_grid, tile.width, tile.height)
                valid &= (red >= 0) & (nir >= 0) & (swir >= 0) & ((nir + red) > 0.02) & ((nir + swir) > 0.02)
                if valid.sum() < 0.70 * tile_region.sum():
                    continue
                samples.append([
                    np.divide(nir - red, nir + red, where=valid, out=np.full_like(nir, np.nan)),
                    np.divide(nir - swir, nir + swir, where=valid, out=np.full_like(nir, np.nan)),
                ])
            if len(samples) < 2:
                return np.full((2, tile.height, tile.width), np.nan, dtype="float32")
            stack = np.asarray(samples)
            covered = np.isfinite(stack[:, 0]).sum(axis=0) >= 2
            median = np.full(stack.shape[1:], np.nan, dtype=stack.dtype)
            median[:, covered] = np.nanmedian(stack[:, :, covered], axis=0)
            return median

        b = tile_composite(items_before)
        a = tile_composite(items_after)
        loss_swir = b[1] - a[1]
        if cp_file:
            with _checkpoint_lock_for(cp_file):
                completed_tiles[tile.tile_id] = {
                    "before_ndvi": b[0].tolist(),
                    "after_ndvi": a[0].tolist(),
                    "loss_swir": loss_swir.tolist(),
                }
                tmp_file = cp_file.with_name(f"{cp_file.name}.{uuid.uuid4().hex}.tmp")
                tmp_file.write_text(json.dumps(state), encoding="utf-8")
                tmp_file.replace(cp_file)
        else:
            completed_tiles[tile.tile_id] = {
                "before_ndvi": b[0].tolist(),
                "after_ndvi": a[0].tolist(),
                "loss_swir": loss_swir.tolist(),
            }
        return tile.tile_id, b[0], a[0], loss_swir, False

    before_ndvi_full = np.full((height, width), np.nan, dtype="float32")
    after_ndvi_full = np.full((height, width), np.nan, dtype="float32")
    loss_swir_full = np.full((height, width), np.nan, dtype="float32")

    effective_workers = max(1, int(max_workers if max_workers is not None else os.getenv("MTUMISHI_TILED_MAX_WORKERS", "2")))
    with ThreadPoolExecutor(max_workers=effective_workers) as pool:
        for idx, (tile, res) in enumerate(zip(tiles, pool.map(process_tile, tiles)), 1):
            _, b0, a0, ls, from_cp = res
            if from_cp:
                tiles_from_checkpoint += 1
            else:
                tiles_computed_now += 1
            r0, c0 = tile.row_off, tile.col_off
            before_ndvi_full[r0:r0 + tile.height, c0:c0 + tile.width] = b0
            after_ndvi_full[r0:r0 + tile.height, c0:c0 + tile.width] = a0
            loss_swir_full[r0:r0 + tile.height, c0:c0 + tile.width] = ls
            if on_progress:
                on_progress({"tile_id": tile.tile_id, "completed": idx, "total": len(tiles), "from_checkpoint": from_cp})

    valid = region & np.isfinite(before_ndvi_full) & np.isfinite(after_ndvi_full) & np.isfinite(loss_swir_full)
    if not valid.any():
        raise ValueError("Aucun pixel exploitable en commun entre les deux périodes.")

    ndvi_loss = before_ndvi_full - after_ndvi_full
    candidates = valid & (before_ndvi_full >= 0.65) & (ndvi_loss >= 0.20) & (loss_swir_full >= 0.20)

    # Unified vectorization on the assembled mask avoids boundary duplicates across tiles
    features = []
    raster = SimpleNamespace(width=width, height=height, transform=grid)
    for polygon, _ in shapes(candidates.astype("uint8"), mask=candidates, transform=grid):
        window = geometry_window(raster, [polygon])
        rows, cols = window.toslices()
        patch = candidates[rows, cols]
        mask = geometry_mask([polygon], patch.shape, window_transform(window, grid), invert=True) & patch
        features.append({
            "type": "Feature",
            "geometry": transform_geom(crs, "EPSG:4326", polygon, precision=7),
            "properties": {
                "area_ha": round(float(mask.sum()) * PIXEL_AREA_HA, 2),
                "ndvi_loss": round(float(ndvi_loss[rows, cols][mask].mean()), 3),
            },
        })
    features.sort(key=lambda f: f["properties"]["area_ha"], reverse=True)
    for index, feature in enumerate(features, 1):
        feature["properties"]["target_id"] = f"V{index:03d}"

    nodata = -9999
    score = np.where(valid, ndvi_loss, nodata).astype("float32")
    with MemoryFile() as memory:
        with memory.open(
            driver="GTiff", width=width, height=height, count=1, dtype="float32",
            transform=grid, crs=crs, nodata=nodata, compress="deflate",
        ) as dataset:
            dataset.write(score, 1)
        tiff = memory.read()

    x0, y0, x1, y1 = transform_bounds("EPSG:4326", "EPSG:3857", *bbox)
    preview = np.full_like(score, nodata)
    reproject(
        score, preview, src_crs=crs, src_transform=grid, src_nodata=nodata,
        dst_crs="EPSG:3857", dst_transform=from_origin(x0, y1, (x1 - x0) / width, (y1 - y0) / height),
        dst_nodata=nodata, resampling=Resampling.nearest,
    )
    rgba = np.zeros((height, width, 4), dtype="uint8")
    shown = np.isfinite(preview) & (preview > 0)
    rgba[:, :, 0][shown] = 200
    rgba[:, :, 3][shown] = 255
    image = BytesIO()
    Image.fromarray(rgba).save(image, format="PNG", optimize=True)

    region_pixels = int(region.sum())
    valid_pixels = int(valid.sum())
    candidate_area_ha = round(float(candidates.sum()) * PIXEL_AREA_HA, 2)
    stats = {
        "before_year": before_year,
        "after_year": after_year,
        "scenes_before": [{"id": i.id, "date": i.datetime.date().isoformat()} for i in items_before],
        "scenes_after": [{"id": i.id, "date": i.datetime.date().isoformat()} for i in items_after],
        "tiled": True,
        "tile_count": len(tiles),
        "tiles_from_checkpoint": tiles_from_checkpoint,
        "tiles_computed_now": tiles_computed_now,
        "input_fingerprint": input_fingerprint,
        "grid_pixels": int(width * height),
        "region_pixels": region_pixels,
        "valid_pixels": valid_pixels,
        "excluded_pixels": int(region_pixels - valid_pixels),
        "coverage_percent": round(100 * float(valid_pixels / region_pixels), 1),
        "region_area_ha": round(region_pixels * PIXEL_AREA_HA, 2),
        "valid_area_ha": round(valid_pixels * PIXEL_AREA_HA, 2),
        "candidate_area_ha": candidate_area_ha,
        "candidate_ha": candidate_area_ha,
        "candidate_count": len(features),
    }
    return stats, [
        {"kind": "raster_image", "fileName": "baisse-ndvi.png", "sizeBytes": len(image.getvalue()),
         "contentBase64": b64encode(image.getvalue()).decode("ascii"), "bbox": list(bbox)},
        {"kind": "raster_geotiff", "fileName": "variation-ndvi.tif", "sizeBytes": len(tiff),
         "contentBase64": b64encode(tiff).decode("ascii")},
        {"kind": "vector_geojson", "fileName": "zones-candidates.geojson",
         "geojson": {"type": "FeatureCollection", "features": features}},
    ]
