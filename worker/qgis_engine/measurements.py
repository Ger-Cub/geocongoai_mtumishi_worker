"""Ellipsoidal PyQGIS measurements: area (m2, ha, km2), perimeter, length, and distances."""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional

from worker.qgis_engine.geometry import normalize_feature_collection, qgis_geometry_from_geojson


def _make_distance_area(crs_code: str):
    from qgis.core import QgsCoordinateReferenceSystem, QgsCoordinateTransformContext, QgsDistanceArea

    crs = QgsCoordinateReferenceSystem(crs_code)
    if not crs.isValid():
        raise ValueError(f"Système de coordonnées inconnu : {crs_code}")
    da = QgsDistanceArea()
    da.setSourceCrs(crs, QgsCoordinateTransformContext())
    da.setEllipsoid("WGS84")
    return da


def measure_geometry_payload(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Measure areas, perimeters, lengths, cumulative totals, and optional pairwise distances."""
    crs_code = str(payload.get("crs") or "EPSG:4326")
    data = payload.get("geojson") or payload.get("geometry")
    if data is None:
        raise ValueError("Fournissez un objet GeoJSON ('geojson' ou 'geometry').")
    fc = normalize_feature_collection(data, crs_code=crs_code)
    da = _make_distance_area(crs_code)

    results: List[Dict[str, Any]] = []
    total_area_m2 = 0.0
    total_perimeter_m = 0.0
    total_length_m = 0.0

    qgs_geoms = []
    for idx, feat in enumerate(fc["features"]):
        geom_dict = feat["geometry"]
        qgeom = qgis_geometry_from_geojson(geom_dict)
        if qgeom.isEmpty():
            raise ValueError(f"La géométrie à l'index {idx} est vide.")
        gtype = geom_dict["type"]
        entry: Dict[str, Any] = {"index": idx, "type": gtype, "properties": feat.get("properties") or {}}

        if gtype in ("Polygon", "MultiPolygon"):
            if not qgeom.isGeosValid():
                raise ValueError(f"Polygone invalide à l'index {idx}. Utilisez la validation géométrique.")
            area_m2 = abs(float(da.measureArea(qgeom)))
            perimeter_m = abs(float(da.measurePerimeter(qgeom)))
            if not (math.isfinite(area_m2) and math.isfinite(perimeter_m)):
                raise ValueError("Mesure non finie.")
            total_area_m2 += area_m2
            total_perimeter_m += perimeter_m
            entry.update({
                "area_m2": round(area_m2, 3),
                "area_ha": round(area_m2 / 10_000.0, 4),
                "area_km2": round(area_m2 / 1_000_000.0, 6),
                "perimeter_m": round(perimeter_m, 3),
                "perimeter_km": round(perimeter_m / 1_000.0, 4),
            })
        elif gtype in ("LineString", "MultiLineString"):
            length_m = abs(float(da.measureLength(qgeom)))
            if not math.isfinite(length_m):
                raise ValueError("Longueur non finie.")
            total_length_m += length_m
            entry.update({
                "length_m": round(length_m, 3),
                "length_km": round(length_m / 1_000.0, 4),
            })
        else:
            pt = qgeom.asPoint() if gtype == "Point" else qgeom.centroid().asPoint()
            entry.update({"x": pt.x(), "y": pt.y()})

        qgs_geoms.append(qgeom)
        results.append(entry)

    # Optional distance between two sites or from each feature to a reference geometry.
    distances_m: List[Dict[str, Any]] = []
    target = payload.get("target_geometry")
    if target is not None:
        target_fc = normalize_feature_collection(target, crs_code=crs_code)
        target_geom = qgis_geometry_from_geojson(target_fc["features"][0]["geometry"])
        for idx, qgeom in enumerate(qgs_geoms):
            p1 = qgeom.nearestPoint(target_geom).asPoint()
            p2 = target_geom.nearestPoint(qgeom).asPoint()
            d_m = abs(float(da.measureLine(p1, p2)))
            distances_m.append({
                "feature_index": idx,
                "distance_m": round(d_m, 3),
                "distance_km": round(d_m / 1_000.0, 4),
            })
    elif len(qgs_geoms) == 2 and payload.get("measure_distance", True):
        p1 = qgs_geoms[0].nearestPoint(qgs_geoms[1]).asPoint()
        p2 = qgs_geoms[1].nearestPoint(qgs_geoms[0]).asPoint()
        d_m = abs(float(da.measureLine(p1, p2)))
        distances_m.append({
            "from_index": 0,
            "to_index": 1,
            "distance_m": round(d_m, 3),
            "distance_km": round(d_m / 1_000.0, 4),
        })

    summary: Dict[str, Any] = {
        "crs": crs_code,
        "ellipsoid": "WGS84",
        "feature_count": len(results),
        "features": results,
    }
    if total_area_m2 > 0:
        summary.update({
            "total_area_m2": round(total_area_m2, 3),
            "total_area_ha": round(total_area_m2 / 10_000.0, 4),
            "total_area_km2": round(total_area_m2 / 1_000_000.0, 6),
            "total_perimeter_m": round(total_perimeter_m, 3),
        })
    if total_length_m > 0:
        summary.update({
            "total_length_m": round(total_length_m, 3),
            "total_length_km": round(total_length_m / 1_000.0, 4),
        })
    if distances_m:
        summary["distances"] = distances_m
    return summary
