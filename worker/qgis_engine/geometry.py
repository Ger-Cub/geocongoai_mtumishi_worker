"""GeoJSON and CRS validation helpers for headless PyQGIS operations."""
from __future__ import annotations

import math
from typing import Any, Dict, Iterable, List, Tuple

MAX_FEATURES = 5_000
MAX_VERTICES = 100_000
MAX_RINGS = 100


def _check_point(point: Any) -> Tuple[float, float]:
    if not isinstance(point, (list, tuple)) or len(point) < 2:
        raise ValueError("Chaque position doit contenir au moins deux coordonnées [x, y].")
    x, y = point[0], point[1]
    if type(x) not in (int, float) or type(y) not in (int, float):
        raise ValueError("Les coordonnées doivent être numériques.")
    if not (math.isfinite(x) and math.isfinite(y)):
        raise ValueError("Coordonnée non finie détectée.")
    return float(x), float(y)


def _count_ring(ring: Any, crs_code: str) -> int:
    if not isinstance(ring, (list, tuple)) or len(ring) < 4 or list(ring[0][:2]) != list(ring[-1][:2]):
        raise ValueError("Chaque anneau de polygone doit être fermé et contenir au moins 4 positions.")
    for pt in ring:
        x, y = _check_point(pt)
        if crs_code.upper() == "EPSG:4326" and (not -180.0 <= x <= 180.0 or not -90.0 <= y <= 90.0):
            raise ValueError("Coordonnée hors des limites EPSG:4326.")
    return len(ring)


def validate_geojson_geometry(geometry: Any, crs_code: str = "EPSG:4326") -> Dict[str, Any]:
    """Validate a GeoJSON Geometry dict and enforce vertex/finite bounds."""
    if not isinstance(geometry, dict):
        raise ValueError("La géométrie doit être un objet GeoJSON.")
    gtype = geometry.get("type")
    coords = geometry.get("coordinates")
    vertices = 0

    if gtype == "Point":
        x, y = _check_point(coords)
        if crs_code.upper() == "EPSG:4326" and (not -180.0 <= x <= 180.0 or not -90.0 <= y <= 90.0):
            raise ValueError("Coordonnée hors des limites EPSG:4326.")
        vertices = 1
    elif gtype == "MultiPoint":
        if not isinstance(coords, list) or not coords:
            raise ValueError("MultiPoint vide ou invalide.")
        for pt in coords:
            x, y = _check_point(pt)
            if crs_code.upper() == "EPSG:4326" and (not -180.0 <= x <= 180.0 or not -90.0 <= y <= 90.0):
                raise ValueError("Coordonnée hors des limites EPSG:4326.")
            vertices += 1
    elif gtype == "LineString":
        if not isinstance(coords, list) or len(coords) < 2:
            raise ValueError("LineString doit contenir au moins 2 positions.")
        for pt in coords:
            x, y = _check_point(pt)
            if crs_code.upper() == "EPSG:4326" and (not -180.0 <= x <= 180.0 or not -90.0 <= y <= 90.0):
                raise ValueError("Coordonnée hors des limites EPSG:4326.")
            vertices += 1
    elif gtype == "MultiLineString":
        if not isinstance(coords, list) or not coords:
            raise ValueError("MultiLineString vide ou invalide.")
        for line in coords:
            if not isinstance(line, list) or len(line) < 2:
                raise ValueError("Chaque ligne doit contenir au moins 2 positions.")
            for pt in line:
                _check_point(pt)
                vertices += 1
    elif gtype == "Polygon":
        if not isinstance(coords, list) or not coords or len(coords) > MAX_RINGS:
            raise ValueError("Le polygone doit contenir entre 1 et 100 anneaux.")
        for ring in coords:
            vertices += _count_ring(ring, crs_code)
    elif gtype == "MultiPolygon":
        if not isinstance(coords, list) or not coords:
            raise ValueError("MultiPolygon vide ou invalide.")
        for poly in coords:
            if not isinstance(poly, list) or not poly or len(poly) > MAX_RINGS:
                raise ValueError("Chaque polygone du MultiPolygon doit contenir entre 1 et 100 anneaux.")
            for ring in poly:
                vertices += _count_ring(ring, crs_code)
    else:
        raise ValueError(f"Type de géométrie non pris en charge : {gtype!r}.")

    if vertices > MAX_VERTICES:
        raise ValueError(f"La géométrie dépasse la limite de {MAX_VERTICES} sommets.")
    return geometry


def normalize_feature_collection(data: Any, crs_code: str = "EPSG:4326") -> Dict[str, Any]:
    """Normalize a GeoJSON Geometry, Feature, or FeatureCollection into a validated FeatureCollection."""
    if not isinstance(data, dict):
        raise ValueError("Les données vectorielles doivent être un objet GeoJSON.")
    kind = data.get("type")
    if kind == "FeatureCollection":
        features = data.get("features")
        if not isinstance(features, list):
            raise ValueError("FeatureCollection sans liste 'features'.")
        if len(features) > MAX_FEATURES:
            raise ValueError(f"La couche dépasse {MAX_FEATURES} entités.")
        out: List[Dict[str, Any]] = []
        for idx, feat in enumerate(features):
            if not isinstance(feat, dict) or feat.get("type") != "Feature":
                raise ValueError(f"Entité invalide à l'index {idx}.")
            geom = validate_geojson_geometry(feat.get("geometry"), crs_code=crs_code)
            props = dict(feat.get("properties") or {})
            out.append({"type": "Feature", "geometry": geom, "properties": props})
        return {"type": "FeatureCollection", "features": out}
    if kind == "Feature":
        geom = validate_geojson_geometry(data.get("geometry"), crs_code=crs_code)
        return {
            "type": "FeatureCollection",
            "features": [{"type": "Feature", "geometry": geom, "properties": dict(data.get("properties") or {})}],
        }
    geom = validate_geojson_geometry(data, crs_code=crs_code)
    return {"type": "FeatureCollection", "features": [{"type": "Feature", "geometry": geom, "properties": {}}]}


def suggest_utm_epsg(lon: float, lat: float) -> str:
    """Return the WGS84 UTM EPSG code for a given longitude and latitude."""
    if not (-180.0 <= lon <= 180.0 and -80.0 <= lat <= 84.0):
        raise ValueError("Coordonnées hors de la plage UTM (80° S à 84° N).")
    zone = min(60, max(1, int((lon + 180.0) // 6.0) + 1))
    return f"EPSG:{32600 + zone if lat >= 0 else 32700 + zone}"


def qgis_geometry_from_geojson(geojson_geom: Dict[str, Any]):
    """Convert a GeoJSON geometry dict into a PyQGIS QgsGeometry."""
    from qgis.core import QgsGeometry, QgsPointXY

    gtype = geojson_geom["type"]
    coords = geojson_geom["coordinates"]
    if gtype == "Point":
        return QgsGeometry.fromPointXY(QgsPointXY(coords[0], coords[1]))
    if gtype == "MultiPoint":
        return QgsGeometry.fromMultiPointXY([QgsPointXY(p[0], p[1]) for p in coords])
    if gtype == "LineString":
        return QgsGeometry.fromPolylineXY([QgsPointXY(p[0], p[1]) for p in coords])
    if gtype == "MultiLineString":
        return QgsGeometry.fromMultiPolylineXY([[QgsPointXY(p[0], p[1]) for p in line] for line in coords])
    if gtype == "Polygon":
        return QgsGeometry.fromPolygonXY([[QgsPointXY(p[0], p[1]) for p in ring] for ring in coords])
    if gtype == "MultiPolygon":
        return QgsGeometry.fromMultiPolygonXY(
            [[[QgsPointXY(p[0], p[1]) for p in ring] for ring in poly] for poly in coords]
        )
    raise ValueError(f"Type de géométrie non pris en charge : {gtype}")
