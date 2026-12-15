"""PyQGIS coordinate reprojection (QgsCoordinateTransform & GeoPackage/GeoJSON export)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from worker.qgis_engine.geometry import (
    normalize_feature_collection,
    qgis_geometry_from_geojson,
    suggest_utm_epsg,
)


def reproject_layer_payload(payload: Dict[str, Any], output_dir: Optional[Path] = None) -> Dict[str, Any]:
    """Reproject a GeoJSON FeatureCollection from source_crs to target_crs (or auto UTM)."""
    from qgis.core import (
        QgsCoordinateReferenceSystem,
        QgsCoordinateTransform,
        QgsFeature,
        QgsProject,
        QgsVectorFileWriter,
        QgsVectorLayer,
    )

    source_crs_code = str(payload.get("source_crs") or "EPSG:4326")
    target_crs_code = payload.get("target_crs")
    data = payload.get("geojson") or payload.get("layer")
    if data is None:
        raise ValueError("Fournissez un objet GeoJSON ('geojson' ou 'layer').")

    fc = normalize_feature_collection(data, crs_code=source_crs_code)
    source_crs = QgsCoordinateReferenceSystem(source_crs_code)
    if not source_crs.isValid():
        raise ValueError(f"Système source inconnu : {source_crs_code}")

    if not target_crs_code:
        if not fc["features"]:
            raise ValueError("Impossible de déduire le système cible sur une couche vide.")
        first_geom = qgis_geometry_from_geojson(fc["features"][0]["geometry"])
        centroid = first_geom.centroid().asPoint()
        if source_crs_code.upper() != "EPSG:4326":
            to_wgs = QgsCoordinateTransform(source_crs, QgsCoordinateReferenceSystem("EPSG:4326"), QgsProject.instance())
            centroid = to_wgs.transform(centroid)
        target_crs_code = suggest_utm_epsg(centroid.x(), centroid.y())

    target_crs = QgsCoordinateReferenceSystem(str(target_crs_code))
    if not target_crs.isValid():
        raise ValueError(f"Système cible inconnu : {target_crs_code}")

    transform = QgsCoordinateTransform(source_crs, target_crs, QgsProject.instance())
    reprojected: List[Dict[str, Any]] = []
    first_type = fc["features"][0]["geometry"]["type"] if fc["features"] else "MultiPolygon"
    layer_geom_type = {
        "Point": "Point",
        "MultiPoint": "MultiPoint",
        "LineString": "LineString",
        "MultiLineString": "MultiLineString",
        "Polygon": "MultiPolygon",
        "MultiPolygon": "MultiPolygon",
    }.get(first_type, "MultiPolygon")
    mem_layer = QgsVectorLayer(f"{layer_geom_type}?crs={target_crs.authid()}", "reprojected", "memory")
    provider = mem_layer.dataProvider()

    for feat in fc["features"]:
        qgeom = qgis_geometry_from_geojson(feat["geometry"])
        if qgeom.isEmpty():
            continue
        qgeom.transform(transform)
        reprojected.append({
            "type": "Feature",
            "geometry": json.loads(qgeom.asJson(15)),
            "properties": dict(feat.get("properties") or {}),
        })
        qf = QgsFeature()
        qf.setGeometry(qgeom)
        provider.addFeatures([qf])

    result: Dict[str, Any] = {
        "source_crs": source_crs.authid(),
        "target_crs": target_crs.authid(),
        "feature_count": len(reprojected),
        "geojson": {"type": "FeatureCollection", "features": reprojected},
    }
    if output_dir is not None and reprojected:
        mem_layer.updateExtents()
        gpkg_path = Path(output_dir) / "reprojected.gpkg"
        opts = QgsVectorFileWriter.SaveVectorOptions()
        opts.driverName = "GPKG"
        opts.layerName = "reprojected"
        status = QgsVectorFileWriter.writeAsVectorFormatV3(
            mem_layer, str(gpkg_path), QgsProject.instance().transformContext(), opts
        )
        if status[0] != QgsVectorFileWriter.NoError:
            raise ValueError(f"Échec écriture GeoPackage : {status[1]}")
        result["gpkg_path"] = str(gpkg_path)
    return result
