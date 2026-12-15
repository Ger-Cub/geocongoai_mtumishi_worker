"""PyQGIS vector geometry validation, non-destructive repair, and spatial clipping."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from worker.qgis_engine.geometry import normalize_feature_collection, qgis_geometry_from_geojson


def validate_vector_payload(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Validate geometries with GEOS and optionally return a repaired copy with a change report."""
    crs_code = str(payload.get("crs") or "EPSG:4326")
    repair = bool(payload.get("repair", False))
    data = payload.get("geojson") or payload.get("geometry")
    if data is None:
        raise ValueError("Fournissez un objet GeoJSON ('geojson' ou 'geometry').")
    fc = normalize_feature_collection(data, crs_code=crs_code)

    report: List[Dict[str, Any]] = []
    repaired_features: List[Dict[str, Any]] = []
    valid_count = 0
    invalid_count = 0
    repaired_count = 0

    for idx, feat in enumerate(fc["features"]):
        qgeom = qgis_geometry_from_geojson(feat["geometry"])
        is_empty = qgeom.isEmpty()
        is_valid = (not is_empty) and bool(qgeom.isGeosValid())
        errors = [] if is_valid else [err.what() for err in qgeom.validateGeometry()]

        entry: Dict[str, Any] = {
            "index": idx,
            "is_empty": is_empty,
            "is_valid": is_valid,
            "errors": errors,
        }
        if is_valid:
            valid_count += 1
            repaired_features.append(feat)
        else:
            invalid_count += 1
            if repair and not is_empty:
                fixed = qgeom.makeValid()
                fixed_valid = (not fixed.isEmpty()) and bool(fixed.isGeosValid())
                entry["repaired"] = fixed_valid
                entry["repaired_type"] = fixed.wkbType()
                if fixed_valid:
                    repaired_count += 1
                    repaired_features.append({
                        "type": "Feature",
                        "geometry": json.loads(fixed.asJson(15)),
                        "properties": {**dict(feat.get("properties") or {}), "_repaired": True},
                    })
        report.append(entry)

    out: Dict[str, Any] = {
        "crs": crs_code,
        "feature_count": len(fc["features"]),
        "valid_count": valid_count,
        "invalid_count": invalid_count,
        "report": report,
    }
    if repair:
        out["repaired_count"] = repaired_count
        out["repaired_geojson"] = {"type": "FeatureCollection", "features": repaired_features}
    return out


def clip_layer_payload(payload: Dict[str, Any], output_dir: Optional[Path] = None) -> Dict[str, Any]:
    """Clip a vector FeatureCollection by a mask geometry using QgsSpatialIndex + intersection."""
    from qgis.core import (
        QgsCoordinateReferenceSystem,
        QgsCoordinateTransformContext,
        QgsDistanceArea,
        QgsFeature,
        QgsField,
        QgsProject,
        QgsSpatialIndex,
        QgsVectorFileWriter,
        QgsVectorLayer,
    )
    from qgis.PyQt.QtCore import QVariant

    crs_code = str(payload.get("crs") or "EPSG:4326")
    layer_data = payload.get("layer") or payload.get("geojson")
    mask_data = payload.get("mask") or payload.get("clip_geometry")
    if layer_data is None or mask_data is None:
        raise ValueError("Fournissez 'layer' et 'mask' pour le découpage.")

    layer_fc = normalize_feature_collection(layer_data, crs_code=crs_code)
    mask_fc = normalize_feature_collection(mask_data, crs_code=crs_code)
    if not mask_fc["features"]:
        raise ValueError("Le masque de découpage est vide.")

    mask_geom = qgis_geometry_from_geojson(mask_fc["features"][0]["geometry"])
    for extra in mask_fc["features"][1:]:
        mask_geom = mask_geom.combine(qgis_geometry_from_geojson(extra["geometry"]))
    if mask_geom.isEmpty() or not mask_geom.isGeosValid():
        raise ValueError("La géométrie de découpage est invalide ou vide.")

    crs = QgsCoordinateReferenceSystem(crs_code)
    da = QgsDistanceArea()
    da.setSourceCrs(crs, QgsCoordinateTransformContext())
    da.setEllipsoid("WGS84")

    # Index source geometries directly in QgsSpatialIndex.
    index = QgsSpatialIndex()
    geoms_by_id: Dict[int, Any] = {}
    props_by_id: Dict[int, Dict[str, Any]] = {}
    for idx, feat in enumerate(layer_fc["features"]):
        qgeom = qgis_geometry_from_geojson(feat["geometry"])
        if qgeom.isEmpty():
            continue
        fid = idx + 1
        qf = QgsFeature()
        qf.setId(fid)
        qf.setGeometry(qgeom)
        index.addFeature(qf)
        geoms_by_id[fid] = qgeom
        props_by_id[fid] = dict(feat.get("properties") or {})

    candidate_ids = set(index.intersects(mask_geom.boundingBox()))

    clipped_features: List[Dict[str, Any]] = []
    total_area_ha = 0.0
    out_layer = QgsVectorLayer(f"MultiPolygon?crs={crs_code}", "decoupe", "memory")
    out_provider = out_layer.dataProvider()
    out_provider.addAttributes([QgsField("src_idx", QVariant.Int), QgsField("clip_ha", QVariant.Double)])
    out_layer.updateFields()

    for fid in sorted(candidate_ids):
        cut = geoms_by_id[fid].intersection(mask_geom)
        if cut.isEmpty():
            continue
        # Ignore point/line-only touches when clipping polygons.
        area_m2 = abs(float(da.measureArea(cut)))
        if area_m2 <= 0:
            continue
        area_ha = area_m2 / 10_000.0
        total_area_ha += area_ha
        props = {**props_by_id.get(fid, {}), "clip_ha": round(area_ha, 4)}
        clipped_features.append({
            "type": "Feature",
            "geometry": json.loads(cut.asJson(15)),
            "properties": props,
        })
        if output_dir is not None:
            cut_multi = cut
            cut_multi.convertToMultiType()
            item = QgsFeature(out_layer.fields())
            item.setGeometry(cut_multi)
            item.setAttributes([fid, round(area_ha, 4)])
            out_provider.addFeatures([item])

    result: Dict[str, Any] = {
        "crs": crs_code,
        "clipped_count": len(clipped_features),
        "total_clip_ha": round(total_area_ha, 4),
        "geojson": {"type": "FeatureCollection", "features": clipped_features},
    }
    if output_dir is not None and clipped_features:
        out_layer.updateExtents()
        gpkg_path = Path(output_dir) / "decoupe.gpkg"
        opts = QgsVectorFileWriter.SaveVectorOptions()
        opts.driverName = "GPKG"
        opts.layerName = "decoupe"
        status = QgsVectorFileWriter.writeAsVectorFormatV3(
            out_layer, str(gpkg_path), QgsProject.instance().transformContext(), opts
        )
        if status[0] != QgsVectorFileWriter.NoError:
            raise ValueError(f"Échec écriture GeoPackage : {status[1]}")
        result["gpkg_path"] = str(gpkg_path)
    return result
