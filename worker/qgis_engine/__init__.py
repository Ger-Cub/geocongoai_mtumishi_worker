"""Headless PyQGIS processing and cartographic restitution module (Phase 12 bis)."""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from worker.qgis_engine.symbology import PALETTES
from worker.qgis_engine.executor import execute_qgis_operation


def register_qgis_engine_tools(
    mtumishi: Any,
    deliverables: Optional[List[Dict[str, Any]]] = None,
    default_geometry: Optional[Dict[str, Any]] = None,
    archive=None,
) -> None:
    """Register the 8 specialized headless PyQGIS tools on an Mtumishi instance."""
    from geocongoai.mtumishi.tools import GeoTool

    def _with_default_geom(kwargs: Dict[str, Any]) -> Dict[str, Any]:
        payload = dict(kwargs)
        if not payload.get("geojson") and not payload.get("geometry") and default_geometry is not None:
            payload["geojson"] = default_geometry
        return payload

    def _run_and_collect(operation: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        if payload.get("style_name") == "mining.prospectivity":
            payload["style_name"] = "greenfield"
        result = execute_qgis_operation(operation, payload, deliverables=deliverables, archive=archive)
        if deliverables is not None and isinstance(result, dict) and isinstance(result.get("geojson"), dict):
            deliverables.append({
                "name": f"QGIS · {operation}",
                "kind": "geojson",
                "geojson": result["geojson"],
            })
        return result

    mtumishi.register_tool(GeoTool(
        name="qgis_measure_geometry",
        description="Mesure ellipsoïdale WGS84 via PyQGIS : superficie (m², ha, km²), périmètre, longueur de lignes et distance entre sites.",
        parameters={
            "type": "object",
            "properties": {
                "geojson": {"type": "object", "description": "Objet GeoJSON (Geometry, Feature ou FeatureCollection)."},
                "crs": {"type": "string", "description": "SCR source (défaut EPSG:4326)."},
                "target_geometry": {"type": "object", "description": "Géométrie cible optionnelle pour calculer la distance."},
            },
        },
        handler=lambda **kwargs: execute_qgis_operation("measure", _with_default_geom(kwargs)),
    ))

    mtumishi.register_tool(GeoTool(
        name="qgis_validate_geometry",
        description="Contrôle la validité GEOS d'une géométrie et produit optionnellement une copie réparée avec rapport de modification.",
        parameters={
            "type": "object",
            "properties": {
                "geojson": {"type": "object"},
                "crs": {"type": "string"},
                "repair": {"type": "boolean", "description": "Si vrai, produit une copie réparée sans modifier l'original."},
            },
        },
        handler=lambda **kwargs: execute_qgis_operation("validate", _with_default_geom(kwargs)),
    ))

    mtumishi.register_tool(GeoTool(
        name="qgis_clip_layer",
        description="Découpe une couche vectorielle selon un polygone masque via QgsSpatialIndex et recalcule les superficies en hectares.",
        parameters={
            "type": "object",
            "properties": {
                "layer": {"type": "object", "description": "Couche GeoJSON à découper."},
                "mask": {"type": "object", "description": "Polygone masque GeoJSON."},
                "crs": {"type": "string"},
            },
            "required": ["layer", "mask"],
        },
        handler=lambda **kwargs: _run_and_collect("clip", kwargs),
    ))

    mtumishi.register_tool(GeoTool(
        name="qgis_reproject_layer",
        description="Reprojette une couche GeoJSON vers un SCR cible (ex: EPSG:32735, EPSG:4326) ou UTM automatique.",
        parameters={
            "type": "object",
            "properties": {
                "geojson": {"type": "object"},
                "source_crs": {"type": "string"},
                "target_crs": {"type": "string"},
            },
        },
        handler=lambda **kwargs: _run_and_collect("reproject", _with_default_geom(kwargs)),
    ))

    mtumishi.register_tool(GeoTool(
        name="qgis_apply_style",
        description="Applique une symbologie scientifique partagée (landcover, ndvi, ndwi, greenfield, landslide, hydrothermal, flood) et génère le QML.",
        parameters={
            "type": "object",
            "properties": {
                "geojson": {"type": "object"},
                "style_name": {"type": "string", "enum": sorted(PALETTES)},
                "layer_name": {"type": "string"},
            },
            "required": ["style_name"],
        },
        handler=lambda **kwargs: _run_and_collect("apply_style", _with_default_geom(kwargs)),
    ))

    mtumishi.register_tool(GeoTool(
        name="qgis_export_map",
        description="Génère une carte scientifique A4 ou A3 (PDF et PNG) avec titre, légende, échelle, nord et sources via QgsPrintLayout.",
        parameters={
            "type": "object",
            "properties": {
                "geojson": {"type": "object"},
                "title": {"type": "string"},
                "location": {"type": "string"},
                "style_name": {"type": "string", "enum": sorted(PALETTES)},
                "page_format": {"type": "string", "enum": ["A4", "A3"]},
                "crs": {"type": "string"},
            },
        },
        handler=lambda **kwargs: _run_and_collect("export_map", _with_default_geom(kwargs)),
    ))

    mtumishi.register_tool(GeoTool(
        name="qgis_create_project",
        description="Crée un projet QGIS portable (.qgz) en chemins relatifs avec ses couches, styles QML et carte d'aperçu empaquetés en ZIP.",
        parameters={
            "type": "object",
            "properties": {
                "geojson": {"type": "object"},
                "project_name": {"type": "string"},
                "title": {"type": "string"},
                "style_name": {"type": "string", "enum": sorted(PALETTES)},
                "crs": {"type": "string"},
            },
        },
        handler=lambda **kwargs: _run_and_collect("create_project", _with_default_geom(kwargs)),
    ))

    mtumishi.register_tool(GeoTool(
        name="qgis_generate_atlas",
        description="Produit un atlas cartographique PDF multi-pages automatisé via QgsLayoutAtlas pour une couche de couverture.",
        parameters={
            "type": "object",
            "properties": {
                "geojson": {"type": "object"},
                "title": {"type": "string"},
                "style_name": {"type": "string", "enum": sorted(PALETTES)},
                "sort_field": {"type": "string"},
                "max_pages": {"type": "integer"},
                "crs": {"type": "string"},
            },
        },
        handler=lambda **kwargs: _run_and_collect("generate_atlas", _with_default_geom(kwargs)),
    ))
