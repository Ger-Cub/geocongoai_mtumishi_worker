"""Automated QgsLayoutAtlas multi-page cartographic atlas generator."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

from worker.qgis_engine.layout import build_scientific_layout
from worker.qgis_engine.symbology import apply_vector_style

MAX_ATLAS_PAGES = 100


def generate_atlas_payload(payload: Dict[str, Any], output_dir: Path) -> Dict[str, Any]:
    """Generate a multi-page PDF atlas over a GeoJSON coverage layer using QgsLayoutAtlas."""
    from qgis.core import (
        QgsCoordinateReferenceSystem,
        QgsLayoutExporter,
        QgsProject,
        QgsVectorLayer,
    )

    geojson = payload.get("geojson")
    if not isinstance(geojson, dict):
        raise ValueError("Fournissez un objet GeoJSON ('geojson') pour générer l'atlas.")

    max_pages = min(MAX_ATLAS_PAGES, max(1, int(payload.get("max_pages") or 20)))
    crs_code = str(payload.get("crs") or "EPSG:4326")
    crs = QgsCoordinateReferenceSystem(crs_code)
    if not crs.isValid():
        raise ValueError(f"Système de coordonnées inconnu : {crs_code}")

    vec_path = output_dir / "coverage.geojson"
    vec_path.write_text(json.dumps(geojson), encoding="utf-8")

    project = QgsProject.instance()
    project.clear()
    project.setCrs(crs)

    layer = QgsVectorLayer(str(vec_path), str(payload.get("layer_name") or "Couverture"), "ogr")
    if not layer.isValid():
        raise ValueError("Couche de couverture invalide pour l'atlas.")
    total_features = layer.featureCount()
    if total_features == 0:
        raise ValueError("La couche de couverture est vide : aucune page d'atlas à générer.")
    project.addMapLayer(layer)

    style_name = str(payload.get("style_name") or "greenfield")
    qml_path = output_dir / f"{style_name}.qml"
    apply_vector_style(layer, style_name, qml_path, payload.get("legend"))

    layout, map_item, _, _ = build_scientific_layout(
        project=project,
        layers=[layer],
        title=str(payload.get("title") or "Atlas cartographique GeoCongo AI"),
        location=str(payload.get("location") or "RDC"),
        crs_label=crs.authid(),
        stats_text=f"{min(total_features, max_pages)} fiche(s) / {total_features} entité(s)",
        page_format=str(payload.get("page_format") or "A4"),
        layout_name="Atlas",
    )

    atlas = layout.atlas()
    atlas.setEnabled(True)
    atlas.setCoverageLayer(layer)
    atlas.setHideCoverage(False)
    sort_field = str(payload.get("sort_field") or "")
    if sort_field and layer.fields().indexFromName(sort_field) >= 0:
        atlas.setSortFeatures(True)
        atlas.setSortExpression(sort_field)
    if total_features > max_pages:
        # Limit coverage features cleanly using FID subset when exceeding max_pages.
        fids = [str(f.id()) for _, f in zip(range(max_pages), layer.getFeatures())]
        atlas.setFilterFeatures(True)
        atlas.setFilterExpression(f"$id IN ({','.join(fids)})")

    map_item.setAtlasDriven(True)
    map_item.setAtlasMargin(0.15)
    project.layoutManager().addLayout(layout)

    if not atlas.beginRender():
        raise ValueError("Impossible d'initialiser le rendu de l'atlas PyQGIS.")
    page_count = atlas.count()
    atlas_pdf = output_dir / "atlas.pdf"
    exporter = QgsLayoutExporter(layout)
    pdf_settings = QgsLayoutExporter.PdfExportSettings()
    pdf_settings.dpi = int(payload.get("dpi") or 150)

    status, err = exporter.exportToPdf(atlas, str(atlas_pdf), pdf_settings)
    atlas.endRender()
    if status != QgsLayoutExporter.Success:
        raise ValueError(f"Échec de l'export PDF de l'atlas : {err}")

    return {
        "crs": crs.authid(),
        "atlas_pdf_path": str(atlas_pdf),
        "page_count": page_count,
        "total_features": total_features,
    }
