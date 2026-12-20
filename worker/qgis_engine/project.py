"""Portable QgsProject (.qgz) builder with relative paths and ZIP packaging."""
from __future__ import annotations

import json
import re
import zipfile
from pathlib import Path
from typing import Any, Dict

from worker.qgis_engine.layout import build_scientific_layout
from worker.qgis_engine.symbology import apply_vector_style


def create_project_payload(payload: Dict[str, Any], output_dir: Path) -> Dict[str, Any]:
    """Create a self-contained portable QGIS project (.qgz) and ZIP archive."""
    from qgis.core import (
        QgsCoordinateReferenceSystem,
        QgsLayoutExporter,
        QgsProject,
        QgsVectorLayer,
    )
    from qgis.PyQt.QtCore import QSize

    geojson = payload.get("geojson")
    if not isinstance(geojson, dict):
        raise ValueError("Fournissez un objet GeoJSON ('geojson') pour créer le projet QGIS.")

    project_slug = str(payload.get("project_name") or "Etude_GeoCongoAI").replace("/", "_")
    project_slug = re.sub(r"[^a-zA-Z0-9_.-]", "_", project_slug).lstrip(".") or "Etude_GeoCongoAI"
    root = output_dir / project_slug
    for sub in ("vecteurs", "styles", "cartes"):
        (root / sub).mkdir(parents=True, exist_ok=True)

    crs_code = str(payload.get("crs") or "EPSG:4326")
    crs = QgsCoordinateReferenceSystem(crs_code)
    if not crs.isValid():
        raise ValueError(f"Système de coordonnées inconnu : {crs_code}")

    vec_path = root / "vecteurs" / "cibles.geojson"
    vec_path.write_text(json.dumps(geojson), encoding="utf-8")

    project = QgsProject.instance()
    project.clear()
    project.setCrs(crs)
    project.writeEntry("Paths", "/Absolute", False)

    layer = QgsVectorLayer(str(vec_path), str(payload.get("layer_name") or "Couche principale"), "ogr")
    if not layer.isValid():
        raise ValueError("Couche vectorielle invalide pour le projet QGIS.")
    project.addMapLayer(layer)

    style_name = str(payload.get("style_name") or "greenfield")
    qml_path = root / "styles" / f"{style_name}.qml"
    apply_vector_style(layer, style_name, qml_path, payload.get("legend"))

    layout, map_item, _, _ = build_scientific_layout(
        project=project,
        layers=[layer],
        title=str(payload.get("title") or project_slug),
        location=str(payload.get("location") or "RDC"),
        crs_label=crs.authid(),
        stats_text=str(payload.get("stats_text") or f"{layer.featureCount()} entité(s)"),
        page_format=str(payload.get("page_format") or "A4"),
    )
    project.layoutManager().addLayout(layout)

    qgz_path = root / f"{project_slug}.qgz"
    if not project.write(str(qgz_path)):
        raise ValueError("Échec d'écriture du projet .qgz.")

    # Export preview map alongside the project.
    exporter = QgsLayoutExporter(layout)
    pdf_settings = QgsLayoutExporter.PdfExportSettings()
    pdf_settings.dpi = 150
    map_item.invalidateCache()
    layout.refresh()
    pdf_path = root / "cartes" / "carte.pdf"
    png_path = root / "cartes" / "carte.png"
    exporter.exportToPdf(str(pdf_path), pdf_settings)
    exporter.renderPageToImage(0, QSize(), 150).save(str(png_path))

    feature_count = layer.featureCount()
    # Verify portability by clearing and reopening from disk.
    project.clear()
    if not project.read(str(qgz_path)) or len(project.mapLayers()) < 1:
        raise ValueError("Le projet .qgz généré n'a pas pu être relu.")

    manifest = {
        "schema_version": "1.0",
        "project_file": qgz_path.name,
        "crs": crs.authid(),
        "feature_count": feature_count,
        "style": style_name,
    }
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    zip_path = output_dir / f"{project_slug}.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for file_path in sorted(root.rglob("*")):
            if file_path.is_file():
                zf.write(file_path, arcname=f"{project_slug}/{file_path.relative_to(root)}")

    return {
        "project_name": project_slug,
        "qgz_path": str(qgz_path),
        "zip_path": str(zip_path),
        "pdf_path": str(pdf_path),
        "png_path": str(png_path),
        "feature_count": feature_count,
    }
