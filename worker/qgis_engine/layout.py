"""Scientific print layout (A4/A3) and PDF/PNG exporter using PyQGIS."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from worker.qgis_engine.symbology import apply_vector_style

PAGE_SIZES_MM: Dict[str, Tuple[float, float]] = {
    "A4": (297.0, 210.0),
    "A3": (420.0, 297.0),
}


def build_scientific_layout(
    project,
    layers: List[Any],
    title: str,
    subtitle: str = "GeoCongo AI / Gundua Engine",
    location: str = "RDC",
    crs_label: str = "EPSG:4326",
    stats_text: str = "",
    methodology: str = "Analyse satellitaire et vectorielle PyQGIS",
    sources: str = "Earth Search • GeoCongo AI",
    limitations: str = "Résultat exploratoire à valider sur le terrain.",
    page_format: str = "A4",
    extent_rect=None,
    layout_name: str = "Carte scientifique",
):
    """Build a QgsPrintLayout with map, scale bar, north indicator, legend, and metadata."""
    from qgis.core import (
        QgsLayoutItemLabel,
        QgsLayoutItemLegend,
        QgsLayoutItemMap,
        QgsLayoutItemPage,
        QgsLayoutItemScaleBar,
        QgsLayoutPoint,
        QgsLayoutSize,
        QgsPrintLayout,
        QgsUnitTypes,
    )
    from qgis.PyQt.QtGui import QColor, QFont

    fmt = page_format.upper()
    if fmt not in PAGE_SIZES_MM:
        raise ValueError(f"Format non pris en charge : {page_format}. Utilisez A4 ou A3.")
    pw, ph = PAGE_SIZES_MM[fmt]
    scale_factor = pw / 297.0

    layout = QgsPrintLayout(project)
    layout.initializeDefaults()
    layout.setName(layout_name)
    page = layout.pageCollection().page(0)
    page.setPageSize(QgsLayoutSize(pw, ph, QgsUnitTypes.LayoutMillimeters))

    def place(item, x: float, y: float, w: float, h: float):
        layout.addLayoutItem(item)
        item.attemptResize(QgsLayoutSize(w * scale_factor, h * scale_factor))
        item.attemptMove(QgsLayoutPoint(x * scale_factor, y * scale_factor))
        return item

    def label(text: str, x: float, y: float, w: float, h: float, size: int, bold: bool = False, color: str = "#153C42"):
        item = QgsLayoutItemLabel(layout)
        item.setText(text)
        item.setFont(QFont("DejaVu Sans", max(7, int(size * scale_factor)), QFont.Bold if bold else QFont.Normal))
        item.setFontColor(QColor(color))
        return place(item, x, y, w, h)

    label(f"{subtitle}   •   {location}", 12, 6, 272, 8, 10, True, "#126351")
    label(title, 12, 15, 275, 13, 18, True)

    map_item = QgsLayoutItemMap(layout)
    map_item.setCrs(project.crs())
    map_item.setKeepLayerSet(True)
    map_item.setLayers(layers)
    map_item.setBackgroundEnabled(True)
    map_item.setBackgroundColor(QColor("#F1F6F4"))
    map_item.setFrameEnabled(True)
    place(map_item, 12, 32, 161, 161)

    if extent_rect is not None and not extent_rect.isEmpty():
        rect = extent_rect
        rect.scale(1.05)
        map_item.zoomToExtent(rect)
    elif layers:
        rect = layers[0].extent()
        for lyr in layers[1:]:
            rect.combineExtentWith(lyr.extent())
        if not rect.isEmpty():
            rect.scale(1.05)
            map_item.zoomToExtent(rect)

    label("N ↑", 18, 35, 18, 9, 12, True)

    scale = QgsLayoutItemScaleBar(layout)
    scale.setLinkedMap(map_item)
    scale.setStyle("Single Box")
    scale.setUnits(QgsUnitTypes.DistanceKilometers)
    scale.setUnitLabel("km")
    scale.setNumberOfSegments(2)
    scale.setNumberOfSegmentsLeft(0)
    scale.setUnitsPerSegment(1)
    place(scale, 182, 72, 60, 12)

    heading = label(title, 182, 32, 105, 14, 15, True, "#126351")
    details = label(stats_text or f"SCR : {crs_label}", 182, 48, 105, 22, 11)

    legend = QgsLayoutItemLegend(layout)
    legend.setLinkedMap(map_item)
    legend.setTitle("LÉGENDE")
    place(legend, 182, 86, 105, 34)

    label("MÉTHODE", 182, 122, 105, 7, 10, True)
    label(f"{methodology}\nSCR : {crs_label}", 182, 130, 105, 28, 10)
    label(limitations, 182, 162, 105, 26, 10, True)
    label(f"Sources : {sources}", 12, 196, 275, 9, 9)

    return layout, map_item, heading, details


def export_map_payload(payload: Dict[str, Any], output_dir: Path) -> Dict[str, Any]:
    """Generate a scientific PDF and PNG map from GeoJSON layers."""
    from qgis.core import (
        QgsCoordinateReferenceSystem,
        QgsLayoutExporter,
        QgsProject,
        QgsVectorLayer,
    )
    from qgis.PyQt.QtCore import QSize

    geojson = payload.get("geojson")
    if not isinstance(geojson, dict):
        raise ValueError("Fournissez un objet GeoJSON ('geojson') pour générer la carte.")

    crs_code = str(payload.get("crs") or "EPSG:4326")
    crs = QgsCoordinateReferenceSystem(crs_code)
    if not crs.isValid():
        raise ValueError(f"Système de coordonnées inconnu : {crs_code}")

    project = QgsProject.instance()
    project.clear()
    project.setCrs(crs)

    vec_path = output_dir / "layer.geojson"
    vec_path.write_text(json.dumps(geojson), encoding="utf-8")
    layer = QgsVectorLayer(str(vec_path), str(payload.get("layer_name") or "Couche d'étude"), "ogr")
    if not layer.isValid():
        raise ValueError("Couche vectorielle invalide pour l'export cartographique.")
    project.addMapLayer(layer)

    style_name = str(payload.get("style_name") or "greenfield")
    qml_path = output_dir / f"{style_name}.qml"
    apply_vector_style(layer, style_name, qml_path, payload.get("legend"))

    layout, map_item, _, _ = build_scientific_layout(
        project=project,
        layers=[layer],
        title=str(payload.get("title") or "Carte scientifique GeoCongo AI"),
        location=str(payload.get("location") or "RDC"),
        crs_label=crs.authid(),
        stats_text=str(payload.get("stats_text") or f"{layer.featureCount()} entité(s)"),
        methodology=str(payload.get("methodology") or "Traitement PyQGIS headless"),
        sources=str(payload.get("sources") or "GeoCongo AI • Gundua Engine"),
        limitations=str(payload.get("limitations") or "Résultat exploratoire à valider sur le terrain."),
        page_format=str(payload.get("page_format") or "A4"),
    )
    project.layoutManager().addLayout(layout)

    exporter = QgsLayoutExporter(layout)
    pdf_settings = QgsLayoutExporter.PdfExportSettings()
    pdf_settings.dpi = int(payload.get("dpi") or 150)

    pdf_path = output_dir / "carte.pdf"
    png_path = output_dir / "carte.png"

    map_item.invalidateCache()
    layout.refresh()
    if exporter.exportToPdf(str(pdf_path), pdf_settings) != QgsLayoutExporter.Success:
        raise ValueError("Échec de l'export PDF PyQGIS.")
    image = exporter.renderPageToImage(0, QSize(), pdf_settings.dpi)
    if image.isNull() or not image.save(str(png_path)):
        raise ValueError("Échec de l'export PNG PyQGIS.")

    return {
        "crs": crs.authid(),
        "page_format": str(payload.get("page_format") or "A4").upper(),
        "pdf_path": str(pdf_path),
        "png_path": str(png_path),
        "qml_path": str(qml_path),
        "feature_count": layer.featureCount(),
    }
