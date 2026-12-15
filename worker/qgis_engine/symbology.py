"""Shared scientific legend definitions (Web JSON <-> PyQGIS QML) and style application."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

STYLES_DIR = Path(__file__).with_name("styles")

PALETTES: Dict[str, Dict[str, Any]] = {
    "landcover": {
        "title": "Occupation du sol",
        "kind": "categorized",
        "field": "class",
        "classes": [
            {"value": "water", "label": "Eau probable", "color": "#2B83BA"},
            {"value": "dense_vegetation", "label": "Végétation dense", "color": "#1A9641"},
            {"value": "open_vegetation", "label": "Végétation ouverte", "color": "#A6D96A"},
            {"value": "built_bare", "label": "Bâti ou sol nu", "color": "#FDAE61"},
            {"value": "mixed", "label": "Surface mixte", "color": "#D9D9D9"},
        ],
    },
    "ndvi": {
        "title": "NDVI",
        "kind": "graduated",
        "field": "ndvi",
        "classes": [
            {"min": -1.0, "max": 0.1, "label": "< 0,10 (Eau / Nu)", "color": "#8C510A"},
            {"min": 0.1, "max": 0.3, "label": "0,10 – 0,30", "color": "#DFC27D"},
            {"min": 0.3, "max": 0.55, "label": "0,30 – 0,55", "color": "#80CDC1"},
            {"min": 0.55, "max": 1.0, "label": ">= 0,55 (Dense)", "color": "#01665E"},
        ],
    },
    "ndwi": {
        "title": "NDWI",
        "kind": "graduated",
        "field": "ndwi",
        "classes": [
            {"min": -1.0, "max": 0.0, "label": "< 0,00", "color": "#F7FBFF"},
            {"min": 0.0, "max": 0.1, "label": "0,00 – 0,10", "color": "#6BAED6"},
            {"min": 0.1, "max": 1.0, "label": ">= 0,10 (Eau)", "color": "#08519C"},
        ],
    },
    "greenfield": {
        "title": "Prospectivité minérale",
        "kind": "graduated",
        "field": "score_moyen",
        "classes": [
            {"min": 0.0, "max": 0.35, "label": "Faible (< 0,35)", "color": "#2C7BB6"},
            {"min": 0.35, "max": 0.55, "label": "Modérée (0,35 – 0,55)", "color": "#00CCBC"},
            {"min": 0.55, "max": 0.75, "label": "Forte (0,55 – 0,75)", "color": "#FFFFBF"},
            {"min": 0.75, "max": 1.0, "label": "Très forte (>= 0,75)", "color": "#D7191C"},
        ],
    },
    "landslide": {
        "title": "Susceptibilité aux glissements",
        "kind": "graduated",
        "field": "susceptibility",
        "classes": [
            {"min": 0.0, "max": 0.33, "label": "Faible", "color": "#1A9641"},
            {"min": 0.33, "max": 0.66, "label": "Modérée", "color": "#FDAE61"},
            {"min": 0.66, "max": 1.0, "label": "Élevée", "color": "#D7191C"},
        ],
    },
    "hydrothermal": {
        "title": "Altération hydrothermale",
        "kind": "graduated",
        "field": "alteration",
        "classes": [
            {"min": 0.0, "max": 0.4, "label": "Fond", "color": "#FEE0D2"},
            {"min": 0.4, "max": 0.7, "label": "Modérée", "color": "#FC9272"},
            {"min": 0.7, "max": 1.0, "label": "Forte", "color": "#DE2D26"},
        ],
    },
    "flood": {
        "title": "Inondation",
        "kind": "graduated",
        "field": "flood_index",
        "classes": [
            {"min": 0.0, "max": 0.3, "label": "Faible", "color": "#DEEBF7"},
            {"min": 0.3, "max": 0.6, "label": "Modérée", "color": "#9ECAE1"},
            {"min": 0.6, "max": 1.0, "label": "Élevée", "color": "#08519C"},
        ],
    },
}


def get_legend_definition(style_name: str, custom_legend: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Return a validated shared legend JSON definition."""
    if custom_legend is not None:
        if not isinstance(custom_legend, dict) or not isinstance(custom_legend.get("classes"), list):
            raise ValueError("La légende personnalisée doit contenir une liste 'classes'.")
        return custom_legend
    key = style_name.strip().lower()
    if key not in PALETTES:
        raise ValueError(f"Palette inconnue : {style_name}. Palettes disponibles : {', '.join(sorted(PALETTES))}.")
    return PALETTES[key]


def apply_vector_style(layer, style_name: str, qml_out: Path, custom_legend: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Apply a categorized, graduated, or simple PyQGIS renderer to a vector layer and save QML."""
    from qgis.core import (
        QgsCategorizedSymbolRenderer,
        QgsFillSymbol,
        QgsGraduatedSymbolRenderer,
        QgsRendererCategory,
        QgsRendererRange,
        QgsSingleSymbolRenderer,
    )
    from qgis.PyQt.QtGui import QColor

    legend = get_legend_definition(style_name, custom_legend)
    field_name = str(legend.get("field") or "")
    kind = str(legend.get("kind") or "graduated")
    has_field = bool(field_name) and layer.fields().indexFromName(field_name) >= 0

    if has_field and kind == "categorized":
        categories = []
        for cls in legend["classes"]:
            sym = QgsFillSymbol.createSimple({
                "color": cls["color"],
                "outline_color": "#153C42",
                "outline_width": "0.26",
            })
            categories.append(QgsRendererCategory(cls["value"], sym, str(cls.get("label", cls["value"]))))
        layer.setRenderer(QgsCategorizedSymbolRenderer(field_name, categories))
    elif has_field and kind == "graduated":
        ranges = []
        for cls in legend["classes"]:
            sym = QgsFillSymbol.createSimple({
                "color": cls["color"],
                "outline_color": "#153C42",
                "outline_width": "0.26",
            })
            ranges.append(QgsRendererRange(float(cls["min"]), float(cls["max"]), sym, str(cls.get("label", ""))))
        layer.setRenderer(QgsGraduatedSymbolRenderer(field_name, ranges))
    else:
        first_color = legend["classes"][0]["color"] if legend.get("classes") else "#126351"
        sym = QgsFillSymbol.createSimple({
            "color": first_color,
            "outline_color": "#153C42",
            "outline_width": "0.26",
        })
        sym.setColor(QColor(first_color))
        layer.setRenderer(QgsSingleSymbolRenderer(sym))

    msg, ok = layer.saveNamedStyle(str(qml_out))
    if not ok:
        raise ValueError(f"Échec sauvegarde style QML : {msg}")
    return {"style_name": style_name, "legend": legend, "qml_path": str(qml_out)}


def apply_style_payload(payload: Dict[str, Any], output_dir: Path) -> Dict[str, Any]:
    """Load GeoJSON into a PyQGIS layer, apply style, save QML and reload to verify."""
    from qgis.core import QgsVectorLayer

    style_name = str(payload.get("style_name") or "greenfield")
    geojson = payload.get("geojson")
    if not isinstance(geojson, dict):
        raise ValueError("Fournissez un GeoJSON à styliser.")
    src_path = output_dir / "styled_input.geojson"
    src_path.write_text(json.dumps(geojson), encoding="utf-8")
    layer = QgsVectorLayer(str(src_path), str(payload.get("layer_name") or style_name), "ogr")
    if not layer.isValid():
        raise ValueError("Couche vectorielle invalide pour l'application du style.")
    qml_path = output_dir / f"{style_name}.qml"
    info = apply_vector_style(layer, style_name, qml_path, payload.get("legend"))
    _, reloaded = layer.loadNamedStyle(str(qml_path))
    if not reloaded:
        raise ValueError("Le style QML généré n'a pas pu être rechargé.")
    info["qml_content"] = qml_path.read_text(encoding="utf-8")
    return info
