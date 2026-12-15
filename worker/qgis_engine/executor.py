"""Isolated headless PyQGIS subprocess executor and operation dispatcher."""
from __future__ import annotations

import hashlib
import json
import logging
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)

FAST_OPERATIONS = {"measure", "validate", "reproject", "clip", "apply_style"}
RENDER_OPERATIONS = {"export_map", "create_project", "generate_atlas"}


def _file_meta(path_str: Optional[str]) -> Optional[Dict[str, Any]]:
    if not path_str:
        return None
    p = Path(path_str)
    if not p.is_file():
        return None
    data = p.read_bytes()
    return {
        "name": p.name,
        "size_bytes": len(data),
        "sha256": hashlib.sha256(data).hexdigest(),
    }


def _run_in_qgis(operation: str, payload: Dict[str, Any], output_dir: Path) -> Dict[str, Any]:
    # Ensure worker package is importable when invoked via `/usr/bin/python3 -I`.
    worker_root = str(Path(__file__).resolve().parents[2])
    if worker_root not in sys.path:
        sys.path.insert(0, worker_root)

    from qgis.core import QgsApplication

    from worker.qgis_engine.atlas import generate_atlas_payload
    from worker.qgis_engine.layout import export_map_payload
    from worker.qgis_engine.measurements import measure_geometry_payload
    from worker.qgis_engine.project import create_project_payload
    from worker.qgis_engine.reprojection import reproject_layer_payload
    from worker.qgis_engine.symbology import apply_style_payload
    from worker.qgis_engine.vector_processing import clip_layer_payload, validate_vector_payload

    app = QgsApplication([], False)
    app.initQgis()
    try:
        if operation == "measure":
            return measure_geometry_payload(payload)
        if operation == "validate":
            return validate_vector_payload(payload)
        if operation == "clip":
            res = clip_layer_payload(payload, output_dir=output_dir)
            if "gpkg_path" in res:
                res["gpkg_meta"] = _file_meta(res.pop("gpkg_path"))
            return res
        if operation == "reproject":
            res = reproject_layer_payload(payload, output_dir=output_dir)
            if "gpkg_path" in res:
                res["gpkg_meta"] = _file_meta(res.pop("gpkg_path"))
            return res
        if operation == "apply_style":
            res = apply_style_payload(payload, output_dir=output_dir)
            if "qml_path" in res:
                res["qml_meta"] = _file_meta(res.pop("qml_path"))
            return res
        if operation == "export_map":
            res = export_map_payload(payload, output_dir=output_dir)
            for key, meta_key in (("pdf_path", "pdf_meta"), ("png_path", "png_meta"), ("qml_path", "qml_meta")):
                if key in res:
                    res[meta_key] = _file_meta(res.pop(key))
            return res
        if operation == "create_project":
            res = create_project_payload(payload, output_dir=output_dir)
            for key, meta_key in (
                ("qgz_path", "qgz_meta"),
                ("zip_path", "zip_meta"),
                ("pdf_path", "pdf_meta"),
                ("png_path", "png_meta"),
            ):
                if key in res:
                    res[meta_key] = _file_meta(res.pop(key))
            return res
        if operation == "generate_atlas":
            res = generate_atlas_payload(payload, output_dir=output_dir)
            if "atlas_pdf_path" in res:
                res["atlas_pdf_meta"] = _file_meta(res.pop("atlas_pdf_path"))
            return res
        raise ValueError(f"Opération PyQGIS inconnue : {operation}")
    finally:
        app.exitQgis()


def execute_qgis_operation(
    operation: str,
    payload: Dict[str, Any],
    timeout_seconds: Optional[int] = None,
) -> Dict[str, Any]:
    """Run an enumerated PyQGIS operation in an isolated offscreen subprocess."""
    if operation not in FAST_OPERATIONS and operation not in RENDER_OPERATIONS:
        return {"status": "error", "error": f"Opération PyQGIS non autorisée : {operation}"}

    timeout = timeout_seconds or (120 if operation in RENDER_OPERATIONS else 30)
    script = Path(__file__).resolve()
    request_body = {"operation": operation, "payload": payload or {}}

    try:
        with TemporaryDirectory(prefix="mtumishi-qgis-engine-") as workspace:
            process = subprocess.run(
                ["/usr/bin/python3", "-I", str(script)],
                input=json.dumps(request_body, allow_nan=False),
                text=True,
                capture_output=True,
                cwd=workspace,
                env={
                    "PATH": "/usr/bin:/bin",
                    "QT_QPA_PLATFORM": "offscreen",
                    "HOME": workspace,
                    "XDG_RUNTIME_DIR": workspace,
                    "LANG": os.environ.get("LANG", "C.UTF-8"),
                },
                timeout=timeout,
                check=True,
            )
        return json.loads(process.stdout)
    except subprocess.TimeoutExpired:
        return {"status": "error", "error": f"L'opération PyQGIS '{operation}' a dépassé {timeout} secondes."}
    except (OSError, subprocess.CalledProcessError, ValueError):
        logger.exception("Headless PyQGIS operation %s failed", operation)
        return {"status": "error", "error": f"Le moteur PyQGIS headless a échoué pour '{operation}'."}


if __name__ == "__main__":
    try:
        raw = json.load(sys.stdin)
        op = str(raw.get("operation") or "")
        data = raw.get("payload") or {}
        out_dir = Path.cwd() / "artifacts"
        out_dir.mkdir(parents=True, exist_ok=True)
        print(json.dumps(_run_in_qgis(op, data, out_dir), allow_nan=False))
    except ValueError as exc:
        print(json.dumps({"status": "error", "error": str(exc)}, allow_nan=False))
