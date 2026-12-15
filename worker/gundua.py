"""Attach local SDK artifacts to a single worker invocation, outside model context."""
import json
from base64 import b64encode
from pathlib import Path
from tempfile import TemporaryDirectory

from geocongoai import gundua_engine
from geocongoai.mtumishi.tools import GeoTool


def register_gundua(agent, deliverables, archive=None):
    registry = getattr(agent, "registry", None)
    if registry is None:
        return
    registry._tools.pop("ia_prithvi_predict", None)
    name = "gundua_analyse_deterministe"
    tool = registry._tools.get(name)
    if not tool:
        return
    if not hasattr(gundua_engine, "analyze_local"):
        # A worker still pinned to the legacy wheel must not fall back to the old HTTP service.
        registry._tools.pop(name)
        return

    def run(analysis_type, bbox, datetime=None, months=3):
        with TemporaryDirectory(prefix="mtumishi-") as root:
            result = gundua_engine.analyze_local(analysis_type, bbox, datetime, months, output_dir=root)
            if result.get("status") != "success" or result.get("error") or not result.get("valid"):
                raise ValueError("Aucun résultat Gundua vérifié")
            folder = Path(result.pop("directory"))
            files = result["files"]
            required = gundua_engine.study_catalog()[result["study"]]["required_files"]
            if not set(required) <= set(files):
                raise ValueError("Livrables Gundua incomplets")
            from geocongoai.gundua_engine.manifest import validate
            manifest = json.loads((folder / "manifest.json").read_text(encoding="utf8"))
            if manifest != json.loads(json.dumps({k: v for k, v in result.items() if k != "status"})):
                raise ValueError("Manifeste différent du résultat")
            validate(folder, manifest)
            artifacts = []
            for filename in files:
                content = (folder / filename).read_bytes()
                if not content:
                    raise ValueError("Fichier Gundua vide")
                artifact = dict(kind="file", fileName=filename, name=filename,
                                analysisType=result["study"], sizeBytes=len(content),
                                contentBase64=b64encode(content).decode("ascii"))
                if filename.endswith(".geojson"):
                    collection = json.loads(content)
                    if collection["type"] != "FeatureCollection" or len(collection["features"]) != result["vector"]["count"]:
                        raise ValueError("Couche vectorielle Gundua incohérente")
                    artifact.pop("contentBase64")
                    artifact.update(kind="vector_geojson", geojson=collection, crs="EPSG:4326")
                elif filename == "preview.png":
                    artifact.update(kind="raster_image", name=result["title"], bbox=result["bbox"],
                                    legend=result["legend"])
                elif filename.endswith(".tif"):
                    artifact.update(kind="raster_geotiff")
                artifacts.append(artifact)
            if archive:
                try:
                    result["laboratory"] = {"state": "ready", "version": archive(folder, manifest)}
                except Exception:
                    # Keep the scientific result downloadable, never expose signed URLs in errors.
                    result["laboratory"] = {"state": "unconfirmed", "warning": "Sauvegarde non confirmée. Téléchargez les fichiers."}
            deliverables.extend(artifacts)
            return result

    agent.register_tool(GeoTool(name=name, description=tool.description, parameters=tool.parameters, handler=run))
