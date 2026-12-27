"""Copernicus surface derivatives and descriptive overlay on Gundua targets."""
from base64 import b64encode
import json
import logging
from worker.laboratory import offload_inline_exports

log = logging.getLogger(__name__)


def derivatives(z, spacing=30):
    import numpy as np
    # Rows go south. Aspect = downslope azimuth clockwise from true grid north.
    south, east = np.gradient(z.astype("float64"), spacing)
    slope = np.degrees(np.arctan(np.hypot(east, south)))
    aspect = np.arctan2(-east, south) % (2*np.pi)
    angle = np.radians(slope)
    shade = np.clip((np.cos(angle) + np.sin(angle)*np.cos(np.radians(315)-aspect))
                    / np.sqrt(2), 0, 1)
    return slope, np.where(slope > 1e-6, np.degrees(aspect), np.nan), shade


def terrain(bbox, targets=None):
    import numpy as np
    import rasterio as rio
    from rasterio.io import MemoryFile
    from rasterio.features import geometry_mask
    from rasterio.warp import transform_geom
    from shapely.geometry import shape
    from geocongoai.gundua_engine import sources
    grid = sources.study_grid(bbox, 30)
    with rio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", GDAL_HTTP_TIMEOUT="30",
                 GDAL_HTTP_MAX_RETRY="1"):
        dem, counts = sources.elevation(bbox, grid)
    if not np.isfinite(dem).any():
        raise ValueError("DEM sans données")
    slope, aspect, shade = derivatives(dem)
    west, south, east, north = bbox
    area = {"type":"Polygon","coordinates":[[[west,south],[east,south],[east,north],[west,north],[west,south]]]}
    crs = f"EPSG:{grid.epsg}"

    def mask(geometry):
        return geometry_mask([transform_geom("EPSG:4326", crs, geometry)], dem.shape,
                             grid.transform, invert=True)

    inside = mask(area)
    valid = inside & np.isfinite(slope) & np.isfinite(dem)
    if not valid.any():
        raise ValueError("Aucune pente calculable")
    files = []
    for name, values in (("altitude_m",dem), ("pente_deg",slope), ("exposition_deg",aspect), ("ombrage",shade)):
        with MemoryFile() as mem:
            with mem.open(driver="GTiff", width=grid.width, height=grid.height, count=1,
                          dtype="float32", crs=crs, transform=grid.transform, nodata=-9999,
                          compress="deflate") as dst:
                dst.write(np.where(inside & np.isfinite(values),values,-9999).astype("float32"),1)
            raw = mem.read()
        files.append(dict(kind="raster_geotiff", fileName=name+".tif", name=name,
                          contentBase64=b64encode(raw).decode("ascii"), sizeBytes=len(raw), crs=crs))
    report = dict(source="Copernicus GLO-30", tiles=list(counts), resolution_m=30,
                  coverage_pct=round(100*valid.sum().item()/inside.sum().item(),2),
                  altitude_min=round(float(dem[valid].min()),2), altitude_max=round(float(dem[valid].max()),2),
                  slope_median=round(float(np.median(slope[valid])),2),
                  method="Surface, pente en degrés, exposition horaire depuis le nord grille (plats exclus), ombrage 315°/45°.")
    if targets is not None:
        import copy
        collection = copy.deepcopy(targets)
        flat = missing = 0
        for feature in collection["features"]:
            geometry = feature["geometry"]
            cells = valid & mask(geometry)
            point = shape(geometry).representative_point()
            props = feature["properties"]
            props.update(lon=point.x, lat=point.y, dem_pixels=int(cells.sum()), altitude_m=None, slope_deg=None)
            if cells.any():
                props.update(altitude_m=round(float(dem[cells].mean()),2),
                             slope_deg=round(float(slope[cells].mean()),2))
                flat += int(props["slope_deg"] == 0)
            else:
                missing += 1
        report.update(targets=len(collection["features"]), flat=flat, missing=missing,
                      overlay="Moyennes des pixels DEM dont le centre est dans la cible. Classement spectral inchangé.")
        files.append(dict(kind="vector_geojson",name="Cibles et relief",fileName="cibles-relief.geojson",
                          geojson=collection,crs="EPSG:4326"))
    raw = json.dumps(report,ensure_ascii=False,allow_nan=False).encode()
    files.append(dict(kind="file",fileName="relief.json",name="Méthode et relief",
                      contentBase64=b64encode(raw).decode(),sizeBytes=len(raw)))
    return report, files


def register_terrain(agent, run, deliverables, archive):
    from geocongoai.mtumishi.tools import GeoTool

    def execute(bbox, datetime=None, combined=False):
        if combined and (not isinstance(datetime, str) or not datetime.strip()):
            return {"status":"awaiting_user_response","message":"Quelle période Sentinel-2 souhaitez-vous analyser ?"}
        start = len(deliverables)
        result = run("greenfield", bbox, datetime) if combined else {"status":"success"}
        if result.get("status") != "success":
            return result
        try:
            targets = next((f.get("geojson") for f in deliverables[start:]
                            if f.get("fileName") == "greenfield.geojson"), None)
            report, files = terrain(bbox, targets)
            offload_inline_exports(archive, files, result, "greenfield" if combined else "relief")
            result["terrain"] = report
            deliverables.extend(files)
            if combined and (targets is None or report.get("missing")):
                result["status"] = "partial"
        except Exception:
            log.exception("Terrain calculation unavailable")
            result.update(status="partial" if combined else "error",
                          message="Relief indisponible. Fournissez un DEM GeoTIFF géoréférencé ou réessayez.")
        return result

    for combined in (False,True):
        props = {"bbox":{"type":"array","items":{"type":"number"},"minItems":4,"maxItems":4}}
        if combined:
            props["datetime"] = {"type":"string","description":"Intervalle Sentinel-2 AAAA-MM-JJ/AAAA-MM-JJ"}
        agent.register_tool(GeoTool(
            name="gundua_prospection_relief" if combined else "gundua_relief",
            description=("Prospectivité Sentinel-2 et croisement des cibles avec le relief. " if combined else "")
                        + "Copernicus DEM 30 m sans date, altitude, pente, exposition et ombrage. Emprise rectangulaire WGS84.",
            parameters={"type":"object","properties":props,"required":list(props),"additionalProperties":False},
            handler=(lambda bbox,datetime=None: execute(bbox,datetime,True)) if combined else (lambda bbox: execute(bbox))))


def summarize(result):
    lines = []
    if result.get("valid"):
        candidate = next((x for x in result["legend"] if x["code"] == 2), None)
        lines.append(f"**Prospectivité relative · Sentinel-2** ({result['period']})")
        lines.append(f"{len(result['scenes'])} scène(s) contributrice(s). Couverture analysable : {result['coverage_pct']:.2f} %.")
        if candidate:
            lines.append(f"{candidate['ha']:.2f} ha de pixels candidats. {result['vector']['count']} polygone(s) après filtrage. Ces indices ne prouvent pas une minéralisation.")
    t = result.get("terrain")
    if t:
        lines.append(f"**Copernicus GLO-30 · modèle de surface**\n\nAltitude de {t['altitude_min']} à {t['altitude_max']} m. Pente médiane {t['slope_median']}°. Couverture du relief {t['coverage_pct']} %.")
        if "targets" in t:
            lines.append(f"{t['targets']-t['missing']} cible(s) sur {t['targets']} avec relief mesuré. Le classement reste spectral.")
        if t.get("missing"):
            lines.append(f"Pour {t['missing']} cible(s), aucun centre de pixel valide du modèle à 30 m ne tombe dans le contour. Altitude et pente restent indéterminées. Fournissez un MNT plus fin pour compléter le croisement.")
        if t.get("flat"):
            lines.append(f"{t['flat']} cible(s) à pente moyenne proche de zéro. Vérifiez l’eau, les aménagements et les artefacts du modèle sur le terrain.")
    if result.get("message"):
        lines.append(result["message"])
    return "\n\n".join(lines) or "Calcul incomplet. Vérifiez les dates et l’emprise."
