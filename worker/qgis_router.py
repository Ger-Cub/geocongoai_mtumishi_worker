"""QGIS submits and polls jobs through the worker without a local SDK."""
import hashlib
import json
from tempfile import SpooledTemporaryFile
import re
from uuid import UUID

import httpx
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse
from starlette.background import BackgroundTask

from worker.config import load_config
from worker.qgis_headless import polygon_rings

router = APIRouter(prefix="/api/v1/qgis", tags=["qgis"])


def credential(request):
    keys = request.headers.getlist("x-geocongo-api-key")
    if "authorization" in request.headers or len(keys) != 1 or not re.fullmatch("gcg_live_[a-f0-9]{64}", keys[0]):
        raise HTTPException(401, "Clé GeoCongo AI requise")
    return keys[0]


async def forward(key, *, run_id=None, payload=None):
    path = "mtumishi_status" if run_id else "mtumishi_run"
    url = load_config().supabase_url.rstrip("/") + "/functions/v1/" + path
    headers = {"x-geocongo-api-key": key}
    try:
        async with httpx.AsyncClient(timeout=30, follow_redirects=False) as client:
            if run_id:
                response = await client.get(url, headers=headers, params={"run_id": str(run_id)})
            else:
                response = await client.post(url, headers=headers, json=payload)
        if response.status_code not in (200, 202, 400, 401, 402, 403, 404, 409, 429):
            raise HTTPException(502, "Service de tâches indisponible")
        data = response.json()
        if not isinstance(data, dict):
            raise ValueError()
        data.pop("qgis_scripts", None)
        return JSONResponse(data, response.status_code, headers={"Cache-Control": "no-store"})
    except (httpx.HTTPError, ValueError):
        raise HTTPException(502, "Service de tâches indisponible") from None


@router.post("/runs")
async def submit(request: Request):
    key = credential(request)
    body = bytearray()
    async for part in request.stream():
        if len(body) + len(part) > 262144:
            raise HTTPException(413, "Sélection trop volumineuse")
        body.extend(part)
    try:
        value = json.loads(body)
        operation = UUID(str(value["operation_id"]))
        prompt = value["prompt"]
        context = value.get("context", {})
        if (set(value) - {"prompt", "operation_id", "context"} or not isinstance(prompt, str)
                or not 1 <= len(prompt.strip()) <= 32000 or not isinstance(context, dict)
                or set(context) - {"geometry", "bbox", "crs", "province", "gundua_study"}):
            raise ValueError()
        if context.get("crs", "EPSG:4326") != "EPSG:4326":
            raise ValueError()
        for field in ("province", "gundua_study"):
            if field in context and (not isinstance(context[field], str) or len(context[field]) > 160):
                raise ValueError()
        if "geometry" in context:
            rings = polygon_rings(context["geometry"])
            context["geometry"] = {"type": "Polygon", "coordinates": rings}
            x, y = zip(*(point for ring in rings for point in ring))
            context.setdefault("bbox", [min(x), min(y), max(x), max(y)])
        if "bbox" in context:
            bounds = context["bbox"]
            if not isinstance(bounds, list) or not all(type(c) in (float, int) for c in bounds):
                raise ValueError()
            west, south, east, north = bounds
            if not (-180 <= west < east <= 180 and -90 <= south < north <= 90):
                raise ValueError()
            if "geometry" in context and not (west <= min(x) and max(x) <= east and south <= min(y) and max(y) <= north):
                raise ValueError()
    except (TypeError, ValueError, KeyError, RecursionError):
        raise HTTPException(400, "Opération, demande ou contexte invalide") from None
    return await forward(key, payload={"operation_id": str(operation), "prompt": prompt,
        "context": {**context, "environment": "web", "source": "qgis"}})


@router.get("/runs/{run_id}")
async def status(run_id: UUID, request: Request):
    return await forward(credential(request), run_id=run_id)


async def verified_file(client, config, key, run_id, version, name, stream):
    secret = config.supabase_service_role_key
    response = await client.post(config.supabase_url.rstrip("/") + "/functions/v1/r2-storage",
        headers={"Authorization": "Bearer " + secret, "apikey": secret, "x-geocongo-api-key": key},
        json={"operation": "lab-qgis-download", "run_id": str(run_id), "version": str(version), "name": name})
    if response.status_code in (401, 403, 404):
        raise HTTPException(response.status_code, "Fichier inaccessible")
    response.raise_for_status()
    data = response.json()
    size = data["size"]
    if not isinstance(size, int) or size <= 0 or not data["url"].startswith("https://"):
        raise ValueError()
    if size > 512 * 1024 * 1024:
        raise HTTPException(413, "Fichier supérieur à 512 Mio")
    digest = hashlib.sha256()
    async with client.stream("GET", data["url"]) as obj:
        obj.raise_for_status()
        async for block in obj.aiter_bytes():
            if stream.tell() + len(block) > size:
                raise ValueError()
            digest.update(block)
            stream.write(block)
    if stream.tell() != size or digest.hexdigest() != data["sha256"]:
        raise ValueError()
    stream.seek(0)
    return size, digest.hexdigest()


@router.get("/runs/{run_id}/versions/{version}/files/{name}")
async def download(run_id: UUID, version: UUID, name: str, request: Request):
    key = credential(request)
    if not re.fullmatch(r"[A-Za-z0-9_-][A-Za-z0-9_.-]{0,254}", name):
        raise HTTPException(400, "Nom de fichier invalide")
    stream = SpooledTemporaryFile(max_size=4 * 1024 * 1024)
    try:
        async with httpx.AsyncClient(timeout=120, follow_redirects=False) as client:
            size, digest = await verified_file(client, load_config(), key, run_id, version, name, stream)
    except (httpx.HTTPError, ValueError, KeyError, TypeError, AttributeError, OSError):
        stream.close()
        raise HTTPException(502, "Lecture ou vérification impossible") from None
    except BaseException:
        stream.close()
        raise
    return StreamingResponse(iter(lambda: stream.read(262144), b""), media_type="application/octet-stream",
        headers={"Cache-Control": "no-store", "Content-Length": str(size), "X-Checksum-SHA256": digest,
                 "Content-Disposition": f'attachment; filename="{name}"'}, background=BackgroundTask(stream.close))
