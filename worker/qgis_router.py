"""QGIS submits and polls jobs through the worker without a local SDK."""
import json
import re
from uuid import UUID

import httpx
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse

from worker.config import load_config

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
    except (TypeError, ValueError, KeyError, RecursionError):
        raise HTTPException(400, "Opération, demande ou contexte invalide") from None
    return await forward(key, payload={"operation_id": str(operation), "prompt": prompt,
        "context": {**context, "environment": "web", "source": "qgis"}})


@router.get("/runs/{run_id}")
async def status(run_id: UUID, request: Request):
    return await forward(credential(request), run_id=run_id)
