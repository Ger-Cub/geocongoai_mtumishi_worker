"""FastAPI SSE streaming router for real-time Mtumishi AI web agent sessions."""
from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
from pathlib import Path
import tempfile
import time
import urllib.parse
import urllib.request
import uuid
from collections import Counter
from collections import OrderedDict
from contextlib import aclosing
from typing import Annotated, Any, AsyncIterator, Dict, List, Optional

from fastapi import APIRouter, Header, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from supabase import create_client

from geocongoai import GeoCongoClient, Mtumishi
from geocongoai.mtumishi.events import GeoTraceEvent
from geocongoai.mtumishi.memory import MtumishiMemory
from geocongoai.mtumishi.tools import GeoTool
from worker.gundua import register_gundua
from worker.tool_recovery import SUMMARY_ONLY, data_question, gundua_failure
from worker.laboratory import archiver, offload_inline_exports
from worker.config import load_config
from worker.forest_change import analyze_forest_change
from worker.resume_cache import (
    canonical_input_fingerprint,
    check_resume_allowed,
    effective_owner,
    effective_project,
    install_branch_wrappers,
    mark_mission_cancelled,
    register_mission_state,
)
from worker.gundua_tiled import analyze_forest_change_tiled, plan_tiled_grid
from geocongoai.mtumishi.runtimes.openrouter import is_openrouter_model
from worker.model_health import MODEL_HEALTH_REGISTRY, classify_interruption_reason
from worker.web_tools import web_tools, WebTools
from worker.pekua import register_pekua_tools
from worker.qgis_engine import register_qgis_engine_tools
from worker.runtime import (
    QGIS_AREA_TOOL,
    build_context,
    restore_history,
    measure_web_area,
    tool_failure,
)

logger = logging.getLogger("geocongoai.worker.agent_stream")

router = APIRouter(prefix="/api/v1/agent", tags=["mtumishi-agent-stream"])

# Bounded in-memory session cache for multi-turn conversation memory
_MAX_SESSIONS = 100
_HEARTBEAT_SECONDS = 20
_PROGRESS_TIMEOUT_SECONDS = 150
_EXECUTION_TIMEOUT_SECONDS = 600
_FREE_ROUTER_MODEL = "openrouter/free"


def web_model(requested):
    # Legacy direct Gemini selections must never initiate a paid request.
    return requested if requested and "/" in requested else _FREE_ROUTER_MODEL


def chat_block(model, config):
    if not getattr(config, "openrouter_api_key", None):
        return "provider_unconfigured", "Je ne peux pas répondre pour le moment. Vous pouvez réessayer plus tard ou lancer une analyse guidée."
    if model != _FREE_ROUTER_MODEL and not model.endswith(":free"):
        return "payment_required", "Ce modèle est payant. La facturation et votre accord doivent être vérifiés avant tout appel. Aucun débit effectué."
    return None
_SESSIONS: OrderedDict[tuple[Optional[str], str], MtumishiMemory] = OrderedDict()


class AgentStreamRequest(BaseModel):
    """Payload for starting or continuing a real-time Mtumishi SSE session."""

    prompt: str = Field(..., min_length=1, max_length=32000)
    context: Optional[Dict[str, Any]] = Field(default=None)
    session_id: Optional[str] = Field(default=None)
    model_name: Optional[str] = Field(default=None)
    runtime: Optional[str] = Field(default="auto")
    payment_id: Optional[uuid.UUID] = None
    approved_units: Optional[int] = Field(default=None, gt=0, le=2147483647, strict=True)


def _sse_event(event: str, data: Dict[str, Any]) -> str:
    """Format a single Server-Sent Event frame."""
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False, default=str)}\n\n"


async def _with_heartbeats(events, queue=None):
    loop = asyncio.get_running_loop()
    deadline = loop.time() + _EXECUTION_TIMEOUT_SECONDS
    if queue is None:
        queue = asyncio.Queue(maxsize=1)
    consumed = asyncio.Event()
    finished = object()

    async def produce():
        async with aclosing(events):
            try:
                async for event in events:
                    await queue.put(event)
                    await consumed.wait()
                    consumed.clear()
            except Exception as exc:
                await queue.put(exc)
            else:
                await queue.put(finished)

    producer = asyncio.create_task(produce())
    try:
        while True:
            progress_deadline = min(deadline, loop.time() + _PROGRESS_TIMEOUT_SECONDS)
            while True:
                remaining = progress_deadline - loop.time()
                if remaining <= 0:
                    raise TimeoutError
                try:
                    event = await asyncio.wait_for(queue.get(), min(_HEARTBEAT_SECONDS, remaining))
                    break
                except asyncio.TimeoutError:
                    if loop.time() >= progress_deadline:
                        raise TimeoutError
                    yield None
            if event is finished:
                return
            if isinstance(event, Exception):
                raise event
            yield event
            if not isinstance(event, tuple):  # Only SDK events need an acknowledgement.
                consumed.set()
    finally:
        producer.cancel()
        await asyncio.gather(producer, return_exceptions=True)


def _recovery_question(tool: str, error: str) -> Dict[str, Any]:
    """Expose only known causes, never raw provider errors or credentials."""
    if tool == "gundua_analyse_deterministe" and "emprise incompatible" in error.casefold():
        return {
            "question": (
                "Gundua n’a pas pu analyser toute la zone. La grille doit contenir de 2 à 4 096 "
                "cellules par axe et au maximum 2 millions de cellules au total. "
                "Une localisation de ville ne délimite pas une concession. "
                "Les cibles de cette étape ne sont donc pas confirmées. Comment souhaitez-vous poursuivre ?"
            ),
            "options": [
                "Je vais préciser les limites de la zone à analyser.",
                "Proposez-moi une zone réduite à valider avant de relancer le calcul.",
                SUMMARY_ONLY,
            ],
        }
    if tool in {"geocode_place", "zoom_to_place", "geocode_area"}:
        reason = "Je n’ai pas pu confirmer la localisation."
    elif tool.startswith(("stac_", "sentinel2_")):
        reason = "Le traitement satellitaire n’a pas abouti."
    elif tool.startswith("pekua_"):
        reason = "La recherche documentaire n’a pas abouti."
    else:
        reason = "Un outil a échoué et je ne peux pas confirmer le résultat de cette étape."
    return {
        "question": f"{reason} Comment souhaitez-vous poursuivre ?",
        "options": [
            "Proposez une autre méthode et attendez mon accord.",
            "Indiquez les paramètres à préciser pour reprendre cette étape.",
            SUMMARY_ONLY,
        ],
    }


async def _stream_with_tool_results(agent, prompt, context):
    """Recover completed Antigravity actions when provider chunks omit their result."""
    cursor = len(agent.memory.steps)
    recovered = Counter()
    reported = Counter()

    def completed_steps():
        nonlocal cursor
        steps = agent.memory.steps
        for step in steps[cursor:]:
            name = step.tool_name
            if reported[name]:
                reported[name] -= 1
                continue
            recovered[name] += 1
            yield GeoTraceEvent.tool_result(name, step.result, status=step.status)
        cursor = len(steps)

    async with aclosing(agent.stream(prompt, context_override=context)) as events:
        async for event in events:
            if agent.runtime_type == "antigravity":
                if event.type.value == "tool_call":
                    yield event
                    continue
                for result in completed_steps():
                    yield result
                if event.type.value == "tool_result":
                    name = (event.metadata or {}).get("tool")
                    if recovered[name]:
                        recovered[name] -= 1
                        continue
                    reported[name] += 1
            yield event

    if agent.runtime_type == "antigravity":
        for result in completed_steps():
            yield result


def _get_or_create_session(
    session_id: str,
    runtime_type: str,
    model_name: str,
    api_key: Optional[str],
    qgis_rpc_port: int,
    openrouter_api_key: Optional[str] = None,
    *,
    user_id: Optional[str] = None,
    tool_client: Optional[GeoCongoClient] = None,
) -> Mtumishi:
    """Create a request-scoped agent with memory scoped to its verified owner."""
    expected_runtime = "openrouter" if (runtime_type != "native" and is_openrouter_model(model_name)) else runtime_type
    session_key = (user_id, session_id)
    previous_memory = _SESSIONS.get(session_key) if user_id else None

    runtime_kwargs: Dict[str, Any] = {"model_name": model_name}
    if expected_runtime == "antigravity":
        runtime_kwargs.update(api_key=api_key or "", workspaces=[])

    if expected_runtime == "openrouter":
        runtime_kwargs.update(openrouter_api_key=openrouter_api_key, workspaces=[])
    pilot = set(os.getenv("MTUMISHI_MULTI_AGENT_USERS", "").split(","))
    enabled = bool(user_id and user_id in pilot and expected_runtime == "antigravity"
                   and os.getenv("MTUMISHI_MULTI_AGENT") == "1")
    inst = Mtumishi(client=tool_client, runtime_type=expected_runtime,
                    qgis_rpc_port=qgis_rpc_port, runtime_kwargs=runtime_kwargs,
                    multi_agent=enabled)
    if expected_runtime == "openrouter":
        # The web transport must never select another provider or native runtime.
        from worker.openrouter_client import OpenRouterRuntime
        inst.runtime = OpenRouterRuntime(model_name=model_name, api_key=openrouter_api_key)
        inst.planner.runtime = inst.runtime
    web_tools(inst)
    if previous_memory is not None:
        for msg in previous_memory.messages:
            inst.memory.add_message(msg["role"], msg["content"])
    return inst


def _remember(user_id, session_id, messages):
    """Persist bounded conversational turns only, never tool results or request credentials."""
    if not user_id:
        return
    from geocongoai.mtumishi.policy import history
    snapshot = MtumishiMemory()
    for msg in history(messages):
        snapshot.add_message(msg["role"], msg["content"])
    key = (user_id, session_id)
    _SESSIONS[key] = snapshot
    _SESSIONS.move_to_end(key)
    while len(_SESSIONS) > _MAX_SESSIONS:
        _SESSIONS.popitem(last=False)


def _register_web_tools(
    mtumishi: Mtumishi,
    geometry: Optional[Dict[str, Any]],
    pending_questions: List[Dict[str, Any]],
    pending_deliverables: List[Dict[str, Any]],
    archive=None,
    execution_context: Optional[Dict[str, Any]] = None,
) -> None:
    """Register web-compatible GeoTools (area, Sentinel-2, human-in-the-loop) on the agent."""
    register_gundua(mtumishi, pending_deliverables, archive, pending_questions)
    register_pekua_tools(mtumishi, allow_formation=bool(mtumishi.client and mtumishi.client.access_token))
    register_qgis_engine_tools(
        mtumishi,
        pending_deliverables,
        archive=archive,
        default_geometry=geometry if isinstance(geometry, dict) else None,
    )
    if isinstance(geometry, dict):
        mtumishi.register_tool(
            GeoTool(
                name=QGIS_AREA_TOOL,
                description="Mesure la superficie ellipsoïdale de la zone dessinée et produit sa couche GeoJSON.",
                parameters={"type": "object", "properties": {}},
                handler=lambda: measure_web_area(geometry),
            )
        )

        def _forest_change(before_year: int, after_year: int, bbox=None) -> Dict[str, Any]:
            try:
                # Never replace the selected polygon with model-supplied bounds.
                if bbox is not None:
                    from shapely.geometry import shape
                    bounds = shape(geometry).bounds
                    if not (isinstance(bbox, (list, tuple)) and len(bbox) == len(bounds) == 4
                            and all(type(x) in (int, float) and abs(x-y) <= 1e-7 for x,y in zip(bbox, bounds))):
                        raise ValueError("La zone fournie diffère de la sélection. Utilisez seulement before_year et after_year.")
                try:
                    stats, layers = analyze_forest_change(geometry, before_year, after_year)
                except ValueError as exc:
                    if "256 × 256" in str(exc):
                        exec_ctx = execution_context or {}
                        server_limit = int(exec_ctx.get("budget_units") or 4)
                        stats, layers = analyze_forest_change_tiled(
                            geometry,
                            before_year,
                            after_year,
                            budget_units=server_limit,
                            checkpoint_path=exec_ctx.get("checkpoint_path"),
                            owner_id=exec_ctx.get("owner_id"),
                            project_id=exec_ctx.get("project_id"),
                            mission_id=exec_ctx.get("mission_id"),
                            on_progress=exec_ctx.get("on_progress"),
                        )
                    else:
                        raise
                offload_inline_exports(archive, layers, stats, "deforestation")
                pending_deliverables.extend(layers)
                stats["forest_outputs"] = [layer.get("kind") for layer in layers]
                return stats
            except ValueError as exc:
                return {"status": "error", "error": str(exc)[:500]}
            except Exception:
                logger.exception("Sentinel-2 forest change analysis failed")
                return {"status": "error", "error": "Impossible de traiter les acquisitions Sentinel-2."}

        mtumishi.register_tool(
            GeoTool(
                name="sentinel2_forest_change",
                description="Compare les composites Sentinel-2 d'août à septembre de deux années sur le polygone dessiné. Fournir uniquement before_year et after_year, sans bbox ni geometry.",
                parameters={
                    "type": "object",
                    "properties": {
                        "before_year": {"type": "integer"},
                        "after_year": {"type": "integer"},
                    },
                    "required": ["before_year", "after_year"],
                    "additionalProperties": False,
                },
                handler=_forest_change,
            )
        )

    def _ask_user_confirmation(question: str, options: Optional[List[str]] = None) -> Dict[str, Any]:
        payload = {"question": question, "options": options or []}
        if not pending_questions:
            pending_questions.append(payload)
        return {"status": "awaiting_user_response", **pending_questions[0]}

    mtumishi.register_tool(
        GeoTool(
            name="ask_user_confirmation",
            description=(
                "OBLIGATOIRE dès qu'il manque une précision sur un paramètre (période temporelle / dates, zone d'étude, capteur, type d'analyse) "
                "ou pour demander confirmation avant une analyse lourde : ne pose JAMAIS la question en texte libre, appelle cet outil. "
                "Place chaque choix concret proposé dans options (ex. pour des dates : '3 derniers mois', 'Année 2024 (2024-01-01/2024-12-31)', "
                "'Année 2023 (2023-01-01/2023-12-31)') et garde question pour le contexte et la demande."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "question": {"type": "string", "description": "Question claire à poser à l'utilisateur"},
                    "options": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Liste de choix concrets et complets proposés à l'utilisateur (ex. périodes, secteurs ou options). Tableau vide uniquement si aucun choix prédéfini n'est pertinent.",
                    },
                },
                "required": ["question", "options"],
            },
            handler=_ask_user_confirmation,
        )
    )

    def _geocode_place(query: str, limit: int = 3, *, publish_layer: bool = True) -> Dict[str, Any]:
        clean_query = (query or "").strip()
        if not clean_query:
            return {"status": "error", "error": "Le nom du lieu ne peut pas être vide."}

        geocoding_base = (os.getenv("GEOCODING_API_URL") or "https://nominatim.openstreetmap.org").rstrip("/")
        api_key = (os.getenv("GEOCODING_API_KEY") or "").strip()
        params: Dict[str, Any] = {
            "q": clean_query,
            "format": "jsonv2",
            "addressdetails": 1,
            "limit": max(1, min(int(limit or 3), 5)),
        }
        if api_key:
            params["key"] = api_key

        url = f"{geocoding_base}/search?{urllib.parse.urlencode(params)}"
        req = urllib.request.Request(
            url,
            headers={
                "User-Agent": "GeoCongoAI/1.0 (gerardcubakabisimwa@gmail.com)",
                "Referer": "https://www.geocongoai.com",
                "Accept": "application/json",
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=12) as resp:
                raw = json.loads(resp.read().decode("utf-8"))
        except Exception as exc:
            logger.warning("Geocoding lookup failed for %r: %s", clean_query, exc)
            return {"status": "error", "error": f"Échec du géocodage pour '{clean_query}': {str(exc)[:200]}"}

        if not isinstance(raw, list) or not raw:
            return {"status": "not_found", "query": clean_query, "results": [], "message": f"Aucun lieu trouvé pour '{clean_query}'."}

        parsed_results: List[Dict[str, Any]] = []
        for item in raw:
            try:
                lat = float(item["lat"])
                lon = float(item["lon"])
            except (KeyError, TypeError, ValueError):
                continue
            raw_bbox = item.get("boundingbox")
            bbox = None
            if isinstance(raw_bbox, list) and len(raw_bbox) == 4:
                try:
                    south, north, west, east = [float(x) for x in raw_bbox]
                    bbox = [west, south, east, north]
                except (TypeError, ValueError):
                    bbox = None
            parsed_results.append({
                "display_name": item.get("display_name"),
                "lat": lat,
                "lon": lon,
                "bbox": bbox,
                "type": item.get("type"),
                "address": item.get("address") or {},
            })

        if not parsed_results:
            return {"status": "not_found", "query": clean_query, "results": []}

        top = parsed_results[0]
        if publish_layer:
            features: List[Dict[str, Any]] = [
                {
                    "type": "Feature",
                    "properties": {"name": top.get("display_name") or clean_query, "query": clean_query, "lat": top["lat"], "lon": top["lon"]},
                    "geometry": {"type": "Point", "coordinates": [top["lon"], top["lat"]]},
                }
            ]
            if top.get("bbox"):
                w, s, e, n = top["bbox"]
                features.append({
                    "type": "Feature",
                    "properties": {"name": f"Emprise - {clean_query}", "bbox": top["bbox"]},
                    "geometry": {"type": "Polygon", "coordinates": [[[w, s], [e, s], [e, n], [w, n], [w, s]]]},
                })

            pending_deliverables.append({
                "id": f"geocode-{uuid.uuid4().hex[:8]}",
                "kind": "vector_geojson",
                "name": f"Localisation : {clean_query}",
                "format": "geojson",
                "displayable": True,
                "geojson": {"type": "FeatureCollection", "features": features},
                "bbox": top.get("bbox"),
            })

        return {
            "status": "success",
            "query": clean_query,
            "lat": top["lat"],
            "lon": top["lon"],
            "bbox": top.get("bbox"),
            "display_name": top.get("display_name"),
            "address": top.get("address"),
            "results": parsed_results,
        }

    mtumishi.register_tool(
        GeoTool(
            name="geocode_place",
            description="Convertit un nom de lieu, ville, mine, province ou adresse (ex: 'Kolwezi', 'Goma', 'Parc des Virunga') en coordonnées géographiques (latitude, longitude, bbox). Pour une demande de zoom ou de recentrage, utiliser zoom_to_place.",
            parameters={
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Nom du lieu ou adresse à géocoder"},
                    "limit": {"type": "integer", "description": "Nombre max de résultats (1 à 5)", "default": 3},
                },
                "required": ["query"],
            },
            handler=_geocode_place,
        )
    )


    def _zoom_to_place(query: str) -> Dict[str, Any]:
        result = _geocode_place(query, limit=1, publish_layer=False)
        if result["status"] == "success":
            result["message"] = "Commande de zoom transmise à la carte. Le déplacement est exécuté par le navigateur."
        return result

    mtumishi.register_tool(
        GeoTool(
            name="zoom_to_place",
            description="À utiliser quand l’utilisateur demande de zoomer, centrer ou aller sur un lieu dans la carte interactive. Géocode le lieu et transmet la commande au navigateur. Confirmer l’envoi de la commande, sans prétendre avoir vérifié le déplacement.",
            parameters={
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Nom du lieu, avec la province ou le pays si nécessaire"},
                },
                "required": ["query"],
            },
            handler=_zoom_to_place,
        )
    )


def _extract_deliverables(result_payload: Any, extra_layers: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Collect any GeoJSON/raster/file deliverables produced by a tool call."""
    items: List[Dict[str, Any]] = list(extra_layers)
    if isinstance(result_payload, dict):
        if isinstance(result_payload.get("geojson"), dict):
            items.append({
                "kind": "vector_geojson",
                "name": result_payload.get("name") or "Couche vectorielle Mtumishi",
                "geojson": result_payload["geojson"],
            })
        if isinstance(result_payload.get("raster_overlay"), dict):
            items.append({
                "kind": "raster_image",
                **result_payload["raster_overlay"],
            })
        if isinstance(result_payload.get("deliverables"), list):
            items.extend(result_payload["deliverables"])
    return items


def _verify_supabase_jwt(authorization: Optional[str], supabase_url: str, service_key: str) -> Optional[str]:
    """Validate Supabase Bearer JWT and return user_id when auth is enforced or token is present."""
    require_auth = os.getenv("MTUMISHI_REQUIRE_AUTH", "0").lower() in ("1", "true", "yes")
    if not authorization:
        if require_auth:
            raise HTTPException(status_code=401, detail="Authentification Supabase requise (Bearer token manquant)")
        return None

    scheme, _, token = authorization.partition(" ")
    token = token.strip()
    if scheme.lower() != "bearer" or not token:
        raise HTTPException(status_code=401, detail="Jeton Bearer invalide")

    try:
        client = create_client(supabase_url, os.getenv("SUPABASE_PUBLISHABLE_KEY") or service_key)
        user_resp = client.auth.get_user(token)
        user = getattr(user_resp, "user", None)
        if user and getattr(user, "id", None):
            return str(user.id)
    except Exception as exc:
        code = getattr(exc, "code", None)
        if code not in ("bad_jwt", "session_not_found", "session_expired", "user_not_found"):
            logger.warning("Session verification unavailable (%s)", type(exc).__name__)
            raise HTTPException(status_code=503, detail="Vérification de session indisponible") from exc
    raise HTTPException(status_code=401, detail="Session Supabase expirée ou invalide")


def _split_layers_and_artifacts(items: List[Dict[str, Any]]) -> tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Separate map-renderable layers from downloadable artifact files."""
    layers: List[Dict[str, Any]] = []
    artifacts: List[Dict[str, Any]] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        kind = str(item.get("kind") or item.get("layer_type") or "")
        if kind == "vector_layer" or isinstance(item.get("geojson"), dict):
            kind = "vector_geojson"
        if kind in ("vector_geojson", "raster_image"):
            layers.append({**item, "kind": kind})
        if item.get("url") or item.get("contentBase64") or item.get("geojson") or kind == "file":
            artifacts.append({
                "id": item.get("id") or str(uuid.uuid4()),
                "name": item.get("name") or item.get("fileName") or "Livrable Mtumishi",
                "fileName": item.get("fileName") or item.get("name") or "livrable.json",
                "kind": kind or "file",
                "url": item.get("url"),
                "contentBase64": item.get("contentBase64"),
                "labVersion": item.get("labVersion"),
                "sizeBytes": item.get("sizeBytes"),
                "geojson": item.get("geojson"),
            })
    return layers, artifacts


@router.get("/health")
def agent_health() -> Dict[str, Any]:
    """Verify that the streaming agent endpoint is online."""
    return {"status": "online", "service": "mtumishi-agent-stream", "active_sessions": len(_SESSIONS)}


@router.post("/stream")
async def stream_agent(
    req: AgentStreamRequest,
    request: Request,
    authorization: Annotated[Optional[str], Header()] = None,
    x_geocongo_api_key: Annotated[Optional[str], Header()] = None,
) -> StreamingResponse:
    """Stream Mtumishi thoughts, tool calls, map layers, artifacts, questions, and text via SSE."""
    if x_geocongo_api_key is not None or (req.context or {}).get("source") == "qgis":
        raise HTTPException(401, detail="Utilisez la route QGIS dédiée")
    prompt = req.prompt
    if not prompt.strip():
        raise HTTPException(status_code=400, detail="Prompt vide")

    config = load_config()
    user_id = await asyncio.to_thread(_verify_supabase_jwt, authorization, config.supabase_url, config.supabase_service_role_key)
    tool_client = None
    if user_id and authorization:
        token = authorization.partition(" ")[2].strip()
        tool_client = GeoCongoClient(access_token=token, supabase_url=config.supabase_url, timeout=120.0)

    session_id = req.session_id or str(uuid.uuid4())
    context_dict = req.context or {}
    geometry = context_dict.get("geometry") if isinstance(context_dict, dict) else None
    from worker.web_tools import is_greeting
    simple = not any(context_dict.get(k) for k in ("attachment", "user_question", "gundua_study"))
    direct = not req.model_name and config.default_model_name == "native"
    runtime_type = "native" if direct else "openrouter"
    model_name = "native" if direct else web_model(req.model_name or config.default_model_name)

    async def event_generator() -> AsyncIterator[str]:
        run_id = str(uuid.uuid4())
        resume_mid = context_dict.get("resume_mission_id") if isinstance(context_dict, dict) else None
        mission_id = str(resume_mid) if isinstance(resume_mid, str) and resume_mid else run_id
        outcome = None
        drillhole_summary = None
        interrupted = False
        mtumishi = None

        def stream_frame(kind, data):
            return _sse_event(
                kind,
                {**data, "run_id": run_id, "mission_id": mission_id}
                if isinstance(data, dict) and kind not in ("layer", "artifact")
                else data,
            )

        progress_queue = asyncio.Queue()
        stream_loop = asyncio.get_running_loop()
        t0 = time.time()
        yield stream_frame("status", {
            "session_id": session_id,
            "runtime": runtime_type,
            "message": "Connexion à Mtumishi AI...",
        })

        # Check selective resume compatibility before executing any tool
        owner_scope = effective_owner(user_id, session_id)
        project_scope = effective_project(context_dict if isinstance(context_dict, dict) else None)
        mission_fp = canonical_input_fingerprint(prompt, context_dict if isinstance(context_dict, dict) else {})
        if isinstance(resume_mid, str) and resume_mid:
            err_msg = check_resume_allowed(owner_scope, project_scope, resume_mid, mission_fp)
            if err_msg:
                yield stream_frame("error", {"message": err_msg})
                yield stream_frame("done", {"session_id": session_id, "status": "failed", "runtime_used": None, "used_model": None, "fallback": False})
                return

        if (not geometry and not context_dict.get("user_question")
                and any(term in prompt.casefold() for term in (
                    "perte forestière", "déforestation", "couvert forestier",
                    "évolution du couvert", "surface forestière", "changement forestier",
                ))
                and any(term in prompt.casefold() for term in (
                    "calcule", "analyse", "mesure", "hectares", "évolution", "rayon", "autour de",
                ))
                and not any(term in prompt.casefold() for term in ("document", "article", "bibliographie"))):
            yield stream_frame("text", {"content": "Pour mesurer l’évolution ou les pertes du couvert forestier, fournissez un polygone GeoJSON ou dessinez la zone dans la carte, puis précisez les deux années à comparer."})
            yield stream_frame("done", {"session_id": session_id, "status": "awaiting_input",
                                        "runtime_used": None, "used_model": None, "fallback": False})
            return

        prospectivity = ("prospectivité" in prompt.casefold()
                         and any(t in prompt.casefold() for t in ("réalise", "génère", "identifie", "calcule")))
        area_request = any(t in prompt.casefold() for t in ("superficie de ma zone", "superficie de cette zone"))
        if not geometry and simple and (area_request or (prospectivity and "cette zone" in prompt.casefold())):
            yield stream_frame("status", {"message": "Vérification de la zone d’étude…"})
            message = "La zone d’étude manque. Dessinez son contour sur la carte ou joignez un polygone GeoJSON."
            if prospectivity:
                message += " Aucun calcul de prospectivité, export A3 ou projet QGIS n’a été généré."
            yield stream_frame("text", {"content": message})
            yield stream_frame("done", {"session_id": session_id, "status": "awaiting_input",
                                        "runtime_used": None, "used_model": None, "fallback": False})
            return

        blocked = None if direct else chat_block(model_name, config)
        billing = None
        if blocked and blocked[0] == "payment_required":
            from worker.chat_billing import ChatBilling
            billing = ChatBilling.from_request(config, user_id, req, model_name)
            if billing:
                blocked = None
        if blocked:
            code, message = blocked
            yield stream_frame("text", {"content": message})
            yield stream_frame("done", {"status": "awaiting_input", "reason": code,
                                        "session_id": session_id, "fallback": False, "used_model": None})
            return

        # Full agentic streaming path
        pending_questions: List[Dict[str, Any]] = []
        pending_deliverables: List[Dict[str, Any]] = []

        execution_prompt = prompt
        completed_tools = set()
        auth_required_tools: List[str] = []
        unresolved = {}
        confirmation_running = False
        answer = []
        references = None
        emitted_text = False
        used_model = "native" if runtime_type == "native" else model_name
        fallback_used = False
        attempts: List[Dict[str, Any]] = []
        runtime_used = runtime_type
        try:
            archive = archiver(config, user_id, run_id)
            mcp_manager = getattr(getattr(request, "app", None), "state", None)
            mcp_manager = getattr(mcp_manager, "mcp_manager", None)
            mcp_client = None
            mcp_servers = []
            mcp_loop = asyncio.get_running_loop()
            from worker import mcp_approval
            if user_id and mcp_manager is not None and mcp_approval.enabled():
                try:
                    from worker.mcp_pilot_authorization import require_pilot_user
                    from worker.mcp_router import _client as mcp_database_client

                    require_pilot_user(user_id)
                    mcp_client = mcp_database_client()
                    response = await asyncio.to_thread(
                        lambda: mcp_client.table("mcp_servers")
                        .select("*")
                        .eq("user_id", user_id)
                        .eq("scope", "personal")
                        .eq("is_enabled", True)
                        .execute()
                    )
                    mcp_servers = response.data or []
                except HTTPException:
                    # MCP is optional; a denied pilot must not break ordinary chat.
                    mcp_client = None
                except Exception:
                    logger.warning("Unable to load personal MCP tools for agent user=%s", user_id)

            def create_agent(selected_model):
                agent = _get_or_create_session(
                    session_id,
                    runtime_type,
                    selected_model,
                    config.gemini_api_key,
                    config.qgis_rpc_port,
                    openrouter_api_key=getattr(config, "openrouter_api_key", None),
                    user_id=user_id,
                    tool_client=tool_client,
                )
                if isinstance(agent.registry, WebTools):
                    agent.registry.set_drillhole_context(context_dict.get("metadata"))
                restore_history(agent, context_dict)
                mission_id_val = str(resume_mid or run_id)
                cp_dir = Path(tempfile.gettempdir()) / "mtumishi_tile_checkpoints"
                cp_dir.mkdir(parents=True, exist_ok=True)
                cp_digest = hashlib.sha256(f"{owner_scope}:{project_scope}:{mission_id_val}".encode("utf-8")).hexdigest()[:24]
                cp_path = str(cp_dir / f"{cp_digest}.json")

                def _tile_progress(ev: Dict[str, Any]) -> None:
                    completed, total = ev.get("completed"), ev.get("total")
                    if isinstance(completed, int) and isinstance(total, int) and 0 < completed <= total:
                        stream_loop.call_soon_threadsafe(progress_queue.put_nowait, (completed, total))
                    logger.info("Tiled progress mission=%s tile=%s (%s/%s)", mission_id_val, ev.get("tile_id"), ev.get("completed"), ev.get("total"))

                _register_web_tools(
                    agent,
                    geometry,
                    pending_questions,
                    pending_deliverables,
                    archive,
                    execution_context={
                        "owner_id": owner_scope,
                        "project_id": project_scope,
                        "mission_id": mission_id_val,
                        "budget_units": int(getattr(config, "default_reserved_units", 12)),
                        "checkpoint_path": cp_path,
                        "on_progress": _tile_progress,
                    },
                )
                if user_id and mcp_manager is not None and mcp_client is not None and mcp_servers:
                    from worker.mcp_agent_tools import register_mcp_tools
                    from worker.mcp_router import _oauth_persist

                    try:
                        count = register_mcp_tools(
                            agent,
                            mcp_servers,
                            manager=mcp_manager,
                            user_id=user_id,
                            loop=mcp_loop,
                            database=mcp_client,
                            pending_questions=pending_questions,
                            session_id=session_id,
                            oauth_persist_factory=lambda server_id: _oauth_persist(
                                mcp_client, user_id, server_id
                            ),
                        )
                    except HTTPException:
                        count = 0
                    if count:
                        logger.info("Registered %d personal MCP tools for agent user=%s", count, user_id)
                if isinstance(agent.registry, WebTools):
                    agent.registry.scope_analysis(prompt)
                if context_dict.get("source") == "chat" and isinstance(agent.registry, WebTools):
                    agent.registry.names.discard("zoom_to_place")
                if context_dict.get("user_question") and prompt == SUMMARY_ONLY:
                    agent.registry.names.clear()
                install_branch_wrappers(
                    agent,
                    owner_scope=owner_scope,
                    project_scope=project_scope,
                    mission_id=str(resume_mid or run_id),
                    mission_fp=mission_fp,
                    prompt=prompt,
                    context_dict=context_dict if isinstance(context_dict, dict) else {},
                    resume_mid=resume_mid if isinstance(resume_mid, str) else None,
                )
                return agent

            mtumishi = create_agent(model_name)
            if billing:
                mtumishi.runtime.billing = billing
            ctx = build_context(context_dict)
            runtime_used = mtumishi.runtime_type
            original_messages = getattr(mtumishi.memory, "messages", [])
            first_new_step = len(mtumishi.memory.steps)
            zoom_result_sent = False
            streamed_deliverables: List[Dict[str, Any]] = []

            started_tool = False
            async def run_models():
                nonlocal outcome, started_tool
                async with aclosing(_stream_with_tool_results(mtumishi, execution_prompt, ctx)) as primary:
                    async for event in primary:
                        if event.type.value in ("tool_call", "tool_result"):
                            started_tool = True
                        if (event.type.value == "error" and not emitted_text and not completed_tools
                                and len(mtumishi.memory.steps) == first_new_step and not pending_questions
                                and runtime_type == "openrouter" and not started_tool):
                            outcome = "awaiting_input"
                            reason = getattr(mtumishi, "runtime", None)
                            code = getattr(reason, "last_run_metadata", {}).get("http_status")
                            if billing:
                                message = "Appel payant interrompu. Vérifiez le plafond autorisé et le solde avant de réessayer."
                            elif code in (401, 403):
                                message = "Je ne peux pas répondre pour le moment. Vous pouvez réessayer plus tard ou lancer une analyse guidée."
                            else:
                                message = "Le modèle sélectionné est temporairement indisponible. Réessayez gratuitement ou consultez les modèles payants. Aucun passage au payant sans votre accord."
                            yield GeoTraceEvent.text(message)
                            return
                        yield event

            async def relay_event(ev):
                nonlocal drillhole_summary, outcome, runtime_used, emitted_text, used_model, fallback_used, attempts, zoom_result_sent, confirmation_running
                ev_type = ev.type.value if hasattr(ev.type, "value") else str(ev.type)
                meta = ev.metadata or {}
                correlation = {"call_id": meta.get("call_id"), "sdk_run_id": meta.get("run_id")}
                if ev_type == "status" and meta.get("status"):
                    if meta["status"] not in ("success", "completed") or not outcome:
                        outcome = meta["status"]
                if ev_type == "status" and "[Moteur Natif]" in str(ev.content):
                    fallback_used |= runtime_used != "native"
                    runtime_used = "native"
                    used_model = "native"
                if meta.get("used_model"):
                    used_model = str(meta["used_model"])
                if meta.get("fallback"):
                    fallback_used = True
                if isinstance(meta.get("attempts"), list):
                    attempts = [{k: attempt[k] for k in ("model", "status") if k in attempt}
                                for attempt in meta["attempts"] if isinstance(attempt, dict)]

                if ev_type == "thought" and ev.content:
                    return
                elif ev_type == "tool_call":
                    tool_name = str(meta.get("tool") or "tool")
                    if tool_name == "ask_user_confirmation":
                        confirmation_running = True
                    if not tool_name.startswith("dev_"):
                        tool_args = meta.get("args") or {}
                        if tool_name.startswith("chimbua_") and isinstance(tool_args, dict):
                            tool_args = {k: len(v) if k in ("collars", "assays") and isinstance(v, list) else v
                                         for k, v in tool_args.items()}
                        if tool_name.startswith("mcp_"):
                            tool_args = {}
                        yield stream_frame("tool_call", {**correlation, "tool": tool_name, "args": tool_args})
                elif ev_type == "tool_result":
                    tool_name = str(meta.get("tool") or "tool")
                    if tool_name.startswith("dev_"):
                        return
                    if tool_name == "ask_user_confirmation":
                        confirmation_running = False
                    res = meta.get("result")
                    err = tool_failure(res) or (str(res)[:500] if meta.get("status") in ("error", "failed") and isinstance(res, str) else None)
                    status = "error" if err else (meta.get("status") or "success")
                    if isinstance(res, dict) and res.get("status") == "awaiting_user_response":
                        status = "awaiting_user_response"
                    if isinstance(res, dict) and res.get("status") in ("auth_required", "awaiting_input", "partial"):
                        status = res["status"]
                    if status == "auth_required":
                        if tool_name and tool_name not in auth_required_tools:
                            auth_required_tools.append(tool_name)
                        outcome = "auth_required"
                    elif status in ("awaiting_input", "partial"):
                        outcome = status
                    if tool_name == "chimbua_analyse_forages_3d" and status == "success" and isinstance(res, dict):
                        summary = res.get("clustering_summary") or {}
                        if "cluster_count" in summary:
                            drillhole_summary = (
                                f"Chimbua a traité {res.get('total_intervals')} intervalles. "
                                f"Nombre de groupes DBSCAN en 3D obtenus avec ces paramètres : {summary['cluster_count']}. "
                                f"Système de coordonnées : {summary.get('crs', 'non précisé')}."
                            )
                    diagnostic = None
                    if tool_name == "gundua_analyse_deterministe" and err:
                        diagnostic = gundua_failure(err, res.get("period") if isinstance(res, dict) else None)
                        if diagnostic:
                            res = diagnostic
                    if tool_name.startswith("mcp_"):
                        from worker.mcp_agent_tools import _sanitize_mcp_output
                        res = _sanitize_mcp_output(res)
                        err = _sanitize_mcp_output(err) if err else None
                    yield stream_frame("tool_result", {**correlation, "tool": tool_name, "status": status, "result": res, "error": err})
                    if status in ("error", "failed") and not pending_questions:
                        recovery = data_question(diagnostic) if diagnostic else _recovery_question(tool_name, err or "")
                        if tool_name == "gundua_analyse_deterministe" and "stac_calc_indices" in completed_tools:
                            recovery["question"] = (
                                "Le calcul des indices spectraux a abouti. " + recovery["question"]
                            )
                        # Pause for decisions that change scientific scope. For other
                        # errors let the runtime see the observation and adjust its call.
                        if diagnostic or "emprise incompatible" in (err or "").casefold():
                            pending_questions.append(recovery)
                        else:
                            unresolved[tool_name] = recovery
                        return
                    if status == "success":
                        unresolved.pop(tool_name, None)
                        completed_tools.add(tool_name)
                    if tool_name == "zoom_to_place" and status == "success":
                        zoom_result_sent = True

                    deliverables = _extract_deliverables(res, pending_deliverables)
                    pending_deliverables.clear()
                    if deliverables:
                        streamed_deliverables.extend(deliverables)
                        layers, artifacts = _split_layers_and_artifacts(deliverables)
                        for layer in layers:
                            yield stream_frame("layer", layer)
                        for artifact in artifacts:
                            yield stream_frame("artifact", artifact)
                elif ev_type == "text" and ev.content and not pending_questions:
                    content = ev.content
                    if drillhole_summary and runtime_used == "native" and "Analyse des données de forage lancée." in content:
                        content = content.replace("Analyse des données de forage lancée.", drillhole_summary)
                    answer.append(content)
                    emitted_text = True
                    yield stream_frame("text", {"content": content})
                elif ev_type == "status" and ev.content:
                    status_payload: Dict[str, Any] = {"message": ev.content}
                    for key in ("status", "model", "used_model", "requested_model", "fallback", "attempts"):
                        if key in meta:
                            status_payload[key] = meta[key]
                    if "attempts" in status_payload:
                        status_payload["attempts"] = attempts
                    if meta.get("status") == "success" and (unresolved or outcome not in ("success", "completed")):
                        return
                    if meta.get("used_model") == "native" and meta.get("fallback"):
                        status_payload["message"] = "Passage au moteur natif."
                    yield stream_frame("status", status_payload)
                elif ev_type == "error" and ev.content:
                    if "Bascule vers le runtime natif" in ev.content:
                        yield stream_frame("status", {"message": "Passage au moteur natif."})
                    else:
                        code = getattr(getattr(mtumishi, "runtime", None), "last_run_metadata", {}).get("http_status")
                        detail = {402: "Le budget ou le crédit disponible ne permet pas de poursuivre.",
                                  429: "Le modèle reçoit trop de demandes. Réessayez plus tard."}.get(code, "Le modèle n’a pas pu poursuivre la réponse.")
                        if completed_tools == {"geocode_place"}:
                            detail = "La localisation a réussi. Aucun résultat d’analyse n’a été confirmé. " + detail
                        yield stream_frame("error", {"message": detail})

            interrupted = False
            timed_out = False
            last_http_status: Optional[int] = None
            last_error_text = ""
            try:
                async with aclosing(_with_heartbeats(run_models(), progress_queue)) as events:
                    async for ev in events:
                        if isinstance(ev, tuple):
                            completed, total = ev
                            yield stream_frame("status", {
                                "status": "tile_progress", "completed": completed, "total": total,
                                "message": f"Analyse satellite · {completed}/{total} secteurs traités",
                            })
                            continue
                        if ev is None:
                            yield stream_frame("heartbeat", {})
                            continue
                        if ev.type.value == "error" and "Bascule vers le runtime natif" not in str(ev.content):
                            interrupted = True
                            last_error_text = str(ev.content or "")
                            last_http_status = getattr(getattr(mtumishi, "runtime", None), "last_run_metadata", {}).get("http_status")
                        async for frame in relay_event(ev):
                            yield frame
                        if pending_questions and ev.type.value == "tool_result":
                            break
            except TimeoutError:
                interrupted = True
                timed_out = True
                logger.warning("Mtumishi SSE execution timed out session=%s model=%s", session_id, used_model)
                yield stream_frame("error", {"message": "Le délai d’exécution de Mtumishi est dépassé."})
            except Exception as exc:
                interrupted = True
                last_error_text = str(exc)
                logger.exception("Error during Mtumishi execution session=%s", session_id)
                yield stream_frame("error", {"message": "L’exécution de Mtumishi a été interrompue."})

            else:
                if unresolved and not answer and not pending_questions and not interrupted:
                    pending_questions.append(next(reversed(unresolved.values())))
                if answer and not pending_questions and not interrupted:
                    _remember(user_id, session_id, [*original_messages, {"role": "user", "content": prompt},
                                                   {"role": "assistant", "content": "".join(answer)}])
            references = getattr(mtumishi, "answer_references", None)
            if pending_questions:
                if confirmation_running:
                    yield stream_frame("tool_result", {"tool": "ask_user_confirmation",
                        "status": "awaiting_user_response", "result": pending_questions[0]})
                yield stream_frame("question", pending_questions[0])

            # Recover outputs from this request if the SDK omitted tool result events.
            recovered_deliverables = list(pending_deliverables)
            recovered_zoom = None
            for step in mtumishi.memory.steps[first_new_step:]:
                tool_name = step.get("tool") if isinstance(step, dict) else step.tool_name
                result = step.get("result") if isinstance(step, dict) else step.result
                if not tool_name or tool_name.startswith("dev_"):
                    continue
                recovered_deliverables.extend(_extract_deliverables(result, []))
                if tool_name == "zoom_to_place" and isinstance(result, dict) and result.get("status") == "success":
                    recovered_zoom = result
            if recovered_zoom is not None and not zoom_result_sent:
                yield stream_frame("tool_result", {"tool": "zoom_to_place", "status": "success", "result": recovered_zoom})
            layers, artifacts = _split_layers_and_artifacts(
                [item for item in recovered_deliverables if item not in streamed_deliverables]
            )
            for layer in layers:
                yield stream_frame("layer", layer)
            for artifact in artifacts:
                yield stream_frame("artifact", artifact)
        except asyncio.CancelledError:
            logger.info("Client disconnected from SSE stream session=%s", session_id)
            return
        except Exception as exc:
            interrupted = True
            logger.exception("Error during Mtumishi SSE stream session=%s", session_id)
            if not emitted_text:
                yield stream_frame("error", {"message": "Interruption de la réponse de Mtumishi."})

        if interrupted:
            outcome = "partial" if completed_tools else "failed"
        elif pending_questions:
            outcome = "awaiting_input"
        elif completed_tools and (auth_required_tools or unresolved):
            outcome = "partial"
        elif unresolved:
            outcome = "failed"
        elif not completed_tools and any(
            marker in "".join(answer) for marker in ("Je n'ai pas compris de demande géoscientifique", "n'ai pas compris")
        ):
            outcome = "awaiting_input"
        if (prospectivity and fallback_used and outcome in (None, "success", "completed")
                and not any("gundua" in name or "prospect" in name for name in completed_tools)):
            outcome = "partial" if completed_tools else "failed"
            warning = "\n\nAnalyse de prospectivité non confirmée. Vérifiez la zone d’étude et réessayez avec un modèle disponible."
            answer.append(warning)
            yield stream_frame("text", {"content": warning})
        pending_deps = [*auth_required_tools, *[t for t in unresolved if t not in auth_required_tools]]
        exec_ms = round((time.time() - t0) * 1000, 2)
        final_status = outcome or ("success" if emitted_text or completed_tools else "failed")
        interruption_reason = classify_interruption_reason(
            outcome=final_status,
            http_status=last_http_status,
            timed_out=timed_out,
            interrupted=interrupted,
            error_text=last_error_text,
            auth_required=bool(auth_required_tools),
            pending_questions=bool(pending_questions),
            unresolved_tools=bool(unresolved),
        )
        if used_model and used_model != "native":
            provider_name = "OpenRouter" if "/" in str(used_model) else "Google"
            if interruption_reason is None and final_status in ("success", "completed"):
                MODEL_HEALTH_REGISTRY.record_success(str(used_model), exec_ms, provider=provider_name)
            elif interruption_reason in ("model_unavailable", "model_rate_limited", "provider_error", "model_timeout", "tool_incompatible"):
                MODEL_HEALTH_REGISTRY.record_failure(
                    str(used_model),
                    provider=provider_name,
                    http_status=429 if interruption_reason == "model_rate_limited" else (last_http_status or 503),
                    incompatible_tools=(interruption_reason == "tool_incompatible"),
                    reason=last_error_text[:180] or interruption_reason,
                )
        recoverable = final_status in ("partial", "failed") and interruption_reason in (
            "model_unavailable",
            "model_rate_limited",
            "provider_error",
            "model_timeout",
            "context_limit",
            "tool_incompatible",
        )
        if recoverable:
            register_mission_state(owner_scope, project_scope, mission_id, mission_fp)
        done_payload = {
            "status": final_status,
            "multi_agent_enabled": bool(getattr(mtumishi, "multi_agent_enabled", False)),
            "session_id": session_id,
            "mission_id": mission_id,
            **(references.finish("".join(answer)) if references else {}),
            "runtime_used": runtime_used,
            "used_model": used_model,
            "requested_model": model_name,
            "fallback": fallback_used,
            "attempts": attempts,
            "execution_ms": exec_ms,
            "completed_steps": sorted(completed_tools),
            "recoverable": recoverable,
            **({"interruption_reason": interruption_reason} if interruption_reason else {}),
            **({"partial_answer": "".join(answer)} if recoverable and answer else {}),
        }
        if billing:
            done_payload["charged_units"] = billing.charged
            done_payload["billing_pending"] = billing.pending
        if pending_deps:
            done_payload["pending_dependencies"] = pending_deps
            done_payload["auth_required"] = bool(auth_required_tools)
        yield stream_frame("done", done_payload)

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache, no-transform",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


class CancelMissionRequest(BaseModel):
    session_id: Optional[str] = None
    project_id: Optional[str] = None


@router.post("/missions/{mission_id}/cancel")
async def cancel_mission(
    mission_id: str,
    req: Optional[CancelMissionRequest] = None,
    authorization: Annotated[Optional[str], Header()] = None,
) -> Dict[str, Any]:
    """Durably mark a mission as cancelled so subsequent resume attempts are rejected."""
    config = load_config()
    user_id = await asyncio.to_thread(
        _verify_supabase_jwt, authorization, config.supabase_url, config.supabase_service_role_key
    )
    session_id = (req.session_id if req else None) or ""
    if not user_id and not session_id:
        raise HTTPException(401, detail="Session ou authentification requise pour annuler une mission.")
    owner_scope = effective_owner(user_id, session_id)
    project_scope = (req.project_id if req else None) or "default"
    mark_mission_cancelled(owner_scope, project_scope, mission_id)
    return {"status": "cancelled", "mission_id": mission_id}
