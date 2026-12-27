"""Direct deterministic Gundua workflow router (zero AI / Mtumishi instantiation)."""
from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import tempfile
from pathlib import Path
from typing import Annotated, Any, Dict, List, Literal, Optional

from fastapi import APIRouter, Header, HTTPException
from pydantic import BaseModel, Field

from worker.agent_stream_router import _verify_supabase_jwt
from worker.config import load_config
from worker.forest_change import analyze_forest_change
from worker.gundua_tiled import (
    analyze_forest_change_tiled,
    compute_tile_input_fingerprint,
    plan_tiled_grid,
)
from worker.workflows_store import (
    IdempotencyConflictError,
    InsufficientBudgetError,
    MissionCancelledError,
    MissionNotFoundError,
    StaleRunError,
    _default_lease_seconds,
    cancel_workflow_mission,
    canonical_workflow_fingerprint,
    consume_validated_unit,
    fail_mission,
    finalize_mission,
    get_workflow_mission,
    is_mission_cancelled,
    mark_mission_running,
    prepare_mission_resume,
    record_mission_progress,
    renew_attempt_lease,
    reserve_or_get_mission,
)

logger = logging.getLogger("geocongoai.worker.workflows")

router = APIRouter(prefix="/api/v1/workflows", tags=["gundua-workflows"])

DIRECT_WORKFLOWS = {"deforestation"}
_SUPPORTED_DEFORESTATION_PARAMS = {
    "before_year",
    "after_year",
    "sensor",
    "season",
    "resolution_m",
    "cloud_filter",
    "output_level",
}


class DirectWorkflowRequest(BaseModel):
    workflow_id: str = Field(..., min_length=1)
    workflow_version: Literal["1.0"] = "1.0"
    mode: Literal["direct"] = "direct"
    project_id: str = "default"
    geometry: Dict[str, Any]
    crs: Literal["EPSG:4326"] = "EPSG:4326"
    zone_origin: Literal["polygon", "viewport"] = "polygon"
    params: Dict[str, Any] = Field(default_factory=dict)
    outputs: List[str] = Field(default_factory=list)
    idempotency_key: str = Field(..., min_length=8)


def _validate_checkpoint_file(
    cp_file: Path,
    *,
    owner_scope: str,
    project_id: str,
    mission_id: str,
    expected_scientific_fp: str,
    expected_plan: Dict[str, Any],
    before_year: int,
    after_year: int,
) -> str:
    """Validate versioned tiled checkpoint JSON, ownership, scientific fingerprint, grid tiles, and artifact refs."""
    if not cp_file.exists():
        return "absent"
    try:
        raw = cp_file.read_text(encoding="utf-8")
        data = json.loads(raw)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise HTTPException(409, detail=f"Reprise refusée : checkpoint corrompu ({type(exc).__name__}).")
    if not isinstance(data, dict) or not data:
        raise HTTPException(409, detail="Reprise refusée : checkpoint vide ou structure invalide.")

    # Support versioned 1.0 checkpoints (and legacy checkpoints carrying verifiable scientific metadata)
    schema_ver = data.get("schema_version")
    if schema_ver is not None and schema_ver != "1.0":
        raise HTTPException(409, detail=f"Reprise refusée : version de checkpoint non prise en charge ({schema_ver}).")
    if schema_ver == "1.0":
        required_keys = (
            "schema_version", "owner_id", "project_id", "mission_id",
            "scientific_fingerprint", "completed_tiles", "crs", "width", "height",
            "before_year", "after_year",
        )
    else:
        required_keys = ("owner_id", "project_id", "mission_id", "input_fingerprint", "completed_tiles")
    missing = [k for k in required_keys if k not in data]
    if missing:
        raise HTTPException(409, detail=f"Reprise refusée : checkpoint incomplet ({', '.join(missing)}).")

    if data["owner_id"] != owner_scope:
        raise HTTPException(409, detail="Reprise refusée : checkpoint appartenant à un autre utilisateur.")
    if data["project_id"] != project_id:
        raise HTTPException(409, detail="Reprise refusée : checkpoint associé à un autre projet.")
    if data["mission_id"] != mission_id:
        raise HTTPException(409, detail="Reprise refusée : checkpoint associé à une autre mission.")

    cp_sci_fp = data.get("scientific_fingerprint") or data.get("input_fingerprint")
    if cp_sci_fp != expected_scientific_fp:
        raise HTTPException(409, detail="Reprise refusée : empreinte scientifique du checkpoint incompatible.")

    if "crs" in data and data["crs"] != expected_plan["crs"]:
        raise HTTPException(409, detail="Reprise refusée : CRS du checkpoint incompatible.")
    if "width" in data and data["width"] != expected_plan["width"]:
        raise HTTPException(409, detail="Reprise refusée : largeur de grille du checkpoint incompatible.")
    if "height" in data and data["height"] != expected_plan["height"]:
        raise HTTPException(409, detail="Reprise refusée : hauteur de grille du checkpoint incompatible.")
    if "before_year" in data and data["before_year"] != before_year:
        raise HTTPException(409, detail="Reprise refusée : année initiale du checkpoint incompatible.")
    if "after_year" in data and data["after_year"] != after_year:
        raise HTTPException(409, detail="Reprise refusée : année finale du checkpoint incompatible.")

    completed_tiles = data.get("completed_tiles")
    if not isinstance(completed_tiles, dict):
        raise HTTPException(409, detail="Reprise refusée : structure des tuiles terminées corrompue.")

    valid_tile_map = {t.tile_id: t for t in expected_plan.get("tiles", [])}
    for tile_id, tile_val in completed_tiles.items():
        if tile_id not in valid_tile_map:
            raise HTTPException(409, detail=f"Reprise refusée : tuile {tile_id} hors grille attendue.")
        if not isinstance(tile_val, dict):
            raise HTTPException(409, detail=f"Reprise refusée : données de tuile {tile_id} invalides.")
        for band_key in ("before_ndvi", "after_ndvi", "loss_swir"):
            band = tile_val.get(band_key)
            if not isinstance(band, list) or len(band) != valid_tile_map[tile_id].height:
                raise HTTPException(409, detail=f"Reprise refusée : matrice {band_key} invalide pour la tuile {tile_id}.")

    if "artifact_refs" in data:
        refs = data["artifact_refs"]
        if not isinstance(refs, list):
            raise HTTPException(409, detail="Reprise refusée : références d’artefacts invalides.")
        for ref in refs:
            if not isinstance(ref, (str, dict)):
                raise HTTPException(409, detail="Reprise refusée : référence d’artefact corrompue.")
            ref_path = ref if isinstance(ref, str) else str(ref.get("path") or ref.get("ref") or "")
            if ".." in Path(ref_path).parts:
                raise HTTPException(409, detail="Reprise refusée : référence d’artefact hors périmètre.")
    return "valid"


def _validate_deforestation_params(params: Dict[str, Any]) -> tuple[int, int]:
    unknown = sorted(set(params.keys()) - _SUPPORTED_DEFORESTATION_PARAMS)
    if unknown:
        raise HTTPException(
            422,
            detail=f"Paramètre(s) non pris en charge en mode direct déforestation : {', '.join(unknown)}.",
        )
    before_year = params.get("before_year")
    after_year = params.get("after_year")
    if type(before_year) is not int or type(after_year) is not int:
        raise HTTPException(422, detail="Indiquez before_year et after_year en entiers.")
    if not (2018 <= before_year < after_year <= 2100):
        raise HTTPException(422, detail="Période invalide : indiquez deux années croissantes à partir de 2018.")
    sensor = params.get("sensor")
    if sensor is not None and sensor not in ("auto", "sentinel-2-l2a"):
        raise HTTPException(422, detail=f"Capteur non pris en charge pour la déforestation directe : {sensor}.")
    resolution = params.get("resolution_m")
    if resolution is not None and resolution != 20:
        raise HTTPException(422, detail="Résolution fixe à 20 m pour la déforestation directe.")
    return before_year, after_year


def _estimate_units(geometry: Dict[str, Any]) -> tuple[int, bool]:
    """Estimate required budget units (1 for <=256x256 grid, or tile count when tiled)."""
    try:
        plan = plan_tiled_grid(geometry)
        if int(plan.get("width", 0)) <= 256 and int(plan.get("height", 0)) <= 256:
            return 1, False
        return max(1, int(plan.get("estimated_units", 1))), True
    except Exception:
        return 1, False


def _build_result_payload(
    *,
    workflow_id: str,
    workflow_version: str,
    mission_id: str,
    run_id: str,
    before_year: int,
    after_year: int,
    stats: Dict[str, Any],
    layers: List[Dict[str, Any]],
) -> Dict[str, Any]:
    summary = (
        f"Août–septembre {before_year} et {after_year} · Sentinel-2 L2A à 20 m. "
        f"Couverture comparable : {stats['coverage_percent']} %. "
        f"Zones candidates : {stats['candidate_count']}, soit {stats['candidate_ha']} ha. "
        "Les contours indiquent des baisses spectrales à vérifier sur des données complémentaires."
    )
    return {
        "status": "completed",
        "mode": "direct",
        "ai_used": False,
        "workflow_id": workflow_id,
        "workflow_version": workflow_version,
        "mission_id": mission_id,
        "run_id": run_id,
        "summary": summary,
        "stats": stats,
        "deliverables": layers,
    }


async def _execute_reserved_mission(
    *,
    mission_row: Dict[str, Any],
    user_id: str,
    project_id: str,
    workflow_id: str,
    workflow_version: str,
    geometry: Dict[str, Any],
    before_year: int,
    after_year: int,
    estimated_units: int,
) -> Dict[str, Any]:
    mission_id = mission_row["mission_id"]
    run_id = mission_row["run_id"]
    lease_owner = mission_row.get("lease_owner")
    owner_scope = f"user:{user_id}"

    started = await asyncio.to_thread(
        mark_mission_running,
        mission_id,
        {"step": "running", "label": "Traitement Sentinel-2 L2A en cours"},
        run_id=run_id,
    )
    if not started or await asyncio.to_thread(is_mission_cancelled, owner_scope, project_id, mission_id):
        raise HTTPException(409, detail="Mission annulée ou reprise par une autre tentative.")

    cp_dir = Path(tempfile.gettempdir()) / "mtumishi_workflow_checkpoints"
    cp_dir.mkdir(parents=True, exist_ok=True)
    cp_digest = hashlib.sha256(f"{owner_scope}:{project_id}:{mission_id}".encode("utf-8")).hexdigest()[:24]
    cp_path = str(cp_dir / f"{cp_digest}.json")

    lease_lost = asyncio.Event()
    lease_secs = _default_lease_seconds()
    heartbeat_interval = max(0.05, lease_secs / 3.0)

    async def _heartbeat_loop() -> None:
        while True:
            await asyncio.sleep(heartbeat_interval)
            renewed = await asyncio.to_thread(
                renew_attempt_lease,
                mission_id,
                run_id,
                lease_owner=lease_owner,
                lease_seconds=lease_secs,
            )
            if not renewed:
                lease_lost.set()
                return

    def _tile_progress(ev: Dict[str, Any]) -> None:
        if lease_lost.is_set():
            raise MissionCancelledError("Bail perdu pendant le traitement tuilé.")
        tile_id = ev.get("tile_id")
        if tile_id:
            consume_validated_unit(
                mission_id,
                unit_id=str(tile_id),
                run_id=run_id,
                units=1,
                lease_owner=lease_owner,
            )
        ok = record_mission_progress(
            mission_id,
            run_id=run_id,
            checkpoints_completed=int(ev.get("completed", 0)),
            event={
                "step": "tile",
                "label": f"Tuile {ev.get('completed', 0)}/{ev.get('total', '?')} traitée",
                "tile_id": tile_id,
                "from_checkpoint": bool(ev.get("from_checkpoint")),
            },
        )
        if not ok:
            raise MissionCancelledError("Mission annulée ou remplacée pendant le traitement tuilé.")

    def _run_sync():
        if lease_lost.is_set() or is_mission_cancelled(owner_scope, project_id, mission_id):
            raise MissionCancelledError("Mission annulée ou bail expiré.")
        try:
            return analyze_forest_change(geometry, before_year, after_year)
        except ValueError as exc:
            if "256 × 256" in str(exc):
                return analyze_forest_change_tiled(
                    geometry,
                    before_year,
                    after_year,
                    budget_units=estimated_units,
                    checkpoint_path=cp_path,
                    on_progress=_tile_progress,
                    owner_id=owner_scope,
                    project_id=project_id,
                    mission_id=mission_id,
                )
            raise

    heartbeat_task = asyncio.create_task(_heartbeat_loop())
    try:
        stats, layers = await asyncio.to_thread(_run_sync)
    except MissionCancelledError as exc:
        raise HTTPException(409, detail=str(exc))
    except ValueError as exc:
        await asyncio.to_thread(fail_mission, mission_id, str(exc), run_id=run_id)
        raise HTTPException(422, detail=str(exc)[:500])
    except Exception:
        await asyncio.to_thread(fail_mission, mission_id, "Impossible de traiter les acquisitions Sentinel-2.", run_id=run_id)
        logger.exception("Direct workflow execution failed workflow=%s mission=%s", workflow_id, mission_id)
        raise HTTPException(500, detail="Impossible de traiter les acquisitions Sentinel-2.")
    finally:
        heartbeat_task.cancel()
        await asyncio.gather(heartbeat_task, return_exceptions=True)

    if lease_lost.is_set():
        raise HTTPException(409, detail="Bail perdu pendant l’exécution : finalisation refusée.")

    if stats.get("tiled"):
        consumed = int(stats.get("tiles_computed_now", estimated_units))
        checkpoints_done = int(stats.get("tiles_from_checkpoint", 0)) + int(stats.get("tiles_computed_now", 0))
    else:
        consumed = 1
        checkpoints_done = 1

    payload = _build_result_payload(
        workflow_id=workflow_id,
        workflow_version=workflow_version,
        mission_id=mission_id,
        run_id=run_id,
        before_year=before_year,
        after_year=after_year,
        stats=stats,
        layers=layers,
    )
    try:
        final_row = await asyncio.to_thread(
            finalize_mission,
            mission_id=mission_id,
            consumed_units=consumed,
            result_payload=payload,
            run_id=run_id,
            lease_owner=lease_owner,
            checkpoints_completed=checkpoints_done,
        )
    except (MissionCancelledError, StaleRunError) as exc:
        raise HTTPException(409, detail=str(exc))

    result = dict(final_row["result"] or payload)
    result["idempotent_replay"] = False
    return result


@router.post("/execute")
async def execute_direct_workflow(
    req: DirectWorkflowRequest,
    authorization: Annotated[Optional[str], Header()] = None,
) -> Dict[str, Any]:
    """Execute a qualified deterministic workflow directly without Mtumishi or any AI model."""
    config = load_config()
    user_id = await asyncio.to_thread(
        _verify_supabase_jwt, authorization, config.supabase_url, config.supabase_service_role_key
    )
    if not user_id:
        raise HTTPException(401, detail="Connectez-vous pour exécuter une analyse directe.")

    if req.workflow_id not in DIRECT_WORKFLOWS:
        raise HTTPException(400, detail=f"Workflow direct non activé : {req.workflow_id}")

    before_year, after_year = _validate_deforestation_params(req.params)
    estimated_units, _is_tiled = _estimate_units(req.geometry)
    default_budget = int(getattr(config, "default_reserved_units", 12))
    input_fp = canonical_workflow_fingerprint(req.model_dump(mode="json"))

    try:
        action, row = await asyncio.to_thread(
            reserve_or_get_mission,
            user_id=user_id,
            project_id=req.project_id,
            idempotency_key=req.idempotency_key,
            input_fingerprint=input_fp,
            workflow_id=req.workflow_id,
            estimated_units=estimated_units,
            default_budget=default_budget,
        )
    except IdempotencyConflictError as exc:
        raise HTTPException(409, detail=str(exc))
    except MissionCancelledError as exc:
        raise HTTPException(409, detail=str(exc))
    except InsufficientBudgetError as exc:
        raise HTTPException(422, detail=str(exc))

    if action == "replay" and row.get("result"):
        replayed = dict(row["result"])
        replayed["idempotent_replay"] = True
        return replayed

    if action == "in_flight":
        for _ in range(300):
            await asyncio.sleep(0.05)
            latest = await asyncio.to_thread(get_workflow_mission, user_id, row["mission_id"])
            if latest["status"] == "completed" and latest.get("result"):
                replayed = dict(latest["result"])
                replayed["idempotent_replay"] = True
                return replayed
            if latest["status"] == "cancelled":
                raise HTTPException(409, detail="Cette mission a été annulée.")
            if latest["status"] == "failed":
                raise HTTPException(422, detail=latest.get("error_detail") or "Échec du traitement.")
        raise HTTPException(409, detail="Une exécution identique est déjà en cours.")

    if action == "failed":
        raise HTTPException(422, detail=row.get("error_detail") or "La mission précédente a échoué. Utilisez la reprise explicite.")

    return await _execute_reserved_mission(
        mission_row=row,
        user_id=user_id,
        project_id=req.project_id,
        workflow_id=req.workflow_id,
        workflow_version=req.workflow_version,
        geometry=req.geometry,
        before_year=before_year,
        after_year=after_year,
        estimated_units=estimated_units,
    )


@router.get("/missions/{mission_id}")
async def get_direct_mission(
    mission_id: str,
    authorization: Annotated[Optional[str], Header()] = None,
) -> Dict[str, Any]:
    """Return persistent mission state, progress events, checkpoints, and budget snapshot."""
    config = load_config()
    user_id = await asyncio.to_thread(
        _verify_supabase_jwt, authorization, config.supabase_url, config.supabase_service_role_key
    )
    if not user_id:
        raise HTTPException(401, detail="Authentification requise.")
    try:
        row = await asyncio.to_thread(get_workflow_mission, user_id, mission_id)
    except MissionNotFoundError as exc:
        raise HTTPException(404, detail=str(exc))
    return {
        "mission_id": row["mission_id"],
        "run_id": row["run_id"],
        "project_id": row["project_id"],
        "workflow_id": row["workflow_id"],
        "status": row["status"],
        "checkpoints_completed": row["checkpoints_completed"],
        "progress_events": row["progress_events"],
        "budget": {
            "estimated_units": row["estimated_units"],
            "reserved_units": row["reserved_units"],
            "consumed_units": row["consumed_units"],
            "refunded_units": row["refunded_units"],
        },
        "result": row.get("result"),
        "error_detail": row.get("error_detail"),
    }


@router.post("/missions/{mission_id}/cancel")
async def cancel_direct_mission(
    mission_id: str,
    authorization: Annotated[Optional[str], Header()] = None,
) -> Dict[str, Any]:
    """Persistently cancel a direct workflow mission and refund unused reserved units."""
    config = load_config()
    user_id = await asyncio.to_thread(
        _verify_supabase_jwt, authorization, config.supabase_url, config.supabase_service_role_key
    )
    if not user_id:
        raise HTTPException(401, detail="Authentification requise.")
    try:
        row = await asyncio.to_thread(cancel_workflow_mission, user_id, mission_id)
    except MissionNotFoundError as exc:
        raise HTTPException(404, detail=str(exc))
    except IdempotencyConflictError as exc:
        raise HTTPException(409, detail=str(exc))
    return {
        "mission_id": row["mission_id"],
        "run_id": row["run_id"],
        "status": row["status"],
        "refunded_units": row["refunded_units"],
        "progress_events": row["progress_events"],
    }


@router.post("/missions/{mission_id}/resume")
async def resume_direct_mission(
    mission_id: str,
    req: DirectWorkflowRequest,
    authorization: Annotated[Optional[str], Header()] = None,
) -> Dict[str, Any]:
    """Explicitly resume a failed/incomplete direct mission: preserves mission_id and generates a new run_id."""
    config = load_config()
    user_id = await asyncio.to_thread(
        _verify_supabase_jwt, authorization, config.supabase_url, config.supabase_service_role_key
    )
    if not user_id:
        raise HTTPException(401, detail="Authentification requise.")

    before_year, after_year = _validate_deforestation_params(req.params)
    estimated_units, is_tiled = _estimate_units(req.geometry)
    default_budget = int(getattr(config, "default_reserved_units", 12))
    workflow_fp = canonical_workflow_fingerprint(req.model_dump(mode="json"))
    expected_plan = plan_tiled_grid(req.geometry)
    scientific_fp = compute_tile_input_fingerprint(
        req.geometry, expected_plan["crs"], expected_plan["width"], expected_plan["height"], before_year, after_year
    )

    # Check checkpoint integrity and compatibility on disk before reserving any resume units
    cp_dir = Path(tempfile.gettempdir()) / "mtumishi_workflow_checkpoints"
    cp_digest = hashlib.sha256(f"user:{user_id}:{req.project_id}:{mission_id}".encode("utf-8")).hexdigest()[:24]
    cp_file = cp_dir / f"{cp_digest}.json"
    cp_status = _validate_checkpoint_file(
        cp_file,
        owner_scope=f"user:{user_id}",
        project_id=req.project_id,
        mission_id=mission_id,
        expected_scientific_fp=scientific_fp,
        expected_plan=expected_plan,
        before_year=before_year,
        after_year=after_year,
    )

    try:
        action, row = await asyncio.to_thread(
            prepare_mission_resume,
            user_id,
            mission_id,
            default_budget,
            expected_fingerprint=workflow_fp,
            expected_project_id=req.project_id,
        )
    except MissionNotFoundError as exc:
        raise HTTPException(404, detail=str(exc))
    except (MissionCancelledError, IdempotencyConflictError) as exc:
        raise HTTPException(409, detail=str(exc))
    except InsufficientBudgetError as exc:
        raise HTTPException(422, detail=str(exc))

    if action == "replay" and row.get("result"):
        replayed = dict(row["result"])
        replayed["idempotent_replay"] = True
        return replayed

    if action == "in_flight":
        raise HTTPException(409, detail="Une reprise est déjà active pour cette mission.")

    if is_tiled and int(row.get("reserved_units", 0)) == 0 and cp_status == "absent":
        await asyncio.to_thread(fail_mission, mission_id, "Checkpoint manquant pour reprise à solde nul.", run_id=row["run_id"])
        raise HTTPException(409, detail="Reprise refusée : checkpoint scientifique absent pour finaliser sans crédit supplémentaire.")

    return await _execute_reserved_mission(
        mission_row=row,
        user_id=user_id,
        project_id=req.project_id,
        workflow_id=req.workflow_id,
        workflow_version=req.workflow_version,
        geometry=req.geometry,
        before_year=before_year,
        after_year=after_year,
        estimated_units=estimated_units,
    )
