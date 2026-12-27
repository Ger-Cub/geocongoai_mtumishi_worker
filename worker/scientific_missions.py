"""Opt-in single-host checkpoints for deterministic, offline SDK operations."""
import json
import os
import sqlite3
from contextlib import closing
from uuid import UUID

from fastapi import APIRouter, Depends, Header, HTTPException
from pydantic import BaseModel, Field, model_validator
from geocongoai.mtumishi.tools import ToolRegistry

from worker.web_tools import require_clustering
from worker.agent_stream_router import _verify_supabase_jwt, load_config

router = APIRouter(prefix="/api/v1/scientific-missions")
ALLOWED = {
    "scientific_temporal_coverage_check", "scientific_unit_consistency_check",
    "scientific_crs_consistency_check", "scientific_surface_consistency_check",
    "chimbua_compute_drillholes", "chimbua_analyse_forages_3d",
}


class Operation(BaseModel):
    tool: str
    arguments: dict

    @model_validator(mode="after")
    def validate_tool(self):
        if self.tool not in ALLOWED or "output_html_path" in self.arguments:
            raise ValueError("Opération non autorisée")
        return self


class Plan(BaseModel):
    budget: int = Field(ge=1)
    operations: list[Operation] = Field(min_length=1, max_length=20)

    @model_validator(mode="after")
    def validate_size(self):
        if len(self.model_dump_json().encode()) > 65536:
            raise ValueError("Mission trop volumineuse")
        return self


def identity(authorization: str | None = Header(None)):
    path = os.getenv("MTUMISHI_MISSION_DB")
    if not path:
        raise HTTPException(404)
    cfg = load_config()
    owner = _verify_supabase_jwt(authorization, cfg.supabase_url, cfg.supabase_service_role_key)
    if not owner:
        raise HTTPException(401)
    return path, owner


def checkpoint(identity, mission, action, plan=None, expected=None):
    path, owner = identity
    key = (owner, str(mission))
    # A transaction includes exactly one bounded, side-effect-free calculation.
    # Process death rolls it back together with its unit of work.
    with closing(sqlite3.connect(path, timeout=10)) as db, db:
        db.execute("CREATE TABLE IF NOT EXISTS missions(owner TEXT,id TEXT,state TEXT,PRIMARY KEY(owner,id))")
        db.execute("BEGIN IMMEDIATE" if action != "read" else "BEGIN")
        row = db.execute("SELECT state FROM missions WHERE owner=? AND id=?", key).fetchone()
        state = json.loads(row[0]) if row else None
        if action == "create":
            if state and state["plan"] != plan.model_dump(mode="json"):
                raise HTTPException(409, "Identifiant déjà utilisé")
            if not state:
                if plan.budget > int(os.getenv("MTUMISHI_MISSION_LIMIT", "5")):
                    raise HTTPException(422, "Budget supérieur au plafond du serveur")
                state = dict(plan=plan.model_dump(mode="json"), status="ready", results=[])
        elif not state:
            raise HTTPException(404)
        elif action == "cancel" and state["status"] == "ready":
            state["status"] = "cancelled"
        elif action == "resume" and state["status"] == "ready":
            index = len(state["results"])
            if index != expected:
                raise HTTPException(409, "Checkpoint dépassé")
            operations = state["plan"]["operations"]
            op = operations[index]
            try:
                if op["tool"] == "chimbua_analyse_forages_3d":
                    require_clustering()
                result = ToolRegistry().execute(op["tool"], op["arguments"], profile="web")
                json.dumps(result, allow_nan=False)
            except (TypeError, ValueError, KeyError):
                raise HTTPException(422, "Paramètres ou résultat scientifique invalides")
            state["results"].append(result)
            if result.get("status") != "success":
                state["status"] = "failed"
            elif index + 1 == len(operations):
                state["status"] = "completed"
            elif index + 1 >= state["plan"]["budget"]:
                state["status"] = "budget_exhausted"
        if action != "read":
            db.execute("INSERT OR REPLACE INTO missions VALUES(?,?,?)", (*key, json.dumps(state)))
        spent = len(state["results"])
        return dict(id=str(mission), status=state["status"], results=state["results"],
                    checkpoint=spent, remaining=state["plan"]["budget"] - spent)


@router.put("/{mission}")
def create(mission: UUID, plan: Plan, user=Depends(identity)):
    return checkpoint(user, mission, "create", plan)


@router.get("/{mission}")
def read(mission: UUID, user=Depends(identity)):
    return checkpoint(user, mission, "read")


@router.post("/{mission}/resume")
def resume(mission: UUID, expected: int, user=Depends(identity)):
    return checkpoint(user, mission, "resume", expected=expected)


@router.post("/{mission}/cancel")
def cancel(mission: UUID, user=Depends(identity)):
    return checkpoint(user, mission, "cancel")
