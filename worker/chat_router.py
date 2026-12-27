"""FastAPI router for Mtumishi real-time synchronous chat endpoints."""
from __future__ import annotations

import logging
import time
import uuid
from datetime import datetime, timezone
from typing import Annotated, Any, Dict, List, Optional

from fastapi import APIRouter, Header, HTTPException
from pydantic import BaseModel, Field

from worker.config import load_config
from worker.resume_cache import (
    canonical_input_fingerprint,
    check_resume_allowed,
    effective_owner,
    effective_project,
    install_branch_wrappers,
)

logger = logging.getLogger("geocongoai.worker.chat")

router = APIRouter(prefix="/api/v1/chat", tags=["mtumishi-chat"])


class ChatMessageRequest(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=32000, description="User prompt or greeting")
    context: Optional[Dict[str, Any]] = Field(default=None, description="Optional GIS context (bbox, province, etc.)")
    session_id: Optional[str] = Field(default=None, description="Client session ID")
    model_name: Optional[str] = Field(default=None, description="Model to use (defaults to gemini-2.5-flash)")
    runtime: Optional[str] = Field(default="auto", description="'auto', 'native', or 'antigravity'")


class ChatMessageResponse(BaseModel):
    status: str
    run_id: str
    mission_id: str
    reply: str
    summary: Optional[str] = None
    is_conversational: bool = False
    runtime_used: str = "native"
    steps: List[Dict[str, Any]] = Field(default_factory=list)
    sources: List[Dict[str, Any]] = Field(default_factory=list)
    unknown_citations: List[int] = Field(default_factory=list)
    thoughts: List[str] = Field(default_factory=list)
    qgis_scripts: List[str] = Field(default_factory=list)
    execution_ms: float = 0.0
    used_model: Optional[str] = None
    requested_model: Optional[str] = None
    fallback: bool = False
    attempts: List[Dict[str, Any]] = Field(default_factory=list)


@router.get("/health")
def chat_health() -> Dict[str, Any]:
    """Instant health check to verify that Mtumishi chat worker is alive."""
    return {
        "status": "online",
        "service": "mtumishi-chat",
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


@router.post("", response_model=ChatMessageResponse)
def fast_chat(req: ChatMessageRequest, authorization: Annotated[Optional[str], Header()] = None,
              x_geocongo_api_key: Annotated[Optional[str], Header()] = None) -> ChatMessageResponse:
    """Execute a synchronous conversational or analytical query without blocking on the DB queue."""
    from worker.agent_stream_router import _verify_supabase_jwt, _get_or_create_session
    if x_geocongo_api_key is not None or (req.context or {}).get("source") == "qgis":
        raise HTTPException(401, detail="Utilisez la route QGIS dédiée")
    config = load_config()
    user_id = _verify_supabase_jwt(authorization, config.supabase_url, config.supabase_service_role_key)
    t0 = time.time()
    prompt = req.prompt
    if not prompt.strip():
        raise HTTPException(status_code=400, detail="Prompt vide")

    # 1. Vérification intention conversationnelle (salutations, politesse, aide, identité)
    is_conversational = False
    try:
        from worker.web_tools import is_greeting
        is_conversational = bool(is_greeting(prompt)) and not any(
            (req.context or {}).get(k) for k in ("attachment", "user_question", "gundua_study"))
    except Exception:
        pass

    from worker.openrouter_client import MODEL_UNAVAILABLE_MESSAGE

    try:
        model = req.model_name or config.default_model_name
        from worker.agent_stream_router import GeoCongoClient
        client = GeoCongoClient(access_token=authorization.partition(" ")[2].strip(),
                                supabase_url=config.supabase_url, timeout=120.0) if user_id and authorization else None
        mtumishi = _get_or_create_session(
            "", "native" if is_conversational else "antigravity", model,
            config.gemini_api_key, config.qgis_rpc_port, getattr(config, "openrouter_api_key", None),
            user_id=user_id, tool_client=client,
        )
        from worker.runtime import build_context, restore_history
        from worker.pekua import register_pekua_tools
        from worker.gundua import register_gundua
        from worker.web_tools import WebTools
        register_pekua_tools(mtumishi)
        register_gundua(mtumishi, [])
        if isinstance(getattr(mtumishi, "registry", None), WebTools):
            mtumishi.registry.scope_analysis(prompt)
            mtumishi.registry.set_drillhole_context((req.context or {}).get("metadata"))
        ctx_dict = req.context or {}
        run_id = str(uuid.uuid4())
        resume_mid = ctx_dict.get("resume_mission_id")
        if isinstance(resume_mid, str) and resume_mid and not user_id:
            raise HTTPException(status_code=401, detail="Connectez-vous pour reprendre une mission.")
        owner_scope = effective_owner(user_id, req.session_id or run_id)
        project_scope = effective_project(ctx_dict)
        mission_id = str(resume_mid) if isinstance(resume_mid, str) and resume_mid else run_id
        mission_fp = canonical_input_fingerprint(prompt, ctx_dict)
        if isinstance(resume_mid, str) and resume_mid:
            err_msg = check_resume_allowed(owner_scope, project_scope, resume_mid, mission_fp)
            if err_msg:
                raise HTTPException(status_code=409, detail=err_msg)
        install_branch_wrappers(
            mtumishi,
            owner_scope=owner_scope,
            project_scope=project_scope,
            mission_id=mission_id,
            mission_fp=mission_fp,
            prompt=prompt,
            context_dict=ctx_dict,
            resume_mid=resume_mid if isinstance(resume_mid, str) else None,
        )
        restore_history(mtumishi, ctx_dict)
        result = mtumishi.run(prompt, context_override=build_context(ctx_dict))
        raw_status = getattr(result.status, "value", result.status)
        if raw_status in ("error", "failed"):
            raise HTTPException(status_code=503, detail=MODEL_UNAVAILABLE_MESSAGE)
        steps = getattr(result, "steps", []) or []
        step_statuses = {str(s.get("status", "")).lower() for s in steps if isinstance(s, dict)}
        if "auth_required" in step_statuses:
            final_status = "partial" if "success" in step_statuses else "auth_required"
        elif raw_status in ("success", "completed"):
            final_status = "completed"
        else:
            final_status = str(raw_status)
        reply = result.summary or "Analyse terminée."
        if reply.startswith("[Fallback NativeRuntime:"):
            reply = reply.partition("]")[2].lstrip()
        exec_ms = round((time.time() - t0) * 1000, 2)
        meta = getattr(result, "metadata", None) or {}
        used_model = "native" if is_conversational else meta.get("used_model") or getattr(mtumishi.runtime, "model_name", model)
        requested_model = meta.get("requested_model") or model
        fallback_used = bool(meta.get("fallback", False)) or (used_model == "native" and requested_model != "native")
        return ChatMessageResponse(
            status=final_status,
            run_id=run_id,
            mission_id=mission_id,
            reply=reply,
            summary=reply,
            is_conversational=is_conversational,
            runtime_used=meta.get("runtime") or mtumishi.runtime_type,
            steps=steps,
            **mtumishi.answer_references.finish(reply),
            qgis_scripts=[],
            execution_ms=exec_ms,
            used_model=used_model,
            requested_model=requested_model,
            fallback=fallback_used,
            attempts=meta.get("attempts") or [],
        )
    except HTTPException:
        raise
    except Exception:
        logger.exception("Fast chat execution failed")
        raise HTTPException(status_code=503, detail=MODEL_UNAVAILABLE_MESSAGE)
