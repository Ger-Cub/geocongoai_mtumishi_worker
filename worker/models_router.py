"""FastAPI router for listing and testing available AI models (Gemini + OpenRouter)."""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Query
from pydantic import BaseModel, Field

try:
    from geocongoai.mtumishi.runtimes.openrouter import (
        fetch_openrouter_models,
        is_openrouter_model,
        test_openrouter_model,
    )
except ImportError:
    from worker.openrouter_client import (
        fetch_openrouter_models,
        is_openrouter_model,
        test_openrouter_model,
    )
from worker.config import load_config
from worker.model_health import MODEL_HEALTH_REGISTRY, enrich_models_with_health

logger = logging.getLogger("geocongoai.worker.models")

router = APIRouter(prefix="/api/v1/models", tags=["mtumishi-models"])

NATIVE_GEMINI_MODELS: List[Dict[str, Any]] = [
    {
        "id": "gemini-2.5-flash",
        "name": "Mtumishi · Standard (Gemini 2.5 Flash)",
        "description": "Modèle natif Google Gemini rapide pour les tâches géospatiales.",
        "context_length": 1000000,
        "pricing": {"prompt": 0.0, "completion": 0.0},
        "tier": "gratuit",
        "provider": "Google",
        "supports_tools": True,
    },
    {
        "id": "gemini-3.6-flash",
        "name": "Gemini 3.6 Flash",
        "description": "Modèle natif Google Gemini nouvelle génération.",
        "context_length": 1000000,
        "pricing": {"prompt": 0.0, "completion": 0.0},
        "tier": "gratuit",
        "provider": "Google",
        "supports_tools": True,
    },
    {
        "id": "gemini-2.5-pro",
        "name": "Gemini 2.5 Pro",
        "description": "Modèle natif Google Gemini Pro haute précision.",
        "context_length": 1000000,
        "pricing": {"prompt": 0.00000125, "completion": 0.00001},
        "tier": "payant",
        "provider": "Google",
        "supports_tools": True,
    },
]


class TestModelRequest(BaseModel):
    model: str = Field(..., min_length=1, description="Identifiant du modèle à tester")


@router.get("")
def list_models(
    refresh: bool = Query(default=False, description="Forcer le rafraîchissement depuis OpenRouter"),
    include_unavailable: bool = Query(default=False, description="Inclure les modèles indisponibles ou incompatibles"),
) -> Dict[str, Any]:
    """Retourne les modèles natifs Gemini et OpenRouter enrichis avec leur état de santé réel."""
    config = load_config()
    openrouter_models: List[Dict[str, Any]] = []
    openrouter_error: Optional[str] = None

    try:
        openrouter_models = fetch_openrouter_models(
            api_key=config.openrouter_api_key,
            force_refresh=refresh,
        )
    except Exception as exc:
        logger.warning("Impossible de charger les modèles OpenRouter: %s", exc)
        openrouter_error = str(exc)

    raw_models = list(NATIVE_GEMINI_MODELS) + list(openrouter_models)
    models = enrich_models_with_health(
        raw_models,
        registry=MODEL_HEALTH_REGISTRY,
        provider_configured={
            "Google": bool(config.gemini_api_key),
            "OpenRouter": bool(config.openrouter_api_key),
        },
        include_unavailable=include_unavailable,
    )

    return {
        "models": models,
        "openrouter_enabled": bool(config.openrouter_api_key),
        "openrouter_count": len(openrouter_models),
        "openrouter_error": openrouter_error,
        "available_count": sum(1 for m in models if m.get("availability") in ("available", "unknown")),
    }


@router.post("/test")
def test_model_endpoint(req: TestModelRequest) -> Dict[str, Any]:
    """Teste la disponibilité d'un modèle OpenRouter ou Gemini et met à jour le registre de santé."""
    model_id = req.model.strip()
    config = load_config()
    if is_openrouter_model(model_id):
        res = test_openrouter_model(model_id, api_key=config.openrouter_api_key)
        if res.get("ok"):
            MODEL_HEALTH_REGISTRY.record_success(model_id, float(res.get("latency", 0)) * 1000.0, provider="OpenRouter")
        else:
            err_msg = str(res.get("error") or "")
            status_code = 429 if "429" in err_msg else (404 if "404" in err_msg else 503)
            MODEL_HEALTH_REGISTRY.record_failure(model_id, provider="OpenRouter", http_status=status_code, reason=err_msg[:180])
        res["health"] = MODEL_HEALTH_REGISTRY.get_health(model_id, provider="OpenRouter").to_dict()
        return res
    ok = bool(config.gemini_api_key)
    if ok:
        MODEL_HEALTH_REGISTRY.record_success(model_id, 0.0, provider="Google")
    return {
        "ok": ok,
        "latency": 0.0,
        "preview": "Clé Gemini configurée" if ok else "GEMINI_API_KEY manquante",
        "health": MODEL_HEALTH_REGISTRY.get_health(model_id, provider="Google").to_dict(),
    }

@router.get("/paid-availability")
def paid_availability(model: str = Query(min_length=1, max_length=200)):
    """Check the exact tariff before collecting consent. No provider request."""
    from worker.chat_billing import ChatBilling
    from types import SimpleNamespace
    config = load_config()
    probe = SimpleNamespace(model_name=model, approved_units=1, payment_id="availability")
    return {"model": model, "available": bool(config.openrouter_api_key and
            ChatBilling.from_request(config, "availability", probe, model))}
