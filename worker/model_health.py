"""Centralized server-side model availability tracking and circuit breaker."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta, timezone
from threading import Lock
import time
from typing import Any, Dict, List, Literal, Optional

ModelAvailability = Literal[
    "available",
    "degraded",
    "rate_limited",
    "unavailable",
    "incompatible",
    "unknown",
]

DEFAULT_FAILURE_THRESHOLD = 3
DEFAULT_UNAVAILABLE_COOLDOWN_SECONDS = 300.0
DEFAULT_RATE_LIMIT_COOLDOWN_SECONDS = 60.0
DEFAULT_DEGRADED_COOLDOWN_SECONDS = 120.0


def _iso_now(offset_seconds: float = 0.0) -> str:
    dt = datetime.now(timezone.utc) + timedelta(seconds=offset_seconds)
    return dt.isoformat()


@dataclass
class ModelHealth:
    model_id: str
    provider: str
    availability: ModelAvailability = "unknown"
    last_checked_at: str = field(default_factory=_iso_now)
    last_successful_at: Optional[str] = None
    consecutive_failures: int = 0
    average_latency_ms: Optional[float] = None
    supported_capabilities: List[str] = field(default_factory=lambda: ["streaming", "tools"])
    retry_after: Optional[str] = None
    reason: Optional[str] = None
    # Internal monotonic timestamp until which the circuit stays open
    _blocked_until: float = field(default=0.0, repr=False)

    def to_dict(self) -> Dict[str, Any]:
        payload = asdict(self)
        payload.pop("_blocked_until", None)
        # Expose camelCase aliases alongside snake_case for frontend compatibility
        payload["modelId"] = self.model_id
        payload["lastCheckedAt"] = self.last_checked_at
        payload["lastSuccessfulAt"] = self.last_successful_at
        payload["consecutiveFailures"] = self.consecutive_failures
        payload["averageLatencyMs"] = self.average_latency_ms
        payload["supportedCapabilities"] = list(self.supported_capabilities)
        payload["retryAfter"] = self.retry_after
        return payload


class ModelHealthRegistry:
    """Thread-safe circuit breaker & health registry for AI models."""

    def __init__(
        self,
        failure_threshold: int = DEFAULT_FAILURE_THRESHOLD,
        unavailable_cooldown: float = DEFAULT_UNAVAILABLE_COOLDOWN_SECONDS,
        rate_limit_cooldown: float = DEFAULT_RATE_LIMIT_COOLDOWN_SECONDS,
        degraded_cooldown: float = DEFAULT_DEGRADED_COOLDOWN_SECONDS,
    ) -> None:
        self._lock = Lock()
        self._records: Dict[str, ModelHealth] = {}
        self.failure_threshold = failure_threshold
        self.unavailable_cooldown = unavailable_cooldown
        self.rate_limit_cooldown = rate_limit_cooldown
        self.degraded_cooldown = degraded_cooldown

    def _get_or_init(self, model_id: str, provider: str = "OpenRouter", capabilities: Optional[List[str]] = None) -> ModelHealth:
        rec = self._records.get(model_id)
        if rec is None:
            rec = ModelHealth(
                model_id=model_id,
                provider=provider,
                supported_capabilities=list(capabilities or ["streaming", "tools"]),
            )
            self._records[model_id] = rec
        elif capabilities:
            rec.supported_capabilities = list(capabilities)
        return rec

    def record_success(self, model_id: str, latency_ms: float, provider: str = "OpenRouter") -> ModelHealth:
        now_iso = _iso_now()
        with self._lock:
            rec = self._get_or_init(model_id, provider=provider)
            rec.availability = "available"
            rec.consecutive_failures = 0
            rec.last_checked_at = now_iso
            rec.last_successful_at = now_iso
            rec.retry_after = None
            rec.reason = None
            rec._blocked_until = 0.0
            if rec.average_latency_ms is None:
                rec.average_latency_ms = round(latency_ms, 1)
            else:
                rec.average_latency_ms = round(rec.average_latency_ms * 0.7 + latency_ms * 0.3, 1)
            return rec

    def record_failure(
        self,
        model_id: str,
        *,
        provider: str = "OpenRouter",
        http_status: Optional[int] = None,
        retry_after_seconds: Optional[float] = None,
        reason: Optional[str] = None,
        incompatible_tools: bool = False,
        user_error: bool = False,
    ) -> ModelHealth:
        """Record a model failure. User auth/balance errors never penalize the model."""
        with self._lock:
            rec = self._get_or_init(model_id, provider=provider)
            if user_error or http_status in (401, 402):
                return rec

            now_mono = time.monotonic()
            rec.last_checked_at = _iso_now()
            rec.consecutive_failures += 1
            rec.reason = reason or rec.reason

            if incompatible_tools:
                rec.availability = "incompatible"
                rec.supported_capabilities = [c for c in rec.supported_capabilities if c != "tools"]
                rec._blocked_until = now_mono + self.unavailable_cooldown
                rec.retry_after = _iso_now(self.unavailable_cooldown)
                return rec

            if http_status == 429:
                wait_s = max(10.0, float(retry_after_seconds or self.rate_limit_cooldown))
                rec.availability = "rate_limited"
                rec._blocked_until = now_mono + wait_s
                rec.retry_after = _iso_now(wait_s)
                rec.reason = reason or "Limite de débit atteinte (HTTP 429)"
                return rec

            if http_status == 404 or rec.consecutive_failures >= self.failure_threshold:
                rec.availability = "unavailable"
                rec._blocked_until = now_mono + self.unavailable_cooldown
                rec.retry_after = _iso_now(self.unavailable_cooldown)
                rec.reason = reason or "Modèle temporairement exclu après échecs répétés"
                return rec

            rec.availability = "degraded"
            rec._blocked_until = now_mono + self.degraded_cooldown
            rec.retry_after = _iso_now(self.degraded_cooldown)
            return rec

    def get_health(self, model_id: str, provider: str = "OpenRouter", supports_tools: bool = True) -> ModelHealth:
        with self._lock:
            rec = self._records.get(model_id)
            if rec is None:
                caps = ["streaming", "tools"] if supports_tools else ["streaming"]
                return ModelHealth(
                    model_id=model_id,
                    provider=provider,
                    availability="incompatible" if not supports_tools else "unknown",
                    supported_capabilities=caps,
                    reason=None if supports_tools else "Outils non supportés",
                )

            now_mono = time.monotonic()
            # Half-open recovery once cooldown expires
            if rec.availability in ("rate_limited", "unavailable", "degraded") and rec._blocked_until and now_mono >= rec._blocked_until:
                rec.availability = "unknown"
                rec.retry_after = None
                rec._blocked_until = 0.0
            if not supports_tools and rec.availability != "incompatible":
                rec.availability = "incompatible"
                rec.reason = "Outils non supportés"
            return rec

    def clear(self) -> None:
        with self._lock:
            self._records.clear()


MODEL_HEALTH_REGISTRY = ModelHealthRegistry()


def classify_model_category(model: Dict[str, Any]) -> str:
    tier = model.get("tier", "payant")
    avail = model.get("availability", "unknown")
    mid = str(model.get("id", ""))
    if avail == "available" and (mid == "openrouter/free" or mid.endswith(":free") or mid == "gemini-2.5-flash"):
        return "recommended"
    if tier == "gratuit":
        return "free"
    pricing = model.get("pricing") or {}
    try:
        prompt_p = float(pricing.get("prompt") or 0)
        comp_p = float(pricing.get("completion") or 0)
    except (TypeError, ValueError):
        prompt_p, comp_p = 1.0, 1.0
    if (prompt_p + comp_p) <= 0.000006:
        return "paid_economic"
    return "paid_performant"


def enrich_models_with_health(
    models: List[Dict[str, Any]],
    *,
    registry: ModelHealthRegistry = MODEL_HEALTH_REGISTRY,
    provider_configured: Optional[Dict[str, bool]] = None,
    include_unavailable: bool = False,
) -> List[Dict[str, Any]]:
    enriched: List[Dict[str, Any]] = []
    for item in models:
        m = dict(item)
        mid = str(m.get("id") or "")
        provider = str(m.get("provider") or ("OpenRouter" if "/" in mid else "Google"))
        supports_tools = bool(m.get("supports_tools", True))

        if provider_configured is not None and not provider_configured.get(provider, True):
            health = ModelHealth(
                model_id=mid,
                provider=provider,
                availability="unavailable",
                supported_capabilities=["streaming"] if not supports_tools else ["streaming", "tools"],
                reason=f"Fournisseur {provider} non configuré",
            )
        else:
            health = registry.get_health(mid, provider=provider, supports_tools=supports_tools)

        m["availability"] = health.availability
        m["health"] = health.to_dict()
        m["category"] = classify_model_category(m)
        m["recommended"] = m["category"] == "recommended" or (
            health.availability == "available" and (m.get("tier") == "gratuit" or m["category"] == "paid_economic")
        )

        if not include_unavailable and health.availability in ("unavailable", "incompatible"):
            continue
        enriched.append(m)

    order = {"available": 0, "unknown": 1, "degraded": 2, "rate_limited": 3, "unavailable": 4, "incompatible": 5}
    enriched.sort(
        key=lambda x: (
            order.get(x.get("availability", "unknown"), 9),
            not bool(x.get("recommended")),
            x.get("tier") != "gratuit",
            str(x.get("name", "")).lower(),
        )
    )
    return enriched


def classify_interruption_reason(
    *,
    outcome: Optional[str],
    http_status: Optional[int],
    timed_out: bool = False,
    interrupted: bool = False,
    error_text: str = "",
    auth_required: bool = False,
    pending_questions: bool = False,
    unresolved_tools: bool = False,
) -> Optional[str]:
    """Classify a stream interruption into a structured MissionInterruptionReason."""
    if not interrupted and outcome in (None, "success", "completed") and not unresolved_tools and not auth_required:
        return None
    if auth_required:
        return "authentication_required"
    if pending_questions:
        return "missing_information"
    if http_status == 402:
        return "insufficient_balance"
    if http_status == 429:
        return "model_rate_limited"
    if timed_out:
        return "model_timeout"
    low = error_text.casefold()
    if "context" in low or "token" in low and ("limit" in low or "length" in low):
        return "context_limit"
    if "tool" in low and ("support" in low or "incompatib" in low):
        return "tool_incompatible"
    if http_status == 404 or "unavailable" in low or "unconfigured" in low:
        return "model_unavailable"
    if http_status and http_status >= 500:
        return "provider_error"
    if unresolved_tools and not interrupted:
        return "tool_error"
    if interrupted:
        return "provider_error"
    return "unknown"
