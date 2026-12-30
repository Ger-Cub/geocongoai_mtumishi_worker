"""Tests for ModelHealthRegistry, circuit breaker, interruption classification, and clean RAG references."""
import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from worker.model_health import ModelHealthRegistry, enrich_models_with_health, classify_interruption_reason
from worker.references import References, clean_excerpt_text
from worker.resume_cache import canonical_input_fingerprint, check_resume_allowed, register_mission_state
from worker.chat_billing import ChatBilling
import asyncio
import json
import os
import uuid


def test_circuit_breaker_and_user_error_isolation():
    reg = ModelHealthRegistry(failure_threshold=2, unavailable_cooldown=60.0, rate_limit_cooldown=30.0)
    # 401/402 user errors must NEVER penalize the model
    reg.record_failure("m/free:free", http_status=402, user_error=True)
    assert reg.get_health("m/free:free").availability == "unknown"

    # 429 rate limit
    reg.record_failure("m/free:free", http_status=429, retry_after_seconds=45)
    assert reg.get_health("m/free:free").availability == "rate_limited"

    # Repeated 503 -> unavailable
    reg.record_failure("m/bad:free", http_status=503)
    assert reg.get_health("m/bad:free").availability == "degraded"
    reg.record_failure("m/bad:free", http_status=503)
    assert reg.get_health("m/bad:free").availability == "unavailable"

    # Success restores availability
    reg.record_success("m/good:free", latency_ms=210.0)
    assert reg.get_health("m/good:free").availability == "available"

    enriched = enrich_models_with_health(
        [
            {"id": "m/bad:free", "name": "Bad", "tier": "gratuit", "provider": "OpenRouter", "supports_tools": True},
            {"id": "m/good:free", "name": "Good", "tier": "gratuit", "provider": "OpenRouter", "supports_tools": True},
            {"id": "m/notools:free", "name": "NoTools", "tier": "gratuit", "provider": "OpenRouter", "supports_tools": False},
        ],
        registry=reg,
        include_unavailable=False,
    )
    ids = [m["id"] for m in enriched]
    assert "m/good:free" in ids
    assert "m/bad:free" not in ids
    assert "m/notools:free" not in ids


def test_classify_interruption_reason():
    assert classify_interruption_reason(outcome="success", http_status=None) is None
    assert classify_interruption_reason(outcome="failed", http_status=429, interrupted=True) == "model_rate_limited"
    assert classify_interruption_reason(outcome="failed", http_status=402, interrupted=True) == "insufficient_balance"
    assert classify_interruption_reason(outcome="partial", http_status=None, timed_out=True, interrupted=True) == "model_timeout"
    assert classify_interruption_reason(outcome="awaiting_input", http_status=None, pending_questions=True) == "missing_information"


def test_references_unwraps_serialized_python_dict_and_preserves_page():
    refs = References()
    rows = [
        {
            "document_id": "11111111-1111-1111-1111-111111111111",
            "title": "Géologie du Congo",
            "author": "A. Cahen",
            "year": 2022,
            "relevantChunks": [
                "{'content': '68\\\\n\\\\nLes formations géologiques du Congo...', 'similarity': 0.88}",
                {"content": "Deuxième passage sur le Katanga.", "page_number": 69, "block_id": "doc:p69:c1"},
            ],
        }
    ]
    out = refs.register(rows, "pekua_search_documents")
    assert len(out[0]["passages"]) == 2
    p0, p1 = out[0]["passages"]
    assert not p0["excerpt"].startswith("{")
    assert "Les formations géologiques du Congo" in p0["excerpt"]
    assert p1["page"] == 69
    assert p1["page_number"] == 69
    assert p1["block_id"] == "doc:p69:c1"
    assert clean_excerpt_text("{'content': 'Ligne 1\\nLigne 2'}") == "Ligne 1\nLigne 2"

def test_resume_with_pdf_ocr_geometry_and_fingerprint_integrity():
    owner = f"user:{uuid.uuid4()}"
    project = "default"
    mid = str(uuid.uuid4())
    prompt = "Analyse la zone avec le PDF joint."
    orig_ctx = {
        "geometry": {"type": "Polygon", "coordinates": [[[25.4, -10.7], [25.5, -10.7], [25.5, -10.6], [25.4, -10.7]]]},
        "attachment": {"name": "rapport_katanga.pdf", "text": "Teneur moyenne Cu 3.45%"},
    }
    fp_orig = canonical_input_fingerprint(prompt, orig_ctx)
    register_mission_state(owner, project, mid, fp_orig)

    # Resuming with preserved context + recovery metadata + model switch MUST succeed
    resume_ctx = {
        **orig_ctx,
        "resume_mission_id": mid,
        "recovery_mode": True,
        "completed_steps": ["pekua_search_documents"],
        "previous_model": "openrouter/free",
    }
    fp_resume = canonical_input_fingerprint(prompt, resume_ctx)
    assert fp_resume == fp_orig
    assert check_resume_allowed(owner, project, mid, fp_resume) is None

    # Resuming when attachment or geometry disappears MUST be rejected
    ctx_no_att = {"geometry": orig_ctx["geometry"], "resume_mission_id": mid}
    assert check_resume_allowed(owner, project, mid, canonical_input_fingerprint(prompt, ctx_no_att)) is not None
    ctx_no_geo = {"attachment": orig_ctx["attachment"], "resume_mission_id": mid}
    assert check_resume_allowed(owner, project, mid, canonical_input_fingerprint(prompt, ctx_no_geo)) is not None


def test_simulated_billing_idempotency_and_ceiling():
    class FakeConfig:
        supabase_url = "https://example.supabase.co"
        supabase_service_role_key = "srv-key"

    os.environ["MTUMISHI_APPROVED_USD_PER_MILLION"] = json.dumps({"openai/gpt-4o-mini": {"input": 0.15, "output": 0.6}})
    req_obj = type("Req", (), {"payment_id": uuid.uuid4(), "approved_units": 50, "model_name": "openai/gpt-4o-mini"})()
    billing = ChatBilling.from_request(FakeConfig(), "user-1", req_obj, "openai/gpt-4o-mini")
    assert billing is not None

    # Simulated server-side holds table with primary key on request_id
    holds = {}
    balance = {"u": 100}

    async def fake_rpc(name, **params):
        rid = billing.ids["p_request"]
        if name == "mtumishi_authorize_ai":
            if rid in holds:
                raise ValueError("duplicate key value violates unique constraint mtumishi_ai_holds_pkey")
            limit = params["p_limit"]
            if balance["u"] < limit:
                raise ValueError("Insufficient balance")
            balance["u"] -= limit
            holds[rid] = {"limit": limit, "charged": None}
            return "0.2"
        if name == "mtumishi_settle_ai":
            h = holds[rid]
            if h["charged"] is not None:
                return h["charged"]
            units = min(h["limit"], 12)
            balance["u"] += h["limit"] - units
            h["charged"] = units
            return units

    billing.rpc = fake_rpc

    async def run_sim():
        # 1. Normal authorize + settle
        await billing.run(lambda: asyncio.sleep(0))
        assert balance["u"] == 88
        # 2. Idempotent settle replay (e.g. network retry on settle) does not double refund/charge
        s2 = await billing.rpc("mtumishi_settle_ai", p_input=10, p_output=10, p_input_usd="0.01", p_output_usd="0.01")
        assert s2 == 12
        assert balance["u"] == 88
        # 3. Duplicate authorize with same payment_id (double-click / retry) is rejected without deducting balance
        try:
            await billing.rpc("mtumishi_authorize_ai", p_model="openai/gpt-4o-mini", p_limit=50)
            assert False, "Duplicate payment_id must be rejected"
        except ValueError:
            pass
        assert balance["u"] == 88

    asyncio.run(run_sim())
