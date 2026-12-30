"""Canonical input fingerprinting and selective branch resume cache."""
from __future__ import annotations

import hashlib
import inspect
import json
from collections import OrderedDict
from typing import Any, Dict, Optional

_MAX_MISSIONS = 100
_COMPLETED_MISSIONS: OrderedDict[tuple[str, str, str], Dict[str, Any]] = OrderedDict()


def effective_owner(user_id: Optional[str], session_id: str) -> str:
    return f"user:{user_id}" if user_id else f"guest:{session_id}"


def effective_project(context_dict: Optional[Dict[str, Any]]) -> str:
    if isinstance(context_dict, dict):
        return str(context_dict.get("project_id") or "default")
    return "default"


def canonical_input_fingerprint(
    prompt: str,
    context_dict: Optional[Dict[str, Any]],
    tool_name: Optional[str] = None,
    args: Optional[Dict[str, Any]] = None,
) -> str:
    clean_ctx = {
        k: v
        for k, v in (context_dict or {}).items()
        if k not in (
            "resume_mission_id",
            "resume_branch",
            "conversation_history",
            "recovery_mode",
            "completed_steps",
            "partial_answer",
            "previous_model",
            "previous_charged_units",
            "previous_steps",
        )
    }
    payload = {
        "prompt": prompt,
        "context": clean_ctx,
        "tool": tool_name,
        "args": args or {},
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode("utf-8")).hexdigest()


def _normalize_call_args(fn: Any, args: tuple, kwargs: dict) -> Dict[str, Any]:
    try:
        sig = inspect.signature(fn)
        bound = sig.bind_partial(*args, **kwargs)
        bound.apply_defaults()
        return dict(bound.arguments)
    except Exception:
        return {"_pos": list(args), **kwargs}


def is_reusable_tool_result(res: Any) -> bool:
    """Only completed/successful tool outputs without errors are eligible for resume caching."""
    if res is None:
        return False
    if isinstance(res, dict):
        if res.get("error") or res.get("errors"):
            return False
        status = str(res.get("status", "")).strip().lower()
        if status and status not in ("success", "completed"):
            return False
    return True


def register_mission_state(
    owner_scope: str,
    project_scope: str,
    mission_id: str,
    mission_fp: str,
) -> None:
    """Ensure a recoverable mission exists in _COMPLETED_MISSIONS even before any tool finishes."""
    key = (owner_scope, project_scope, mission_id)
    entry = _COMPLETED_MISSIONS.setdefault(
        key,
        {"mission_fingerprint": mission_fp, "branches": {}, "cancelled": False},
    )
    if not entry.get("mission_fingerprint"):
        entry["mission_fingerprint"] = mission_fp
    _COMPLETED_MISSIONS.move_to_end(key)
    while len(_COMPLETED_MISSIONS) > _MAX_MISSIONS:
        _COMPLETED_MISSIONS.popitem(last=False)


def mark_mission_cancelled(owner_scope: str, project_scope: str, mission_id: str) -> None:
    key = (owner_scope, project_scope, mission_id)
    entry = _COMPLETED_MISSIONS.setdefault(key, {"mission_fingerprint": "", "branches": {}, "cancelled": True})
    entry["cancelled"] = True
    try:
        from worker.workflows_store import persist_cancellation
        persist_cancellation(owner_scope, project_scope, mission_id)
    except Exception:
        pass


def check_resume_allowed(
    owner_scope: str,
    project_scope: str,
    resume_mid: str,
    mission_fp: str,
) -> Optional[str]:
    try:
        from worker.workflows_store import is_mission_cancelled
        if is_mission_cancelled(owner_scope, project_scope, resume_mid):
            return "Reprise refusée : cette mission a été annulée. Démarrez une nouvelle mission."
    except Exception:
        pass
    prior = _COMPLETED_MISSIONS.get((owner_scope, project_scope, resume_mid))
    if prior is None:
        return "Reprise refusée : mission introuvable ou non autorisée pour ce compte/projet."
    if prior.get("cancelled"):
        return "Reprise refusée : cette mission a été annulée. Démarrez une nouvelle mission."
    if prior.get("mission_fingerprint") != mission_fp:
        return "Reprise incompatible : les données ou paramètres scientifiques ont changé. Lancez une nouvelle mission."
    return None


def install_branch_wrappers(
    agent: Any,
    *,
    owner_scope: str,
    project_scope: str,
    mission_id: str,
    mission_fp: str,
    prompt: str,
    context_dict: Dict[str, Any],
    resume_mid: Optional[str] = None,
) -> None:
    """Wrap registered tools to cache successful branches by canonical input fingerprint."""
    prior_branches: Dict[tuple[str, str], Any] = {}
    if isinstance(resume_mid, str) and resume_mid:
        prior = _COMPLETED_MISSIONS.get((owner_scope, project_scope, resume_mid), {})
        prior_branches = dict(prior.get("branches", {}))

    tools = agent.registry.list_tools() if hasattr(agent, "registry") and hasattr(agent.registry, "list_tools") else []
    for tool in tools:
        if getattr(tool, "_resume_wrapped", False):
            continue
        orig_fn = tool.handler

        def _wrapped(*h_args, _fn=orig_fn, _tool_name=tool.name, **h_kwargs):
            norm_args = _normalize_call_args(_fn, h_args, h_kwargs)
            call_fp = canonical_input_fingerprint(prompt, context_dict, _tool_name, norm_args)
            if isinstance(resume_mid, str) and resume_mid:
                if (_tool_name, call_fp) in prior_branches:
                    return prior_branches[(_tool_name, call_fp)]
            res = _fn(*h_args, **h_kwargs)
            if is_reusable_tool_result(res):
                key = (owner_scope, project_scope, str(resume_mid or mission_id))
                entry = _COMPLETED_MISSIONS.setdefault(
                    key,
                    {"mission_fingerprint": mission_fp, "branches": {}, "cancelled": False},
                )
                entry["branches"][(_tool_name, call_fp)] = res
                _COMPLETED_MISSIONS.move_to_end(key)
                while len(_COMPLETED_MISSIONS) > _MAX_MISSIONS:
                    _COMPLETED_MISSIONS.popitem(last=False)
            return res

        _wrapped._resume_wrapped = True  # type: ignore[attr-defined]
        tool.handler = _wrapped
