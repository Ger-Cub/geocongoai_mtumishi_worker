"""Runtime OpenRouter pour Mtumishi avec accès multimodèle et basculement automatique."""
from __future__ import annotations

import asyncio
import inspect
import json
import logging
import os
import re
import time
from pathlib import Path
from typing import Any, AsyncIterator, Callable, Dict, List, Optional

import httpx

from geocongoai.mtumishi.context import GeoSpatialContext
from geocongoai.mtumishi.events import GeoTraceEvent
from geocongoai.mtumishi.memory import MtumishiMemory
from geocongoai.mtumishi.runtimes.base import BaseRuntime
from geocongoai.mtumishi.runtimes.native import NativeRuntime
from geocongoai.mtumishi.tools import GeoTool

logger = logging.getLogger("geocongoai.mtumishi.openrouter")

OPENROUTER_MODELS_URL = "https://openrouter.ai/api/v1/models"
OPENROUTER_CHAT_URL = "https://openrouter.ai/api/v1/chat/completions"
DEFAULT_OPENROUTER_MODEL = "openrouter/free"

_MODELS_CACHE_TTL_SECONDS = 120.0
_MODELS_CACHE: Dict[str, Any] = {"timestamp": 0.0, "models": []}


def is_openrouter_model(model_name: Optional[str]) -> bool:
    """Retourne True si l'identifiant correspond à un modèle OpenRouter (format provider/model)."""
    if not model_name:
        return False
    clean = model_name.strip()
    return "/" in clean


def _read_dotenv_value(var_names: List[str], search_roots: List[str]) -> Optional[str]:
    """Lit une variable depuis un fichier `.env` sans dépendance externe."""
    seen = set()
    for root in search_roots:
        if not root:
            continue
        current = Path(root).resolve()
        for candidate_dir in [current, *current.parents]:
            env_path = candidate_dir / ".env"
            env_key = str(env_path)
            if env_key in seen or not env_path.is_file():
                continue
            seen.add(env_key)
            try:
                for raw_line in env_path.read_text(encoding="utf-8").splitlines():
                    line = raw_line.strip()
                    if not line or line.startswith("#") or "=" not in line:
                        continue
                    key, value = line.split("=", 1)
                    if key.strip() in var_names:
                        return value.strip().strip("'").strip('"')
            except OSError:
                continue
    return None


def _build_headers(api_key: Optional[str]) -> Dict[str, str]:
    headers = {
        "Content-Type": "application/json",
        "HTTP-Referer": os.getenv("OPENROUTER_HTTP_REFERER", "https://www.geocongoai.com"),
        "X-Title": os.getenv("OPENROUTER_APP_TITLE", "GeoCongoAI Mtumishi"),
    }
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    return headers


def is_free_model(model: Dict[str, Any]) -> bool:
    """Un modèle OpenRouter est gratuit si ses tarifs prompt et completion sont nuls."""
    pricing = model.get("pricing") or {}
    try:
        return float(pricing.get("prompt") or 0) == 0.0 and float(pricing.get("completion") or 0) == 0.0
    except (TypeError, ValueError):
        return False


def fetch_openrouter_models(
    api_key: Optional[str] = None,
    force_refresh: bool = False,
    timeout: float = 20.0,
) -> List[Dict[str, Any]]:
    """Récupère les modèles texte disponibles depuis l'API OpenRouter (avec cache court)."""
    now = time.monotonic()
    if not force_refresh and _MODELS_CACHE["models"] and (now - _MODELS_CACHE["timestamp"]) < _MODELS_CACHE_TTL_SECONDS:
        return list(_MODELS_CACHE["models"])

    resolved_key = api_key or os.getenv("OPENROUTER_API_KEY") or _read_dotenv_value(["OPENROUTER_API_KEY"], [os.getcwd()])
    with httpx.Client(timeout=timeout) as client:
        response = client.get(OPENROUTER_MODELS_URL, headers=_build_headers(resolved_key))
        response.raise_for_status()
        payload = response.json()

    models: List[Dict[str, Any]] = []
    for raw in payload.get("data", []):
        architecture = raw.get("architecture") or {}
        modality = architecture.get("modality", "")
        output_type = modality.split("->")[-1] if "->" in modality else "text"
        if "text" not in output_type:
            continue

        pricing = raw.get("pricing") or {}
        try:
            prompt_price = float(pricing.get("prompt") or 0)
            completion_price = float(pricing.get("completion") or 0)
        except (TypeError, ValueError):
            prompt_price = 1.0
            completion_price = 1.0

        free = prompt_price == 0.0 and completion_price == 0.0
        supported_params = raw.get("supported_parameters") or []
        models.append({
            "id": raw.get("id", ""),
            "name": raw.get("name") or raw.get("id", ""),
            "description": raw.get("description", ""),
            "context_length": raw.get("context_length"),
            "pricing": {
                "prompt": prompt_price,
                "completion": completion_price,
            },
            "tier": "gratuit" if free else "payant",
            "provider": "OpenRouter",
            "supports_tools": "tools" in supported_params if supported_params else True,
        })

    models.sort(key=lambda item: (item["tier"] != "gratuit", item["id"] != DEFAULT_OPENROUTER_MODEL, item["name"].lower()))
    _MODELS_CACHE["timestamp"] = now
    _MODELS_CACHE["models"] = models
    return list(models)


def get_fallback_model_ids(
    model_id: str,
    api_key: Optional[str] = None,
    limit: int = 5,
) -> List[str]:
    """Retourne jusqu'à `limit` modèles gratuits alternatifs, sans inclure `model_id`."""
    candidates: List[str] = []
    try:
        models = fetch_openrouter_models(api_key=api_key)
        for model in models:
            mid = model.get("id", "")
            if mid and mid != model_id and is_free_model(model):
                candidates.append(mid)
                if len(candidates) >= limit:
                    break
    except Exception as exc:
        logger.warning("Impossible de récupérer les modèles de secours OpenRouter: %s", exc)

    if DEFAULT_OPENROUTER_MODEL != model_id and DEFAULT_OPENROUTER_MODEL not in candidates:
        candidates.insert(0, DEFAULT_OPENROUTER_MODEL)
        candidates = candidates[:limit]
    return candidates


def test_openrouter_model(model_id: str, api_key: Optional[str] = None) -> Dict[str, Any]:
    """Teste rapidement la disponibilité d'un modèle OpenRouter."""
    resolved_key = api_key or os.getenv("OPENROUTER_API_KEY") or _read_dotenv_value(["OPENROUTER_API_KEY"], [os.getcwd()])
    if not resolved_key:
        return {"ok": False, "latency": 0.0, "error": "OPENROUTER_API_KEY manquante."}

    payload = {
        "model": model_id,
        "messages": [{"role": "user", "content": "Réponds uniquement par 'OK'."}],
        "max_tokens": 32,
    }
    start = time.perf_counter()
    try:
        with httpx.Client(timeout=30.0) as client:
            response = client.post(OPENROUTER_CHAT_URL, headers=_build_headers(resolved_key), json=payload)
        latency = round(time.perf_counter() - start, 2)
        if response.status_code == 200:
            body = response.json()
            choices = body.get("choices") or []
            content = ""
            if choices:
                content = ((choices[0].get("message") or {}).get("content") or "").strip()
            return {"ok": True, "latency": latency, "preview": content[:80]}

        error_message = _extract_error_message(response)
        return {"ok": False, "latency": latency, "error": error_message}
    except httpx.HTTPError as exc:
        latency = round(time.perf_counter() - start, 2)
        return {"ok": False, "latency": latency, "error": str(exc)[:180]}


def _extract_error_message(response: httpx.Response) -> str:
    try:
        body = response.json()
        err = (body.get("error") or {}).get("message")
        if err:
            return str(err)
    except Exception:
        pass
    return f"HTTP {response.status_code}: {response.text[:180]}"


class OpenRouterRuntime(BaseRuntime):
    """Runtime agentique utilisant OpenRouter avec basculement automatique sur modèle gratuit."""

    def __init__(
        self,
        model_name: Optional[str] = None,
        api_key: Optional[str] = None,
        workspaces: Optional[List[str]] = None,
        fallback_runtime: Optional[BaseRuntime] = None,
        max_tokens: int = 2048,
        max_tool_rounds: int = 8,
        **_: Any,
    ):
        self.workspaces = workspaces or [os.getcwd()]
        self._fallback_runtime = fallback_runtime or NativeRuntime()
        self.max_tokens = max_tokens
        self.max_tool_rounds = max_tool_rounds
        dotenv_roots = [os.getcwd(), *self.workspaces]
        self.api_key = (
            api_key
            or os.getenv("OPENROUTER_API_KEY")
            or _read_dotenv_value(["OPENROUTER_API_KEY"], dotenv_roots)
        )
        self.model_name = (
            model_name
            or os.getenv("OPENROUTER_MODEL_NAME")
            or _read_dotenv_value(["OPENROUTER_MODEL_NAME"], dotenv_roots)
            or DEFAULT_OPENROUTER_MODEL
        )
        self.last_run_metadata: Dict[str, Any] = {}

    def has_model_credentials(self) -> bool:
        return bool(self.api_key)

    @staticmethod
    def _build_system_prompt(context: GeoSpatialContext) -> str:
        context_payload = context.to_dict()
        return (
            "Tu es Mtumishi, l'orchestrateur agentique de GeoCongoAI. "
            "Utilise les GeoTools fournis lorsque la requête nécessite une action géospatiale, "
            "géologique ou de recherche, réutilise le contexte fourni et réponds en français "
            "de manière claire, structurée et concise. "
            f"Contexte actif: {json.dumps(context_payload, ensure_ascii=False, default=str)}"
        )

    @staticmethod
    def _tools_to_openai_schema(tools: List[GeoTool]) -> List[Dict[str, Any]]:
        schemas = []
        for tool in tools:
            params = tool.parameters if isinstance(tool.parameters, dict) else {"type": "object", "properties": {}}
            if "type" not in params:
                params = {"type": "object", **params}
            schemas.append({
                "type": "function",
                "function": {
                    "name": tool.name,
                    "description": tool.description or tool.name,
                    "parameters": params,
                },
            })
        return schemas

    async def _execute_tool(
        self,
        tool_map: Dict[str, GeoTool],
        name: str,
        raw_args: str,
        context: GeoSpatialContext,
        memory: MtumishiMemory,
        step_sink: List[Dict[str, Any]],
    ) -> Any:
        tool = tool_map.get(name)
        if tool is None:
            err = {"status": "error", "error": f"Outil inconnu: {name}"}
            step_sink.append({"tool": name, "arguments": {}, "error": err["error"], "status": "error"})
            return err

        try:
            arguments = json.loads(raw_args) if raw_args else {}
            if not isinstance(arguments, dict):
                arguments = {}
        except json.JSONDecodeError:
            arguments = {}

        properties = (tool.parameters or {}).get("properties", {})
        if context.bbox and "bbox" in properties and "bbox" not in arguments:
            arguments["bbox"] = list(context.bbox)
        if context.province and "province" in properties and "province" not in arguments:
            arguments["province"] = context.province

        try:
            result = await asyncio.to_thread(tool.handler, **arguments)
            if inspect.isawaitable(result):
                result = await result
            step_sink.append({
                "tool": name,
                "arguments": arguments,
                "result": result,
                "status": "success",
            })
            memory.record_step(name, arguments, result, status="success")
            return result
        except Exception as exc:
            err = {"status": "error", "error": str(exc)}
            step_sink.append({
                "tool": name,
                "arguments": arguments,
                "error": str(exc),
                "status": "error",
            })
            memory.record_step(name, arguments, err, status="error")
            return err

    def _build_initial_messages(
        self,
        prompt: str,
        context: GeoSpatialContext,
        memory: MtumishiMemory,
    ) -> List[Dict[str, Any]]:
        messages: List[Dict[str, Any]] = [
            {"role": "system", "content": self._build_system_prompt(context)}
        ]
        for msg in memory.messages[-40:]:
            role = msg.get("role", "user")
            if role in ("user", "assistant", "system"):
                messages.append({"role": role, "content": msg.get("content", "")})
        messages.append({"role": "user", "content": prompt})
        return messages

    async def _run_candidate(
        self,
        client: httpx.AsyncClient,
        candidate_id: str,
        initial_messages: List[Dict[str, Any]],
        tools: List[GeoTool],
        context: GeoSpatialContext,
        memory: MtumishiMemory,
        step_sink: List[Dict[str, Any]],
        on_event: Optional[Callable[[GeoTraceEvent], None]] = None,
    ) -> Dict[str, Any]:
        tool_map = {t.name: t for t in tools}
        openai_tools = self._tools_to_openai_schema(tools) if tools else []
        messages = [dict(m) for m in initial_messages]

        for _ in range(self.max_tool_rounds):
            payload: Dict[str, Any] = {
                "model": candidate_id,
                "messages": messages,
                "max_tokens": self.max_tokens,
            }
            if openai_tools:
                payload["tools"] = openai_tools

            response = await client.post(
                OPENROUTER_CHAT_URL,
                headers=_build_headers(self.api_key),
                json=payload,
            )

            # Si le modèle ne supporte pas `tools`, retenter sans outils avant d'abandonner
            if response.status_code in (400, 404) and openai_tools:
                err_lower = _extract_error_message(response).lower()
                if "tool" in err_lower or "function" in err_lower:
                    payload.pop("tools", None)
                    openai_tools = []
                    response = await client.post(
                        OPENROUTER_CHAT_URL,
                        headers=_build_headers(self.api_key),
                        json=payload,
                    )

            if response.status_code != 200:
                return {
                    "ok": False,
                    "status_code": response.status_code,
                    "error": _extract_error_message(response),
                }

            body = response.json()
            choices = body.get("choices") or []
            if not choices:
                return {"ok": False, "status_code": 502, "error": "Réponse OpenRouter sans choix."}

            message = choices[0].get("message") or {}
            tool_calls = message.get("tool_calls") or []
            raw_content = (message.get("content") or "").strip()

            # Extraire les pensées / raisonnements (OpenRouter reasoning, reasoning_content ou balises <think>)
            reasoning_parts: List[str] = []
            for r_key in ("reasoning", "reasoning_content"):
                r_val = message.get(r_key)
                if isinstance(r_val, str) and r_val.strip():
                    reasoning_parts.append(r_val.strip())

            think_matches = re.findall(r"<think>(.*?)</think>", raw_content, flags=re.DOTALL | re.IGNORECASE)
            for tm in think_matches:
                if tm.strip():
                    reasoning_parts.append(tm.strip())
            content = re.sub(r"<think>.*?</think>", "", raw_content, flags=re.DOTALL | re.IGNORECASE).strip()

            if on_event is not None:
                for rp in reasoning_parts:
                    on_event(GeoTraceEvent.thought(rp))

            if tool_calls:
                if on_event is not None and content:
                    on_event(GeoTraceEvent.thought(content))
                elif on_event is not None and not reasoning_parts:
                    tool_names = ", ".join((tc.get("function") or {}).get("name", "outil") for tc in tool_calls)
                    on_event(GeoTraceEvent.thought(f"Appel des outils : {tool_names}"))

                messages.append({
                    "role": "assistant",
                    "content": content or "",
                    "tool_calls": tool_calls,
                })
                for tc in tool_calls:
                    fn = tc.get("function") or {}
                    t_name = fn.get("name", "")
                    raw_args = fn.get("arguments", "{}")
                    try:
                        parsed_args = json.loads(raw_args) if raw_args else {}
                    except json.JSONDecodeError:
                        parsed_args = {}

                    if on_event is not None:
                        on_event(GeoTraceEvent.tool_call(tool=t_name, args=parsed_args))

                    tool_res = await self._execute_tool(
                        tool_map, t_name, raw_args, context, memory, step_sink
                    )
                    res_status = "error" if isinstance(tool_res, dict) and tool_res.get("status") == "error" else "success"
                    if on_event is not None:
                        on_event(GeoTraceEvent.tool_result(tool=t_name, result=tool_res, status=res_status))

                    messages.append({
                        "role": "tool",
                        "tool_call_id": tc.get("id", t_name),
                        "content": json.dumps(tool_res, ensure_ascii=False, default=str),
                    })
                if on_event:
                    on_event(GeoTraceEvent.status("OpenRouter · analyse des résultats des outils…", model=candidate_id))
                continue

            if not content:
                return {"ok": False, "status_code": 502, "error": "Le modèle a répondu sans texte."}

            return {"ok": True, "content": content}

        return {"ok": False, "status_code": 502, "error": "Nombre maximal de tours d'outils atteint."}

    async def _execute_with_fallback(
        self,
        prompt: str,
        tools: List[GeoTool],
        context: GeoSpatialContext,
        memory: MtumishiMemory,
        on_event: Optional[Callable[[GeoTraceEvent], None]] = None,
    ) -> Dict[str, Any]:
        if not self.has_model_credentials():
            res = await asyncio.to_thread(self._fallback_runtime.run, prompt, tools, context, memory)
            res["summary"] = f"[Fallback NativeRuntime: OPENROUTER_API_KEY manquante] {res['summary']}"
            res.setdefault("metadata", {})
            res["metadata"]["runtime"] = "native-fallback"
            self.last_run_metadata = res["metadata"]
            return res

        requested_model = self.model_name or DEFAULT_OPENROUTER_MODEL
        candidate_ids = [requested_model]
        initial_messages = self._build_initial_messages(prompt, context, memory)

        attempts: List[Dict[str, Any]] = []

        async with httpx.AsyncClient(timeout=60.0) as client:
            for candidate_id in candidate_ids:
                if on_event:
                    on_event(GeoTraceEvent.status(f"OpenRouter · {candidate_id} prépare la réponse…", model=candidate_id))
                candidate_steps: List[Dict[str, Any]] = []
                try:
                    outcome = await self._run_candidate(
                        client,
                        candidate_id,
                        initial_messages,
                        tools,
                        context,
                        memory,
                        candidate_steps,
                        on_event=on_event,
                    )
                except httpx.HTTPError as exc:
                    outcome = {"status_code": 502, "error": str(exc)[:180]}

                if outcome.get("ok"):
                    content = outcome["content"]
                    memory.add_message("user", prompt)
                    memory.add_message("assistant", content)
                    is_fallback = candidate_id != requested_model
                    self.model_name = candidate_id
                    meta = {
                        "runtime": "openrouter",
                        "requested_model": requested_model,
                        "used_model": candidate_id,
                        "fallback": is_fallback,
                        "attempts": attempts,
                    }
                    self.last_run_metadata = meta
                    return {
                        "summary": content,
                        "steps": candidate_steps,
                        "qgis_scripts": [],
                        "status": "success",
                        "metadata": meta,
                    }

                attempts.append({
                    "model": candidate_id,
                    "status": outcome.get("status_code", 502),
                    "error": outcome.get("error", "Erreur inconnue"),
                })

                if candidate_id == requested_model:
                    if on_event:
                        on_event(GeoTraceEvent.status("OpenRouter · recherche d’un modèle de secours…"))
                    candidate_ids.extend(await asyncio.to_thread(
                        get_fallback_model_ids, requested_model, api_key=self.api_key, limit=5
                    ))

        # Repli ultime vers NativeRuntime si tous les modèles OpenRouter ont échoué
        res = await asyncio.to_thread(self._fallback_runtime.run, prompt, tools, context, memory)
        last_err = attempts[-1]["error"] if attempts else "OpenRouter indisponible"
        res["summary"] = f"[Fallback NativeRuntime: {last_err}] {res['summary']}"
        meta = {
            "runtime": "native-fallback",
            "requested_model": requested_model,
            "used_model": "native",
            "fallback": True,
            "attempts": attempts,
        }
        res["metadata"] = meta
        self.last_run_metadata = meta
        return res

    def run(
        self,
        prompt: str,
        tools: List[GeoTool],
        context: GeoSpatialContext,
        memory: MtumishiMemory,
    ) -> Dict[str, Any]:
        try:
            asyncio.get_running_loop()
            import threading
            outcome: Dict[str, Any] = {}
            err: List[BaseException] = []

            def _runner() -> None:
                try:
                    outcome["value"] = asyncio.run(self._execute_with_fallback(prompt, tools, context, memory))
                except BaseException as exc:
                    err.append(exc)

            t = threading.Thread(target=_runner, daemon=True)
            t.start()
            t.join()
            if err:
                raise err[0]
            return outcome["value"]
        except RuntimeError:
            return asyncio.run(self._execute_with_fallback(prompt, tools, context, memory))

    async def run_async(
        self,
        prompt: str,
        tools: List[GeoTool],
        context: GeoSpatialContext,
        memory: MtumishiMemory,
    ) -> Dict[str, Any]:
        return await self._execute_with_fallback(prompt, tools, context, memory)

    async def stream(
        self,
        prompt: str,
        tools: List[GeoTool],
        context: GeoSpatialContext,
        memory: MtumishiMemory,
    ) -> AsyncIterator[GeoTraceEvent]:
        if not self.has_model_credentials():
            yield GeoTraceEvent.status(
                "[Mtumishi] OPENROUTER_API_KEY manquante. Bascule vers le runtime natif.",
                fallback=True,
                used_model="native",
            )
            async for ev in self._fallback_runtime.stream(prompt, tools, context, memory):
                yield ev
            return

        requested_model = self.model_name or DEFAULT_OPENROUTER_MODEL
        yield GeoTraceEvent.status(
            f"Connexion à OpenRouter ({requested_model})...",
            model=requested_model,
            requested_model=requested_model,
        )

        events: asyncio.Queue[GeoTraceEvent | None] = asyncio.Queue()

        async def execute() -> Dict[str, Any]:
            try:
                return await self._execute_with_fallback(prompt, tools, context, memory, events.put_nowait)
            finally:
                events.put_nowait(None)

        task = asyncio.create_task(execute())
        try:
            while (event := await events.get()) is not None:
                yield event
            result = await task
        finally:
            if not task.done():
                task.cancel()
            await asyncio.gather(task, return_exceptions=True)

        meta = result.get("metadata") or {}
        used_model = meta.get("used_model", requested_model)
        is_fallback = bool(meta.get("fallback", False))
        attempts = meta.get("attempts") or []

        if is_fallback:
            yield GeoTraceEvent.status(
                f"Basculement automatique vers {used_model}",
                fallback=True,
                requested_model=requested_model,
                used_model=used_model,
                model=used_model,
                attempts=attempts,
            )

        summary = result.get("summary") or ""
        if summary:
            yield GeoTraceEvent.text(
                summary,
                model=used_model,
                used_model=used_model,
                fallback=is_fallback,
            )

        yield GeoTraceEvent.status(
            "Terminé avec succès",
            status="success",
            model=used_model,
            used_model=used_model,
            requested_model=requested_model,
            fallback=is_fallback,
            attempts=attempts,
        )
