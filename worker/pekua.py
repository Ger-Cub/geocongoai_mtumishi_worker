"""Expose the Pekua web endpoints to Mtumishi through the GeoCongo SDK."""
from worker.references import References
from datetime import date
from threading import Lock
from typing import Optional

from geocongoai.mtumishi.tools import GeoTool


def register_pekua_tools(agent, *, allow_formation: bool = False) -> None:
    client = agent.client
    refs = agent.answer_references = References()

    def authenticated_client():
        if client is None:
            raise ValueError("Connectez-vous pour utiliser les outils Pekua.")
        return client

    def ask_rag(query: str, language: str = "fr") -> dict:
        result = authenticated_client().ask_rag(query=query, language=language)
        return {"answer": result.answer, "sources": refs.register([source.to_dict() for source in result.sources], "pekua_ask_rag")}

    def search_documents(
        query: str,
        domain: Optional[str] = None,
        province: Optional[str] = None,
        category: Optional[str] = None,
        limit: int = 20,
    ) -> dict:
        result = authenticated_client().search_documents(
            query=query, domain=domain, province=province, category=category, limit=limit,
        )
        return {"total": result.total_found, "results": refs.register([document.to_dict() for document in result.results], "pekua_search_documents"),
                "filters": result.applied_filters}

    def search_catalog(query: str, type: str = "all", province: Optional[str] = None) -> dict:
        result = authenticated_client().search_geological(query=query, type=type, province=province)
        return {"total": result.total_found, "results": refs.register([item.raw_data for item in result.results], "pekua_search_catalog")}

    for name, handler in (("pekua_ask_rag", ask_rag), ("pekua_search_documents", search_documents)):
        tool = agent.registry.get_tool(name)
        if tool is not None:
            tool.handler = handler
    search_tool = agent.registry.get_tool("pekua_search_documents")
    if search_tool is not None:
        search_tool.parameters["properties"].update({
            "category": {"type": "string", "description": "Catégorie Pekua : TFC, Mémoire, Article, Carte, Thèse, Rapport scientifique, Livres ou Cours."},
            "limit": {"type": "integer", "minimum": 1, "maximum": 20, "default": 20},
        })

    agent.register_tool(GeoTool(
        name="pekua_search_catalog",
        description="Recherche dans le catalogue Pekua (cartes indexées, roches, jeux de données et documents). Pour filtrer les documents par domaine ou catégorie, utiliser pekua_search_documents.",
        parameters={
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "type": {"type": "string", "enum": ["all", "documents", "rocks", "maps", "datasets"]},
                "province": {"type": "string"},
            },
            "required": ["query"],
        },
        handler=search_catalog,
    ))

    def search_satellite(query: str, limit: int = 8) -> dict:
        from worker.geospatial_rag.router import TextSearchRequest, search_by_text

        return search_by_text(TextSearchRequest(query=query, match_count=limit))

    agent.register_tool(GeoTool(
        name="pekua_search_satellite",
        description="Recherche par description des scènes satellites indexées dans Pekua.",
        parameters={
            "type": "object",
            "properties": {"query": {"type": "string"}, "limit": {"type": "integer", "minimum": 1, "maximum": 50, "default": 8}},
            "required": ["query"],
        },
        handler=search_satellite,
    ))

    if not allow_formation:
        return

    formation_lock = Lock()
    created_formation: Optional[dict] = None

    def generate_formation(
        sujet: str, contexte: str, objectif: str, niveau: str,
        duree_jours: int = 7, minutes_par_jour: int = 60, date_debut: Optional[str] = None,
        competences: str = "", secteur: str = "", motivation: str = "",
    ) -> dict:
        payload = {
            "sujet": sujet, "contexte": contexte, "objectif": objectif, "niveau": niveau,
            "duree_jours": duree_jours, "minutes_par_jour": minutes_par_jour,
            "date_debut": date_debut or date.today().isoformat(),
            "competences": competences, "secteur": secteur, "motivation": motivation,
        }
        nonlocal created_formation
        with formation_lock:
            # The model may switch providers after the tool already created a formation.
            if created_formation is None:
                formation = authenticated_client().generate_formation(**payload)
                created_formation = {
                    "id": formation["id"], "title": formation["titre"],
                    "description": formation.get("description_courte"),
                    "formation_url": f"/formations/{formation['id']}",
                }
            return created_formation

    agent.register_tool(GeoTool(
        name="pekua_generate_formation",
        description="Crée et enregistre une formation privée dans le compte de l’utilisateur. Appeler seulement si l’utilisateur demande la création d’une formation. Demander les informations requises qui manquent. Génère et facture la formation comme le parcours Web.",
        parameters={
            "type": "object",
            "properties": {
                "sujet": {"type": "string"},
                "contexte": {"type": "string"},
                "objectif": {"type": "string", "enum": ["entretien", "rattrapage", "curiosite", "projet_pro", "examen", "autre"]},
                "niveau": {"type": "string", "enum": ["Débutant", "Intermédiaire", "Avancé"]},
                "duree_jours": {"type": "integer", "minimum": 1, "maximum": 60, "default": 7},
                "minutes_par_jour": {"type": "integer", "minimum": 1, "maximum": 120, "default": 60},
                "date_debut": {"type": "string", "description": "Date ISO AAAA-MM-JJ, aujourd’hui par défaut."},
                "competences": {"type": "string", "description": "Compétences séparées par des virgules."},
                "secteur": {"type": "string"},
                "motivation": {"type": "string"},
            },
            "required": ["sujet", "contexte", "objectif", "niveau"],
        },
        handler=generate_formation,
    ))
