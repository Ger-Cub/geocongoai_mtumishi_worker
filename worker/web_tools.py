"""Request-local tool selection using only the SDK public registry methods."""
from geocongoai.mtumishi.tools import ToolRegistry


def require_clustering():
    # rc4 otherwise returns zero groups even when DBSCAN did not run.
    try:
        from sklearn.cluster import DBSCAN
    except ImportError as exc:
        raise ValueError("DBSCAN indisponible. Installez l’extra spatial3d.") from exc


class WebTools:
    def __init__(self, registry):
        self.drillhole_context = {}
        self.registry = registry
        tool = registry.get_tool("chimbua_analyse_forages_3d")
        if tool:
            handler = tool.handler

            def analyze(**arguments):
                if "output_html_path" in arguments:
                    raise ValueError("Export local interdit depuis le web.")
                require_clustering()
                return handler(**{**arguments, **self.drillhole_context})

            tool.parameters["properties"].pop("output_html_path", None)
            tool.handler = analyze
        self.names = {
            item["name"] for item in registry.list_tools_catalog(profile="web")
            if not item["name"].startswith(("dev_", "qgis_", "mcp_"))
            and item["name"] not in {"ia_prithvi_predict", "dataset_load_drillholes",
                                  "visualization_export_plotly_3d"}
        }

    def set_drillhole_context(self, metadata):
        # rc4 native only forwards the measurements and clustering parameters.
        if isinstance(metadata, dict) and metadata.get("collars") and metadata.get("assays"):
            self.drillhole_context = {key: metadata[key] for key in
                                      ("crs", "horizontal_unit", "vertical_unit") if key in metadata}

    def scope_analysis(self, prompt):
        text = prompt.casefold()
        if (any(word in text for word in ("chimbua", "forages en 3d", "dbscan"))
                and not any(word in text for word in ("pekua", "document", "article", "référence",
                                                       "publication", "bibliograph", "réglement", "source"))):
            self.names = {name for name in self.names if not name.startswith("pekua_")}

    def list_tools(self):
        return [tool for tool in self.registry.list_tools() if tool.name in self.names]

    def get_tool(self, name):
        return self.registry.get_tool(name) if name in self.names else None

    def register(self, tool):
        self.registry.register(tool)
        self.names.add(tool.name)

    def replace(self, tool):
        self.registry.replace(tool)
        self.names.add(tool.name)


def web_tools(agent):
    if isinstance(agent.registry, ToolRegistry):
        agent.registry = WebTools(agent.registry)
        agent.planner.registry = agent.registry
    return agent.registry


def is_greeting(prompt):
    return prompt.lower().strip(" .!?\n\t") in {"bonjour", "salut", "bonsoir", "hello", "merci", "hi"}
