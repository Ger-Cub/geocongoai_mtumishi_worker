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
        search = registry.get_tool("stac_search_scenes")
        if search and getattr(search.handler, "_static_dem", False) is not True:
            original_search = search.handler

            def search_scenes(bbox, datetime=None, collection="sentinel-2-l2a", **kwargs):
                if collection == "cop-dem-glo-30":
                    datetime = None
                elif not datetime:
                    return {"status":"error","error":"Précisez la période satellite."}
                return original_search(bbox=bbox, datetime=datetime, collection=collection, **kwargs)

            search_scenes._static_dem = True
            search.handler = search_scenes
            search.parameters["required"] = [k for k in search.parameters.get("required", []) if k != "datetime"]
        raster = registry.get_tool("carto_render_raster")
        if raster and not getattr(raster.handler, "_web_renderer", False):
            render = raster.handler

            def render_web(*, geotiff_path, palette=None, mode="continuous", profile=None):
                from base64 import b64encode
                # SDK 0.5.1 declares profile but its renderer expects only palette and mode.
                if profile in ("deforestation", "forest.deforestation", "forest.change"):
                    palette = "geocongoai_forest"
                elif profile not in (None, "mining.prospectivity"):
                    raise ValueError("Profil cartographique non pris en charge.")
                data = dict(render(geotiff_path=geotiff_path, palette=palette or "jet", mode=mode))
                png = data.pop("png_bytes")
                data["raster_overlay"] = {
                    "name": "Rendu cartographique", "fileName": "carte.png",
                    "contentBase64": b64encode(png).decode("ascii"), "sizeBytes": len(png),
                    "bbox": data["bbox"], "legend": data["legend"],
                }
                return data

            render_web._web_renderer = True
            raster.handler = render_web
            raster.parameters["properties"]["profile"] = {
                "type": "string", "enum": ["mining.prospectivity", "forest.deforestation"]
            }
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
