"""Offline smoke checks for the published SDK and system PyQGIS. Run from /app."""
from importlib.metadata import version
from pathlib import Path

import geocongoai
from fastapi.testclient import TestClient
from geocongoai.mtumishi.runtimes.antigravity import Agent
from worker.app import app
from worker.runtime import measure_web_area

assert geocongoai.__version__ == version("geocongoai") == "0.5.0rc1"
assert "site-packages" in Path(geocongoai.__file__).parts
assert not Path("/app/.env").exists()
assert not Path("/app/SDK_Python_GeoCongoAI").exists()
assert Agent is not None
print("SDK", version("geocongoai"), geocongoai.__file__)
result = measure_web_area({"type": "Polygon", "coordinates": [[
    [28.84, -2.51], [28.85, -2.51], [28.85, -2.50], [28.84, -2.50], [28.84, -2.51]
]]})
assert 1.2 < result.get("area_km2", 0) < 1.3, result
print("QGIS polygon km²", result["area_km2"])
with TestClient(app) as client:
    assert client.post("/api/v1/qgis/runs", json={"prompt": "Test"}).status_code == 401
    assert client.post("/api/v1/chat", json={"prompt": "Bonjour"}).status_code == 401
    assert client.post("/api/v1/agent/stream", json={"prompt": "Bonjour"}).status_code == 401
    print("HTTP QGIS, chat and SSE authentication enforced")
