"""FastAPI application for the GeoCongoAI Mtumishi worker."""
from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from worker.chat_router import router as chat_router
from worker.agent_stream_router import router as agent_stream_router
from worker.scientific_missions import router as scientific_missions_router
from worker.workflows_router import router as workflows_router
from worker.models_router import router as models_router
from worker.qgis_router import router as qgis_router
from worker.mcp_manager import MCPManager
from worker.mcp_router import router as mcp_router

logger = logging.getLogger("geocongoai.worker.app")


@asynccontextmanager
async def lifespan(application: FastAPI):
    application.state.mcp_manager = MCPManager()
    logger.info("MCP manager initialized")
    try:
        yield
    finally:
        await application.state.mcp_manager.close_all()
        logger.info("MCP manager closed")


app = FastAPI(
    title="GeoCongoAI Mtumishi Worker API",
    description="Backend service for GeoCongoAI agent runs, chat, and PyQGIS operations",
    version="1.3.0",
    lifespan=lifespan,
)

# Autoriser les requêtes CORS depuis le frontend React
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Monter les routeurs
app.include_router(agent_stream_router)
app.include_router(scientific_missions_router)
app.include_router(workflows_router)
app.include_router(chat_router)
app.include_router(models_router)
app.include_router(qgis_router)
app.include_router(mcp_router)


@app.get("/")
def root():
    return {
        "service": "GeoCongoAI Mtumishi Worker",
        "status": "online",
        "version": "1.3.0",
        "endpoints": {
            "agent_stream": "/api/v1/agent/stream",
            "agent_health": "/api/v1/agent/health",
            "chat": "/api/v1/chat",
            "chat_health": "/api/v1/chat/health",
            "models": "/api/v1/models",
            "models_test": "/api/v1/models/test",
            "mcp_servers": "/api/mcp/servers",
            "mcp_oauth_start": "/api/mcp/servers/{server_id}/oauth/start",
            "mcp_oauth_callback": "/api/mcp/oauth/callback",
        },
    }
