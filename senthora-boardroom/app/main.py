"""Senthora Boardroom service — FastAPI entrypoint.

Exposes the contract the Odysseus proxy (routes/boardroom_routes.py) calls:

    POST /boardroom/session          -> run a deliberation, persist + return it
    GET  /boardroom/sessions         -> list recent sessions (newest first)
    GET  /boardroom/sessions/{id}    -> fetch one full session

Plus GET /health for readiness checks.

The request handler delegates to BoardroomOrchestrator (which uses PromptBuilder
+ LLMClient) and stores the result via SessionDB.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

from app import __version__
from app.db import SessionDB
from app.llm import BoardroomOrchestrator, LLMClient
from app.llm.prompt_templates import BOARD_SEATS

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("boardroom")

app = FastAPI(title="Senthora Boardroom", version=__version__)

# Shared singletons. LLMClient reads config from the environment at startup;
# SessionDB creates its schema on construction.
_llm = LLMClient()
_orchestrator = BoardroomOrchestrator(llm=_llm)
_db = SessionDB()


class SessionRequest(BaseModel):
    idea: str = Field(..., description="The proposal / decision to deliberate on.")
    context: Optional[Dict[str, Any]] = Field(
        default=None, description="Free-form JSON context (constraints, budget, etc.)."
    )


@app.get("/health")
async def health() -> Dict[str, Any]:
    return {
        "status": "ok",
        "service": "senthora-boardroom",
        "version": __version__,
        "llm": _llm.config.describe(),
        "sessions_stored": _db.count(),
    }


@app.get("/")
async def root() -> Dict[str, str]:
    return {"service": "senthora-boardroom", "docs": "/docs", "health": "/health"}


@app.get("/boardroom/seats")
async def seats() -> Dict[str, Any]:
    """The standing council — single source of truth for the UI roster."""
    return {"seats": BOARD_SEATS}


@app.post("/boardroom/session")
async def run_session(request: SessionRequest) -> Dict[str, Any]:
    idea = (request.idea or "").strip()
    if not idea:
        raise HTTPException(status_code=400, detail="`idea` must not be empty.")

    logger.info("Convening boardroom for proposal: %.80s", idea)
    try:
        result = await _orchestrator.run(idea, request.context)
    except Exception as exc:  # pragma: no cover - defensive
        logger.exception("Boardroom deliberation failed")
        raise HTTPException(status_code=500, detail=f"Deliberation failed: {exc}") from exc

    stored = _db.save_session(result)
    logger.info("Boardroom session %s stored.", stored.get("session_id"))
    return stored


@app.get("/boardroom/sessions")
async def list_sessions(
    limit: int = Query(50, ge=1, le=200),
    offset: int = Query(0, ge=0),
) -> Dict[str, Any]:
    sessions = _db.list_sessions(limit=limit, offset=offset)
    return {"sessions": sessions, "count": len(sessions)}


@app.get("/boardroom/sessions/{session_id}")
async def get_session(session_id: str) -> Dict[str, Any]:
    session = _db.get_session(session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="Session not found.")
    return session
