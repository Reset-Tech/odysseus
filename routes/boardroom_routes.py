import logging
import os

import httpx
from fastapi import APIRouter, HTTPException, Request

logger = logging.getLogger(__name__)

_BOARDROOM_SERVICE_URL = os.getenv("SENTHORA_BOARDROOM_URL", "http://senthora-boardroom:8000")


def _forward_to_boardroom(path: str, method: str = "GET", body: dict = None) -> dict:
    async def _inner():
        try:
            async with httpx.AsyncClient(timeout=120.0) as client:
                if method == "POST":
                    response = await client.post(
                        f"{_BOARDROOM_SERVICE_URL}{path}",
                        json=body,
                        headers={"Content-Type": "application/json"},
                    )
                else:
                    response = await client.get(f"{_BOARDROOM_SERVICE_URL}{path}")

            if response.status_code >= 400:
                detail = None
                try:
                    detail = response.json()
                except ValueError:
                    detail = response.text
                logger.warning("Boardroom service returned error %s: %s", response.status_code, detail)
                raise HTTPException(status_code=response.status_code, detail=detail)

            try:
                return response.json()
            except ValueError as exc:
                logger.error("Invalid JSON from boardroom service: %s", exc)
                raise HTTPException(status_code=502, detail="senthora-boardroom returned non-JSON response")

        except httpx.RequestError as exc:
            logger.error("Boardroom service request failed: %s", exc)
            raise HTTPException(status_code=502, detail="Could not connect to senthora-boardroom service")

    return _inner()


def setup_boardroom_routes() -> APIRouter:
    router = APIRouter(prefix="/api/boardroom", tags=["boardroom"])

    @router.post("/session")
    async def run_boardroom_session(request: Request):
        try:
            payload = await request.json()
        except Exception as exc:
            logger.error("Invalid boardroom request payload: %s", exc)
            raise HTTPException(status_code=400, detail="Invalid JSON payload")

        return await _forward_to_boardroom("/boardroom/session", method="POST", body=payload)

    @router.get("/seats")
    async def boardroom_seats():
        return await _forward_to_boardroom("/boardroom/seats")

    @router.get("/sessions")
    async def list_boardroom_sessions(limit: int = 50, offset: int = 0):
        query = f"?limit={limit}&offset={offset}"
        return await _forward_to_boardroom(f"/boardroom/sessions{query}")

    @router.get("/sessions/{session_id}")
    async def get_boardroom_session(session_id: str):
        return await _forward_to_boardroom(f"/boardroom/sessions/{session_id}")

    return router
