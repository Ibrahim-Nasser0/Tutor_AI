"""Guided bilingual advisor chat endpoint."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends

from api.dependencies import AppContainer, get_container
from api.dto import ChatRequest

router = APIRouter(tags=["Advisor Chat"])


@router.post("/api/v1/advisor/chat")
def advisor_chat(
    payload: ChatRequest,
    container: AppContainer = Depends(get_container),
) -> dict[str, Any]:
    reply = container.intent_router.route(payload.query, student=payload.student)
    return {"success": True, "data": reply.model_dump()}
