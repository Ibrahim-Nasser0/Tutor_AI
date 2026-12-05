"""Guided bilingual advisor chat endpoint."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, Header

from api.dependencies import AppContainer, get_container, resolve_student_identity
from api.dto import ChatRequest

router = APIRouter(tags=["Advisor Chat"])


@router.post("/api/v1/advisor/chat")
def advisor_chat(
    payload: ChatRequest,
    authorization: str | None = Header(default=None),
    container: AppContainer = Depends(get_container),
) -> dict[str, Any]:
    requester_id = resolve_student_identity(
        authorization=authorization, require_auth=False
    )
    reply = container.intent_router.route(
        payload.query,
        student=payload.student,
        requester_id=requester_id,
        document_ids=payload.document_ids,
        language=payload.language,
    )
    return {"success": True, "data": reply.model_dump()}
