"""Guided bilingual advisor chat endpoint."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, Header

from api.dependencies import AppContainer, get_container, resolve_student_identity
from api.dto import ChatRequest
from rag.drive_loader import ingest_drive_url_into_store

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
    doc_ids = list(payload.document_ids) if payload.document_ids is not None else None
    if payload.drive_url and payload.drive_url.strip():
        res = ingest_drive_url_into_store(
            store=container.rag_store,
            drive_url=payload.drive_url,
            scope="personal",
            owner_id=requester_id,
            is_admin=False,
            max_bytes=container.rag_max_upload_bytes,
            http_client=container.rag_drive_http_client,
        )
        doc_ids = list(doc_ids or [])
        for doc in res.documents:
            if doc.document_id not in doc_ids:
                doc_ids.append(doc.document_id)

    reply = container.intent_router.route(
        payload.query,
        student=payload.student,
        requester_id=requester_id,
        document_ids=doc_ids,
        language=payload.language,
    )
    return {"success": True, "data": reply.model_dump()}
