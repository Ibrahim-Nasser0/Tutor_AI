"""Lecture RAG document upload, Q&A, SSE streaming, summarization, and study-pack endpoints."""

from __future__ import annotations

import tempfile
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, File, Header, Query, UploadFile
from fastapi.responses import StreamingResponse

from api.dependencies import (
    ApiDomainError,
    AppContainer,
    get_container,
    resolve_student_identity,
)
from api.dto import (
    RagAskRequest,
    RagDriveIngestRequest,
    RagStudyPackRequest,
    RagSummarizeRequest,
)
from rag.drive_loader import ingest_drive_url_into_store
from rag.pipeline import format_sse_event
from rag.schemas import RagScope

router = APIRouter(tags=["Lecture RAG Tutor"])

ALLOWED_RAG_EXTENSIONS = frozenset({".pdf", ".pptx", ".txt", ".md"})
UPLOAD_CHUNK_BYTES = 65536


@router.post("/api/v1/rag/documents")
def upload_personal_lecture(
    file: UploadFile = File(...),
    course_code: str | None = Query(default=None),
    authorization: str | None = Header(default=None),
    container: AppContainer = Depends(get_container),
) -> dict[str, Any]:
    """Upload and index a student-scoped personal lecture file (.pdf, .pptx, .txt, .md)."""
    student_id = resolve_student_identity(authorization=authorization, require_auth=False)
    orig_name = Path(file.filename or "lecture.pdf").name
    suffix = Path(orig_name).suffix.lower()
    if suffix not in ALLOWED_RAG_EXTENSIONS:
        raise ApiDomainError(
            422,
            "VALIDATION_ERROR",
            f"Unsupported lecture file extension '{suffix}'. Allowed: .pdf, .pptx, .txt, .md.",
        )

    max_bytes = container.rag_max_upload_bytes
    with tempfile.TemporaryDirectory() as tmp_dir:
        dest = Path(tmp_dir) / orig_name
        written = 0
        with dest.open("wb") as out:
            while True:
                chunk = file.file.read(UPLOAD_CHUNK_BYTES)
                if not chunk:
                    break
                written += len(chunk)
                if written > max_bytes:
                    raise ApiDomainError(
                        413,
                        "PAYLOAD_TOO_LARGE",
                        f"Uploaded file exceeds maximum allowed size ({max_bytes // (1024 * 1024)} MB).",
                    )
                out.write(chunk)

        if written == 0:
            raise ApiDomainError(422, "VALIDATION_ERROR", "Uploaded file is empty.")

        result = container.rag_store.ingest_file(
            file_path=dest,
            scope="personal",
            owner_id=student_id,
            course_code=course_code,
            display_file_name=orig_name,
            is_admin=False,
        )

    return {"success": True, "data": result.model_dump()}


@router.post("/api/v1/rag/documents/from-drive")
def import_personal_lecture_from_drive(
    payload: RagDriveIngestRequest,
    authorization: str | None = Header(default=None),
    container: AppContainer = Depends(get_container),
) -> dict[str, Any]:
    """Download and index a public Google Drive / Docs / Slides lecture for the student."""
    student_id = resolve_student_identity(authorization=authorization, require_auth=False)
    result = ingest_drive_url_into_store(
        store=container.rag_store,
        drive_url=payload.drive_url,
        scope="personal",
        owner_id=student_id,
        course_code=payload.course_code,
        override_file_name=payload.file_name,
        is_admin=False,
        refresh=payload.refresh,
        max_bytes=container.rag_max_upload_bytes,
        http_client=container.rag_drive_http_client,
    )
    return {"success": True, "data": result.model_dump()}


def _resolve_ask_document_ids(
    payload: RagAskRequest,
    student_id: str,
    container: AppContainer,
) -> list[str] | None:
    doc_ids = list(payload.document_ids) if payload.document_ids is not None else None
    if payload.drive_url and payload.drive_url.strip():
        res = ingest_drive_url_into_store(
            store=container.rag_store,
            drive_url=payload.drive_url,
            scope="personal",
            owner_id=student_id,
            course_code=payload.course_code,
            is_admin=False,
            max_bytes=container.rag_max_upload_bytes,
            http_client=container.rag_drive_http_client,
        )
        combined = list(doc_ids or [])
        for doc in res.documents:
            if doc.document_id not in combined:
                combined.append(doc.document_id)
        return combined
    return doc_ids


@router.get("/api/v1/rag/documents")
def list_accessible_lectures(
    course_code: str | None = Query(default=None),
    scope: RagScope | None = Query(default=None),
    authorization: str | None = Header(default=None),
    container: AppContainer = Depends(get_container),
) -> dict[str, Any]:
    """List official lectures and only the requester's personal uploads."""
    student_id = resolve_student_identity(authorization=authorization, require_auth=False)
    docs = container.rag_store.list_documents(
        requester_id=student_id,
        course_code=course_code,
        scope=scope,
    )
    return {"success": True, "data": [d.model_dump() for d in docs]}


@router.get("/api/v1/rag/documents/{document_id}")
def get_lecture_document(
    document_id: str,
    authorization: str | None = Header(default=None),
    container: AppContainer = Depends(get_container),
) -> dict[str, Any]:
    """Retrieve metadata for a single authorized lecture document."""
    student_id = resolve_student_identity(authorization=authorization, require_auth=False)
    doc = container.rag_store.get_document(document_id, requester_id=student_id)
    return {"success": True, "data": doc.model_dump()}


@router.delete("/api/v1/rag/documents/{document_id}")
def delete_lecture_document(
    document_id: str,
    authorization: str | None = Header(default=None),
    x_admin_token: str | None = Header(default=None),
    container: AppContainer = Depends(get_container),
) -> dict[str, Any]:
    """Delete a student's personal lecture document (or an official doc with valid admin token)."""
    student_id = resolve_student_identity(authorization=authorization, require_auth=False)
    is_admin = bool(container.admin_token and x_admin_token == container.admin_token)
    container.rag_store.delete_document(
        document_id,
        requester_id=student_id,
        is_admin=is_admin,
    )
    return {
        "success": True,
        "data": {"deleted": True, "document_id": document_id},
    }


@router.post("/api/v1/rag/ask")
def ask_lectures(
    payload: RagAskRequest,
    authorization: str | None = Header(default=None),
    container: AppContainer = Depends(get_container),
) -> dict[str, Any]:
    """Answer a student question strictly from authorized lectures with page citations."""
    student_id = resolve_student_identity(authorization=authorization, require_auth=False)
    effective_doc_ids = _resolve_ask_document_ids(payload, student_id, container)
    answer = container.rag_pipeline.answer_question(
        question=payload.question,
        requester_id=student_id,
        course_code=payload.course_code,
        document_ids=effective_doc_ids,
        language=payload.language,
        top_k=payload.top_k,
    )
    return {"success": True, "data": answer.model_dump()}


@router.post("/api/v1/rag/ask/stream")
def stream_ask_lectures(
    payload: RagAskRequest,
    authorization: str | None = Header(default=None),
    container: AppContainer = Depends(get_container),
) -> StreamingResponse:
    """Stream citations, explanation tokens, and completion metadata as Server-Sent Events."""
    student_id = resolve_student_identity(authorization=authorization, require_auth=False)
    effective_doc_ids = _resolve_ask_document_ids(payload, student_id, container)

    def _event_generator() -> Iterator[str]:
        for event_name, event_payload in container.rag_pipeline.stream_answer(
            question=payload.question,
            requester_id=student_id,
            course_code=payload.course_code,
            document_ids=effective_doc_ids,
            language=payload.language,
            top_k=payload.top_k,
        ):
            yield format_sse_event(event_name, event_payload)

    return StreamingResponse(
        _event_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.post("/api/v1/rag/documents/{document_id}/summarize")
def summarize_lecture_document(
    document_id: str,
    payload: RagSummarizeRequest | None = None,
    authorization: str | None = Header(default=None),
    container: AppContainer = Depends(get_container),
) -> dict[str, Any]:
    """Generate a cached quick, detailed, or exam-revision summary for an authorized lecture."""
    student_id = resolve_student_identity(authorization=authorization, require_auth=False)
    req = payload or RagSummarizeRequest()
    summary = container.rag_pipeline.summarize_document(
        document_id=document_id,
        requester_id=student_id,
        mode=req.mode,
        language=req.language,
    )
    return {"success": True, "data": summary.model_dump()}


@router.post("/api/v1/rag/documents/{document_id}/study-pack")
def generate_lecture_study_pack(
    document_id: str,
    payload: RagStudyPackRequest | None = None,
    authorization: str | None = Header(default=None),
    container: AppContainer = Depends(get_container),
) -> dict[str, Any]:
    """Generate validated MCQ questions and flashcards for an authorized lecture."""
    student_id = resolve_student_identity(authorization=authorization, require_auth=False)
    req = payload or RagStudyPackRequest()
    pack = container.study_pack_generator.generate_study_pack(
        document_id=document_id,
        requester_id=student_id,
        num_questions=req.num_questions,
        num_flashcards=req.num_flashcards,
        difficulty=req.difficulty,
        language=req.language,
    )
    return {"success": True, "data": pack.model_dump()}
