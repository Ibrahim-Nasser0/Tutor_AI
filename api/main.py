"""FastAPI application entrypoint, CORS, and StudySync standard error handlers."""

from __future__ import annotations

import logging

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from api.dependencies import ApiDomainError
from api.dto import ApiErrorDetail, ApiErrorResponse
from api.routes import admin, advisor, chat, feedback, opportunities, rag
from engine.dataset_loader import UnknownProgramError
from feedback.moderation_store import (
    DuplicateFeedbackError,
    FeedbackNotFoundError,
    FeedbackValidationError,
)
from rag.vector_store import (
    RagExternalFetchError,
    RagNotFoundError,
    RagPayloadTooLargeError,
    RagPermissionError,
    RagQuotaExceededError,
    RagStoreError,
    RagValidationError,
)


def _error_response(status_code: int, code: str, message: str) -> JSONResponse:
    body = ApiErrorResponse(
        success=False,
        error=ApiErrorDetail(code=code, message=message),
    )
    return JSONResponse(status_code=status_code, content=body.model_dump())


def create_app(container=None) -> FastAPI:
    """Create and configure the FastAPI StudySync Tutor AI application."""
    app = FastAPI(
        title="StudySync Tutor AI",
        version="1.0.0",
        description=(
            "Zero-paid-LLM Academic Advisor, ML Course Ranker, Schedule Clash Solver, "
            "Guided Arabic/English Chat Router, and Career Opportunity Classifier for "
            "Suez Canal University — Faculty of Science."
        ),
    )

    if container is not None:
        app.state.container = container

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.exception_handler(ApiDomainError)
    async def handle_domain_error(
        _request: Request, exc: ApiDomainError
    ) -> JSONResponse:
        return _error_response(exc.status_code, exc.code, exc.message)

    @app.exception_handler(UnknownProgramError)
    async def handle_unknown_program(
        _request: Request, exc: UnknownProgramError
    ) -> JSONResponse:
        return _error_response(404, "PROGRAM_NOT_FOUND", str(exc))

    @app.exception_handler(DuplicateFeedbackError)
    async def handle_duplicate_feedback(
        _request: Request, exc: DuplicateFeedbackError
    ) -> JSONResponse:
        return _error_response(409, "DUPLICATE_FEEDBACK", str(exc))

    @app.exception_handler(FeedbackNotFoundError)
    async def handle_feedback_not_found(
        _request: Request, exc: FeedbackNotFoundError
    ) -> JSONResponse:
        return _error_response(404, "FEEDBACK_NOT_FOUND", str(exc))

    @app.exception_handler(FeedbackValidationError)
    async def handle_feedback_validation(
        _request: Request, exc: FeedbackValidationError
    ) -> JSONResponse:
        return _error_response(422, "VALIDATION_ERROR", str(exc))

    @app.exception_handler(RagNotFoundError)
    async def handle_rag_not_found(
        _request: Request, exc: RagNotFoundError
    ) -> JSONResponse:
        return _error_response(404, "DOCUMENT_NOT_FOUND", str(exc))

    @app.exception_handler(RagPermissionError)
    async def handle_rag_permission(
        _request: Request, exc: RagPermissionError
    ) -> JSONResponse:
        return _error_response(403, "FORBIDDEN", str(exc))

    @app.exception_handler(RagValidationError)
    async def handle_rag_validation(
        _request: Request, exc: RagValidationError
    ) -> JSONResponse:
        return _error_response(422, "VALIDATION_ERROR", str(exc))

    @app.exception_handler(RagQuotaExceededError)
    async def handle_rag_quota(
        _request: Request, exc: RagQuotaExceededError
    ) -> JSONResponse:
        return _error_response(429, "RAG_QUOTA_EXCEEDED", str(exc))

    @app.exception_handler(RagPayloadTooLargeError)
    async def handle_rag_payload_too_large(
        _request: Request, exc: RagPayloadTooLargeError
    ) -> JSONResponse:
        return _error_response(413, "PAYLOAD_TOO_LARGE", str(exc))

    @app.exception_handler(RagExternalFetchError)
    async def handle_rag_external_fetch(
        _request: Request, exc: RagExternalFetchError
    ) -> JSONResponse:
        return _error_response(502, "DRIVE_FETCH_FAILED", str(exc))

    @app.exception_handler(RagStoreError)
    async def handle_rag_store_error(
        _request: Request, exc: RagStoreError
    ) -> JSONResponse:
        return _error_response(400, "RAG_STORE_ERROR", str(exc))

    @app.exception_handler(RequestValidationError)
    async def handle_request_validation(
        _request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        details = "; ".join(
            f"{'.'.join(str(loc) for loc in err['loc'])}: {err['msg']}"
            for err in exc.errors()
        )
        return _error_response(
            422,
            "VALIDATION_ERROR",
            details or "Invalid request parameters.",
        )

    @app.exception_handler(HTTPException)
    async def handle_http_exception(
        _request: Request, exc: HTTPException
    ) -> JSONResponse:
        code_map = {
            400: "BAD_REQUEST",
            401: "UNAUTHORIZED",
            403: "FORBIDDEN",
            404: "NOT_FOUND",
            409: "CONFLICT",
            413: "PAYLOAD_TOO_LARGE",
            422: "VALIDATION_ERROR",
        }
        code = code_map.get(exc.status_code, f"HTTP_{exc.status_code}")
        return _error_response(exc.status_code, code, str(exc.detail))

    @app.exception_handler(Exception)
    async def handle_unexpected_error(
        _request: Request, exc: Exception
    ) -> JSONResponse:
        logging.getLogger(__name__).exception("Unhandled error in StudySync Tutor AI")
        return _error_response(
            500,
            "INTERNAL_SERVER_ERROR",
            f"An unexpected internal error occurred ({exc.__class__.__name__}).",
        )

    @app.get("/health", tags=["Health"])
    def health_check() -> dict[str, object]:
        return {"success": True, "data": {"status": "ok", "service": "studysync-tutor-ai"}}

    app.include_router(advisor.router)
    app.include_router(chat.router)
    app.include_router(rag.router)
    app.include_router(feedback.router)
    app.include_router(opportunities.router)
    app.include_router(admin.router)

    return app


app = create_app()
