"""Student post-exam course feedback submission endpoint."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, Header, status

from api.dependencies import (
    AppContainer,
    get_container,
    resolve_student_identity,
)
from api.dto import CourseFeedbackSubmitRequest
from feedback.moderation_store import FeedbackSubmission

router = APIRouter(tags=["Feedback"])


@router.post("/api/v1/feedback/courses", status_code=status.HTTP_201_CREATED)
def submit_course_feedback(
    payload: CourseFeedbackSubmitRequest,
    authorization: str | None = Header(default=None),
    container: AppContainer = Depends(get_container),
) -> dict[str, Any]:
    student_id_hash = resolve_student_identity(
        authorization=authorization,
        explicit_hash=payload.student_id_hash,
        require_auth=True,
    )
    submission = FeedbackSubmission(
        student_id_hash=student_id_hash,
        student_level=payload.student_level,
        program_id=payload.program_id,
        course_code=payload.course_code,
        doctor_name=payload.doctor_name,
        term_id=payload.term_id,
        checkpoint_phase=payload.checkpoint_phase,
        course_difficulty=payload.course_difficulty,
        doctor_strictness=payload.doctor_strictness,
        gpa_friendliness=payload.gpa_friendliness,
        workload_type=payload.workload_type,
        exam_style=payload.exam_style,
        recommended_track_slug=payload.recommended_track_slug,
        one_line_advice=payload.one_line_advice,
    )
    record = container.store.submit_feedback(submission, source="app")
    return {
        "success": True,
        "data": {
            "id": record.feedback_id,
            "status": record.moderation_status,
        },
    }
