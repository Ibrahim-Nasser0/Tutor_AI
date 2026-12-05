"""Pydantic v2 API request/response contracts matching StudySync Flutter client."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import AliasChoices, BaseModel, ConfigDict, Field, field_validator

from engine.schemas import ClashConflict, ElectiveQuotaStatus, StudentContext
from opportunities.matcher import AlertScope
from rag.schemas import SummaryMode


class ApiErrorDetail(BaseModel):
    """Standard StudySync error object."""

    code: str
    message: str


class ApiErrorResponse(BaseModel):
    """Standard StudySync error envelope."""

    success: Literal[False] = False
    error: ApiErrorDetail


class RecommendedElectiveDTO(BaseModel):
    """Flat advisor elective DTO matching Section 4 REST contract."""

    course_code: str
    title_ar: str
    credit_hours: int | None = None
    credits_verified: bool = True
    requirement_type: str
    elective_group: str | None = None
    eligibility_status: str
    is_retake: bool = False
    missing_prerequisites: list[str] = Field(default_factory=list)
    bylaw_warnings_ar: list[str] = Field(default_factory=list)
    track_fit: float = 0.0
    difficulty_posterior: float | None = None
    doctor_strictness_posterior: float | None = None
    gpa_ease_posterior: float | None = None
    final_rank_score: float = 0.0
    has_schedule_clash: bool = False
    clashing_with: list[str] = Field(default_factory=list)
    reason_ar: str = ""


class RecommendationsDataDTO(BaseModel):
    """Payload returned inside POST /api/v1/advisor/recommendations."""

    program_id: str
    credit_cap: int
    allows_coreq: bool
    credit_cap_rule_id: str
    selected_credits: int
    unverified_credit_courses: list[str] = Field(default_factory=list)
    bylaw_alerts_ar: list[str] = Field(default_factory=list)
    quota_status: dict[str, ElectiveQuotaStatus] = Field(default_factory=dict)
    recommended_electives: list[RecommendedElectiveDTO] = Field(default_factory=list)
    clash_report: list[ClashConflict] = Field(default_factory=list)
    clash_free_suggestions: list[list[str]] = Field(default_factory=list)


def _clean_swagger_str(value: str | None) -> str | None:
    if value is None:
        return None
    cleaned = value.strip()
    if not cleaned or cleaned.lower() in {"string", "null", "none"}:
        return None
    return cleaned


class ChatRequest(BaseModel):
    """Request body for POST /api/v1/advisor/chat."""

    model_config = ConfigDict(
        populate_by_name=True,
        json_schema_extra={"example": {"query": "ميعاد محاضرة MT387 إمتى؟"}},
    )

    query: str = Field(
        ...,
        min_length=1,
        validation_alias=AliasChoices("query", "message"),
    )
    student: StudentContext | None = None
    document_ids: list[str] | None = None
    drive_url: str | None = None
    language: str = "ar"

    @field_validator("drive_url")
    @classmethod
    def _clean_chat_drive_url(cls, value: str | None) -> str | None:
        return _clean_swagger_str(value)

    @field_validator("document_ids")
    @classmethod
    def _clean_chat_doc_ids(cls, values: list[str] | None) -> list[str] | None:
        if values is None:
            return None
        cleaned = [c for v in values if (c := _clean_swagger_str(v))]
        return cleaned or None


class CourseFeedbackSubmitRequest(BaseModel):
    """Request body for POST /api/v1/feedback/courses."""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "course_code": "MT387",
                "doctor_name": "د. حنين اليماني",
                "term_id": "2025_2026_s2",
                "checkpoint_phase": "midterm",
                "course_difficulty": 3,
                "doctor_strictness": 2,
                "gpa_friendliness": 4,
                "workload_type": "coding_projects",
                "exam_style": "mcq_and_problems",
                "recommended_track_slug": "ai_ml",
                "one_line_advice": "مهم تطبق أمثلة المعمل بإيدك قبل الميد.",
            }
        }
    )

    course_code: str = Field(..., min_length=1)
    doctor_name: str = Field(..., min_length=1)
    term_id: str = Field(..., min_length=1)
    checkpoint_phase: str = Field(..., min_length=1)
    course_difficulty: int = Field(..., ge=1, le=5)
    doctor_strictness: int = Field(..., ge=1, le=5)
    gpa_friendliness: int = Field(..., ge=1, le=5)
    workload_type: str | None = None
    exam_style: str | None = None
    recommended_track_slug: str | None = None
    one_line_advice: str | None = None
    student_level: str | None = None
    program_id: str | None = None
    student_id_hash: str | None = None


class AdminFeedbackDecisionRequest(BaseModel):
    """Request body for PATCH /api/v1/admin/feedback/{feedbackId}."""

    decision: Literal["approved", "rejected"]
    moderated_advice: str | None = None
    rejection_reason: str | None = None


class AdminRetrainRequest(BaseModel):
    """Optional parameters for POST /api/v1/admin/ml/retrain."""

    min_approved_rows: int | None = Field(default=None, ge=2)
    model_type: Literal["ridge", "gbr"] = "ridge"


class TrackPreferencesUpdateRequest(BaseModel):
    """Request body for PATCH /api/v1/me/track-preferences."""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "selected_tracks": ["mobile", "ai_ml"],
                "primary_track": "mobile",
                "alerts_enabled": True,
                "alert_scope": "all",
            }
        }
    )

    selected_tracks: list[str] = Field(default_factory=list)
    primary_track: str | None = None
    alerts_enabled: bool = True
    alert_scope: AlertScope = "all"


class AdminOpportunityIngestRequest(BaseModel):
    """Request body for POST /api/v1/admin/opportunities/ingest."""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "raw_text": (
                    "ازاى تتعلم برمجة الموبايل وتحولها لفرص شغل حقيقية\n"
                    "على مدار 5 أيام هتتعلم:\n"
                    "- كتابة Clean Code واستخدام Git & GitHub.\n"
                    "- تجهيز التطبيقات ونشرها على المتاجر.\n"
                    "من 6 إلى 10 ديسمبر\n"
                    "https://forms.gle/8fEbYYKGEw6cr5fu9\n"
                    "#CreativaHubSohag"
                )
            }
        }
    )

    source_url: str | None = None
    raw_text: str | None = None
    html: str | None = None
    overrides: dict[str, Any] | None = None


class RagAskRequest(BaseModel):
    """Request body for POST /api/v1/rag/ask and /api/v1/rag/ask/stream."""

    question: str = Field(..., min_length=1)
    course_code: str | None = None
    document_ids: list[str] | None = None
    drive_url: str | None = None
    language: str = "ar"
    top_k: int = Field(default=5, ge=1, le=15)

    @field_validator("question")
    @classmethod
    def _non_blank_question(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("question cannot be blank.")
        return cleaned

    @field_validator("course_code", "drive_url")
    @classmethod
    def _clean_optional_fields(cls, value: str | None) -> str | None:
        return _clean_swagger_str(value)

    @field_validator("document_ids")
    @classmethod
    def _clean_doc_ids(cls, values: list[str] | None) -> list[str] | None:
        if values is None:
            return None
        cleaned = [c for v in values if (c := _clean_swagger_str(v))]
        return cleaned or None


class RagDriveIngestRequest(BaseModel):
    """Request body for POST /api/v1/rag/documents/from-drive."""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "drive_url": "https://drive.google.com/drive/folders/1FCCqU3eWYd9dPOgWEx_HYKNGGvyFV4Fx?usp=drive_link",
                "course_code": "MT366",
                "file_name": "Lecture 6.pdf",
                "refresh": False,
            }
        }
    )

    drive_url: str = Field(..., min_length=1)
    course_code: str | None = None
    file_name: str | None = None
    refresh: bool = False

    @field_validator("drive_url")
    @classmethod
    def _non_blank_drive_url(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("drive_url cannot be blank.")
        return cleaned

    @field_validator("course_code", "file_name")
    @classmethod
    def _clean_drive_optionals(cls, value: str | None) -> str | None:
        return _clean_swagger_str(value)


class AdminDriveIngestRequest(BaseModel):
    """Request body for POST /api/v1/admin/courses/{course_code}/lectures-ingest-drive."""

    drive_urls: list[str] = Field(..., min_length=1, max_length=20)
    index_for_rag: bool = True

    @field_validator("drive_urls")
    @classmethod
    def _strip_drive_urls(cls, values: list[str]) -> list[str]:
        cleaned = [v.strip() for v in values if v and v.strip()]
        if not cleaned:
            raise ValueError("At least one non-empty Google Drive URL is required.")
        return cleaned


class RagSummarizeRequest(BaseModel):
    """Request body for POST /api/v1/rag/documents/{document_id}/summarize."""

    mode: SummaryMode = "quick"
    language: str = "ar"


class RagStudyPackRequest(BaseModel):
    """Request body for POST /api/v1/rag/documents/{document_id}/study-pack."""

    num_questions: int = Field(default=5, ge=1, le=20)
    num_flashcards: int = Field(default=6, ge=0, le=30)
    difficulty: Literal["easy", "medium", "hard"] = "medium"
    language: str = "ar"
