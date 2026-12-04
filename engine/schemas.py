"""Typed Pydantic v2 domain models for the deterministic rule and schedule engine."""

from __future__ import annotations

import re
from enum import Enum
from typing import Any, Literal

from pydantic import AliasChoices, BaseModel, ConfigDict, Field, field_validator


def normalize_course_code(code: str) -> str:
    """Normalize course code to uppercase alphanumeric form (e.g. 'mt-387' -> 'MT387')."""
    return re.sub(r"[^A-Z0-9]", "", code.strip().upper())


def parse_hhmm_to_minutes(hhmm: str) -> int:
    """Convert an 'HH:MM' 24-hour string into minutes since midnight."""
    parts = hhmm.strip().split(":")
    if len(parts) != 2:
        raise ValueError(f"Invalid time format '{hhmm}', expected HH:MM")
    hours, minutes = int(parts[0]), int(parts[1])
    return hours * 60 + minutes


def format_minutes_to_hhmm(total_minutes: int) -> str:
    """Format minutes since midnight back to 'HH:MM'."""
    hours, minutes = divmod(total_minutes, 60)
    return f"{hours:02d}:{minutes:02d}"


TermType = Literal["regular", "summer"]
GoalType = Literal["gpa_boost", "track_focus", "balanced"]


class EligibilityStatus(str, Enum):
    """Deterministic academic eligibility outcomes per SCU Faculty of Science bylaws."""

    ELIGIBLE = "eligible"
    CONDITIONAL_MULTI_PREREQ = "conditional_multi_prereq"
    GRADUATION_COREQ_EXCEPTION = "graduation_coreq_exception"
    BLOCKED_MISSING_PREREQ = "blocked_missing_prereq"
    ALREADY_PASSED = "already_passed"
    QUOTA_EXCEEDED = "quota_exceeded"


class StudentContext(BaseModel):
    """Academic profile and current term selection submitted for evaluation."""

    model_config = ConfigDict(populate_by_name=True)

    program_id: str = Field(..., min_length=1)
    level: int = Field(..., ge=1, le=4)
    completed_credits: int = Field(..., ge=0)
    term_type: TermType = "regular"
    is_at_risk_dismissal: bool = False
    has_taken_new_summer_before: bool = False
    summer_new_credits_taken: int = Field(default=0, ge=0)
    passed_courses: list[str] = Field(default_factory=list)
    failed_courses: list[str] = Field(default_factory=list)
    enrolled_or_chosen_courses: list[str] = Field(
        default_factory=list,
        validation_alias=AliasChoices("enrolled_or_chosen_courses", "chosen_courses"),
    )
    goal: GoalType = "balanced"
    selected_tracks: list[str] = Field(default_factory=list)
    student_gpa: float | None = Field(default=None, ge=0.0, le=4.0)

    @field_validator("program_id")
    @classmethod
    def _normalize_program_id(cls, value: str) -> str:
        return value.strip().lower()

    @field_validator("passed_courses", "failed_courses", "enrolled_or_chosen_courses")
    @classmethod
    def _normalize_course_lists(cls, values: list[str]) -> list[str]:
        seen: set[str] = set()
        normalized: list[str] = []
        for raw in values:
            code = normalize_course_code(raw)
            if code and code not in seen:
                seen.add(code)
                normalized.append(code)
        return normalized

    @field_validator("selected_tracks")
    @classmethod
    def _normalize_tracks(cls, values: list[str]) -> list[str]:
        seen: set[str] = set()
        normalized: list[str] = []
        for raw in values:
            slug = raw.strip().lower()
            if slug and slug not in seen:
                seen.add(slug)
                normalized.append(slug)
        return normalized


class CourseIntelligenceStats(BaseModel):
    """Approved student-feedback Bayesian statistics attached to a course."""

    approved_reviews_count: int = 0
    difficulty_posterior: float | None = None
    doctor_strictness_posterior: float | None = None
    gpa_ease_posterior: float | None = None
    instructor_ratings: dict[str, dict[str, Any]] = Field(default_factory=dict)
    approved_tips: list[str] = Field(default_factory=list)


class CourseRecord(BaseModel):
    """Canonical course record from dataset/canonical/courses_master.json."""

    course_code: str
    title_ar: str
    credit_hours: int | None = None
    credits_verified: bool = True
    department: str = ""
    default_prerequisites: list[str] = Field(default_factory=list)
    brief_ar: str | None = None
    brief_source: str = "pending_lectures"
    topics: list[str] = Field(default_factory=list)
    track_weights: dict[str, float] = Field(default_factory=dict)
    doctors_observed_s2_2026: list[str] = Field(default_factory=list)
    assistants_observed_s2_2026: list[str] = Field(default_factory=list)
    intelligence_stats: CourseIntelligenceStats = Field(
        default_factory=CourseIntelligenceStats
    )
    data_hygiene_notes: list[str] = Field(default_factory=list)

    @field_validator("course_code")
    @classmethod
    def _normalize_code(cls, value: str) -> str:
        return normalize_course_code(value)

    @field_validator("default_prerequisites")
    @classmethod
    def _normalize_prereqs(cls, values: list[str]) -> list[str]:
        return [normalize_course_code(v) for v in values if normalize_course_code(v)]


class ProgramPlanEntry(BaseModel):
    """Single curriculum entry within a program plan."""

    course_code: str
    recommended_level: int = Field(..., ge=1, le=4)
    requirement_type: str
    elective_group: str | None = None
    group_required_courses: int | None = None
    prerequisites_override: list[str] | None = None
    raw_code_in_export: str | None = None
    source: str | None = None
    data_note: str | None = None

    @field_validator("course_code")
    @classmethod
    def _normalize_code(cls, value: str) -> str:
        return normalize_course_code(value)

    @field_validator("prerequisites_override")
    @classmethod
    def _normalize_override(cls, values: list[str] | None) -> list[str] | None:
        if values is None:
            return None
        return [normalize_course_code(v) for v in values if normalize_course_code(v)]


class ProgramPlan(BaseModel):
    """Program curriculum definition from dataset/canonical/program_plans.json."""

    program_id: str
    name_ar: str
    name_en: str
    coverage_status: str
    group_quotas: dict[str, dict[str, Any]] | None = None
    entries: list[ProgramPlanEntry] = Field(default_factory=list)

    @field_validator("program_id")
    @classmethod
    def _normalize_prog_id(cls, value: str) -> str:
        return value.strip().lower()


class ScheduleSession(BaseModel):
    """Single weekly timetable session from term_schedules_s2_2026.json."""

    term_id: str
    program_id: str
    level: int
    day: str
    start_time: str
    end_time: str
    course_code: str | None = None
    title_ar: str
    requirement_type: str
    session_type: str
    location: str | None = None
    instructor: str | None = None
    raw_code_in_pdf: str | None = None
    data_note: str | None = None

    @field_validator("program_id", "day")
    @classmethod
    def _normalize_lower(cls, value: str) -> str:
        return value.strip().lower()

    @field_validator("course_code")
    @classmethod
    def _normalize_optional_code(cls, value: str | None) -> str | None:
        if value is None:
            return None
        normalized = normalize_course_code(value)
        return normalized or None

    @property
    def start_min(self) -> int:
        return parse_hhmm_to_minutes(self.start_time)

    @property
    def end_min(self) -> int:
        return parse_hhmm_to_minutes(self.end_time)


class ExamRule(BaseModel):
    """Exam conduct regulation from dataset/canonical/exam_rules.json."""

    rule_number: int
    category: str
    severity: str
    short_title_ar: str
    text_ar: str
    applies_to: list[str] = Field(default_factory=list)
    legal_references: list[str] = Field(default_factory=list)


class FaqItem(BaseModel):
    """Bilingual regulation FAQ item from dataset/canonical/faq_regulations.json."""

    id: str
    intent: str
    keywords: list[str] = Field(default_factory=list)
    question_ar: str
    answer_ar: str


class CourseScores(BaseModel):
    """Score breakdown for ranking and explainability."""

    track_fit: float = 0.0
    difficulty: float | None = None
    doctor_strictness: float | None = None
    gpa_ease: float | None = None
    final_rank_score: float = 0.0


class ElectiveQuotaStatus(BaseModel):
    """Progress against a program's elective group quota."""

    group: str
    required_courses: int | None = None
    completed_or_chosen_courses: int = 0
    remaining_courses: int | None = None
    credits_per_course: int | None = None


class ClashSessionRef(BaseModel):
    """Compact session descriptor inside a timetable conflict report."""

    course_code: str | None = None
    title_ar: str
    session_type: str
    day: str
    start_time: str
    end_time: str
    location: str | None = None
    instructor: str | None = None


class ClashConflict(BaseModel):
    """Pairwise timetable overlap between two scheduled sessions."""

    day: str
    overlap_start: str
    overlap_end: str
    session_a: ClashSessionRef
    session_b: ClashSessionRef
    description_ar: str


class CourseEvaluation(BaseModel):
    """Evaluated eligibility, bylaw status, and score details for a single course."""

    course_code: str
    title_ar: str
    credit_hours: int | None = None
    credits_verified: bool = True
    recommended_level: int | None = None
    requirement_type: str
    elective_group: str | None = None
    eligibility_status: EligibilityStatus
    is_retake: bool = False
    missing_prerequisites: list[str] = Field(default_factory=list)
    bylaw_warnings_ar: list[str] = Field(default_factory=list)
    has_schedule_clash: bool = False
    clashing_with: list[str] = Field(default_factory=list)
    scores: CourseScores = Field(default_factory=CourseScores)
    reason_ar: str = ""


class CreditCapEvaluation(BaseModel):
    """Deterministic credit load cap evaluation for a student's term."""

    max_credits: int
    allows_coreq: bool
    rule_id: str
    selected_credits: int = 0
    unverified_credit_courses: list[str] = Field(default_factory=list)
    is_over_cap: bool = False
    warnings_ar: list[str] = Field(default_factory=list)


class RecommendationBundle(BaseModel):
    """Full deterministic advisory output returned by AcademicRuleEngine."""

    program_id: str
    credit_cap: int
    allows_coreq: bool
    credit_cap_rule_id: str
    selected_credits: int
    unverified_credit_courses: list[str] = Field(default_factory=list)
    bylaw_alerts_ar: list[str] = Field(default_factory=list)
    quota_status: dict[str, ElectiveQuotaStatus] = Field(default_factory=dict)
    evaluations: list[CourseEvaluation] = Field(default_factory=list)
    recommended_electives: list[CourseEvaluation] = Field(default_factory=list)
    clash_report: list[ClashConflict] = Field(default_factory=list)
    clash_free_suggestions: list[list[str]] = Field(default_factory=list)
