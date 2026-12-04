"""Advisor programs, deterministic+ML recommendations, and course intelligence endpoints."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, Query

from api.dependencies import ApiDomainError, AppContainer, get_container
from api.dto import RecommendationsDataDTO, RecommendedElectiveDTO
from engine.schemas import StudentContext, normalize_course_code

router = APIRouter(tags=["Advisor"])


@router.get("/api/v1/advisor/programs")
def list_programs(container: AppContainer = Depends(get_container)) -> dict[str, Any]:
    programs_out = []
    for prog in container.repo.programs_by_id.values():
        programs_out.append(
            {
                "program_id": prog.program_id,
                "name_ar": prog.name_ar,
                "name_en": prog.name_en,
                "coverage_status": prog.coverage_status,
                "group_quotas": prog.group_quotas,
                "total_plan_entries": len(prog.entries),
            }
        )
    return {"success": True, "data": programs_out}


@router.post("/api/v1/advisor/recommendations")
def get_recommendations(
    student: StudentContext,
    use_learned_ranker: bool = Query(default=False),
    container: AppContainer = Depends(get_container),
) -> dict[str, Any]:
    bundle = container.recommender.recommend(
        student, use_learned_ranker=use_learned_ranker
    )
    electives_dto = [
        RecommendedElectiveDTO(
            course_code=ev.course_code,
            title_ar=ev.title_ar,
            credit_hours=ev.credit_hours,
            credits_verified=ev.credits_verified,
            requirement_type=ev.requirement_type,
            elective_group=ev.elective_group,
            eligibility_status=ev.eligibility_status.value,
            is_retake=ev.is_retake,
            missing_prerequisites=ev.missing_prerequisites,
            bylaw_warnings_ar=ev.bylaw_warnings_ar,
            track_fit=ev.scores.track_fit,
            difficulty_posterior=ev.scores.difficulty,
            doctor_strictness_posterior=ev.scores.doctor_strictness,
            gpa_ease_posterior=ev.scores.gpa_ease,
            final_rank_score=ev.scores.final_rank_score,
            has_schedule_clash=ev.has_schedule_clash,
            clashing_with=ev.clashing_with,
            reason_ar=ev.reason_ar,
        )
        for ev in bundle.recommended_electives
    ]

    data = RecommendationsDataDTO(
        program_id=bundle.program_id,
        credit_cap=bundle.credit_cap,
        allows_coreq=bundle.allows_coreq,
        credit_cap_rule_id=bundle.credit_cap_rule_id,
        selected_credits=bundle.selected_credits,
        unverified_credit_courses=bundle.unverified_credit_courses,
        bylaw_alerts_ar=bundle.bylaw_alerts_ar,
        quota_status=bundle.quota_status,
        recommended_electives=electives_dto,
        clash_report=bundle.clash_report,
        clash_free_suggestions=bundle.clash_free_suggestions,
    )
    return {"success": True, "data": data.model_dump()}


def _build_course_intelligence_payload(
    course_code: str,
    program_id: str | None,
    container: AppContainer,
) -> dict[str, Any]:
    norm_code = normalize_course_code(course_code)
    course = container.repo.get_course(norm_code)
    if course is None:
        raise ApiDomainError(
            404,
            "COURSE_NOT_FOUND",
            f"Course '{course_code}' was not found in courses_master.json.",
        )

    stats = container.store.get_course_stats(norm_code)
    if stats.approved_reviews_count == 0:
        stats = course.intelligence_stats

    lec_profile = container.store.get_lecture_profile(norm_code)
    merged_tracks = dict(course.track_weights)
    if lec_profile:
        for slug, w in lec_profile.get("predicted_tracks", {}).items():
            merged_tracks.setdefault(slug, float(w))

    schedules: dict[str, list[dict[str, Any]]] = {}
    target_programs = (
        [program_id.strip().lower()]
        if program_id
        else container.repo.list_program_ids()
    )
    for pid in target_programs:
        if pid not in container.repo.programs_by_id:
            continue
        sess = container.repo.get_sessions(pid, norm_code)
        if sess:
            schedules[pid] = [s.model_dump() for s in sess]

    return {
        "course_code": course.course_code,
        "title_ar": course.title_ar,
        "credit_hours": course.credit_hours,
        "credits_verified": course.credits_verified,
        "department": course.department,
        "default_prerequisites": course.default_prerequisites,
        "brief_ar": (
            lec_profile["brief_ar"]
            if lec_profile and lec_profile.get("brief_ar")
            else course.brief_ar
        ),
        "topics": (
            lec_profile["topics"]
            if lec_profile and lec_profile.get("topics")
            else course.topics
        ),
        "track_weights": merged_tracks,
        "doctors_observed_s2_2026": course.doctors_observed_s2_2026,
        "assistants_observed_s2_2026": course.assistants_observed_s2_2026,
        "intelligence_stats": stats.model_dump(),
        "lecture_profile": lec_profile,
        "s2_schedule_sessions": schedules,
    }


@router.get("/api/v1/courses/{course_code}/intelligence")
@router.get("/api/v1/advisor/courses/{course_code}/intelligence", include_in_schema=False)
def get_course_intelligence(
    course_code: str,
    program_id: str | None = Query(default=None),
    container: AppContainer = Depends(get_container),
) -> dict[str, Any]:
    payload = _build_course_intelligence_payload(course_code, program_id, container)
    return {"success": True, "data": payload}
