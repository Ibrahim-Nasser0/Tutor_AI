"""Goal-based hybrid Bayesian + learned ranker course recommender."""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from config.settings import SETTINGS
from engine.clash_detector import ClashDetector
from engine.dataset_loader import DatasetRepository
from engine.rule_engine import AcademicRuleEngine
from engine.schemas import (
    CourseEvaluation,
    CourseIntelligenceStats,
    CourseScores,
    EligibilityStatus,
    GoalType,
    RecommendationBundle,
    StudentContext,
)
from feedback.moderation_store import ModerationStore
from ml.track_taxonomy import CANONICAL_TRACKS

DEFAULT_RANKER_PATH = SETTINGS.artifacts_dir / "ranker.joblib"

RANKER_FEATURE_NAMES: tuple[str, ...] = (
    "credit_hours",
    "math_density",
    "code_density",
    "prereq_depth",
    "difficulty_posterior",
    "doctor_strictness_posterior",
    "gpa_ease_posterior",
    "student_gpa",
    "track_cosine_similarity",
)


def compute_prereq_depth(
    repo: DatasetRepository,
    course_code: str,
    program_id: str | None = None,
    _visited: set[str] | None = None,
) -> int:
    """Compute transitive prerequisite depth in the course DAG (0 if none)."""
    visited = _visited if _visited is not None else set()
    if course_code in visited:
        return 0
    visited = visited | {course_code}

    course = repo.get_course(course_code)
    prereqs: list[str] = list(course.default_prerequisites) if course else []
    if program_id and program_id in repo.programs_by_id:
        entries = repo.get_plan_entries(program_id, course_code)
        if entries and entries[0].prerequisites_override is not None:
            prereqs = list(entries[0].prerequisites_override)

    if not prereqs:
        return 0
    return 1 + max(
        compute_prereq_depth(repo, p, program_id=program_id, _visited=visited)
        for p in prereqs
    )


def compute_track_cosine(
    course_weights: dict[str, float],
    selected_tracks: Sequence[str],
) -> float:
    """Cosine similarity in 15-track space between selected_tracks and course weights."""
    if not course_weights or not selected_tracks:
        return 0.0
    selected_set = {t.strip().lower() for t in selected_tracks if t.strip()}
    if not selected_set:
        return 0.0

    dot = 0.0
    course_norm_sq = 0.0
    sel_norm_sq = float(len(selected_set))
    for slug in CANONICAL_TRACKS:
        w = float(course_weights.get(slug, 0.0))
        if w > 0.0:
            course_norm_sq += w * w
            if slug in selected_set:
                dot += w

    if dot <= 0.0 or course_norm_sq <= 0.0 or sel_norm_sq <= 0.0:
        return 0.0
    return round(dot / (math.sqrt(course_norm_sq) * math.sqrt(sel_norm_sq)), 4)


def compute_goal_heuristic_score(
    goal: GoalType,
    track_fit: float,
    difficulty: float,
    doctor_strictness: float,
    gpa_ease: float,
    has_schedule_clash: bool,
) -> float:
    """Compute [0..1]-scaled goal score matching AI_MODEL_IMPLEMENTATION_GUIDE Section 3.3."""
    gpa_norm = gpa_ease / 5.0
    diff_ease_norm = (6.0 - difficulty) / 5.0
    strict_ease_norm = (6.0 - doctor_strictness) / 5.0
    clash_free_bonus = 0.0 if has_schedule_clash else 1.0

    if goal == "gpa_boost":
        score = (
            0.45 * gpa_norm
            + 0.25 * diff_ease_norm
            + 0.20 * strict_ease_norm
            + 0.10 * track_fit
        )
    elif goal == "track_focus":
        score = (
            0.65 * track_fit
            + 0.20 * gpa_norm
            + 0.15 * clash_free_bonus
        )
    else:  # balanced
        score = (
            0.35 * track_fit
            + 0.30 * gpa_norm
            + 0.20 * diff_ease_norm
            + 0.15 * clash_free_bonus
        )
    return round(float(score), 4)


def build_ranker_feature_vector(
    credit_hours: float,
    math_density: float,
    code_density: float,
    prereq_depth: int,
    difficulty_posterior: float,
    doctor_strictness_posterior: float,
    gpa_ease_posterior: float,
    student_gpa: float,
    track_cosine_similarity: float,
) -> list[float]:
    """Assemble the exact 9-feature vector shared by ml/trainer.py and ml/recommender.py."""
    return [
        float(credit_hours),
        float(math_density),
        float(code_density),
        float(prereq_depth),
        float(difficulty_posterior),
        float(doctor_strictness_posterior),
        float(gpa_ease_posterior),
        float(student_gpa),
        float(track_cosine_similarity),
    ]


class CourseRecommender:
    """Adaptive elective ranker preserving 100% deterministic bylaw & clash constraints."""

    def __init__(
        self,
        repo: DatasetRepository,
        store: ModerationStore | None = None,
        rule_engine: AcademicRuleEngine | None = None,
        ranker_path: Path | str | None = None,
        min_approved_rows: int | None = None,
    ) -> None:
        self.repo = repo
        self.store = store
        self.clash_detector = ClashDetector(repo)
        self.rule_engine = rule_engine or AcademicRuleEngine(
            repo, clash_detector=self.clash_detector
        )
        self.ranker_path = Path(ranker_path or DEFAULT_RANKER_PATH)
        self.min_approved_rows = (
            min_approved_rows
            if min_approved_rows is not None
            else SETTINGS.batch_ml_min_approved_rows
        )
        self._ranker_model: Any | None = None
        self.reload_ranker()

    def reload_ranker(self) -> bool:
        """Load artifacts/ranker.joblib if present on disk."""
        if self.ranker_path.exists():
            payload = joblib.load(self.ranker_path)
            self._ranker_model = (
                payload["model"] if isinstance(payload, dict) and "model" in payload else payload
            )
            return True
        self._ranker_model = None
        return False

    @property
    def has_learned_ranker(self) -> bool:
        return self._ranker_model is not None

    def _effective_course_stats(
        self, course_code: str
    ) -> tuple[CourseIntelligenceStats, float, float, float, float, float, dict[str, float]]:
        """Return (public_stats, eff_diff, eff_strict, eff_gpa, math_d, code_d, track_weights)."""
        course = self.repo.get_course(course_code)
        track_weights = dict(course.track_weights) if course else {}
        stats = course.intelligence_stats if course else CourseIntelligenceStats()

        prior_diff, prior_gpa, prior_strict = (3.0, 3.0, 3.0)
        math_density, code_density = 0.0, 0.0

        if self.store is not None:
            stored_stats = self.store.get_course_stats(course_code)
            if stored_stats.approved_reviews_count > 0:
                stats = stored_stats
            prior_diff, prior_gpa, prior_strict = self.store.get_course_prior(course_code)
            lec = self.store.get_lecture_profile(course_code)
            if lec is not None:
                math_density = float(lec["math_density"])
                code_density = float(lec["code_density"])
                for slug, w in lec.get("predicted_tracks", {}).items():
                    track_weights.setdefault(slug, float(w))

        eff_diff = (
            float(stats.difficulty_posterior)
            if stats.approved_reviews_count > 0 and stats.difficulty_posterior is not None
            else prior_diff
        )
        eff_strict = (
            float(stats.doctor_strictness_posterior)
            if stats.approved_reviews_count > 0
            and stats.doctor_strictness_posterior is not None
            else prior_strict
        )
        eff_gpa = (
            float(stats.gpa_ease_posterior)
            if stats.approved_reviews_count > 0 and stats.gpa_ease_posterior is not None
            else prior_gpa
        )
        return (
            stats,
            eff_diff,
            eff_strict,
            eff_gpa,
            math_density,
            code_density,
            track_weights,
        )

    @staticmethod
    def _build_reason_ar(
        ev: CourseEvaluation,
        stats: CourseIntelligenceStats,
        selected_tracks: Sequence[str],
        track_fit: float,
    ) -> str:
        parts: list[str] = []
        if ev.eligibility_status == EligibilityStatus.BLOCKED_MISSING_PREREQ:
            parts.append("مغلقة لعدم استيفاء المتطلب: " + "، ".join(ev.missing_prerequisites))
        elif ev.eligibility_status == EligibilityStatus.QUOTA_EXCEEDED:
            parts.append("تم استيفاء حصة المجموعة الاختيارية")
        elif ev.eligibility_status == EligibilityStatus.CONDITIONAL_MULTI_PREREQ:
            parts.append("متاحة بتسجيل مشروط عبر المرشد ووحدة IT")
        elif ev.eligibility_status == EligibilityStatus.GRADUATION_COREQ_EXCEPTION:
            parts.append("متاحة باستثناء التخرج للتسجيل المتزامن")

        if selected_tracks and track_fit > 0:
            pct = int(round(track_fit * 100))
            parts.append(f"متطابقة بنسبة {pct}% مع تراك {', '.join(selected_tracks)}")

        if stats.approved_reviews_count > 0 and stats.gpa_ease_posterior is not None:
            parts.append(
                f"سهولة التقدير {stats.gpa_ease_posterior:.1f}/5 بناءً على {stats.approved_reviews_count} تقييم معتمد"
            )
        elif not parts:
            parts.append("ترتيب مبدئي من بيانات الخطة والمحاضرات (بانتظار تقييمات معتمدة)")

        if ev.has_schedule_clash:
            parts.append("يوجد تعارض جدول مع: " + "، ".join(ev.clashing_with))

        return "، ".join(parts)

    def _should_use_learned_ranker(self, force_learned: bool) -> bool:
        if self._ranker_model is None:
            return False
        if force_learned:
            return True
        if self.store is None:
            return True
        return self.store.count_approved_feedback() >= self.min_approved_rows

    def recommend(
        self,
        student: StudentContext,
        use_learned_ranker: bool = False,
    ) -> RecommendationBundle:
        """Evaluate hard bylaws deterministically, then score & rank electives."""
        bundle = self.rule_engine.evaluate(student)
        use_model = self._should_use_learned_ranker(force_learned=use_learned_ranker)
        student_gpa = student.student_gpa if student.student_gpa is not None else 3.0

        for ev in bundle.evaluations:
            (
                stats,
                eff_diff,
                eff_strict,
                eff_gpa,
                math_d,
                code_d,
                track_weights,
            ) = self._effective_course_stats(ev.course_code)

            if student.selected_tracks:
                track_fit = round(
                    max(
                        (float(track_weights.get(t, 0.0)) for t in student.selected_tracks),
                        default=0.0,
                    ),
                    4,
                )
            elif track_weights:
                track_fit = round(max(float(v) for v in track_weights.values()), 4)
            else:
                track_fit = 0.0

            if use_model:
                credits = (
                    float(ev.credit_hours)
                    if ev.credits_verified and ev.credit_hours is not None
                    else 3.0
                )
                depth = compute_prereq_depth(
                    self.repo, ev.course_code, program_id=student.program_id
                )
                cos_sim = compute_track_cosine(track_weights, student.selected_tracks)
                feat = build_ranker_feature_vector(
                    credit_hours=credits,
                    math_density=math_d,
                    code_density=code_d,
                    prereq_depth=depth,
                    difficulty_posterior=eff_diff,
                    doctor_strictness_posterior=eff_strict,
                    gpa_ease_posterior=eff_gpa,
                    student_gpa=student_gpa,
                    track_cosine_similarity=cos_sim,
                )
                pred = float(self._ranker_model.predict(np.asarray([feat]))[0])
                final_score = round(float(np.clip(pred, 0.0, 1.0)), 4)
            else:
                final_score = compute_goal_heuristic_score(
                    goal=student.goal,
                    track_fit=track_fit,
                    difficulty=eff_diff,
                    doctor_strictness=eff_strict,
                    gpa_ease=eff_gpa,
                    has_schedule_clash=ev.has_schedule_clash,
                )

            ev.scores = CourseScores(
                track_fit=track_fit,
                difficulty=(
                    stats.difficulty_posterior
                    if stats.approved_reviews_count > 0
                    else None
                ),
                doctor_strictness=(
                    stats.doctor_strictness_posterior
                    if stats.approved_reviews_count > 0
                    else None
                ),
                gpa_ease=(
                    stats.gpa_ease_posterior
                    if stats.approved_reviews_count > 0
                    else None
                ),
                final_rank_score=final_score,
            )
            ev.reason_ar = self._build_reason_ar(
                ev=ev,
                stats=stats,
                selected_tracks=student.selected_tracks,
                track_fit=track_fit,
            )

        status_order = {
            EligibilityStatus.ELIGIBLE: 0,
            EligibilityStatus.CONDITIONAL_MULTI_PREREQ: 1,
            EligibilityStatus.GRADUATION_COREQ_EXCEPTION: 2,
            EligibilityStatus.BLOCKED_MISSING_PREREQ: 3,
            EligibilityStatus.QUOTA_EXCEEDED: 4,
            EligibilityStatus.ALREADY_PASSED: 5,
        }
        bundle.recommended_electives.sort(
            key=lambda item: (
                status_order[item.eligibility_status],
                item.has_schedule_clash,
                -item.scores.final_rank_score,
                -item.scores.track_fit,
                item.course_code,
            )
        )

        eligible_electives = [
            ev
            for ev in bundle.recommended_electives
            if ev.eligibility_status
            in {
                EligibilityStatus.ELIGIBLE,
                EligibilityStatus.CONDITIONAL_MULTI_PREREQ,
                EligibilityStatus.GRADUATION_COREQ_EXCEPTION,
            }
            and self.repo.is_offered_in_schedule(bundle.program_id, ev.course_code)
        ]
        bundle.clash_free_suggestions = self.clash_detector.suggest_clash_free_electives(
            program_id=bundle.program_id,
            chosen_mandatory=student.enrolled_or_chosen_courses,
            ranked_electives=eligible_electives,
            target_slots=1,
            top_k=3,
            require_scheduled=True,
        )
        return bundle
