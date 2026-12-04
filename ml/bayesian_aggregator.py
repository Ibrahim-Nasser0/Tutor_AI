"""Phase-weighted Bayesian posterior aggregation with syllabus vs doctor isolation."""

from __future__ import annotations

import re
from collections import defaultdict
from typing import Any

from config.settings import SETTINGS
from engine.dataset_loader import DatasetRepository
from engine.schemas import CourseIntelligenceStats, normalize_course_code
from feedback.moderation_store import FeedbackRecord, ModerationStore


def normalize_doctor_name(name: str) -> str:
    """Normalize Arabic/English doctor names for reliable schedule matching."""
    cleaned = re.sub(r"\s+", " ", name.strip())
    cleaned = re.sub(r"^(أ\.?د\.?|د\.?)\s*", "د. ", cleaned)
    return cleaned.strip().lower()


class BayesianAggregator:
    """Computes course_intelligence_stats strictly from Admin-approved feedback rows."""

    def __init__(
        self,
        store: ModerationStore,
        repo: DatasetRepository | None = None,
        prior_weight: float | None = None,
    ) -> None:
        self.store = store
        self.repo = repo or store.repo
        self.prior_weight = (
            float(prior_weight)
            if prior_weight is not None
            else float(SETTINGS.bayesian_prior_weight)
        )
        self.store.set_recompute_callback(self.recompute_course)

    def _get_active_doctors_normalized(self, course_code: str) -> set[str]:
        if self.repo is None:
            return set()
        active: set[str] = set()
        for pid in self.repo.list_program_ids():
            for doc in self.repo.get_active_doctors(pid, course_code):
                norm = normalize_doctor_name(doc)
                if norm:
                    active.add(norm)
        course = self.repo.get_course(course_code)
        if course:
            for doc in course.doctors_observed_s2_2026:
                norm = normalize_doctor_name(doc)
                if norm:
                    active.add(norm)
        return active

    @staticmethod
    def _posterior(
        prior_mean: float,
        prior_weight: float,
        weighted_sum: float,
        total_weight: float,
    ) -> float:
        denom = prior_weight + total_weight
        if denom <= 0:
            return round(prior_mean, 4)
        return round((prior_weight * prior_mean + weighted_sum) / denom, 4)

    def recompute_course(self, course_code: str) -> CourseIntelligenceStats:
        """Recompute Bayesian posteriors for one course using ONLY approved rows."""
        code = normalize_course_code(course_code)
        approved_rows = self.store.list_approved_feedback(code)
        if not approved_rows:
            empty_stats = CourseIntelligenceStats()
            self.store.save_course_stats(code, empty_stats)
            return empty_stats

        prior_diff, prior_gpa, prior_strict = self.store.get_course_prior(code)
        m = self.prior_weight
        active_doctors = self._get_active_doctors_normalized(code)

        total_weight = 0.0
        diff_weighted_sum = 0.0
        gpa_weighted_sum = 0.0

        active_strict_weight = 0.0
        active_strict_sum = 0.0

        by_doctor: dict[str, list[FeedbackRecord]] = defaultdict(list)

        for row in approved_rows:
            w = float(SETTINGS.phase_weights.get(row.checkpoint_phase, 1.0))
            total_weight += w
            diff_weighted_sum += w * row.course_difficulty
            gpa_weighted_sum += w * row.gpa_friendliness
            by_doctor[row.doctor_name.strip()].append(row)

            # Instructor isolation: if active schedule instructors are known, exclude
            # historical non-active doctors from the active strictness posterior while
            # keeping course syllabus difficulty and gpa_ease intact.
            doc_norm = normalize_doctor_name(row.doctor_name)
            if not active_doctors or doc_norm in active_doctors:
                active_strict_weight += w
                active_strict_sum += w * row.doctor_strictness

        difficulty_posterior = self._posterior(
            prior_diff, m, diff_weighted_sum, total_weight
        )
        gpa_ease_posterior = self._posterior(
            prior_gpa, m, gpa_weighted_sum, total_weight
        )
        doctor_strictness_posterior = self._posterior(
            prior_strict, m, active_strict_sum, active_strict_weight
        )

        instructor_ratings: dict[str, dict[str, Any]] = {}
        for doctor_name, rows in by_doctor.items():
            doc_w = 0.0
            doc_strict_sum = 0.0
            doc_diff_sum = 0.0
            doc_gpa_sum = 0.0
            for r in rows:
                w = float(SETTINGS.phase_weights.get(r.checkpoint_phase, 1.0))
                doc_w += w
                doc_strict_sum += w * r.doctor_strictness
                doc_diff_sum += w * r.course_difficulty
                doc_gpa_sum += w * r.gpa_friendliness
            doc_norm = normalize_doctor_name(doctor_name)
            instructor_ratings[doctor_name] = {
                "reviews_count": len(rows),
                "effective_weight": round(doc_w, 4),
                "strictness_posterior": self._posterior(
                    prior_strict, m, doc_strict_sum, doc_w
                ),
                "difficulty_mean": round(doc_diff_sum / doc_w, 4) if doc_w else None,
                "gpa_ease_mean": round(doc_gpa_sum / doc_w, 4) if doc_w else None,
                "is_active_in_schedule": (
                    doc_norm in active_doctors if active_doctors else True
                ),
            }

        tips: list[str] = []
        seen_tips: set[str] = set()
        for row in reversed(approved_rows):
            tip = (row.moderated_advice or row.one_line_advice or "").strip()
            if tip and tip not in seen_tips:
                seen_tips.add(tip)
                tips.append(tip)
                if len(tips) >= 20:
                    break

        stats = CourseIntelligenceStats(
            approved_reviews_count=len(approved_rows),
            difficulty_posterior=difficulty_posterior,
            doctor_strictness_posterior=doctor_strictness_posterior,
            gpa_ease_posterior=gpa_ease_posterior,
            instructor_ratings=instructor_ratings,
            approved_tips=tips,
        )
        self.store.save_course_stats(code, stats)
        return stats

    def recompute_all(self) -> dict[str, CourseIntelligenceStats]:
        """Recompute Bayesian posteriors across all courses that have approved reviews."""
        approved = self.store.list_approved_feedback()
        codes = sorted({r.course_code for r in approved})
        return {code: self.recompute_course(code) for code in codes}
