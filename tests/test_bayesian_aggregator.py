"""Unit tests for phase-weighted BayesianAggregator and instructor strictness isolation."""

from __future__ import annotations

from pathlib import Path

import pytest

from engine.dataset_loader import DatasetRepository
from feedback.moderation_store import FeedbackSubmission, ModerationStore
from ml.bayesian_aggregator import BayesianAggregator


@pytest.fixture(scope="module")
def repo() -> DatasetRepository:
    return DatasetRepository()


@pytest.fixture
def store_and_agg(
    tmp_path: Path, repo: DatasetRepository
) -> tuple[ModerationStore, BayesianAggregator]:
    store = ModerationStore(db_path=tmp_path / "bayes.db", repo=repo)
    agg = BayesianAggregator(store=store, repo=repo, prior_weight=5.0)
    return store, agg


def _make_fb(
    student_id: str,
    course_code: str = "MT387",
    doctor_name: str = "د. حنين اليماني",
    phase: str = "finalExam",
    difficulty: int = 3,
    strictness: int = 3,
    gpa: int = 3,
) -> FeedbackSubmission:
    return FeedbackSubmission(
        student_id_hash=student_id,
        course_code=course_code,
        doctor_name=doctor_name,
        term_id="2025_2026_s2",
        checkpoint_phase=phase,
        course_difficulty=difficulty,
        doctor_strictness=strictness,
        gpa_friendliness=gpa,
    )


def test_pending_and_rejected_feedback_never_affect_posteriors(
    store_and_agg: tuple[ModerationStore, BayesianAggregator],
) -> None:
    store, agg = store_and_agg
    for idx in range(4):
        store.submit_feedback(
            _make_fb(f"pending_{idx}", difficulty=5, strictness=5, gpa=1)
        )
    rej = store.submit_feedback(
        _make_fb("rejected_1", difficulty=5, strictness=5, gpa=1)
    )
    store.reject(rej.feedback_id, reason="troll")

    stats = agg.recompute_course("MT387")
    assert stats.approved_reviews_count == 0
    assert stats.difficulty_posterior is None
    assert stats.doctor_strictness_posterior is None
    assert stats.gpa_ease_posterior is None


def test_phase_weighted_bayesian_formula_with_lecture_priors(
    store_and_agg: tuple[ModerationStore, BayesianAggregator],
) -> None:
    store, _ = store_and_agg
    # Custom lecture prior: difficulty=3.6, gpa_ease=2.2, strictness=3.0
    store.save_course_prior(
        "MT387", prior_difficulty=3.6, prior_gpa_ease=2.2, prior_doctor_strictness=3.0
    )

    fb_quiz = store.submit_feedback(
        _make_fb("s1", phase="quiz", difficulty=5, strictness=4, gpa=1)
    )  # w=0.25
    fb_final = store.submit_feedback(
        _make_fb("s2", phase="finalExam", difficulty=2, strictness=2, gpa=5)
    )  # w=1.00
    store.approve(fb_quiz.feedback_id)
    store.approve(fb_final.feedback_id)

    stats = store.get_course_stats("MT387")
    assert stats.approved_reviews_count == 2

    # m=5.0, w_total=1.25
    expected_diff = round((5.0 * 3.6 + 0.25 * 5 + 1.0 * 2) / (5.0 + 1.25), 4)
    expected_gpa = round((5.0 * 2.2 + 0.25 * 1 + 1.0 * 5) / (5.0 + 1.25), 4)
    expected_strict = round((5.0 * 3.0 + 0.25 * 4 + 1.0 * 2) / (5.0 + 1.25), 4)

    assert stats.difficulty_posterior == pytest.approx(expected_diff)
    assert stats.gpa_ease_posterior == pytest.approx(expected_gpa)
    assert stats.doctor_strictness_posterior == pytest.approx(expected_strict)


def test_instructor_isolation_keeps_syllabus_difficulty_intact(
    store_and_agg: tuple[ModerationStore, BayesianAggregator],
) -> None:
    store, _ = store_and_agg
    # MT387 active S2 2026 doctor is "د. حنين اليماني"
    old_fb = store.submit_feedback(
        _make_fb(
            "old_doc_student",
            course_code="MT387",
            doctor_name="د. قديم متشدد",
            phase="finalExam",
            difficulty=5,
            strictness=5,
            gpa=2,
        )
    )
    active_fb = store.submit_feedback(
        _make_fb(
            "active_doc_student",
            course_code="MT387",
            doctor_name="د. حنين اليماني",
            phase="finalExam",
            difficulty=4,
            strictness=1,
            gpa=4,
        )
    )
    store.approve(old_fb.feedback_id)
    store.approve(active_fb.feedback_id)

    stats = store.get_course_stats("MT387")
    assert stats.approved_reviews_count == 2

    # Syllabus difficulty includes BOTH historical & active reviews: (5*3 + 1*5 + 1*4)/7
    assert stats.difficulty_posterior == pytest.approx(round((15.0 + 5.0 + 4.0) / 7.0, 4))

    # Active doctor strictness excludes historical doctor: (5*3 + 1*1)/6
    assert stats.doctor_strictness_posterior == pytest.approx(round((15.0 + 1.0) / 6.0, 4))

    # Per-instructor dictionary retains both separately
    assert stats.instructor_ratings["د. قديم متشدد"]["is_active_in_schedule"] is False
    assert stats.instructor_ratings["د. قديم متشدد"]["strictness_posterior"] == pytest.approx(
        round((15.0 + 5.0) / 6.0, 4)
    )
    assert stats.instructor_ratings["د. حنين اليماني"]["is_active_in_schedule"] is True
    assert stats.instructor_ratings["د. حنين اليماني"]["strictness_posterior"] == pytest.approx(
        round((15.0 + 1.0) / 6.0, 4)
    )


def test_unscheduled_course_uses_all_approved_instructors(
    store_and_agg: tuple[ModerationStore, BayesianAggregator],
) -> None:
    store, _ = store_and_agg
    # MT320 has no observed S2 doctors in courses_master/schedule
    fb = store.submit_feedback(
        _make_fb(
            "stu_320",
            course_code="MT320",
            doctor_name="د. غير مدرج بالجدول",
            phase="finalExam",
            difficulty=4,
            strictness=5,
            gpa=2,
        )
    )
    store.approve(fb.feedback_id)
    stats = store.get_course_stats("MT320")
    assert stats.doctor_strictness_posterior == pytest.approx(round((15.0 + 5.0) / 6.0, 4))
