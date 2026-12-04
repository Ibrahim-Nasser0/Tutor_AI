"""Unit tests for CourseRecommender goal modes and batch ranker NDCG@5 gate."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from sklearn.base import BaseEstimator, RegressorMixin

from engine.dataset_loader import DatasetRepository
from engine.schemas import EligibilityStatus, StudentContext
from feedback.moderation_store import FeedbackSubmission, ModerationStore
from ml.bayesian_aggregator import BayesianAggregator
from ml.recommender import CourseRecommender
from ml.trainer import train_ranker


class _InvertedDummyRegressor(BaseEstimator, RegressorMixin):
    """Test double that intentionally scores inversely to degrade NDCG@5."""

    def fit(self, X, y):
        return self

    def predict(self, X):
        # Negative correlation with gpa_ease_posterior (column 6)
        return -np.asarray(X)[:, 6]


@pytest.fixture(scope="module")
def repo() -> DatasetRepository:
    return DatasetRepository()


@pytest.fixture
def store_with_agg(
    tmp_path: Path, repo: DatasetRepository
) -> tuple[ModerationStore, BayesianAggregator]:
    store = ModerationStore(db_path=tmp_path / "rec_test.db", repo=repo)
    agg = BayesianAggregator(store=store, repo=repo)
    return store, agg


def _add_approved(
    store: ModerationStore,
    student_id: str,
    course_code: str,
    diff: int,
    strict: int,
    gpa: int,
    track: str | None = None,
) -> None:
    rec = store.submit_feedback(
        FeedbackSubmission(
            student_id_hash=student_id,
            course_code=course_code,
            doctor_name="د. اختبار",
            term_id="2025_2026_s2",
            checkpoint_phase="finalExam",
            course_difficulty=diff,
            doctor_strictness=strict,
            gpa_friendliness=gpa,
            recommended_track_slug=track,
            one_line_advice=f"نصيحة لمادة {course_code}",
        )
    )
    store.approve(rec.feedback_id)


def test_recommender_switches_order_between_track_focus_and_gpa_boost(
    store_with_agg: tuple[ModerationStore, BayesianAggregator],
    repo: DatasetRepository,
) -> None:
    store, _ = store_with_agg
    # MT387: track_weights={"ai_ml": 0.98}, give hard/low-GPA reviews
    # MT388: track_weights={}, give easy/high-GPA reviews
    for i in range(4):
        _add_approved(store, f"u387_{i}", "MT387", diff=5, strict=5, gpa=1, track="ai_ml")
        _add_approved(store, f"u388_{i}", "MT388", diff=1, strict=1, gpa=5, track=None)

    recommender = CourseRecommender(repo=repo, store=store, ranker_path=Path("nonexistent.joblib"))

    # Both MT387 (prereq MT364) and MT388 (no prereq) are eligible
    base_kwargs = dict(
        program_id="cs",
        level=3,
        completed_credits=76,
        passed_courses=["MT364"],
        selected_tracks=["ai_ml"],
    )
    track_bundle = recommender.recommend(StudentContext(goal="track_focus", **base_kwargs))
    gpa_bundle = recommender.recommend(StudentContext(goal="gpa_boost", **base_kwargs))

    track_codes = [ev.course_code for ev in track_bundle.recommended_electives]
    gpa_codes = [ev.course_code for ev in gpa_bundle.recommended_electives]

    assert track_codes.index("MT387") < track_codes.index("MT388")
    assert gpa_codes.index("MT388") < gpa_codes.index("MT387")

    mt387_eval = next(ev for ev in track_bundle.recommended_electives if ev.course_code == "MT387")
    assert mt387_eval.scores.difficulty is not None
    assert "تقييم معتمد" in mt387_eval.reason_ar


def test_recommender_preserves_hard_bylaw_and_clash_constraints(
    store_with_agg: tuple[ModerationStore, BayesianAggregator],
    repo: DatasetRepository,
) -> None:
    store, _ = store_with_agg
    _add_approved(store, "u_easy", "MT387", diff=1, strict=1, gpa=5, track="ai_ml")
    recommender = CourseRecommender(repo=repo, store=store, ranker_path=Path("nonexistent.joblib"))

    # MT364 missing -> MT387 must remain blocked; MT367 clashes with MT471
    bundle = recommender.recommend(
        StudentContext(
            program_id="cs",
            level=3,
            completed_credits=76,
            passed_courses=[],
            chosen_courses=["MT365", "MT367", "MT380"],
            goal="track_focus",
            selected_tracks=["ai_ml"],
        )
    )
    ev_map = {ev.course_code: ev for ev in bundle.recommended_electives}
    assert ev_map["MT387"].eligibility_status == EligibilityStatus.BLOCKED_MISSING_PREREQ
    assert ev_map["MT471"].has_schedule_clash is True
    assert all("MT471" not in combo for combo in bundle.clash_free_suggestions)


def test_trainer_skips_below_min_rows_and_enforces_ndcg_gate(
    tmp_path: Path,
    store_with_agg: tuple[ModerationStore, BayesianAggregator],
    repo: DatasetRepository,
) -> None:
    store, _ = store_with_agg
    out_path = tmp_path / "ranker.joblib"

    # Seed 24 approved rows across 6 distinct courses with consistent feature/target signal
    course_profiles = [
        ("MT387", 2, 2, 5, "ai_ml"),
        ("MT388", 4, 4, 2, "backend"),
        ("MT379", 2, 3, 4, "data_science"),
        ("MT463", 5, 5, 1, "cybersecurity"),
        ("MT471", 1, 2, 5, "ai_ml"),
        ("MT472", 3, 3, 3, "networking"),
    ]
    for code, diff, strict, gpa, trk in course_profiles:
        for idx in range(4):
            _add_approved(
                store,
                f"s_{code}_{idx}",
                code,
                diff=diff,
                strict=strict,
                gpa=gpa,
                track=trk,
            )

    # 1) Default min_approved_rows=500 skips cleanly without creating artifact
    skip_report = train_ranker(store=store, repo=repo, output_path=out_path)
    assert skip_report.status == "skipped_insufficient_data"
    assert skip_report.promoted is False
    assert not out_path.exists()

    # 2) Inverted estimator fails NDCG@5 gate and does NOT save ranker.joblib
    bad_report = train_ranker(
        store=store,
        repo=repo,
        output_path=out_path,
        min_approved_rows=10,
        estimator=_InvertedDummyRegressor(),
    )
    assert bad_report.status == "rejected_below_baseline"
    assert bad_report.promoted is False
    assert bad_report.ndcg_trained < bad_report.ndcg_baseline
    assert not out_path.exists()

    # 3) Valid Ridge ranker meets/beats baseline and promotes ranker.joblib
    good_report = train_ranker(
        store=store,
        repo=repo,
        output_path=out_path,
        min_approved_rows=10,
        model_type="ridge",
    )
    assert good_report.status == "promoted"
    assert good_report.promoted is True
    assert good_report.ndcg_trained >= good_report.ndcg_baseline
    assert out_path.exists()

    # Recommender loads promoted ranker and scores cleanly
    rec = CourseRecommender(
        repo=repo, store=store, ranker_path=out_path, min_approved_rows=10
    )
    assert rec.has_learned_ranker is True
    bundle = rec.recommend(
        StudentContext(
            program_id="cs",
            level=4,
            completed_credits=100,
            passed_courses=["MT364", "MT231", "MT365", "MT464"],
            selected_tracks=["ai_ml"],
            student_gpa=3.4,
        )
    )
    assert len(bundle.recommended_electives) > 0
    assert all(0.0 <= ev.scores.final_rank_score <= 1.0 for ev in bundle.recommended_electives)
