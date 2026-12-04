"""Batch ranker retraining pipeline with GroupKFold NDCG@5 safety gate."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Literal

import joblib
import numpy as np
from pydantic import BaseModel
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import ndcg_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from config.settings import SETTINGS
from engine.dataset_loader import DatasetRepository
from feedback.moderation_store import FeedbackRecord, ModerationStore
from ml.recommender import (
    DEFAULT_RANKER_PATH,
    RANKER_FEATURE_NAMES,
    build_ranker_feature_vector,
    compute_goal_heuristic_score,
    compute_prereq_depth,
    compute_track_cosine,
)


class RankerTrainingReport(BaseModel):
    """Structured outcome of a batch ranker retraining job."""

    status: Literal[
        "promoted",
        "rejected_below_baseline",
        "skipped_insufficient_data",
        "skipped_insufficient_groups",
    ]
    approved_rows_used: int
    unique_courses: int
    ndcg_baseline: float | None = None
    ndcg_trained: float | None = None
    promoted: bool = False
    artifact_path: str | None = None
    message: str


def _row_to_feature_target_baseline(
    row: FeedbackRecord,
    repo: DatasetRepository,
    store: ModerationStore,
) -> tuple[list[float], float, float]:
    course = repo.get_course(row.course_code)
    credits = (
        float(course.credit_hours)
        if course and course.credits_verified and course.credit_hours is not None
        else 3.0
    )
    stats = store.get_course_stats(row.course_code)
    prior_diff, prior_gpa, prior_strict = store.get_course_prior(row.course_code)
    lec = store.get_lecture_profile(row.course_code)
    math_d = float(lec["math_density"]) if lec else 0.0
    code_d = float(lec["code_density"]) if lec else 0.0

    diff_post = (
        float(stats.difficulty_posterior)
        if stats.difficulty_posterior is not None
        else prior_diff
    )
    strict_post = (
        float(stats.doctor_strictness_posterior)
        if stats.doctor_strictness_posterior is not None
        else prior_strict
    )
    gpa_post = (
        float(stats.gpa_ease_posterior)
        if stats.gpa_ease_posterior is not None
        else prior_gpa
    )

    track_weights = dict(course.track_weights) if course else {}
    if lec:
        for slug, w in lec.get("predicted_tracks", {}).items():
            track_weights.setdefault(slug, float(w))

    selected_tracks = (
        [row.recommended_track_slug] if row.recommended_track_slug else []
    )
    track_cos = compute_track_cosine(track_weights, selected_tracks)
    track_fit = (
        float(track_weights.get(row.recommended_track_slug, 0.0))
        if row.recommended_track_slug
        else 0.0
    )
    depth = compute_prereq_depth(repo, row.course_code, program_id=row.program_id)

    features = build_ranker_feature_vector(
        credit_hours=credits,
        math_density=math_d,
        code_density=code_d,
        prereq_depth=depth,
        difficulty_posterior=diff_post,
        doctor_strictness_posterior=strict_post,
        gpa_ease_posterior=gpa_post,
        student_gpa=3.0,
        track_cosine_similarity=track_cos,
    )
    target = round((float(row.gpa_friendliness) - 1.0) / 4.0, 4)
    baseline = compute_goal_heuristic_score(
        goal="balanced",
        track_fit=track_fit,
        difficulty=diff_post,
        doctor_strictness=strict_post,
        gpa_ease=gpa_post,
        has_schedule_clash=False,
    )
    return features, target, baseline


def build_default_estimator(model_type: Literal["ridge", "gbr"] = "ridge") -> Pipeline:
    if model_type == "gbr":
        return Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "regressor",
                    HistGradientBoostingRegressor(
                        max_depth=4, max_iter=100, random_state=42
                    ),
                ),
            ]
        )
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            ("regressor", Ridge(alpha=1.0)),
        ]
    )


def train_ranker(
    store: ModerationStore,
    repo: DatasetRepository,
    output_path: Path | str | None = None,
    min_approved_rows: int | None = None,
    model_type: Literal["ridge", "gbr"] = "ridge",
    estimator: Any | None = None,
) -> RankerTrainingReport:
    """Train ranker on approved feedback only and promote iff GroupKFold NDCG@5 >= baseline."""
    min_rows = (
        min_approved_rows
        if min_approved_rows is not None
        else SETTINGS.batch_ml_min_approved_rows
    )
    approved_rows = store.list_approved_feedback()
    n_rows = len(approved_rows)
    unique_courses = sorted({r.course_code for r in approved_rows})

    if n_rows < min_rows:
        return RankerTrainingReport(
            status="skipped_insufficient_data",
            approved_rows_used=n_rows,
            unique_courses=len(unique_courses),
            promoted=False,
            message=(
                f"Need at least {min_rows} approved feedback rows to train; "
                f"found {n_rows}."
            ),
        )

    if len(unique_courses) < 2:
        return RankerTrainingReport(
            status="skipped_insufficient_groups",
            approved_rows_used=n_rows,
            unique_courses=len(unique_courses),
            promoted=False,
            message="Need at least 2 distinct course_code groups for GroupKFold validation.",
        )

    x_list: list[list[float]] = []
    y_list: list[float] = []
    base_list: list[float] = []
    groups: list[str] = []

    for row in approved_rows:
        feat, target, base = _row_to_feature_target_baseline(row, repo, store)
        x_list.append(feat)
        y_list.append(target)
        base_list.append(base)
        groups.append(row.course_code)

    x = np.asarray(x_list, dtype=float)
    y = np.asarray(y_list, dtype=float)
    baseline_arr = np.asarray(base_list, dtype=float)
    group_arr = np.asarray(groups)

    # Ensure each validation fold contains >= 2 courses so NDCG@5 evaluates actual ranking
    n_splits = min(5, max(2, len(unique_courses) // 2)) if len(unique_courses) >= 4 else 2
    gkf = GroupKFold(n_splits=n_splits)
    base_estimator = estimator or build_default_estimator(model_type=model_type)

    fold_base_ndcgs: list[float] = []
    fold_model_ndcgs: list[float] = []

    for train_idx, val_idx in gkf.split(x, y, groups=group_arr):
        model = clone(base_estimator)
        model.fit(x[train_idx], y[train_idx])
        preds = np.asarray(model.predict(x[val_idx]), dtype=float)

        y_val = y[val_idx]
        if len(val_idx) >= 2 and np.any(y_val > 0) and np.ptp(y_val) > 0:
            k = min(5, len(val_idx))
            fold_base_ndcgs.append(
                float(ndcg_score(y_val.reshape(1, -1), baseline_arr[val_idx].reshape(1, -1), k=k))
            )
            fold_model_ndcgs.append(
                float(ndcg_score(y_val.reshape(1, -1), preds.reshape(1, -1), k=k))
            )

    ndcg_baseline = round(float(np.mean(fold_base_ndcgs)) if fold_base_ndcgs else 0.0, 4)
    ndcg_trained = round(float(np.mean(fold_model_ndcgs)) if fold_model_ndcgs else 0.0, 4)

    if ndcg_trained < ndcg_baseline:
        return RankerTrainingReport(
            status="rejected_below_baseline",
            approved_rows_used=n_rows,
            unique_courses=len(unique_courses),
            ndcg_baseline=ndcg_baseline,
            ndcg_trained=ndcg_trained,
            promoted=False,
            message=(
                f"Trained ranker rejected by NDCG@5 gate "
                f"({ndcg_trained:.4f} < baseline {ndcg_baseline:.4f})."
            ),
        )

    final_model = clone(base_estimator)
    final_model.fit(x, y)
    target_path = Path(output_path or DEFAULT_RANKER_PATH)
    target_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model": final_model,
            "feature_names": list(RANKER_FEATURE_NAMES),
            "ndcg_baseline": ndcg_baseline,
            "ndcg_trained": ndcg_trained,
            "approved_rows_used": n_rows,
        },
        target_path,
    )

    return RankerTrainingReport(
        status="promoted",
        approved_rows_used=n_rows,
        unique_courses=len(unique_courses),
        ndcg_baseline=ndcg_baseline,
        ndcg_trained=ndcg_trained,
        promoted=True,
        artifact_path=str(target_path),
        message=(
            f"Ranker promoted and saved to {target_path} "
            f"(NDCG@5 {ndcg_trained:.4f} >= baseline {ndcg_baseline:.4f})."
        ),
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Retrain StudySync course ranker on Admin-approved feedback."
    )
    parser.add_argument(
        "--min-rows",
        type=int,
        default=SETTINGS.batch_ml_min_approved_rows,
        help="Minimum approved feedback rows required to train.",
    )
    parser.add_argument(
        "--model-type",
        choices=("ridge", "gbr"),
        default="ridge",
        help="Regressor architecture for batch ranker.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_RANKER_PATH,
        help="Output artifact path for ranker.joblib.",
    )
    args = parser.parse_args()

    repo = DatasetRepository()
    store = ModerationStore(repo=repo)
    report = train_ranker(
        store=store,
        repo=repo,
        output_path=args.output,
        min_approved_rows=args.min_rows,
        model_type=args.model_type,
    )
    print(report.model_dump_json(indent=2))


if __name__ == "__main__":
    main()
