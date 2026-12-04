"""Training & holdout evaluation CLI for artifacts/opportunity_classifier.joblib."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from pydantic import BaseModel
from sklearn.metrics import f1_score

from config.settings import SETTINGS
from ml.track_taxonomy import CANONICAL_TRACKS, TRACK_METADATA, load_track_skill_lexicon
from opportunities.classifier import (
    DEFAULT_OPPORTUNITY_CLASSIFIER_PATH,
    OpportunityTrackClassifier,
)


class OpportunityTrainingReport(BaseModel):
    """Evaluation and artifact summary for OpportunityTrackClassifier training."""

    silver_rows: int
    gold_rows: int
    gold_holdout_rows: int
    micro_f1_holdout: float
    macro_f1_holdout: float
    threshold: float
    artifact_path: str


def _row_to_text(row: dict[str, Any]) -> str:
    skills = row.get("skills") or []
    skills_str = " ".join(str(s) for s in skills) if isinstance(skills, list) else str(skills)
    return " ".join(
        str(part)
        for part in (
            row.get("title", ""),
            row.get("provider", ""),
            row.get("description", ""),
            skills_str,
            row.get("kind", ""),
            row.get("level", ""),
        )
        if part
    )


def load_opportunities_datasets(
    opp_dir: Path | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    base = Path(opp_dir or SETTINGS.opportunities_dataset_dir)
    gold = json.loads((base / "opportunities_gold_seed.json").read_text(encoding="utf-8"))
    silver: list[dict[str, Any]] = []
    with (base / "opportunities_silver_train.jsonl").open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                silver.append(json.loads(line))
    return gold, silver


def _build_lexicon_anchor_samples(
    lexicon: dict[str, Any],
) -> tuple[list[str], list[list[str]], list[float]]:
    texts: list[str] = []
    labels: list[list[str]] = []
    weights: list[float] = []
    tracks_cfg = lexicon.get("tracks", {})
    for slug in CANONICAL_TRACKS:
        meta = TRACK_METADATA[slug]
        cfg = tracks_cfg.get(slug, {})
        parts = [
            meta["domain"],
            meta["title_ar"],
            *meta["seed_keywords"],
            *cfg.get("high_weight", []),
            *cfg.get("medium_weight", []),
        ]
        texts.append(" ".join(parts))
        labels.append([slug])
        weights.append(1.5)
    return texts, labels, weights


def train_opportunity_classifier(
    opp_dir: Path | None = None,
    output_path: Path | str | None = None,
    threshold: float = 0.60,
    silver_weight: float = 0.7,
    gold_weight: float = 2.0,
) -> OpportunityTrainingReport:
    """Train on Silver (0.7) + Gold (2.0), evaluate Gold bilingual holdout, and save."""
    base_dir = Path(opp_dir or SETTINGS.opportunities_dataset_dir)
    gold_rows, silver_rows = load_opportunities_datasets(base_dir)
    lexicon = load_track_skill_lexicon(base_dir / "track_skill_lexicon.json")

    # Hold out bilingual Egyptian Gold items (ar/mixed) plus one extra English item if needed
    holdout_gold = [r for r in gold_rows if r.get("language") in {"ar", "mixed"}]
    train_gold = [r for r in gold_rows if r.get("language") not in {"ar", "mixed"}]
    if not holdout_gold:
        split_idx = max(1, int(len(gold_rows) * 0.25))
        holdout_gold = gold_rows[:split_idx]
        train_gold = gold_rows[split_idx:]

    anc_texts, anc_labels, anc_weights = _build_lexicon_anchor_samples(lexicon)

    eval_texts = (
        [_row_to_text(r) for r in silver_rows]
        + [_row_to_text(r) for r in train_gold]
        + anc_texts
    )
    eval_labels = (
        [list(r["matched_tracks"]) for r in silver_rows]
        + [list(r["matched_tracks"]) for r in train_gold]
        + anc_labels
    )
    eval_weights = (
        [silver_weight * float(r.get("confidence_prior", 1.0)) for r in silver_rows]
        + [gold_weight for _ in train_gold]
        + anc_weights
    )

    eval_clf = OpportunityTrackClassifier(
        threshold=threshold,
        lexicon_path=base_dir / "track_skill_lexicon.json",
    )
    eval_clf.fit(eval_texts, eval_labels, sample_weights=eval_weights)

    y_true = eval_clf.binarizer.transform([list(r["matched_tracks"]) for r in holdout_gold])
    y_pred = eval_clf.predict_batch([_row_to_text(r) for r in holdout_gold], threshold=threshold)
    micro_f1 = round(float(f1_score(y_true, y_pred, average="micro", zero_division=0)), 4)
    macro_f1 = round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4)

    # Final production artifact trained on full Silver (0.7) + full Gold (2.0) + lexicon anchors
    full_texts = (
        [_row_to_text(r) for r in silver_rows]
        + [_row_to_text(r) for r in gold_rows]
        + anc_texts
    )
    full_labels = (
        [list(r["matched_tracks"]) for r in silver_rows]
        + [list(r["matched_tracks"]) for r in gold_rows]
        + anc_labels
    )
    full_weights = (
        [silver_weight * float(r.get("confidence_prior", 1.0)) for r in silver_rows]
        + [gold_weight for _ in gold_rows]
        + anc_weights
    )

    final_clf = OpportunityTrackClassifier(
        threshold=threshold,
        lexicon_path=base_dir / "track_skill_lexicon.json",
    )
    final_clf.fit(full_texts, full_labels, sample_weights=full_weights)
    saved_path = final_clf.save(output_path or DEFAULT_OPPORTUNITY_CLASSIFIER_PATH)

    return OpportunityTrainingReport(
        silver_rows=len(silver_rows),
        gold_rows=len(gold_rows),
        gold_holdout_rows=len(holdout_gold),
        micro_f1_holdout=micro_f1,
        macro_f1_holdout=macro_f1,
        threshold=threshold,
        artifact_path=str(saved_path),
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train StudySync external opportunities 15-track classifier."
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.60,
        help="Confidence cutoff for track assignment.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OPPORTUNITY_CLASSIFIER_PATH,
        help="Output joblib artifact path.",
    )
    args = parser.parse_args()
    report = train_opportunity_classifier(
        output_path=args.output,
        threshold=args.threshold,
    )
    print(report.model_dump_json(indent=2))


if __name__ == "__main__":
    main()
