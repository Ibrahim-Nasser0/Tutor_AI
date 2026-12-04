"""Dedicated 15-track multi-label classifier for external career opportunities."""

from __future__ import annotations

import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import MultiLabelBinarizer

from config.settings import SETTINGS
from ml.text_utils import normalize_bilingual_text
from ml.track_taxonomy import (
    CANONICAL_TRACKS,
    CANONICAL_TRACK_SET,
    load_track_skill_lexicon,
)

DEFAULT_OPPORTUNITY_CLASSIFIER_PATH = (
    SETTINGS.artifacts_dir / "opportunity_classifier.joblib"
)


def _compile_lexicon_patterns(
    lexicon: dict[str, Any],
) -> dict[str, list[tuple[re.Pattern[str], float]]]:
    compiled: dict[str, list[tuple[re.Pattern[str], float]]] = {}
    tracks_cfg = lexicon.get("tracks", {})
    for slug in CANONICAL_TRACKS:
        cfg = tracks_cfg.get(slug, {})
        pats: list[tuple[re.Pattern[str], float]] = []
        for kw in cfg.get("high_weight", []):
            norm_kw = normalize_bilingual_text(str(kw))
            if norm_kw:
                pats.append(
                    (
                        re.compile(rf"(?<!\w){re.escape(norm_kw)}(?!\w)", re.U),
                        3.0,
                    )
                )
        for kw in cfg.get("medium_weight", []):
            norm_kw = normalize_bilingual_text(str(kw))
            if not norm_kw or (len(norm_kw) <= 2 and norm_kw in {"ai", "r"}):
                continue
            pats.append(
                (
                    re.compile(rf"(?<!\w){re.escape(norm_kw)}(?!\w)", re.U),
                    1.0,
                )
            )
        compiled[slug] = pats
    return compiled


class OpportunityTrackClassifier:
    """Bilingual TF-IDF + lexicon-enriched multi-label classifier (threshold >= 0.60)."""

    def __init__(
        self,
        threshold: float = 0.60,
        max_tracks: int = 3,
        lexicon_path: Path | None = None,
    ) -> None:
        self.threshold = threshold
        self.max_tracks = max_tracks
        self.lexicon = load_track_skill_lexicon(lexicon_path)
        self._compiled_lexicon = _compile_lexicon_patterns(self.lexicon)

        self.vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            sublinear_tf=True,
            max_features=12000,
            token_pattern=r"(?u)\b[\w\+\#\.\-]+\b",
        )
        self.binarizer = MultiLabelBinarizer(classes=list(CANONICAL_TRACKS))
        self.estimators: list[LogisticRegression] = []
        self.is_fitted = False

    def _lexicon_feature_matrix(self, norm_texts: Sequence[str]) -> csr_matrix:
        rows = len(norm_texts)
        cols = len(CANONICAL_TRACKS)
        mat = np.zeros((rows, cols), dtype=float)
        for r_idx, text in enumerate(norm_texts):
            if not text:
                continue
            for c_idx, slug in enumerate(CANONICAL_TRACKS):
                score = 0.0
                for pat, weight in self._compiled_lexicon.get(slug, []):
                    if pat.search(text):
                        score += weight
                # Scale lexicon hits cleanly so bilingual/Arabic cues carry strong weight
                mat[r_idx, c_idx] = min(1.0, score / 4.5) * 2.5
        return csr_matrix(mat)

    def _transform_texts(self, texts: Sequence[str]) -> csr_matrix:
        norm_texts = [normalize_bilingual_text(t) for t in texts]
        tfidf_mat = self.vectorizer.transform(norm_texts)
        lex_mat = self._lexicon_feature_matrix(norm_texts)
        return hstack([tfidf_mat, lex_mat], format="csr")

    def fit(
        self,
        texts: Sequence[str],
        label_lists: Sequence[Sequence[str]],
        sample_weights: Sequence[float] | None = None,
    ) -> OpportunityTrackClassifier:
        if not texts or len(texts) != len(label_lists):
            raise ValueError("texts and label_lists must be non-empty and equal length.")

        norm_texts = [normalize_bilingual_text(t) for t in texts]
        y = self.binarizer.fit_transform(label_lists)
        tfidf_mat = self.vectorizer.fit_transform(norm_texts)
        lex_mat = self._lexicon_feature_matrix(norm_texts)
        x = hstack([tfidf_mat, lex_mat], format="csr")

        weights_arr = (
            np.asarray(sample_weights, dtype=float)
            if sample_weights is not None
            else None
        )

        self.estimators = []
        for col_idx in range(len(self.binarizer.classes_)):
            est = LogisticRegression(
                class_weight="balanced",
                max_iter=1000,
                C=3.0,
                random_state=42,
            )
            est.fit(x, y[:, col_idx], sample_weight=weights_arr)
            self.estimators.append(est)

        self.is_fitted = True
        return self

    def predict_proba_dict(self, text: str) -> dict[str, float]:
        if not self.is_fitted:
            raise RuntimeError(
                "OpportunityTrackClassifier must be fitted before prediction."
            )
        norm = normalize_bilingual_text(text)
        if not norm:
            return {slug: 0.0 for slug in CANONICAL_TRACKS}
        x = self._transform_texts([norm])
        probs: dict[str, float] = {}
        for slug, est in zip(self.binarizer.classes_, self.estimators):
            p = float(est.predict_proba(x)[0, 1])
            probs[str(slug)] = round(p, 4)
        return probs

    def predict(
        self,
        text: str,
        threshold: float | None = None,
        max_tracks: int | None = None,
    ) -> tuple[list[str], float, dict[str, float]]:
        """Return (matched_tracks[1..3], confidence, filtered_track_scores) dropping < 0.60."""
        cutoff = self.threshold if threshold is None else threshold
        limit = self.max_tracks if max_tracks is None else max_tracks
        all_probs = self.predict_proba_dict(text)

        passing = [
            (slug, prob)
            for slug, prob in all_probs.items()
            if slug in CANONICAL_TRACK_SET and prob >= cutoff
        ]
        passing.sort(key=lambda item: item[1], reverse=True)
        top_items = passing[:limit]

        if not top_items:
            return [], 0.0, {}

        matched_tracks = [slug for slug, _ in top_items]
        confidence = round(top_items[0][1], 4)
        return matched_tracks, confidence, dict(top_items)

    def predict_batch(
        self,
        texts: Sequence[str],
        threshold: float | None = None,
    ) -> np.ndarray:
        """Return binary multi-label prediction matrix (N, 15) aligned with CANONICAL_TRACKS."""
        cutoff = self.threshold if threshold is None else threshold
        x = self._transform_texts(texts)
        preds = np.zeros((len(texts), len(self.binarizer.classes_)), dtype=int)
        for col_idx, est in enumerate(self.estimators):
            col_probs = est.predict_proba(x)[:, 1]
            preds[:, col_idx] = (col_probs >= cutoff).astype(int)
        return preds

    def save(self, path: Path | str | None = None) -> Path:
        target = Path(path or DEFAULT_OPPORTUNITY_CLASSIFIER_PATH)
        target.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "threshold": self.threshold,
                "max_tracks": self.max_tracks,
                "lexicon": self.lexicon,
                "vectorizer": self.vectorizer,
                "binarizer": self.binarizer,
                "estimators": self.estimators,
                "is_fitted": self.is_fitted,
            },
            target,
        )
        return target

    @classmethod
    def load(cls, path: Path | str | None = None) -> OpportunityTrackClassifier:
        source = Path(path or DEFAULT_OPPORTUNITY_CLASSIFIER_PATH)
        payload = joblib.load(source)
        instance = cls(
            threshold=float(payload.get("threshold", 0.60)),
            max_tracks=int(payload.get("max_tracks", 3)),
        )
        instance.lexicon = payload["lexicon"]
        instance._compiled_lexicon = _compile_lexicon_patterns(instance.lexicon)
        instance.vectorizer = payload["vectorizer"]
        instance.binarizer = payload["binarizer"]
        instance.estimators = payload["estimators"]
        instance.is_fitted = bool(payload.get("is_fitted", True))
        return instance
