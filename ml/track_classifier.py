"""Multi-label course/lecture text classifier onto StudySync's 15 canonical tracks."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.preprocessing import MultiLabelBinarizer

from config.settings import SETTINGS
from engine.dataset_loader import DatasetRepository
from ml.text_utils import normalize_bilingual_text
from ml.track_taxonomy import (
    CANONICAL_TRACKS,
    TRACK_METADATA,
    load_track_skill_lexicon,
)

DEFAULT_TRACK_CLASSIFIER_PATH = SETTINGS.artifacts_dir / "track_classifier.joblib"


class TrackMultiLabelClassifier:
    """TF-IDF + OneVsRest LogisticRegression classifier over the 15 canonical tracks."""

    def __init__(self, threshold: float = 0.25) -> None:
        self.threshold = threshold
        self.vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            sublinear_tf=True,
            token_pattern=r"(?u)\b[\w\+\#\.\-]+\b",
        )
        self.binarizer = MultiLabelBinarizer(classes=list(CANONICAL_TRACKS))
        self.classifier = OneVsRestClassifier(
            LogisticRegression(
                class_weight="balanced",
                max_iter=1000,
                C=2.0,
                random_state=42,
            )
        )
        self.is_fitted = False

    def fit(self, texts: list[str], label_lists: list[list[str]]) -> TrackMultiLabelClassifier:
        if not texts or len(texts) != len(label_lists):
            raise ValueError("texts and label_lists must be non-empty and equal length.")
        norm_texts = [normalize_bilingual_text(t) for t in texts]
        y = self.binarizer.fit_transform(label_lists)
        x = self.vectorizer.fit_transform(norm_texts)
        self.classifier.fit(x, y)
        self.is_fitted = True
        return self

    def fit_from_repository(
        self,
        repo: DatasetRepository,
        extra_course_texts: dict[str, str] | None = None,
    ) -> TrackMultiLabelClassifier:
        """Train using 15-track taxonomy seeds/lexicon + track-tagged master courses."""
        texts: list[str] = []
        label_lists: list[list[str]] = []

        # 1) Seed keyword anchors from TRACK_METADATA & bilingual lexicon
        lexicon: dict[str, Any] = {}
        try:
            lexicon = load_track_skill_lexicon()
        except FileNotFoundError:
            lexicon = {}

        lex_tracks = lexicon.get("tracks", {})
        for slug in CANONICAL_TRACKS:
            meta = TRACK_METADATA[slug]
            lex_entry = lex_tracks.get(slug, {})
            seed_parts = [
                slug.replace("_", " "),
                meta["domain"],
                meta["title_ar"],
                *meta["seed_keywords"],
                *lex_entry.get("high_weight", []),
            ]
            # Anchor sample 1: high-signal domain + high_weight skills
            texts.append(" ".join(seed_parts))
            label_lists.append([slug])

            # Anchor sample 2: medium-weight + Arabic title enrichment
            med_parts = [
                meta["title_ar"],
                *meta["seed_keywords"],
                *lex_entry.get("medium_weight", []),
            ]
            texts.append(" ".join(med_parts))
            label_lists.append([slug])

        # 2) Ground-truth pre-tagged courses in courses_master.json (54 courses)
        extra = extra_course_texts or {}
        for code, course in repo.courses_by_code.items():
            if not course.track_weights:
                continue
            labels = [
                slug
                for slug, w in course.track_weights.items()
                if slug in CANONICAL_TRACKS and w > 0.0
            ]
            if not labels:
                continue
            parts = [
                course.title_ar,
                course.department,
                course.brief_ar or "",
                " ".join(course.topics),
                extra.get(code, ""),
            ]
            texts.append(" ".join(p for p in parts if p))
            label_lists.append(labels)

        return self.fit(texts, label_lists)

    def predict_tracks(
        self,
        text: str,
        threshold: float | None = None,
    ) -> dict[str, float]:
        """Predict canonical track weights filtered by >= threshold (default 0.25)."""
        if not self.is_fitted:
            raise RuntimeError("TrackMultiLabelClassifier must be fitted before prediction.")
        cutoff = self.threshold if threshold is None else threshold
        norm = normalize_bilingual_text(text)
        if not norm:
            return {}
        x = self.vectorizer.transform([norm])
        probs = np.asarray(self.classifier.predict_proba(x))[0]
        scored: list[tuple[str, float]] = []
        for slug, prob in zip(self.binarizer.classes_, probs):
            p = float(prob)
            if p >= cutoff:
                scored.append((str(slug), round(p, 4)))
        scored.sort(key=lambda item: item[1], reverse=True)
        return dict(scored)

    def save(self, path: Path | str | None = None) -> Path:
        target = Path(path or DEFAULT_TRACK_CLASSIFIER_PATH)
        target.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "threshold": self.threshold,
                "vectorizer": self.vectorizer,
                "binarizer": self.binarizer,
                "classifier": self.classifier,
                "is_fitted": self.is_fitted,
            },
            target,
        )
        return target

    @classmethod
    def load(cls, path: Path | str | None = None) -> TrackMultiLabelClassifier:
        source = Path(path or DEFAULT_TRACK_CLASSIFIER_PATH)
        payload = joblib.load(source)
        instance = cls(threshold=float(payload.get("threshold", 0.25)))
        instance.vectorizer = payload["vectorizer"]
        instance.binarizer = payload["binarizer"]
        instance.classifier = payload["classifier"]
        instance.is_fitted = bool(payload.get("is_fitted", True))
        return instance

    @classmethod
    def load_or_train(
        cls,
        repo: DatasetRepository,
        path: Path | str | None = None,
        save_artifact: bool = True,
    ) -> TrackMultiLabelClassifier:
        target = Path(path or DEFAULT_TRACK_CLASSIFIER_PATH)
        if target.exists():
            return cls.load(target)
        clf = cls()
        clf.fit_from_repository(repo)
        if save_artifact:
            clf.save(target)
        return clf
