"""Unit tests for LectureExtractor (PDF/PPTX) and TrackMultiLabelClassifier."""

from __future__ import annotations

from pathlib import Path

import pymupdf
import pytest
from pptx import Presentation

from engine.dataset_loader import DatasetRepository
from ml.lecture_extractor import extract_course_lecture_profile
from ml.track_classifier import TrackMultiLabelClassifier
from ml.track_taxonomy import CANONICAL_TRACK_SET


@pytest.fixture(scope="module")
def repo() -> DatasetRepository:
    return DatasetRepository()


def test_lecture_extractor_parses_pdf_and_pptx_and_computes_priors(
    tmp_path: Path,
) -> None:
    pdf_path = tmp_path / "lec1.pdf"
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text(
        (72, 72),
        "\n".join(
            [
                "Neural Networks and Backpropagation",
                "Theorem: Gradient descent minimizes loss",
                "L = sum((y - y_hat)^2)",
                "def forward(x):",
                "    return relu(w @ x + b)",
            ]
        ),
    )
    doc.save(pdf_path)
    doc.close()

    pptx_path = tmp_path / "lec2.pptx"
    prs = Presentation()
    slide = prs.slides.add_slide(prs.slide_layouts[1])
    slide.shapes.title.text = "Convolutional Neural Networks"
    slide.placeholders[1].text = "\n".join(
        [
            "Convolution kernel matrix and gradient update",
            "import torch",
            "class Net(nn.Module):",
            "    def __init__(self): pass",
        ]
    )
    prs.save(pptx_path)

    profile = extract_course_lecture_profile([pdf_path, pptx_path])
    assert profile.files_processed == 2
    assert profile.total_pages_or_slides == 2
    assert profile.avg_slides_per_lecture == 1.0
    assert profile.code_density > 0.0
    assert profile.math_density > 0.0
    assert (
        profile.code_density + profile.math_density + profile.memorization_density
        == pytest.approx(1.0, abs=1e-3)
    )
    assert 1.0 <= profile.prior_difficulty <= 5.0
    assert 1.0 <= profile.prior_gpa_ease <= 5.0
    assert len(profile.topics) > 0
    assert profile.brief_ar.endswith(".")


def test_track_classifier_trains_persists_and_predicts_canonical_slugs(
    tmp_path: Path, repo: DatasetRepository
) -> None:
    artifact_path = tmp_path / "track_classifier.joblib"
    clf = TrackMultiLabelClassifier(threshold=0.25)
    clf.fit_from_repository(repo)
    saved = clf.save(artifact_path)
    assert saved.exists()

    reloaded = TrackMultiLabelClassifier.load(artifact_path)

    ai_preds = reloaded.predict_tracks(
        "Deep learning neural networks backpropagation PyTorch NLP computer vision"
    )
    assert "ai_ml" in ai_preds
    assert set(ai_preds.keys()).issubset(CANONICAL_TRACK_SET)
    assert all(w >= 0.25 for w in ai_preds.values())

    backend_preds = reloaded.predict_tracks(
        "FastAPI REST APIs PostgreSQL SQL database design server-side backend"
    )
    assert "backend" in backend_preds

    sec_preds = reloaded.predict_tracks(
        "Cryptography network security penetration testing OWASP access control"
    )
    assert "cybersecurity" in sec_preds

    arabic_ai = reloaded.predict_tracks("الشبكات العصبيه وتعلم الاله والذكاء الاصطناعي")
    assert "ai_ml" in arabic_ai
