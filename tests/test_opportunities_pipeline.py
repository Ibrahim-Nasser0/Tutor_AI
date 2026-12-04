"""Unit tests for the separate Career Opportunities pipeline (Milestone 4)."""

from __future__ import annotations

from pathlib import Path

import pytest

from ml.track_taxonomy import CANONICAL_TRACK_SET
from opportunities.classifier import OpportunityTrackClassifier
from opportunities.deduplicator import OpportunityDeduplicator, canonicalize_url
from opportunities.extractor import ExtractedOpportunity, OpportunityExtractor
from opportunities.matcher import (
    ClassifiedOpportunity,
    OpportunityMatcher,
    StudentTrackPreferences,
)
from opportunities.trainer import train_opportunity_classifier


def test_extractor_parses_html_and_strips_nav_footer_noise() -> None:
    html = """
    <html>
      <head>
        <title>Ignored Site Title</title>
        <meta property="og:site_name" content="ITI Tech Hub" />
      </head>
      <body>
        <nav>Home Courses About Navigation Noise</nav>
        <main>
          <h1>Applied GenAI &amp; LLM Engineering Cohort</h1>
          <p>Free 6 weeks practical training bootcamp covering PyTorch and NLP.</p>
          <p>Deadline: 2026-12-20</p>
        </main>
        <footer>Copyright 2026 Footer Noise</footer>
      </body>
    </html>
    """
    extractor = OpportunityExtractor()
    opp = extractor.extract_from_html(
        html, source_url="https://iti.gov.eg/opportunities/9421"
    )
    assert opp.title == "Applied GenAI & LLM Engineering Cohort"
    assert opp.provider == "ITI Tech Hub"
    assert opp.duration == "6w"
    assert opp.kind == "training"
    assert opp.deadline == "2026-12-20"
    assert opp.is_free is True
    assert "Navigation Noise" not in opp.raw_text
    assert "Footer Noise" not in opp.raw_text


def test_deduplicator_catches_utm_urls_and_cosine_near_duplicates() -> None:
    dedup = OpportunityDeduplicator(similarity_threshold=0.88)

    u1 = canonicalize_url("https://www.iti.gov.eg/tracks/ai/?utm_source=fb&fbclid=123/")
    u2 = canonicalize_url("https://iti.gov.eg/tracks/ai")
    assert u1 == u2

    existing = [
        ExtractedOpportunity(
            id="opp-1",
            title="Applied GenAI & LLM Engineering Cohort",
            provider="ITI",
            source_url="https://iti.gov.eg/cohort?utm_medium=social",
            raw_text="Free 6 weeks practical training in GenAI, PyTorch, Transformers and NLP.",
        )
    ]

    same_url = ExtractedOpportunity(
        title="Completely Rephrased Title",
        provider="ITI",
        source_url="https://www.iti.gov.eg/cohort/",
        raw_text="Different blurb",
    )
    url_match = dedup.find_duplicate(same_url, existing)
    assert url_match is not None
    assert url_match.reason == "canonical_url_match"

    near_dup = ExtractedOpportunity(
        title="Applied GenAI & LLM Engineering Cohort",
        provider="ITI",
        source_url="https://linkedin.com/posts/iti-genai",
        raw_text="Free 6 weeks practical training in GenAI, PyTorch, Transformers and NLP!",
    )
    cos_match = dedup.find_duplicate(near_dup, existing)
    assert cos_match is not None
    assert cos_match.reason == "cosine_near_duplicate"
    assert cos_match.similarity >= 0.88

    distinct = ExtractedOpportunity(
        title="Flutter & Dart Mobile Development",
        provider="Google",
        source_url="https://flutter.dev/learn",
        raw_text="Build cross-platform Android and iOS apps using Flutter BLoC.",
    )
    assert dedup.find_duplicate(distinct, existing) is None


def test_trainer_and_classifier_predict_15_tracks_and_drop_below_060(
    tmp_path: Path,
) -> None:
    artifact_path = tmp_path / "opportunity_classifier.joblib"
    report = train_opportunity_classifier(output_path=artifact_path, threshold=0.60)
    assert artifact_path.exists()
    assert report.silver_rows == 1364
    assert report.gold_rows == 44
    assert report.micro_f1_holdout >= 0.65

    clf = OpportunityTrackClassifier.load(artifact_path)

    # English AI/ML cohort
    tracks_ai, conf_ai, scores_ai = clf.predict(
        "Applied GenAI & LLM Engineering Cohort using PyTorch, Deep Learning, and NLP"
    )
    assert "ai_ml" in tracks_ai
    assert 1 <= len(tracks_ai) <= 3
    assert conf_ai >= 0.60
    assert set(tracks_ai).issubset(CANONICAL_TRACK_SET)
    assert all(v >= 0.60 for v in scores_ai.values())

    # Bilingual Egyptian Cybersecurity training
    tracks_sec, conf_sec, _ = clf.predict(
        "تدريب عملي مجاني في الأمن السيبراني وتحليل الثغرات Penetration Testing & SOC من NTI"
    )
    assert "cybersecurity" in tracks_sec
    assert conf_sec >= 0.60

    # Bilingual Mobile Flutter training
    tracks_mob, conf_mob, _ = clf.predict(
        "تطوير تطبيقات الموبايل باستخدام Flutter و Dart من معهد ITI"
    )
    assert "mobile" in tracks_mob
    assert conf_mob >= 0.60

    # Non-tech cooking text must be dropped (< 0.60)
    tracks_non_tech, conf_non_tech, scores_non_tech = clf.predict(
        "دورة فنون الطهي والمخبوزات المنزلية وتزيين الحلويات للمبتدئين"
    )
    assert tracks_non_tech == []
    assert conf_non_tech == 0.0
    assert scores_non_tech == {}


def test_matcher_respects_alerts_enabled_tracks_and_scope() -> None:
    matcher = OpportunityMatcher()
    opps = [
        ClassifiedOpportunity(
            id="opp-course",
            title="Flutter State Management",
            provider="StudySync",
            kind="course",
            level="intermediate",
            matched_tracks=["mobile"],
            confidence=0.91,
        ),
        ClassifiedOpportunity(
            id="opp-training",
            title="AI Summer Bootcamp",
            provider="ITI",
            kind="training",
            level="intermediate",
            matched_tracks=["ai_ml"],
            confidence=0.88,
        ),
        ClassifiedOpportunity(
            id="opp-intern",
            title="ML Engineering Internship",
            provider="Tech Hub",
            kind="internship",
            level="beginner",
            matched_tracks=["ai_ml"],
            confidence=0.85,
        ),
        ClassifiedOpportunity(
            id="opp-low-conf",
            title="Uncertain Tech Event",
            provider="Unknown",
            kind="course",
            level="beginner",
            matched_tracks=["ai_ml"],
            confidence=0.55,
        ),
    ]

    prefs_disabled = StudentTrackPreferences(
        selected_tracks=["mobile", "ai_ml"],
        alerts_enabled=False,
        alert_scope="all",
    )
    assert matcher.filter_for_student(opps, prefs_disabled) == []

    prefs_trainings = StudentTrackPreferences(
        selected_tracks=["mobile", "ai_ml"],
        primary_track="ai_ml",
        alerts_enabled=True,
        alert_scope="trainings",
    )
    res_trainings = matcher.filter_for_student(opps, prefs_trainings)
    assert [o.id for o in res_trainings] == ["opp-training", "opp-intern"]

    prefs_courses = StudentTrackPreferences(
        selected_tracks=["mobile", "ai_ml"],
        alerts_enabled=True,
        alert_scope="courses",
    )
    res_courses = matcher.filter_for_student(opps, prefs_courses)
    assert [o.id for o in res_courses] == ["opp-course"]

    prefs_all = StudentTrackPreferences(
        selected_tracks=["mobile", "ai_ml"],
        primary_track="mobile",
        alerts_enabled=True,
        alert_scope="all",
    )
    res_all = matcher.filter_for_student(opps, prefs_all)
    assert [o.id for o in res_all] == ["opp-course", "opp-training", "opp-intern"]
