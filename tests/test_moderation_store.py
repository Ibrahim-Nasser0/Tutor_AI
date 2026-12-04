"""Unit tests for feedback ModerationStore, duplicate gate, and CSV importer."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from config.settings import SETTINGS
from engine.dataset_loader import DatasetRepository
from feedback.csv_importer import CsvFeedbackImporter
from feedback.moderation_store import (
    DuplicateFeedbackError,
    FeedbackSubmission,
    FeedbackValidationError,
    ModerationStore,
)


@pytest.fixture(scope="module")
def repo() -> DatasetRepository:
    return DatasetRepository()


@pytest.fixture
def store(tmp_path: Path, repo: DatasetRepository) -> ModerationStore:
    return ModerationStore(db_path=tmp_path / "test_feedback.db", repo=repo)


def _sample_submission(**overrides) -> FeedbackSubmission:
    base = {
        "student_id_hash": "stu_hash_001",
        "course_code": "MT387",
        "doctor_name": "د. حنين اليماني",
        "term_id": "2025_2026_s2",
        "checkpoint_phase": "midterm",
        "course_difficulty": 3,
        "doctor_strictness": 2,
        "gpa_friendliness": 4,
        "workload_type": "coding_projects",
        "exam_style": "mcq_and_problems",
        "recommended_track_slug": "ai_ml",
        "one_line_advice": "حل أمثلة المعمل بإيدك قبل الميد.",
    }
    base.update(overrides)
    return FeedbackSubmission(**base)


def test_submit_feedback_always_starts_pending_and_leaves_stats_untouched(
    store: ModerationStore,
) -> None:
    record = store.submit_feedback(_sample_submission())
    assert record.feedback_id.startswith("fb-")
    assert record.moderation_status == "pending_review"

    stats = store.get_course_stats("MT387")
    assert stats.approved_reviews_count == 0
    assert stats.difficulty_posterior is None
    assert stats.doctor_strictness_posterior is None
    assert stats.gpa_ease_posterior is None


def test_duplicate_composite_key_raises_error_but_different_phase_allowed(
    store: ModerationStore,
) -> None:
    store.submit_feedback(_sample_submission(checkpoint_phase="midterm"))
    with pytest.raises(DuplicateFeedbackError):
        store.submit_feedback(_sample_submission(checkpoint_phase="midterm"))

    # Same student + course + term at a different exam checkpoint is allowed
    second = store.submit_feedback(_sample_submission(checkpoint_phase="finalExam"))
    assert second.checkpoint_phase == "finalExam"


def test_validation_rejects_bad_course_phase_rating_and_track(
    store: ModerationStore,
) -> None:
    with pytest.raises(FeedbackValidationError):
        store.submit_feedback(_sample_submission(course_code="FAKE999"))

    with pytest.raises(FeedbackValidationError):
        store.submit_feedback(_sample_submission(checkpoint_phase="surpriseExam"))

    with pytest.raises(FeedbackValidationError):
        store.submit_feedback(_sample_submission(recommended_track_slug="blockchain"))

    with pytest.raises(ValidationError):
        _sample_submission(course_difficulty=6)


def test_approve_with_edited_advice_updates_stats_immediately(
    store: ModerationStore,
) -> None:
    rec = store.submit_feedback(
        _sample_submission(one_line_advice="كلام غير مناسب محتاج تعديل")
    )
    approved = store.approve(
        rec.feedback_id,
        moderated_advice="مادة عملية ممتازة، ركز على مشاريع البايثون.",
    )
    assert approved.moderation_status == "approved"
    assert approved.moderated_advice == "مادة عملية ممتازة، ركز على مشاريع البايثون."

    stats = store.get_course_stats("MT387")
    assert stats.approved_reviews_count == 1
    assert stats.difficulty_posterior is not None
    assert stats.approved_tips == ["مادة عملية ممتازة، ركز على مشاريع البايثون."]


def test_reject_pending_and_revoke_approved(store: ModerationStore) -> None:
    rec1 = store.submit_feedback(_sample_submission(student_id_hash="stu_a"))
    rejected = store.reject(rec1.feedback_id, reason="spam")
    assert rejected.moderation_status == "rejected"
    assert store.get_course_stats("MT387").approved_reviews_count == 0

    rec2 = store.submit_feedback(_sample_submission(student_id_hash="stu_b"))
    store.approve(rec2.feedback_id)
    assert store.get_course_stats("MT387").approved_reviews_count == 1

    store.reject(rec2.feedback_id, reason="revoked")
    revoked_stats = store.get_course_stats("MT387")
    assert revoked_stats.approved_reviews_count == 0
    assert revoked_stats.difficulty_posterior is None


def test_csv_importer_skips_sample_ignore_template(
    store: ModerationStore, repo: DatasetRepository
) -> None:
    importer = CsvFeedbackImporter(store=store, repo=repo)
    report = importer.import_file(
        SETTINGS.surveys_dir / "student_rating_survey_template.csv"
    )
    assert report.total_rows == 1
    assert report.skipped_sample_ignore == 1
    assert report.inserted_pending == 0


def test_csv_importer_blocks_status_poisoning_and_deduplicates(
    store: ModerationStore, repo: DatasetRepository
) -> None:
    csv_payload = "\n".join(
        [
            "timestamp,student_id_hash,student_level,program_id,course_code,course_title_ar,doctor_name,course_difficulty_1_to_5,doctor_strictness_1_to_5,gpa_friendliness_1_to_5,exam_style,workload_type,recommended_track_slug,notes,moderation_status",
            "2026-12-04T12:00:00Z,SAMPLE_IGNORE,3,cs,MT387,الشبكات العصبية,د. حنين اليماني,3,3,4,mcq_and_problems,coding_projects,ai_ml,sample,sample_ignore",
            "2026-12-04T12:05:00Z,hash_u1,3,cs,MT-387,الشبكات العصبية,د. حنين اليماني,3,2,5,mcq_and_problems,coding_projects,ai_ml,مادة ممتازة,approved",
            "2026-12-04T12:06:00Z,hash_u2,4,cs,BAD999,مادة وهمية,د. فلان,3,3,3,mcq,balanced,ai_ml,bad course,pending_review",
            "2026-12-04T12:07:00Z,hash_u3,4,cs,MT388,موضوعات مختارة,د. أحمد,9,2,4,mcq,balanced,ai_ml,bad rating,pending_review",
        ]
    )
    importer = CsvFeedbackImporter(store=store, repo=repo)
    report1 = importer.import_csv_text(csv_payload)
    assert report1.total_rows == 4
    assert report1.skipped_sample_ignore == 1
    assert report1.inserted_pending == 1
    assert report1.rejected_invalid == 2

    # Even though CSV row claimed moderation_status="approved", store MUST hold it in pending_review
    pending = store.list_feedback(status="pending_review")
    assert len(pending) == 1
    assert pending[0].course_code == "MT387"
    assert pending[0].moderation_status == "pending_review"
    assert store.get_course_stats("MT387").approved_reviews_count == 0

    # Re-importing the same CSV must deduplicate the valid row
    report2 = importer.import_csv_text(csv_payload)
    assert report2.inserted_pending == 0
    assert report2.skipped_duplicates == 1
