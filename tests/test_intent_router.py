"""Unit tests for ArabicNormalizer and 8-intent GuidedIntentRouter."""

from __future__ import annotations

from pathlib import Path

import pytest

from chat.arabic_normalizer import (
    extract_course_codes,
    fuzzy_match_course_title,
    normalize_chat_text,
)
from chat.intent_router import GuidedIntentRouter
from engine.dataset_loader import DatasetRepository
from engine.schemas import StudentContext
from feedback.moderation_store import FeedbackSubmission, ModerationStore
from ml.bayesian_aggregator import BayesianAggregator


@pytest.fixture(scope="module")
def repo() -> DatasetRepository:
    return DatasetRepository()


@pytest.fixture
def router(tmp_path: Path, repo: DatasetRepository) -> GuidedIntentRouter:
    store = ModerationStore(db_path=tmp_path / "chat_test.db", repo=repo)
    BayesianAggregator(store=store, repo=repo)
    fb = store.submit_feedback(
        FeedbackSubmission(
            student_id_hash="chat_u1",
            course_code="MT387",
            doctor_name="د. حنين اليماني",
            term_id="2025_2026_s2",
            checkpoint_phase="finalExam",
            course_difficulty=3,
            doctor_strictness=2,
            gpa_friendliness=5,
            recommended_track_slug="ai_ml",
            one_line_advice="ركز على مشاريع المعمل قبل الامتحان.",
        )
    )
    store.approve(fb.feedback_id)
    return GuidedIntentRouter(repo=repo, store=store)


def test_arabic_normalizer_and_course_code_extractor(repo: DatasetRepository) -> None:
    assert normalize_chat_text("إلى أين تأخذنا المادة الأولى؟ MT٣٨٧") == "الي اين تاخذنا الماده الاولي؟ MT387"

    valid = set(repo.courses_by_code.keys())
    assert extract_course_codes("عايز أسجل mt 387 مع MT-380 و CH١٠١", valid) == [
        "MT387",
        "MT380",
        "CH101",
    ]
    assert fuzzy_match_course_title("كلمني عن مادة الشبكات العصبيه", repo) == "MT387"
    assert fuzzy_match_course_title("ايه شروط الفصل الصيفي؟", repo) is None


def test_all_8_intents_and_dataset_backed_responses(router: GuidedIntentRouter) -> None:
    # 1. course_brief (including approved Bayesian stats & fuzzy title)
    r_brief = router.route("كلمني عن مادة الشبكات العصبية")
    assert r_brief.intent == "course_brief"
    assert r_brief.detected_course_code == "MT387"
    assert "الشبكات العصبية" in r_brief.answer_ar
    assert "تقييم الطلاب المعتمد" in r_brief.answer_ar
    assert len(r_brief.quick_actions) >= 1

    # 2. easiest_electives
    r_easy = router.route(
        "ايه أسهل مواد اختيارية ترفع الـ GPA؟",
        student=StudentContext(
            program_id="cs", level=3, completed_credits=76, passed_courses=["MT364"]
        ),
    )
    assert r_easy.intent == "easiest_electives"
    assert "MT387" in r_easy.answer_ar or len(r_easy.data["recommended_codes"]) > 0

    # 3. track_course_fit
    r_fit = router.route("مادة mt-387 تنفع لتراك ai_ml؟")
    assert r_fit.intent == "track_course_fit"
    assert r_fit.detected_course_code == "MT387"
    assert r_fit.detected_track_slug == "ai_ml"
    assert "98%" in r_fit.answer_ar

    # 4. prereq_eligibility (with student context showing multi-prereq conditional)
    r_prereq = router.route(
        "ينفع أسجل MT476 وأنا راسب في المتطلب السابق؟",
        student=StudentContext(
            program_id="cs",
            level=4,
            completed_credits=110,
            passed_courses=["MT231"],
            failed_courses=["MT364"],
        ),
    )
    assert r_prereq.intent == "prereq_eligibility"
    assert r_prereq.detected_course_code == "MT476"
    assert "conditional_multi_prereq" in r_prereq.answer_ar

    # 5. schedule_timing
    r_sched = router.route("ميعاد محاضرة MT387 إمتى؟")
    assert r_sched.intent == "schedule_timing"
    assert r_sched.detected_course_code == "MT387"
    assert "09:00–11:00" in r_sched.answer_ar
    assert "حنين اليماني" in r_sched.answer_ar

    # 6. bylaw_faq
    r_bylaw = router.route("إمتى الحذف والإضافة وإيقاف القيد على برنامج ابن الهيثم؟")
    assert r_bylaw.intent == "bylaw_faq"
    assert "الأسبوع الثالث" in r_bylaw.answer_ar

    # 7. exam_conduct
    r_exam = router.route("إيه تعليمات دخول لجنة امتحان الميدتيرم والموبايل؟")
    assert r_exam.intent == "exam_conduct"
    assert "الهواتف المحمولة" in r_exam.answer_ar or "الموبايلات" in r_exam.answer_ar

    # 8. career_track_advice
    r_career = router.route("ابدأ تراك cybersecurity إزاي وايه المهارات المطلوبة؟")
    assert r_career.intent == "career_track_advice"
    assert r_career.detected_track_slug == "cybersecurity"
    assert len(r_career.data["skills"]) > 0
