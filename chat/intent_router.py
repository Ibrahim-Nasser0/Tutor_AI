"""Guided 9-intent bilingual advisor router (8 deterministic Phase 1 + lecture_rag_qa)."""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    from rag.pipeline import RagPipeline

from pydantic import BaseModel, Field
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from chat.arabic_normalizer import (
    extract_course_codes,
    fuzzy_match_course_title,
    normalize_chat_text,
)
from config.settings import SETTINGS
from engine.clash_detector import DAY_NAMES_AR, SESSION_TYPE_AR
from engine.dataset_loader import DatasetRepository
from engine.rule_engine import AcademicRuleEngine
from engine.schemas import EligibilityStatus, StudentContext
from feedback.moderation_store import ModerationStore
from ml.recommender import CourseRecommender
from ml.track_taxonomy import (
    CANONICAL_TRACKS,
    TRACK_METADATA,
    load_track_skill_lexicon,
)

IntentName = Literal[
    "course_brief",
    "easiest_electives",
    "track_course_fit",
    "prereq_eligibility",
    "schedule_timing",
    "bylaw_faq",
    "exam_conduct",
    "career_track_advice",
    "lecture_rag_qa",
]

INTENT_TRAINING_SAMPLES: dict[IntentName, list[str]] = {
    "course_brief": [
        "كلمني عن مادة MT387",
        "ايه محتوى مادة الشبكات العصبية",
        "ما هي مادة تحليل البيانات",
        "تفاصيل مقرر ونبذة عن المادة وعدد ساعاتها",
        "what is course MT380 about syllabus topics brief",
    ],
    "easiest_electives": [
        "ايه اسهل مواد اختيارية ترفع الجي بي ايه",
        "عايز مواد سهلة تلم درجات GPA",
        "ترشيح اسهل مواد اختياري مستوى تالت ورابع",
        "easiest electives for gpa boost high grade friendliness",
    ],
    "track_course_fit": [
        "ايه المواد المناسبة لتراك الذكاء الاصطناعي",
        "مادة MT387 تنفع لتراك ai_ml",
        "رشحلي مواد اختيارية لتراك backend",
        "which university courses fit mobile or cybersecurity track",
    ],
    "prereq_eligibility": [
        "ينفع اسجل مادة وانا راسب في المتطلب السابق",
        "متطلب سابق مادة MT476 وهل مفتوحة لي",
        "هل اقدر اخد المادة ومتطلبها مع بعض في التخرج",
        "prerequisite eligibility blocked course failed prereq",
    ],
    "schedule_timing": [
        "ميعاد محاضرة MT387 امتى وفي انهي مدرج",
        "جدول مادة MT367 عملي ومحاضرة",
        "الساعة كام بتكون محاضرات يوم الاحد",
        "schedule timing lecture practical room instructor when",
    ],
    "bylaw_faq": [
        "ازاي اسجل على برنامج ابن الهيثم وحفظ المرشد",
        "كم ساعة اقدر اسجلها في الترم العادي والتخرج 24 ساعة و 21 ساعة",
        "امتى الحذف والاضافة وايقاف القيد الاسبوع الثالث والسادس",
        "شروط التسجيل في الفصل الصيفي 9 ساعات التخرج 146 ساعة",
    ],
    "exam_conduct": [
        "ايه تعليمات دخول لجنة الامتحان وهل الموبايل ممنوع",
        "قواعد الغش والكارنيه والتوقيع في كشف الحضور",
        "امتى نحضر قبل امتحان الميدتيرم والفاينال",
        "exam conduct rules mobile phone cheating attendance",
    ],
    "career_track_advice": [
        "ابدأ تراك ai_ml ازاي وايه المهارات المطلوبة",
        "نصائح مسار الشغل وفرص تدريب ومنح التخرج في تراك",
        "ازاي اطور نفسي في تراك الموبايل او الامن السيبراني",
        "career track advice skills roadmap internships trainings",
    ],
    "lecture_rag_qa": [
        "اشرحلي خوارزمية البحث الثنائي من المحاضرة",
        "لخصلي سلايد 2 و 3 في محاضرة CS301",
        "تلخيص ملف المحاضرة واهم المعادلات في السلايدات",
        "explain binary search complexity from lecture slides summarize",
    ],
}

TRACK_ARABIC_ALIASES: dict[str, tuple[str, ...]] = {
    "mobile": ("موبايل", "فلاتر", "اندرويد", "flutter", "android", "ios", "mobile"),
    "frontend": ("فرونت", "واجهات اماميه", "react", "angular", "vue", "frontend"),
    "backend": ("باك اند", "سيرفر", "backend", "fastapi", "django", "node", "api"),
    "fullstack": ("فول ستاك", "ويب متكامل", "fullstack", "full stack", "mern"),
    "game_dev": ("العاب", "جرافيك", "unity", "unreal", "game dev", "game_dev"),
    "embedded_iot": ("انظمه مدمجه", "انترنت الاشياء", "embedded", "iot", "rtos", "arduino"),
    "ai_ml": ("ذكاء اصطناعي", "تعلم اله", "شبكات عصبيه", "ai_ml", "machine learning", "deep learning", "ai"),
    "data_science": ("علم بيانات", "تحليل بيانات", "احصاء", "data science", "data_science", "analytics"),
    "data_engineering": ("هندسه بيانات", "data engineering", "data_engineering", "etl", "spark", "airflow"),
    "cybersecurity": ("امن سيبراني", "امن معلومات", "تشفير", "اختراق", "cybersecurity", "security"),
    "cloud_devops": ("سحابه", "ديف اوبس", "cloud", "devops", "cloud_devops", "docker", "kubernetes"),
    "networking": ("شبكات", "سيسكو", "لينكس", "networking", "ccna", "linux"),
    "ui_ux": ("تجربه مستخدم", "تصميم واجهات", "ui_ux", "ui/ux", "figma", "ux"),
    "qa_testing": ("اختبار برمجيات", "جوده", "qa", "testing", "qa_testing", "selenium", "pytest"),
    "problem_solving": ("برمجه تنافسيه", "خوارزميات", "هياكل بيانات", "problem_solving", "icpc", "ecpc"),
}


class ChatQuickAction(BaseModel):
    """Clickable suggestion chip formatted for StudySync Flutter chat UI."""

    label_ar: str
    query: str
    intent: IntentName


class ChatResponse(BaseModel):
    """Structured response returned by GuidedIntentRouter."""

    intent: IntentName
    answer_ar: str
    detected_course_code: str | None = None
    detected_track_slug: str | None = None
    quick_actions: list[ChatQuickAction] = Field(default_factory=list)
    citations: list[str] = Field(default_factory=list)
    data: dict[str, Any] = Field(default_factory=dict)


class GuidedIntentRouter:
    """Zero-paid-LLM Arabic/English advisor chat router backed by canonical JSON & ML."""

    def __init__(
        self,
        repo: DatasetRepository,
        store: ModerationStore | None = None,
        recommender: CourseRecommender | None = None,
        rule_engine: AcademicRuleEngine | None = None,
        rag_pipeline: RagPipeline | None = None,
    ) -> None:
        self.repo = repo
        self.store = store
        self.rule_engine = rule_engine or AcademicRuleEngine(repo)
        self.recommender = recommender or CourseRecommender(
            repo=repo, store=store, rule_engine=self.rule_engine
        )
        self.rag_pipeline = rag_pipeline
        self._lexicon = self._safe_load_lexicon()
        self._gold_opps = self._safe_load_gold_opportunities()
        self._vectorizer, self._clf = self._train_fallback_intent_classifier()

    @staticmethod
    def _safe_load_lexicon() -> dict[str, Any]:
        try:
            return load_track_skill_lexicon()
        except FileNotFoundError:
            return {}

    @staticmethod
    def _safe_load_gold_opportunities() -> list[dict[str, Any]]:
        path = SETTINGS.opportunities_dataset_dir / "opportunities_gold_seed.json"
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))
        return []

    def _train_fallback_intent_classifier(
        self,
    ) -> tuple[TfidfVectorizer, LogisticRegression]:
        texts: list[str] = []
        labels: list[str] = []
        for intent, samples in INTENT_TRAINING_SAMPLES.items():
            for sample in samples:
                texts.append(normalize_chat_text(sample).lower())
                labels.append(intent)
        for faq in self.repo.faqs:
            combined = f"{faq.question_ar} {' '.join(faq.keywords)}"
            texts.append(normalize_chat_text(combined).lower())
            labels.append(faq.intent)

        vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            sublinear_tf=True,
            token_pattern=r"(?u)\b[\w\+\#_]+\b",
        )
        x = vectorizer.fit_transform(texts)
        clf = LogisticRegression(class_weight="balanced", max_iter=500, random_state=42)
        clf.fit(x, labels)
        return vectorizer, clf

    def detect_track_slug(self, query: str) -> str | None:
        norm = normalize_chat_text(query).lower()
        for slug in CANONICAL_TRACKS:
            if re.search(rf"(?<!\w){re.escape(slug)}(?!\w)", norm):
                return slug
        best_slug: str | None = None
        best_hits = 0
        for slug, aliases in TRACK_ARABIC_ALIASES.items():
            hits = sum(
                1
                for alias in aliases
                if normalize_chat_text(alias).lower() in norm
            )
            if hits > best_hits:
                best_hits = hits
                best_slug = slug
        return best_slug if best_hits > 0 else None

    @staticmethod
    def detect_exam_phase(query: str) -> str | None:
        norm = normalize_chat_text(query).lower()
        if any(k in norm for k in ("final", "فاينال", "نهائي", "تحريري")):
            return "finalExam"
        if any(k in norm for k in ("midterm", "ميدتيرم", "ميد", "منتصف")):
            return "midterm"
        if any(k in norm for k in ("practical", "عملي", "معمل")):
            return "practical"
        if any(k in norm for k in ("oral", "شفوي")):
            return "oral"
        if any(k in norm for k in ("quiz", "كويز")):
            return "quiz"
        return None

    def _detect_program_id(self, query: str, student: StudentContext | None) -> str:
        if student is not None:
            return student.program_id
        norm = normalize_chat_text(query).lower()
        if any(k in norm for k in ("stat_cs", "احصاء", "statistics")):
            return "stat_cs"
        if any(k in norm for k in ("math", "رياضيات")):
            return "math"
        return "cs"

    def classify_intent(
        self,
        query: str,
        course_code: str | None,
        track_slug: str | None,
    ) -> IntentName:
        norm = normalize_chat_text(query).lower()
        scores: dict[IntentName, int] = {k: 0 for k in INTENT_TRAINING_SAMPLES}

        def _add(intent: IntentName, kws: tuple[str, ...], weight: int = 3) -> None:
            for kw in kws:
                if normalize_chat_text(kw).lower() in norm:
                    scores[intent] += weight

        _add("exam_conduct", ("لجنه", "امتحان", "موبايل", "مذكرات", "كارنيه", "غش", "مراقب", "توقيع", "exam", "cheating", "midterm", "final"))
        _add("schedule_timing", ("ميعاد", "امتي", "جدول", "قاعه", "مدرج", "تعارض", "الساعه", "الاحد", "الاثنين", "الثلاثاء", "الاربعاء", "الخميس", "السبت", "schedule", "timing", "when", "room"))
        _add("schedule_timing", ("عملي", "سكشن"), weight=2)
        if any(normalize_chat_text(t).lower() in norm for t in ("ميعاد", "امتي", "جدول", "الساعه", "مدرج", "قاعه", "when", "schedule", "timing", "room")):
            _add("schedule_timing", ("محاضره", "محاضرات", "lecture"), weight=3)
        _add("prereq_eligibility", ("متطلب", "راسب", "سقطت", "فتح", "مقفوله", "متطلبات", "تفتح", "ينفع اسجل", "اسجلها", "prereq", "prerequisite", "eligible", "blocked"))
        _add("easiest_electives", ("اسهل", "جي بي", "gpa", "درجات", "تقدير", "خفيفه", "easiest", "gpa_boost", "boost"))
        _add("bylaw_faq", ("ابن الهيثم", "حفظ", "استماره", "المرشد", "كم ساعه", "حد الساعات", "24 ساعه", "21 ساعه", "146", "حذف", "اضافه", "ايقاف القيد", "انسحاب", "اسبوع ثالث", "اسبوع سادس", "صيفي", "سمر", "9 ساعات", "مستوي اعلي", "لائحه", "bylaw"))
        _add("track_course_fit", ("تراك", "مواد", "اختياري", "مناسبه", "تنفع لتراك", "course", "elective", "fit"))
        _add("career_track_advice", ("مهارات", "ابدأ", "مسار", "تدريب", "منحه", "مشروعك", "شغل", "سوق", "فرص", "roadmap", "career", "internship", "skills", "advice"))
        _add("course_brief", ("نبذه", "محتوي", "تفاصيل", "كلمني عن", "ايه هي", "موضوعات", "صعوبه", "دكتور", "brief", "about", "syllabus", "topics"))
        _add(
            "lecture_rag_qa",
            (
                "سلايد", "سلايدات", "السلايد", "السلايدات", "شريحه", "شرائح",
                "تلخيص", "ملخص", "لخص", "لخصلي", "اشرح", "اشرحلي",
                "من المحاضره", "في المحاضره", "ملف المحاضره", "شرح درس",
                "الفرق بين", "ما معني", "يعني ايه", "مذاكره",
                "slide", "slides", "summarize", "explain", "flashcard",
                "quiz me", "lecture notes", "according to the lecture",
            ),
            weight=4,
        )

        # Prevent generic "explain/summarize/اشرح/لخص" from overriding strong bylaw/exam/prereq/schedule queries
        # unless explicit slide/lecture-file words are present.
        has_explicit_slide_cue = any(
            normalize_chat_text(cue).lower() in norm
            for cue in (
                "سلايد", "سلايدات", "شريحه", "شرائح",
                "من المحاضره", "في المحاضره", "ملف المحاضره",
                "slide", "slides", "flashcard", "lecture notes", "according to the lecture",
            )
        )
        strong_phase1_max = max(
            scores["bylaw_faq"],
            scores["exam_conduct"],
            scores["prereq_eligibility"],
            scores["schedule_timing"],
        )
        if not has_explicit_slide_cue and strong_phase1_max >= 6:
            scores["lecture_rag_qa"] = 0

        if course_code is not None:
            if scores["lecture_rag_qa"] == 0:
                scores["course_brief"] += 2
            if track_slug is not None:
                scores["track_course_fit"] += 4
        elif track_slug is not None:
            if any(k in norm for k in ("مواد", "ماده", "مقررات", "اختيار", "courses", "electives")):
                scores["track_course_fit"] += 4
            elif scores["lecture_rag_qa"] == 0:
                scores["career_track_advice"] += 4

        best_intent, best_score = max(scores.items(), key=lambda x: x[1])
        if best_score >= 3:
            return best_intent

        # Fallback TF-IDF classifier
        vec = self._vectorizer.transform([norm])
        predicted = str(self._clf.predict(vec)[0])
        return predicted  # type: ignore[return-value]

    def route(
        self,
        query: str,
        student: StudentContext | None = None,
        *,
        requester_id: str | None = None,
        document_ids: Sequence[str] | None = None,
        language: str = "ar",
    ) -> ChatResponse:
        """Analyze query, extract entities, and route deterministically (or to RAG for intent #9)."""
        valid_codes = set(self.repo.courses_by_code.keys())
        codes = extract_course_codes(query, valid_codes=valid_codes)
        course_code = codes[0] if codes else fuzzy_match_course_title(query, self.repo)
        track_slug = self.detect_track_slug(query)
        intent = self.classify_intent(query, course_code=course_code, track_slug=track_slug)
        if document_ids:
            intent = "lecture_rag_qa"
        program_id = self._detect_program_id(query, student)

        if intent == "lecture_rag_qa":
            return self._handle_lecture_rag_qa(
                query=query,
                course_code=course_code,
                requester_id=requester_id or "anonymous_student",
                document_ids=document_ids,
                language=language,
            )
        if intent == "course_brief":
            return self._handle_course_brief(course_code, track_slug)
        if intent == "easiest_electives":
            return self._handle_easiest_electives(student, program_id, track_slug)
        if intent == "track_course_fit":
            return self._handle_track_course_fit(student, program_id, course_code, track_slug)
        if intent == "prereq_eligibility":
            return self._handle_prereq_eligibility(query, student, program_id, course_code)
        if intent == "schedule_timing":
            return self._handle_schedule_timing(program_id, course_code)
        if intent == "exam_conduct":
            return self._handle_exam_conduct(query)
        if intent == "career_track_advice":
            return self._handle_career_track_advice(track_slug, student)
        return self._handle_bylaw_faq(query)

    def _handle_lecture_rag_qa(
        self,
        *,
        query: str,
        course_code: str | None,
        requester_id: str,
        document_ids: Sequence[str] | None,
        language: str,
    ) -> ChatResponse:
        if self.rag_pipeline is None:
            return ChatResponse(
                intent="lecture_rag_qa",
                answer_ar=(
                    "خدمة شرح وتلخيص المحاضرات غير مفعلة حالياً على الموجّه. "
                    "استخدم مسارات `/api/v1/rag/*` أو اربط `rag_pipeline` للبحث في السلايدات."
                ),
                detected_course_code=course_code,
                data={"rag_enabled": False},
            )

        rag_ans = self.rag_pipeline.answer_question(
            question=query,
            requester_id=requester_id,
            course_code=course_code,
            document_ids=document_ids,
            language=language,
        )
        citation_labels = [
            f"{c.file_name} (ص {c.page_or_slide_num})"
            for c in rag_ans.citations
        ]
        quick_actions: list[ChatQuickAction] = []
        if rag_ans.citations:
            top_file = rag_ans.citations[0].file_name
            quick_actions.append(
                ChatQuickAction(
                    label_ar=f"تلخيص {top_file[:24]}",
                    query=f"لخصلي محتوى {top_file}",
                    intent="lecture_rag_qa",
                )
            )
        if course_code:
            quick_actions.append(
                ChatQuickAction(
                    label_ar=f"تفاصيل مادة {course_code}",
                    query=f"كلمني عن مادة {course_code}",
                    intent="course_brief",
                )
            )

        return ChatResponse(
            intent="lecture_rag_qa",
            answer_ar=rag_ans.answer_ar,
            detected_course_code=course_code,
            citations=citation_labels,
            quick_actions=quick_actions,
            data={
                "rag_enabled": True,
                "grounded": rag_ans.grounded,
                "provider_used": rag_ans.provider_used,
                "cache_hit": rag_ans.cache_hit,
                "citations": [c.model_dump() for c in rag_ans.citations],
            },
        )

    def _course_stats(self, course_code: str):
        if self.store is not None:
            stored = self.store.get_course_stats(course_code)
            if stored.approved_reviews_count > 0:
                return stored
        course = self.repo.get_course(course_code)
        return course.intelligence_stats if course else None

    def _handle_course_brief(
        self, course_code: str | None, track_slug: str | None
    ) -> ChatResponse:
        if not course_code:
            return ChatResponse(
                intent="course_brief",
                answer_ar=(
                    "اكتبلي كود المادة أو اسمها (زي MT387 أو الشبكات العصبية) "
                    "وهجيبلك عدد الساعات، المتطلبات، التراكات المناسبة، وتقييمات الطلاب المعتمدة."
                ),
                quick_actions=[
                    ChatQuickAction(label_ar="نبذة عن MT387", query="كلمني عن مادة MT387", intent="course_brief"),
                    ChatQuickAction(label_ar="أسهل مواد اختياري", query="ايه أسهل مواد اختيارية للـ GPA؟", intent="easiest_electives"),
                ],
            )

        course = self.repo.get_course(course_code)
        if course is None:
            return ChatResponse(
                intent="course_brief",
                answer_ar=f"المادة {course_code} غير موجودة في دليل المواد المعتمد.",
            )

        credits_txt = (
            f"{course.credit_hours} ساعات معتمدة"
            if course.credits_verified and course.credit_hours is not None
            else "الساعات غير موثقة في ملف الكلية"
        )
        prereqs_txt = (
            "، ".join(course.default_prerequisites)
            if course.default_prerequisites
            else "لا يوجد متطلب سابق"
        )
        docs_txt = (
            "، ".join(course.doctors_observed_s2_2026)
            if course.doctors_observed_s2_2026
            else "غير مدرج في جدول الترم الثاني الحالي"
        )

        lines = [
            f"**{course.course_code} — {course.title_ar}** ({credits_txt})",
            f"- المتطلب السابق: {prereqs_txt}",
            f"- دكاترة S2: {docs_txt}",
        ]
        if course.brief_ar:
            lines.append(f"- المحتوى: {course.brief_ar}")
        if course.topics:
            lines.append(f"- أبرز الموضوعات: {'، '.join(course.topics[:6])}")
        if course.track_weights:
            top_tracks = sorted(
                course.track_weights.items(), key=lambda x: x[1], reverse=True
            )[:3]
            tracks_fmt = "، ".join(f"{s} ({int(round(w * 100))}%)" for s, w in top_tracks)
            lines.append(f"- التراكات المرتبطة: {tracks_fmt}")

        stats = self._course_stats(course_code)
        if stats and stats.approved_reviews_count > 0:
            lines.append(
                f"- تقييم الطلاب المعتمد ({stats.approved_reviews_count} تقييم): "
                f"الصعوبة {stats.difficulty_posterior}/5 | سهولة الـ GPA {stats.gpa_ease_posterior}/5 | "
                f"شدة الدكتور {stats.doctor_strictness_posterior}/5"
            )
            if stats.approved_tips:
                lines.append(f"- نصيحة معتمدة: «{stats.approved_tips[0]}»")

        return ChatResponse(
            intent="course_brief",
            answer_ar="\n".join(lines),
            detected_course_code=course_code,
            detected_track_slug=track_slug,
            citations=["courses_master.json"],
            data={"course_code": course.course_code, "credit_hours": course.credit_hours},
            quick_actions=[
                ChatQuickAction(label_ar=f"جدول {course_code}", query=f"ميعاد محاضرة {course_code} امتى؟", intent="schedule_timing"),
                ChatQuickAction(label_ar=f"شروط تسجيل {course_code}", query=f"ينفع أسجل {course_code}؟", intent="prereq_eligibility"),
            ],
        )

    def _handle_easiest_electives(
        self,
        student: StudentContext | None,
        program_id: str,
        track_slug: str | None,
    ) -> ChatResponse:
        ctx = student or StudentContext(
            program_id=program_id,
            level=3,
            completed_credits=70,
            goal="gpa_boost",
            selected_tracks=[track_slug] if track_slug else [],
        )
        ctx = ctx.model_copy(update={"goal": "gpa_boost"})
        bundle = self.recommender.recommend(ctx)
        candidates = [
            ev
            for ev in bundle.recommended_electives
            if ev.eligibility_status
            in {
                EligibilityStatus.ELIGIBLE,
                EligibilityStatus.CONDITIONAL_MULTI_PREREQ,
                EligibilityStatus.GRADUATION_COREQ_EXCEPTION,
            }
        ][:5]

        if not candidates:
            return ChatResponse(
                intent="easiest_electives",
                answer_ar="مفيش مواد اختيارية متاحة حالياً حسب حالتك الدراسية والمتطلبات المتبقية.",
                citations=["program_plans.json", "courses_master.json"],
            )

        lines = ["أفضل المواد الاختيارية المناسبة لرفع الـ **GPA** حسب وضعك الحالي:"]
        for idx, ev in enumerate(candidates, start=1):
            ease = (
                f"سهولة التقدير {ev.scores.gpa_ease:.1f}/5"
                if ev.scores.gpa_ease is not None
                else "بانتظار تقييمات معتمدة"
            )
            lines.append(
                f"{idx}. **{ev.course_code} — {ev.title_ar}** ({ease} | {ev.reason_ar})"
            )

        return ChatResponse(
            intent="easiest_electives",
            answer_ar="\n".join(lines),
            detected_track_slug=track_slug,
            citations=["courses_master.json", "program_plans.json"],
            data={"recommended_codes": [ev.course_code for ev in candidates]},
            quick_actions=[
                ChatQuickAction(
                    label_ar=f"تفاصيل {candidates[0].course_code}",
                    query=f"كلمني عن مادة {candidates[0].course_code}",
                    intent="course_brief",
                ),
                ChatQuickAction(
                    label_ar="ترشيحات حسب التراك",
                    query=f"ايه المواد المناسبة لتراك {track_slug or 'ai_ml'}؟",
                    intent="track_course_fit",
                ),
            ],
        )

    def _handle_track_course_fit(
        self,
        student: StudentContext | None,
        program_id: str,
        course_code: str | None,
        track_slug: str | None,
    ) -> ChatResponse:
        if course_code and track_slug:
            course = self.repo.get_course(course_code)
            if course is None:
                return ChatResponse(
                    intent="track_course_fit",
                    answer_ar=f"المادة {course_code} غير موجودة.",
                    detected_course_code=course_code,
                    detected_track_slug=track_slug,
                )
            weight = float(course.track_weights.get(track_slug, 0.0))
            if weight > 0:
                pct = int(round(weight * 100))
                answer = (
                    f"أيوه، مادة **{course.course_code} ({course.title_ar})** مناسبة لتراك **{track_slug}** "
                    f"بنسبة تطابق **{pct}%**."
                )
            else:
                answer = (
                    f"مادة **{course.course_code} ({course.title_ar})** مش مصنفة بشكل مباشر لتراك **{track_slug}** في الداتا الحالية."
                )
            return ChatResponse(
                intent="track_course_fit",
                answer_ar=answer,
                detected_course_code=course_code,
                detected_track_slug=track_slug,
                citations=["courses_master.json"],
                data={"course_code": course_code, "track_slug": track_slug, "weight": weight},
                quick_actions=[
                    ChatQuickAction(label_ar=f"أهم مهارات {track_slug}", query=f"ابدأ تراك {track_slug} إزاي؟", intent="career_track_advice"),
                ],
            )

        target_track = track_slug or (
            student.selected_tracks[0]
            if student and student.selected_tracks
            else "ai_ml"
        )
        ctx = (
            student.model_copy(
                update={"goal": "track_focus", "selected_tracks": [target_track]}
            )
            if student
            else StudentContext(
                program_id=program_id,
                level=3,
                completed_credits=76,
                goal="track_focus",
                selected_tracks=[target_track],
            )
        )
        bundle = self.recommender.recommend(ctx)
        top_courses = [
            ev
            for ev in bundle.evaluations
            if ev.scores.track_fit > 0
        ]
        top_courses.sort(key=lambda e: (-e.scores.track_fit, e.course_code))
        top_courses = top_courses[:5]

        meta = TRACK_METADATA.get(target_track, {})
        lines = [
            f"أقوى المواد المرتبطة بتراك **{target_track}** ({meta.get('title_ar', '')}):"
        ]
        for idx, ev in enumerate(top_courses, start=1):
            pct = int(round(ev.scores.track_fit * 100))
            lines.append(
                f"{idx}. **{ev.course_code} — {ev.title_ar}** (تطابق {pct}% | الحالة: {ev.eligibility_status.value})"
            )

        return ChatResponse(
            intent="track_course_fit",
            answer_ar="\n".join(lines),
            detected_track_slug=target_track,
            citations=["courses_master.json", "program_plans.json"],
            data={"courses": [ev.course_code for ev in top_courses]},
            quick_actions=[
                ChatQuickAction(label_ar=f"مسار وفرص {target_track}", query=f"ابدأ تراك {target_track} إزاي؟", intent="career_track_advice"),
                ChatQuickAction(label_ar="أسهل مواد للـ GPA", query="ايه أسهل مواد اختياري ترفع الـ GPA؟", intent="easiest_electives"),
            ],
        )

    def _handle_prereq_eligibility(
        self,
        query: str,
        student: StudentContext | None,
        program_id: str,
        course_code: str | None,
    ) -> ChatResponse:
        if course_code:
            course = self.repo.get_course(course_code)
            entries = (
                self.repo.get_plan_entries(program_id, course_code)
                if program_id in self.repo.programs_by_id
                else []
            )
            if student is not None:
                bundle = self.rule_engine.evaluate(student)
                ev = next(
                    (item for item in bundle.evaluations if item.course_code == course_code),
                    None,
                )
                if ev is not None:
                    status_msgs = {
                        EligibilityStatus.ELIGIBLE: f"مادة **{course_code} ({ev.title_ar})** متاحة ومستوفية المتطلبات.",
                        EligibilityStatus.ALREADY_PASSED: f"أنت ناجح بالفعل في مادة **{course_code} ({ev.title_ar})**.",
                        EligibilityStatus.GRADUATION_COREQ_EXCEPTION: f"مادة **{course_code}** متاحة باستثناء فصل التخرج (`graduation_coreq_exception`): تقدر تسجلها مع متطلبها ({', '.join(ev.missing_prerequisites)}) في نفس الترم.",
                        EligibilityStatus.CONDITIONAL_MULTI_PREREQ: f"مادة **{course_code}** متاحة بتسجيل مشروط (`conditional_multi_prereq`) لأنك راسب في متطلب واحد فقط ({', '.join(ev.missing_prerequisites)}) وباقي المتطلبات ناجح فيها — ده بيتم عبر المرشد ووحدة الـ IT.",
                        EligibilityStatus.BLOCKED_MISSING_PREREQ: f"مادة **{course_code} ({ev.title_ar})** مقفولة حالياً لعدم اجتياز المتطلب: {', '.join(ev.missing_prerequisites)}.",
                        EligibilityStatus.QUOTA_EXCEEDED: f"تم استيفاء حصة المجموعة الاختيارية لمادة **{course_code}**.",
                    }
                    return ChatResponse(
                        intent="prereq_eligibility",
                        answer_ar=status_msgs[ev.eligibility_status],
                        detected_course_code=course_code,
                        citations=["bylaw_rules.json", "program_plans.json"],
                        data={
                            "eligibility_status": ev.eligibility_status.value,
                            "missing_prerequisites": ev.missing_prerequisites,
                        },
                    )

            # No student context -> explain static prerequisites + bylaw rules
            prereqs = (
                entries[0].prerequisites_override
                if entries and entries[0].prerequisites_override is not None
                else (course.default_prerequisites if course else [])
            )
            prereqs_str = "، ".join(prereqs) if prereqs else "ملهاش متطلب سابق"
            rule_note = (
                "لو ليها متطلب واحد فقط مينفعش تتسجل قبل النجاح فيه (إلا في فصل التخرج >= 122 ساعة). "
                if len(prereqs) == 1
                else (
                    "وبما إن ليها أكثر من متطلب، مسموح تسجلها لو راسب في متطلب واحد فقط وناجح في الباقي عبر المرشد ووحدة IT."
                    if len(prereqs) >= 2
                    else ""
                )
            )
            return ChatResponse(
                intent="prereq_eligibility",
                answer_ar=f"المتطلب السابق لمادة **{course_code} ({course.title_ar if course else ''})**: **{prereqs_str}**. {rule_note}".strip(),
                detected_course_code=course_code,
                citations=["courses_master.json", "bylaw_rules.json"],
                data={"prerequisites": prereqs},
                quick_actions=[
                    ChatQuickAction(label_ar=f"مواعيد {course_code}", query=f"ميعاد محاضرة {course_code} امتى؟", intent="schedule_timing"),
                ],
            )

        # General prereq FAQ lookup
        return self._handle_bylaw_faq(query, override_intent="prereq_eligibility")

    def _handle_schedule_timing(
        self, program_id: str, course_code: str | None
    ) -> ChatResponse:
        if not course_code:
            return ChatResponse(
                intent="schedule_timing",
                answer_ar=(
                    "ابعتلي كود المادة أو اسمها عشان أطلعلك مواعيد المحاضرة والعملي والقاعة في جدول الترم الثاني 2025-2026 "
                    "(ملحوظة: الساعة 13:00–14:00 يومياً مخصصة للنشاط الطلابي)."
                ),
                citations=["term_schedules_s2_2026.json"],
                quick_actions=[
                    ChatQuickAction(label_ar="ميعاد MT387", query="ميعاد محاضرة MT387 امتى؟", intent="schedule_timing"),
                    ChatQuickAction(label_ar="ميعاد MT380", query="ميعاد MT380 امتى؟", intent="schedule_timing"),
                ],
            )

        sessions = self.repo.get_sessions(program_id, course_code)
        if not sessions:
            return ChatResponse(
                intent="schedule_timing",
                answer_ar=(
                    f"مفيش جلسات مسجلة لمادة **{course_code}** في جدول برنامج **{program_id}** للترم الثاني 2025-2026."
                ),
                detected_course_code=course_code,
                citations=["term_schedules_s2_2026.json"],
            )

        lines = [f"مواعيد **{course_code}** في برنامج **{program_id}** (S2 2025-2026):"]
        for s in sessions:
            day_ar = DAY_NAMES_AR.get(s.day, s.day)
            type_ar = SESSION_TYPE_AR.get(s.session_type, s.session_type)
            loc = s.location or "قاعة غير محددة"
            doc = s.instructor or "غير محدد"
            lines.append(
                f"- **{day_ar} {s.start_time}–{s.end_time}** ({type_ar}) | المكان: {loc} | {doc}"
            )

        return ChatResponse(
            intent="schedule_timing",
            answer_ar="\n".join(lines),
            detected_course_code=course_code,
            citations=["term_schedules_s2_2026.json"],
            data={"sessions_count": len(sessions)},
            quick_actions=[
                ChatQuickAction(label_ar=f"نبذة عن {course_code}", query=f"كلمني عن {course_code}", intent="course_brief"),
            ],
        )

    def _handle_exam_conduct(self, query: str) -> ChatResponse:
        phase = self.detect_exam_phase(query)
        rules = self.repo.exam_rules
        if phase:
            filtered = [r for r in rules if phase in r.applies_to]
        else:
            filtered = [r for r in rules if r.severity == "critical"] or rules[:5]

        header = (
            f"ضوابط لجنة الامتحان الخاصة بـ **{phase}** (جامعة قناة السويس):"
            if phase
            else "أهم تعليمات وضوابط دخول لجان الامتحانات (جامعة قناة السويس):"
        )
        lines = [header]
        for rule in filtered[:6]:
            lines.append(f"- **قاعدة {rule.rule_number} ({rule.short_title_ar})**: {rule.text_ar}")

        return ChatResponse(
            intent="exam_conduct",
            answer_ar="\n".join(lines),
            citations=["exam_rules.json"],
            data={"phase": phase, "rules_count": len(filtered)},
            quick_actions=[
                ChatQuickAction(label_ar="تعليمات الفاينال", query="ايه قواعد امتحان الفاينال؟", intent="exam_conduct"),
                ChatQuickAction(label_ar="مواعيد الحذف والإضافة", query="امتى الحذف والإضافة وإيقاف القيد؟", intent="bylaw_faq"),
            ],
        )

    def _handle_bylaw_faq(
        self, query: str, override_intent: IntentName = "bylaw_faq"
    ) -> ChatResponse:
        norm = normalize_chat_text(query).lower()
        best_faq = None
        best_hits = 0

        for faq in self.repo.faqs:
            hits = sum(
                1
                for kw in faq.keywords
                if normalize_chat_text(kw).lower() in norm
            )
            if hits > best_hits:
                best_hits = hits
                best_faq = faq

        if best_faq is not None and best_hits > 0:
            return ChatResponse(
                intent=override_intent,
                answer_ar=best_faq.answer_ar,
                citations=["faq_regulations.json", "bylaw_rules.json"],
                data={"faq_id": best_faq.id},
                quick_actions=[
                    ChatQuickAction(label_ar="حدود الساعات 21/24", query="إمتى يتفتح 21 أو 24 ساعة؟", intent="bylaw_faq"),
                    ChatQuickAction(label_ar="ضوابط الصيفي", query="ايه شروط الفصل الصيفي؟", intent="bylaw_faq"),
                ],
            )

        bylaws = self.repo.bylaw_rules
        grad_cr = bylaws.get("graduation", {}).get("total_required_credits", 146)
        return ChatResponse(
            intent=override_intent,
            answer_ar=(
                f"إجمالي ساعات التخرج في كلية العلوم هو {grad_cr} ساعة معتمدة، والتسجيل يتم على برنامج ابن الهيثم "
                "ولا يُعتمد إلا بعد ضغط المرشد الأكاديمي (حفظ) وتوقيعك على الاستمارة. "
                "اسألني تحديداً عن: حدود الساعات (21/24)، الحذف والإضافة (الأسبوع 3)، إيقاف القيد (الأسبوع 6)، أو الفصل الصيفي (9 ساعات)."
            ),
            citations=["bylaw_rules.json"],
        )

    def _handle_career_track_advice(
        self, track_slug: str | None, student: StudentContext | None
    ) -> ChatResponse:
        target = track_slug or (
            student.selected_tracks[0]
            if student and student.selected_tracks
            else "ai_ml"
        )
        meta = TRACK_METADATA.get(target, {})
        lex_entry = self._lexicon.get("tracks", {}).get(target, {})
        skills = lex_entry.get("high_weight", [])[:6] or meta.get("seed_keywords", [])[:6]

        related_courses = [
            c
            for c in self.repo.courses_by_code.values()
            if target in c.track_weights
        ]
        related_courses.sort(
            key=lambda c: c.track_weights.get(target, 0.0), reverse=True
        )
        top_course_str = (
            "، ".join(f"{c.course_code} ({c.title_ar})" for c in related_courses[:3])
            if related_courses
            else "مواد التخصص الأساسية"
        )

        matched_opps = [
            opp
            for opp in self._gold_opps
            if target in opp.get("matched_tracks", [])
        ][:2]

        lines = [
            f"دليل البدء في تراك **{target}** ({meta.get('title_ar', '')}):",
            f"- أهم المهارات والأدوات المطلوبة: {'، '.join(skills)}",
            f"- مواد بالكلية تخدم التراك: {top_course_str}",
        ]
        if matched_opps:
            opps_fmt = " | ".join(f"{o['title']} ({o['provider']})" for o in matched_opps)
            lines.append(f"- أمثلة فرص وتدريبات مناسبة: {opps_fmt}")

        if target in {"ai_ml", "data_science", "embedded_iot"}:
            seed = self.repo.opportunities_seed
            if seed:
                lines.append(
                    f"- لطلبة المستوى الرابع: متاح منحة **{seed.get('program_name_ar')}** "
                    f"(تمويل حتى {seed.get('max_funding_egp')} جنيه)."
                )

        return ChatResponse(
            intent="career_track_advice",
            answer_ar="\n".join(lines),
            detected_track_slug=target,
            citations=["track_skill_lexicon.json", "courses_master.json", "opportunities_gold_seed.json"],
            data={"track_slug": target, "skills": skills},
            quick_actions=[
                ChatQuickAction(label_ar=f"مواد تراك {target}", query=f"ايه المواد المناسبة لتراك {target}؟", intent="track_course_fit"),
                ChatQuickAction(label_ar="أسهل مواد اختيارية", query="ايه أسهل مواد اختيارية للـ GPA؟", intent="easiest_electives"),
            ],
        )
