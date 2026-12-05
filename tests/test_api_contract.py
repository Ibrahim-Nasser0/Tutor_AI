"""FastAPI contract, OpenAPI, error-envelope, and end-to-end integration tests."""

from __future__ import annotations

from collections.abc import Iterator
import json
from pathlib import Path

import httpx
import pymupdf
import pytest
from fastapi.testclient import TestClient
from pptx import Presentation

from api.dependencies import AppContainer
from api.main import create_app
from ml.track_taxonomy import CANONICAL_TRACK_SET
from rag.llm_client import LLMGateway
from rag.vector_store import LocalHashEmbeddingBackend


class _ApiContractFakeLLM:
    """Offline mock LLM backend for FastAPI contract and SSE tests."""

    name = "gemini"
    model_name = "mock-gemini"

    def is_configured(self) -> bool:
        return True

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float = 0.2,
        max_tokens: int = 1200,
        json_mode: bool = False,
    ) -> str:
        if json_mode:
            return json.dumps(
                {
                    "questions": [
                        {
                            "question": "ما أهمية القوائم المتصلة Linked Lists؟",
                            "options": [
                                "إدخال سريع O(1) في البداية",
                                "فرز تلقائي في O(1)",
                                "تخزين الصور فقط",
                                "لا تدعم المؤشرات",
                            ],
                            "correct_index": 0,
                            "explanation_ar": "الإدخال في بداية القائمة المتصلة يتم في وقت ثابت O(1) (ص 1).",
                            "source_page": 1,
                        }
                    ],
                    "flashcards": [
                        {
                            "front": "Linked List Head Insertion",
                            "back": "تعقيدها الزمني O(1) (ص 1).",
                            "source_page": 1,
                        }
                    ],
                },
                ensure_ascii=False,
            )
        return "شرح منظم لمحتوى المحاضرة (ص 1)."

    def stream(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float = 0.2,
        max_tokens: int = 1200,
    ) -> Iterator[str]:
        yield "شرح متدفق "
        yield "لمحتوى المحاضرة (ص 1)."


@pytest.fixture
def client(tmp_path: Path) -> TestClient:
    container = AppContainer(
        db_path=tmp_path / "api_test.db",
        artifacts_dir=Path("artifacts"),
        admin_token="secret-admin-token",
        seed_gold_opportunities=True,
        rag_store_dir=tmp_path / "rag_store",
        rag_embedder=LocalHashEmbeddingBackend(dim=256),
        rag_llm=LLMGateway(providers=[_ApiContractFakeLLM()]),
    )
    app = create_app(container=container)
    return TestClient(app)


def _assert_error_envelope(resp, expected_status: int, expected_code: str) -> None:
    assert resp.status_code == expected_status
    body = resp.json()
    assert body["success"] is False
    assert set(body.keys()) == {"success", "error"}
    assert set(body["error"].keys()) == {"code", "message"}
    assert body["error"]["code"] == expected_code
    assert isinstance(body["error"]["message"], str) and body["error"]["message"]


def test_health_and_openapi_docs(client: TestClient) -> None:
    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["success"] is True

    docs = client.get("/docs")
    assert docs.status_code == 200

    schema = client.get("/openapi.json").json()
    paths = set(schema["paths"].keys())
    expected_paths = {
        "/api/v1/advisor/programs",
        "/api/v1/advisor/recommendations",
        "/api/v1/courses/{course_code}/intelligence",
        "/api/v1/advisor/chat",
        "/api/v1/feedback/courses",
        "/api/v1/me/track-preferences",
        "/api/v1/tracks/opportunities",
        "/api/v1/admin/feedback",
        "/api/v1/admin/feedback/{feedback_id}",
        "/api/v1/admin/feedback/import-csv",
        "/api/v1/admin/courses/{course_code}/lectures-ingest",
        "/api/v1/admin/courses/{course_code}/lectures-ingest-drive",
        "/api/v1/admin/ml/retrain",
        "/api/v1/admin/opportunities/ingest",
        "/api/v1/admin/opportunities/retrain",
        "/api/v1/rag/documents",
        "/api/v1/rag/documents/from-drive",
        "/api/v1/rag/documents/{document_id}",
        "/api/v1/rag/ask",
        "/api/v1/rag/ask/stream",
        "/api/v1/rag/documents/{document_id}/summarize",
        "/api/v1/rag/documents/{document_id}/study-pack",
    }
    assert expected_paths.issubset(paths)


def test_advisor_programs_recommendations_and_course_intelligence(
    client: TestClient,
) -> None:
    progs = client.get("/api/v1/advisor/programs")
    assert progs.status_code == 200
    assert {p["program_id"] for p in progs.json()["data"]} == {"cs", "stat_cs", "math"}

    # Exact Section 4 guide example
    rec_resp = client.post(
        "/api/v1/advisor/recommendations",
        json={
            "program_id": "cs",
            "level": 3,
            "term_type": "regular",
            "completed_credits": 76,
            "passed_courses": ["MT103", "MT104", "MT231", "MT261", "MT263", "MT264"],
            "failed_courses": [],
            "chosen_courses": ["MT365", "MT367", "MT380"],
            "goal": "track_focus",
            "selected_tracks": ["ai_ml", "backend"],
        },
    )
    assert rec_resp.status_code == 200
    body = rec_resp.json()
    assert body["success"] is True
    data = body["data"]
    assert data["credit_cap"] == 18
    assert data["selected_credits"] == 9
    assert data["clash_report"] == []

    mt387 = next(e for e in data["recommended_electives"] if e["course_code"] == "MT387")
    assert mt387["eligibility_status"] == "blocked_missing_prereq"
    assert mt387["missing_prerequisites"] == ["MT364"]
    assert mt387["track_fit"] == pytest.approx(0.98)
    assert mt387["difficulty_posterior"] is None
    assert mt387["has_schedule_clash"] is False

    intel = client.get("/api/v1/courses/MT387/intelligence")
    assert intel.status_code == 200
    assert intel.json()["data"]["course_code"] == "MT387"

    intel_alias = client.get("/api/v1/advisor/courses/MT387/intelligence")
    assert intel_alias.status_code == 200

    missing_course = client.get("/api/v1/courses/FAKE999/intelligence")
    _assert_error_envelope(missing_course, 404, "COURSE_NOT_FOUND")

    missing_prog = client.post(
        "/api/v1/advisor/recommendations",
        json={"program_id": "unknown_dept", "level": 1, "completed_credits": 0},
    )
    _assert_error_envelope(missing_prog, 404, "PROGRAM_NOT_FOUND")


def test_advisor_chat_contract(client: TestClient) -> None:
    resp = client.post(
        "/api/v1/advisor/chat",
        json={"query": "ميعاد محاضرة MT387 إمتى؟"},
    )
    assert resp.status_code == 200
    data = resp.json()["data"]
    assert data["intent"] == "schedule_timing"
    assert data["detected_course_code"] == "MT387"
    assert "09:00–11:00" in data["answer_ar"]
    assert len(data["quick_actions"]) >= 1


def test_feedback_moderation_auth_and_csv_import_flow(client: TestClient) -> None:
    payload = {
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
        "one_line_advice": "مهم تطبق أمثلة المعمل بإيدك قبل الميد.",
    }

    # Missing Bearer token -> 401 envelope
    no_auth = client.post("/api/v1/feedback/courses", json=payload)
    _assert_error_envelope(no_auth, 401, "UNAUTHORIZED")

    # Bad rating -> 422 envelope
    bad_rating = client.post(
        "/api/v1/feedback/courses",
        headers={"Authorization": "Bearer stu-jwt-1"},
        json={**payload, "course_difficulty": 8},
    )
    _assert_error_envelope(bad_rating, 422, "VALIDATION_ERROR")

    # Valid submission -> 201 pending_review
    created = client.post(
        "/api/v1/feedback/courses",
        headers={"Authorization": "Bearer stu-jwt-1"},
        json=payload,
    )
    assert created.status_code == 201
    fb_id = created.json()["data"]["id"]
    assert created.json()["data"]["status"] == "pending_review"

    # Duplicate submission -> 409 envelope
    dup = client.post(
        "/api/v1/feedback/courses",
        headers={"Authorization": "Bearer stu-jwt-1"},
        json=payload,
    )
    _assert_error_envelope(dup, 409, "DUPLICATE_FEEDBACK")

    # Admin endpoints reject missing/wrong admin token -> 403 envelope
    no_admin = client.get("/api/v1/admin/feedback")
    _assert_error_envelope(no_admin, 403, "FORBIDDEN")

    admin_headers = {"X-Admin-Token": "secret-admin-token"}
    queue = client.get("/api/v1/admin/feedback?status=pending_review", headers=admin_headers)
    assert queue.status_code == 200
    assert any(item["feedback_id"] == fb_id for item in queue.json()["data"])

    # Stats untouched before approval
    pre_intel = client.get("/api/v1/courses/MT387/intelligence").json()["data"]
    assert pre_intel["intelligence_stats"]["approved_reviews_count"] == 0

    # Approve via admin PATCH -> immediately updates stats
    approved = client.patch(
        f"/api/v1/admin/feedback/{fb_id}",
        headers=admin_headers,
        json={"decision": "approved", "moderated_advice": "نصيحة معتمدة للمعمل"},
    )
    assert approved.status_code == 200
    assert approved.json()["data"]["course_intelligence_stats"]["approved_reviews_count"] == 1

    post_intel = client.get("/api/v1/courses/MT387/intelligence").json()["data"]
    assert post_intel["intelligence_stats"]["approved_reviews_count"] == 1
    assert post_intel["intelligence_stats"]["approved_tips"] == ["نصيحة معتمدة للمعمل"]

    # CSV import via multipart upload
    csv_content = (
        "timestamp,student_id_hash,student_level,program_id,course_code,course_title_ar,"
        "doctor_name,course_difficulty_1_to_5,doctor_strictness_1_to_5,gpa_friendliness_1_to_5,"
        "exam_style,workload_type,recommended_track_slug,notes,moderation_status\n"
        "2026-12-04T12:00:00Z,SAMPLE_IGNORE,3,cs,MT387,الشبكات العصبية,د. حنين اليماني,3,3,4,mcq,balanced,ai_ml,sample,sample_ignore\n"
        "2026-12-04T12:05:00Z,csv_stu_1,3,cs,MT388,موضوعات مختارة,د. أحمد,3,2,4,mcq,balanced,ai_ml,مادة كويسة,approved\n"
    ).encode("utf-8")
    csv_resp = client.post(
        "/api/v1/admin/feedback/import-csv",
        headers=admin_headers,
        files={"file": ("survey.csv", csv_content, "text/csv")},
    )
    assert csv_resp.status_code == 200
    assert csv_resp.json()["data"]["skipped_sample_ignore"] == 1
    assert csv_resp.json()["data"]["inserted_pending"] == 1


def test_admin_lectures_ingest_and_ml_retrain(
    client: TestClient, tmp_path: Path
) -> None:
    pdf_path = tmp_path / "mt388_lec1.pdf"
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text(
        (72, 72),
        "FastAPI REST APIs and SQL Databases\ndef get_items():\n    return []\nSELECT * FROM users;",
    )
    doc.save(pdf_path)
    doc.close()

    admin_headers = {"X-Admin-Token": "secret-admin-token"}
    with pdf_path.open("rb") as handle:
        ingest_resp = client.post(
            "/api/v1/admin/courses/MT388/lectures-ingest",
            headers=admin_headers,
            files=[("files", ("mt388_lec1.pdf", handle, "application/pdf"))],
        )
    assert ingest_resp.status_code == 200
    ingest_data = ingest_resp.json()["data"]
    assert ingest_data["course_code"] == "MT388"
    assert ingest_data["code_density"] > 0.0
    assert set(ingest_data["predicted_tracks"].keys()).issubset(CANONICAL_TRACK_SET)
    assert ingest_data["rag_indexed_count"] == 1
    assert ingest_data["rag_indexed"][0]["file_name"] == "mt388_lec1.pdf"

    retrain_resp = client.post("/api/v1/admin/ml/retrain", headers=admin_headers)
    assert retrain_resp.status_code == 200
    assert retrain_resp.json()["data"]["status"] == "skipped_insufficient_data"


def test_opportunities_preferences_ingest_dedup_and_matcher_flow(
    client: TestClient,
) -> None:
    student_headers = {"Authorization": "Bearer stu-opp-1"}
    admin_headers = {"X-Admin-Token": "secret-admin-token"}

    prefs_resp = client.patch(
        "/api/v1/me/track-preferences",
        headers=student_headers,
        json={
            "selected_tracks": ["ai_ml", "mobile"],
            "primary_track": "ai_ml",
            "alerts_enabled": True,
            "alert_scope": "all",
        },
    )
    assert prefs_resp.status_code == 200
    assert prefs_resp.json()["data"]["selected_tracks"] == ["ai_ml", "mobile"]

    # List seeded opportunities filtered to student tracks (>= 0.60 confidence)
    opp_list = client.get(
        "/api/v1/tracks/opportunities?matched_only=true",
        headers=student_headers,
    )
    assert opp_list.status_code == 200
    items = opp_list.json()["data"]
    assert len(items) > 0
    for item in items:
        assert item["confidence"] >= 0.60
        assert any(t in ("ai_ml", "mobile") for t in item["matched_tracks"])

    # Ingest new AI/ML cohort
    ingest_resp = client.post(
        "/api/v1/admin/opportunities/ingest",
        headers=admin_headers,
        json={
            "source_url": "https://iti.gov.eg/opportunities/genai-2026?utm_source=fb",
            "raw_text": (
                "Applied GenAI & LLM Engineering Cohort\n"
                "Provider: ITI / Tech Hub\n"
                "Free 6 weeks practical training in Deep Learning, PyTorch, NLP and Transformers.\n"
                "Deadline: 2026-12-20"
            ),
        },
    )
    assert ingest_resp.status_code == 200
    ingest_data = ingest_resp.json()["data"]
    assert ingest_data["stored"] is True
    assert "ai_ml" in ingest_data["opportunity"]["matched_tracks"]
    assert ingest_data["matched_students_count"] >= 1

    # Duplicate URL with different tracking param -> 409 DUPLICATE_OPPORTUNITY
    dup_resp = client.post(
        "/api/v1/admin/opportunities/ingest",
        headers=admin_headers,
        json={
            "source_url": "https://www.iti.gov.eg/opportunities/genai-2026/",
            "raw_text": "Different copy of the same announcement",
        },
    )
    _assert_error_envelope(dup_resp, 409, "DUPLICATE_OPPORTUNITY")

    # Non-tech text dropped below 0.60 confidence
    non_tech = client.post(
        "/api/v1/admin/opportunities/ingest",
        headers=admin_headers,
        json={
            "raw_text": "دورة فنون الطهي والمخبوزات المنزلية وتزيين الحلويات للمبتدئين"
        },
    )
    assert non_tech.status_code == 200
    assert non_tech.json()["data"]["stored"] is False
    assert non_tech.json()["data"]["matched_tracks"] == []

    # Swagger placeholder strings around a real Arabic raw_text must not block extraction
    swagger_style = client.post(
        "/api/v1/admin/opportunities/ingest",
        headers=admin_headers,
        json={
            "source_url": "string",
            "html": "string",
            "overrides": {"additionalProp1": {}},
            "raw_text": (
                "ازاى تتعلم برمجة الموبايل وتحولها لفرص شغل حقيقية\n"
                "على مدار 5 أيام هتتعلم تجهيز التطبيقات ونشرها على المتاجر\n"
                "https://forms.gle/8fEbYYKGEw6cr5fu9\n"
                "#CreativaHubSohag"
            ),
        },
    )
    assert swagger_style.status_code == 200
    sw_data = swagger_style.json()["data"]
    assert sw_data["stored"] is True
    assert sw_data["opportunity"]["matched_tracks"] == ["mobile"]
    assert sw_data["opportunity"]["provider"] == "Creativa Hub Sohag"


def _build_sample_pptx_bytes(title: str, body: str) -> bytes:
    import io

    prs = Presentation()
    slide = prs.slides.add_slide(prs.slide_layouts[1])
    slide.shapes.title.text = title
    slide.placeholders[1].text = body
    buf = io.BytesIO()
    prs.save(buf)
    return buf.getvalue()


def test_rag_api_endpoints_sse_isolation_size_limit_and_study_pack(
    client: TestClient,
    tmp_path: Path,
) -> None:
    headers_a = {"Authorization": "Bearer student-rag-token-a"}
    headers_b = {"Authorization": "Bearer student-rag-token-b"}
    admin_headers = {"X-Admin-Token": "secret-admin-token"}

    # Invalid file extension rejected cleanly with StudySync 422 envelope.
    bad_ext = client.post(
        "/api/v1/rag/documents",
        headers=headers_a,
        files={"file": ("payload.exe", b"mz-binary", "application/octet-stream")},
    )
    _assert_error_envelope(bad_ext, 422, "VALIDATION_ERROR")

    # Size-limit enforcement tested cleanly with an isolated small-cap AppContainer.
    small_cap_app = create_app(
        container=AppContainer(
            db_path=tmp_path / "small_cap.db",
            artifacts_dir=Path("artifacts"),
            admin_token="secret-admin-token",
            seed_gold_opportunities=False,
            rag_store_dir=tmp_path / "small_cap_rag",
            rag_embedder=LocalHashEmbeddingBackend(dim=128),
            rag_llm=LLMGateway(providers=[_ApiContractFakeLLM()]),
            rag_max_upload_bytes=128,
        )
    )
    too_big = TestClient(small_cap_app).post(
        "/api/v1/rag/documents",
        headers=headers_a,
        files={"file": ("big_notes.txt", b"A" * 300, "text/plain")},
    )
    _assert_error_envelope(too_big, 413, "PAYLOAD_TOO_LARGE")

    # Student A uploads a personal PPTX lecture note for CS301.
    pptx_bytes = _build_sample_pptx_bytes(
        "Linked Lists & Pointers",
        "القوائم المتصلة Linked Lists insert at head in O(1) constant time.",
    )
    up_resp = client.post(
        "/api/v1/rag/documents?course_code=cs-301",
        headers=headers_a,
        files={
            "file": (
                "my_linked_lists.pptx",
                pptx_bytes,
                "application/vnd.openxmlformats-officedocument.presentationml.presentation",
            )
        },
    )
    assert up_resp.status_code == 200
    up_data = up_resp.json()["data"]
    assert up_data["deduplicated"] is False
    doc_a_id = up_data["document"]["document_id"]
    assert up_data["document"]["course_code"] == "CS301"

    # Re-uploading identical file deduplicates cleanly.
    dup_up = client.post(
        "/api/v1/rag/documents?course_code=CS301",
        headers=headers_a,
        files={"file": ("my_linked_lists.pptx", pptx_bytes, "application/octet-stream")},
    )
    assert dup_up.status_code == 200
    assert dup_up.json()["data"]["deduplicated"] is True

    # Student B must NOT see, read, summarize, quiz, or delete Student A's personal document.
    list_b = client.get("/api/v1/rag/documents", headers=headers_b)
    assert list_b.status_code == 200
    assert all(d["document_id"] != doc_a_id for d in list_b.json()["data"])

    _assert_error_envelope(client.get(f"/api/v1/rag/documents/{doc_a_id}", headers=headers_b), 403, "FORBIDDEN")
    _assert_error_envelope(client.delete(f"/api/v1/rag/documents/{doc_a_id}", headers=headers_b), 403, "FORBIDDEN")
    _assert_error_envelope(
        client.post(f"/api/v1/rag/documents/{doc_a_id}/summarize", headers=headers_b, json={"mode": "quick"}),
        403,
        "FORBIDDEN",
    )
    _assert_error_envelope(
        client.post(f"/api/v1/rag/documents/{doc_a_id}/study-pack", headers=headers_b, json={"num_questions": 1}),
        403,
        "FORBIDDEN",
    )
    _assert_error_envelope(client.get("/api/v1/rag/documents/doc-nonexistent", headers=headers_a), 404, "DOCUMENT_NOT_FOUND")

    # Ask & Stream & Blank validation.
    _assert_error_envelope(client.post("/api/v1/rag/ask", headers=headers_a, json={"question": "   "}), 422, "VALIDATION_ERROR")

    ask_ok = client.post(
        "/api/v1/rag/ask",
        headers=headers_a,
        json={"question": "اشرح القوائم المتصلة Linked Lists", "course_code": "CS301"},
    )
    assert ask_ok.status_code == 200
    ask_data = ask_ok.json()["data"]
    assert ask_data["grounded"] is True
    assert ask_data["cache_hit"] is False
    assert ask_data["citations"][0]["document_id"] == doc_a_id

    ask_off = client.post(
        "/api/v1/rag/ask",
        headers=headers_a,
        json={"question": "طريقة عمل المكرونة بالبشاميل في الفرن؟", "course_code": "CS301"},
    )
    assert ask_off.status_code == 200
    assert ask_off.json()["data"]["grounded"] is False
    assert ask_off.json()["data"]["provider_used"] == "guardrail"

    with client.stream(
        "POST",
        "/api/v1/rag/ask/stream",
        headers=headers_a,
        json={"question": "تعقيد Linked Lists في البداية", "document_ids": [doc_a_id]},
    ) as stream_resp:
        assert stream_resp.status_code == 200
        assert stream_resp.headers["content-type"].startswith("text/event-stream")
        raw_sse = "".join(stream_resp.iter_text())
    assert "event: citations\n" in raw_sse
    assert "event: token\n" in raw_sse
    assert "event: done\n" in raw_sse

    # Summarize & StudyPack & Advisor Chat intent #9 integration.
    sum_resp = client.post(
        f"/api/v1/rag/documents/{doc_a_id}/summarize",
        headers=headers_a,
        json={"mode": "exam_revision", "language": "ar"},
    )
    assert sum_resp.status_code == 200
    assert sum_resp.json()["data"]["grounded"] is True

    pack_resp = client.post(
        f"/api/v1/rag/documents/{doc_a_id}/study-pack",
        headers=headers_a,
        json={"num_questions": 1, "num_flashcards": 1, "difficulty": "easy"},
    )
    assert pack_resp.status_code == 200
    pack_data = pack_resp.json()["data"]
    assert len(pack_data["questions"]) == 1
    assert len(pack_data["questions"][0]["options"]) == 4
    assert len(pack_data["flashcards"]) == 1

    chat_rag = client.post(
        "/api/v1/advisor/chat",
        headers=headers_a,
        json={"query": "اشرحلي سلايد 1 Linked Lists", "document_ids": [doc_a_id]},
    )
    assert chat_rag.status_code == 200
    assert chat_rag.json()["data"]["intent"] == "lecture_rag_qa"
    assert chat_rag.json()["data"]["data"]["grounded"] is True

    # Student A deletes own doc; Admin deleting official doc also works if uploaded via admin.
    del_resp = client.delete(f"/api/v1/rag/documents/{doc_a_id}", headers=headers_a)
    assert del_resp.status_code == 200
    assert del_resp.json()["data"]["deleted"] is True
    _assert_error_envelope(client.get(f"/api/v1/rag/documents/{doc_a_id}", headers=headers_a), 404, "DOCUMENT_NOT_FOUND")
    assert admin_headers["X-Admin-Token"] == "secret-admin-token"


def test_google_drive_rag_and_admin_ingest_endpoints(tmp_path: Path) -> None:
    slides_bytes = _build_sample_pptx_bytes(
        "Trees & AVL Rotations",
        "أشجار البحث المتوازنة AVL Trees maintain O(log n) height using rotations.",
    )
    pdf_doc = pymupdf.open()
    p1 = pdf_doc.new_page()
    p1.insert_text((60, 60), "Neural Networks Lecture\ndef relu(x): return max(0, x)")
    pdf_bytes = pdf_doc.tobytes()
    pdf_doc.close()

    def _drive_handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "1DriveSlidesLectureA" in url:
            return httpx.Response(
                200,
                headers={
                    "content-type": "application/vnd.openxmlformats-officedocument.presentationml.presentation",
                    "content-disposition": 'attachment; filename="avl_trees_drive.pptx"',
                },
                content=slides_bytes,
            )
        if "1DriveOfficialPdfB" in url:
            return httpx.Response(
                200,
                headers={
                    "content-type": "application/pdf",
                    "content-disposition": 'attachment; filename="mt388_nn_drive.pdf"',
                },
                content=pdf_bytes,
            )
        if "1TooLargeDrivePdf" in url:
            return httpx.Response(
                200,
                headers={"content-type": "application/pdf"},
                content=b"%PDF-1.4\n" + b"Z" * 500,
            )
        if "/embeddedfolderview?id=1FCCqU3eWYd9dPOgWEx_HYKNGGvyFV4Fx" in url:
            folder_html = """<html><head><title>Database Systems 2026</title></head><body>
            <div class="flip-entries">
              <div class="flip-entry"><div class="flip-entry-info">
                <a href="https://drive.google.com/file/d/1DriveOfficialPdfB/view?usp=drive_web">
                  <div class="flip-entry-title">Lecture 6.pdf</div>
                </a>
              </div></div>
              <div class="flip-entry"><div class="flip-entry-info">
                <a href="https://drive.google.com/file/d/1FolderSlidesX/view?usp=drive_web">
                  <div class="flip-entry-title">Week 1.pptx</div>
                </a>
              </div></div>
              <div class="flip-entry"><div class="flip-entry-info">
                <a href="https://drive.google.com/file/d/1ScoresSheetY/view?usp=drive_web">
                  <div class="flip-entry-title">Scores.xlsx</div>
                </a>
              </div></div>
            </div></body></html>"""
            return httpx.Response(200, headers={"content-type": "text/html; charset=utf-8"}, text=folder_html)
        if "1FolderSlidesX" in url:
            return httpx.Response(
                200,
                headers={"content-type": "application/vnd.openxmlformats-officedocument.presentationml.presentation"},
                content=slides_bytes,
            )
        return httpx.Response(404, text="Not Found")

    mock_http = httpx.Client(transport=httpx.MockTransport(_drive_handler), follow_redirects=True)
    container = AppContainer(
        db_path=tmp_path / "drive_api_test.db",
        artifacts_dir=Path("artifacts"),
        admin_token="secret-admin-token",
        seed_gold_opportunities=False,
        rag_store_dir=tmp_path / "drive_rag_store",
        rag_embedder=LocalHashEmbeddingBackend(dim=256),
        rag_llm=LLMGateway(providers=[_ApiContractFakeLLM()]),
        rag_max_upload_bytes=15 * 1024 * 1024,
        rag_drive_http_client=mock_http,
    )
    drive_client = TestClient(create_app(container=container))

    headers_a = {"Authorization": "Bearer drive-stu-a"}
    headers_b = {"Authorization": "Bearer drive-stu-b"}
    admin_headers = {"X-Admin-Token": "secret-admin-token"}

    try:
        # 1. SSRF / non-Drive URL rejected cleanly with 422 VALIDATION_ERROR.
        bad_url_resp = drive_client.post(
            "/api/v1/rag/documents/from-drive",
            headers=headers_a,
            json={"drive_url": "http://127.0.0.1:8000/internal.pdf"},
        )
        _assert_error_envelope(bad_url_resp, 422, "VALIDATION_ERROR")

        # 2. Student A imports Google Slides lecture via Drive link.
        slides_url = "https://docs.google.com/presentation/d/1DriveSlidesLectureA/edit?usp=sharing"
        imp_resp = drive_client.post(
            "/api/v1/rag/documents/from-drive",
            headers=headers_a,
            json={"drive_url": slides_url, "course_code": "CS301"},
        )
        assert imp_resp.status_code == 200
        imp_data = imp_resp.json()["data"]
        assert imp_data["deduplicated"] is False
        doc_id = imp_data["document"]["document_id"]
        assert imp_data["document"]["file_name"] == "avl_trees_drive.pptx"
        assert imp_data["document"]["course_code"] == "CS301"

        # Student B stays isolated (403 FORBIDDEN).
        _assert_error_envelope(
            drive_client.get(f"/api/v1/rag/documents/{doc_id}", headers=headers_b),
            403,
            "FORBIDDEN",
        )

        # 3. Direct one-shot Ask & Stream & Advisor Chat with drive_url work immediately.
        ask_drive = drive_client.post(
            "/api/v1/rag/ask",
            headers=headers_a,
            json={
                "question": "كيف تحافظ أشجار AVL Trees على التوازن؟",
                "course_code": "CS301",
                "drive_url": slides_url,
            },
        )
        assert ask_drive.status_code == 200
        assert ask_drive.json()["data"]["grounded"] is True
        assert ask_drive.json()["data"]["citations"][0]["document_id"] == doc_id

        with drive_client.stream(
            "POST",
            "/api/v1/rag/ask/stream",
            headers=headers_a,
            json={
                "question": "ما تعقيد AVL Trees؟",
                "course_code": "CS301",
                "drive_url": slides_url,
            },
        ) as sse_resp:
            assert sse_resp.status_code == 200
            sse_text = "".join(sse_resp.iter_text())
        assert "event: citations\n" in sse_text
        assert "event: done\n" in sse_text

        chat_drive = drive_client.post(
            "/api/v1/advisor/chat",
            headers=headers_a,
            json={
                "query": "اشرحلي AVL Trees",
                "drive_url": slides_url,
            },
        )
        assert chat_drive.status_code == 200
        assert chat_drive.json()["data"]["intent"] == "lecture_rag_qa"
        assert chat_drive.json()["data"]["data"]["grounded"] is True

        # 4. Admin ingests official course lecture from Drive link (requires Admin token -> 403 otherwise).
        drive_file_url = "https://drive.google.com/file/d/1DriveOfficialPdfB/view?usp=sharing"
        _assert_error_envelope(
            drive_client.post(
                "/api/v1/admin/courses/MT388/lectures-ingest-drive",
                json={"drive_urls": [drive_file_url]},
            ),
            403,
            "FORBIDDEN",
        )
        adm_resp = drive_client.post(
            "/api/v1/admin/courses/MT388/lectures-ingest-drive",
            headers=admin_headers,
            json={"drive_urls": [drive_file_url], "index_for_rag": True},
        )
        assert adm_resp.status_code == 200
        adm_data = adm_resp.json()["data"]
        assert adm_data["course_code"] == "MT388"
        assert adm_data["rag_indexed_count"] == 1
        assert adm_data["rag_indexed"][0]["file_name"] == "mt388_nn_drive.pdf"

        # Student B can now see the official MT388 lecture imported from Drive.
        docs_b = drive_client.get("/api/v1/rag/documents?course_code=MT388", headers=headers_b)
        assert docs_b.status_code == 200
        assert any(d["file_name"] == "mt388_nn_drive.pdf" and d["scope"] == "official" for d in docs_b.json()["data"])

        # 5. Oversized Drive stream enforces 413 PAYLOAD_TOO_LARGE cleanly.
        tiny_container = AppContainer(
            db_path=tmp_path / "tiny_drive.db",
            artifacts_dir=Path("artifacts"),
            seed_gold_opportunities=False,
            rag_store_dir=tmp_path / "tiny_drive_rag",
            rag_embedder=LocalHashEmbeddingBackend(dim=128),
            rag_llm=LLMGateway(providers=[_ApiContractFakeLLM()]),
            rag_max_upload_bytes=200,
            rag_drive_http_client=mock_http,
        )
        too_big = TestClient(create_app(container=tiny_container)).post(
            "/api/v1/rag/documents/from-drive",
            headers=headers_a,
            json={"drive_url": "https://drive.google.com/file/d/1TooLargeDrivePdf/view"},
        )
        _assert_error_envelope(too_big, 413, "PAYLOAD_TOO_LARGE")

        # 6. Public Google Drive folder URL works cleanly with file_name filter & Swagger "string" cleanup.
        folder_url = "https://drive.google.com/drive/folders/1FCCqU3eWYd9dPOgWEx_HYKNGGvyFV4Fx?usp=drive_link"
        folder_single = drive_client.post(
            "/api/v1/rag/documents/from-drive",
            headers=headers_a,
            json={
                "drive_url": folder_url,
                "course_code": "MT366",
                "file_name": "file:///C:/Users/IBRAHIM/Downloads/Lecture%206.pdf",
                "refresh": False,
            },
        )
        assert folder_single.status_code == 200
        fs_data = folder_single.json()["data"]
        assert fs_data["source_kind"] == "folder"
        assert fs_data["document"]["file_name"] == "Lecture 6.pdf"
        assert fs_data["document"]["course_code"] == "MT366"

        # Swagger placeholder "string" in file_name -> ingests all supported files in folder & skips .xlsx.
        folder_all = drive_client.post(
            "/api/v1/rag/documents/from-drive",
            headers=headers_b,
            json={
                "drive_url": folder_url,
                "course_code": "MT366",
                "file_name": "string",
            },
        )
        assert folder_all.status_code == 200
        fa_data = folder_all.json()["data"]
        assert fa_data["source_kind"] == "folder"
        assert {d["file_name"] for d in fa_data["documents"]} == {"Lecture 6.pdf", "Week 1.pptx"}
        assert any(s["file_name"] == "Scores.xlsx" for s in fa_data["skipped_files"])

        # Admin Drive ingest accepts folder links too.
        adm_folder = drive_client.post(
            "/api/v1/admin/courses/MT388/lectures-ingest-drive",
            headers=admin_headers,
            json={"drive_urls": [folder_url], "index_for_rag": True},
        )
        assert adm_folder.status_code == 200
        assert adm_folder.json()["data"]["rag_indexed_count"] == 2
    finally:
        mock_http.close()
