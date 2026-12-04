"""FastAPI contract, OpenAPI, error-envelope, and end-to-end integration tests."""

from __future__ import annotations

from pathlib import Path

import pymupdf
import pytest
from fastapi.testclient import TestClient

from api.dependencies import AppContainer
from api.main import create_app
from ml.track_taxonomy import CANONICAL_TRACK_SET


@pytest.fixture
def client(tmp_path: Path) -> TestClient:
    container = AppContainer(
        db_path=tmp_path / "api_test.db",
        artifacts_dir=Path("artifacts"),
        admin_token="secret-admin-token",
        seed_gold_opportunities=True,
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
        "/api/v1/admin/ml/retrain",
        "/api/v1/admin/opportunities/ingest",
        "/api/v1/admin/opportunities/retrain",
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
