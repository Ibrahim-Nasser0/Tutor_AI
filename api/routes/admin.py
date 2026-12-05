"""Admin moderation, CSV import, lecture ingestion, ML retrain, and opportunity ingest routes."""

from __future__ import annotations

import shutil
import tempfile
import uuid
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, File, Query, UploadFile

from api.dependencies import (
    ApiDomainError,
    AppContainer,
    get_container,
    verify_admin_access,
)
from api.dto import (
    AdminDriveIngestRequest,
    AdminFeedbackDecisionRequest,
    AdminOpportunityIngestRequest,
    AdminRetrainRequest,
)
from engine.schemas import normalize_course_code
from feedback.csv_importer import CsvFeedbackImporter
from ml.lecture_extractor import extract_course_lecture_profile
from ml.trainer import train_ranker
from opportunities.matcher import ClassifiedOpportunity
from opportunities.trainer import train_opportunity_classifier
from rag.drive_loader import (
    download_google_drive_file,
    list_google_drive_folder_entries,
    parse_google_drive_url,
)

router = APIRouter(
    tags=["Admin & ML Operations"],
    dependencies=[Depends(verify_admin_access)],
)


@router.get("/api/v1/admin/feedback")
def list_admin_feedback(
    status: str | None = Query(default="pending_review"),
    course_code: str | None = Query(default=None),
    limit: int = Query(default=200, ge=1, le=1000),
    container: AppContainer = Depends(get_container),
) -> dict[str, Any]:
    allowed = {"pending_review", "approved", "rejected", "all"}
    if status is not None and status not in allowed:
        raise ApiDomainError(
            422,
            "VALIDATION_ERROR",
            f"Invalid status '{status}'. Allowed: {', '.join(sorted(allowed))}.",
        )
    filter_status = None if status in (None, "all") else status
    records = container.store.list_feedback(
        status=filter_status,  # type: ignore[arg-type]
        course_code=course_code,
        limit=limit,
    )
    return {
        "success": True,
        "data": [r.model_dump() for r in records],
    }


@router.patch("/api/v1/admin/feedback/{feedback_id}")
def moderate_feedback(
    feedback_id: str,
    payload: AdminFeedbackDecisionRequest,
    container: AppContainer = Depends(get_container),
) -> dict[str, Any]:
    if payload.decision == "approved":
        updated = container.store.approve(
            feedback_id, moderated_advice=payload.moderated_advice
        )
    else:
        updated = container.store.reject(
            feedback_id, reason=payload.rejection_reason or ""
        )
    stats = container.store.get_course_stats(updated.course_code)
    return {
        "success": True,
        "data": {
            "feedback": updated.model_dump(),
            "course_intelligence_stats": stats.model_dump(),
        },
    }


@router.post("/api/v1/admin/feedback/import-csv")
def import_feedback_csv(
    file: UploadFile = File(...),
    term_id: str = Query(default="google_form_seed"),
    checkpoint_phase: str = Query(default="finalExam"),
    container: AppContainer = Depends(get_container),
) -> dict[str, Any]:
    raw_bytes = file.file.read()
    try:
        csv_text = raw_bytes.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ApiDomainError(
            400, "BAD_REQUEST", "Uploaded CSV must be UTF-8 encoded."
        ) from exc

    importer = CsvFeedbackImporter(
        store=container.store,
        repo=container.repo,
        default_term_id=term_id,
        default_checkpoint_phase=checkpoint_phase,
    )
    report = importer.import_csv_text(csv_text)
    return {"success": True, "data": report.model_dump()}


def _finalize_course_lecture_ingestion(
    *,
    course_code: str,
    saved_files: list[tuple[Path, str]],
    index_for_rag: bool,
    container: AppContainer,
) -> dict[str, Any]:
    norm_code = normalize_course_code(course_code)
    course = container.repo.get_course(norm_code)
    if course is None:
        raise ApiDomainError(
            404,
            "COURSE_NOT_FOUND",
            f"Course '{course_code}' not found in courses_master.json.",
        )

    profile = extract_course_lecture_profile([p for p, _ in saved_files])
    rag_indexed: list[dict[str, Any]] = []
    rag_warning: str | None = None

    if index_for_rag:
        for saved_path, display_name in saved_files:
            try:
                res = container.rag_store.ingest_file(
                    file_path=saved_path,
                    scope="official",
                    owner_id="admin",
                    course_code=norm_code,
                    display_file_name=display_name,
                    is_admin=True,
                )
                rag_indexed.append(
                    {
                        "document_id": res.document.document_id,
                        "file_name": res.document.file_name,
                        "chunks_count": res.document.chunks_count,
                        "deduplicated": res.deduplicated,
                    }
                )
            except Exception as exc:
                rag_warning = (
                    f"RAG indexing skipped for '{display_name}': {exc.__class__.__name__}"
                )

    clf_input = f"{course.title_ar} {profile.extracted_text}"
    predicted_tracks = container.track_classifier.predict_tracks(clf_input)

    container.store.save_course_prior(
        norm_code,
        prior_difficulty=profile.prior_difficulty,
        prior_gpa_ease=profile.prior_gpa_ease,
    )
    container.store.save_lecture_profile(
        norm_code,
        math_density=profile.math_density,
        code_density=profile.code_density,
        memorization_density=profile.memorization_density,
        topics=profile.topics,
        brief_ar=profile.brief_ar,
        predicted_tracks=predicted_tracks,
    )

    return {
        "success": True,
        "data": {
            "course_code": norm_code,
            "files_processed": profile.files_processed,
            "total_pages_or_slides": profile.total_pages_or_slides,
            "code_density": profile.code_density,
            "math_density": profile.math_density,
            "memorization_density": profile.memorization_density,
            "prior_difficulty": profile.prior_difficulty,
            "prior_gpa_ease": profile.prior_gpa_ease,
            "topics": profile.topics,
            "brief_ar": profile.brief_ar,
            "predicted_tracks": predicted_tracks,
            "rag_indexed": rag_indexed,
            "rag_indexed_count": len(rag_indexed),
            "rag_warning": rag_warning,
        },
    }


@router.post("/api/v1/admin/courses/{course_code}/lectures-ingest")
def ingest_course_lectures(
    course_code: str,
    files: list[UploadFile] = File(...),
    index_for_rag: bool = Query(default=True),
    container: AppContainer = Depends(get_container),
) -> dict[str, Any]:
    norm_code = normalize_course_code(course_code)
    if container.repo.get_course(norm_code) is None:
        raise ApiDomainError(
            404,
            "COURSE_NOT_FOUND",
            f"Course '{course_code}' not found in courses_master.json.",
        )
    if not files:
        raise ApiDomainError(
            400, "BAD_REQUEST", "At least one .pdf or .pptx file is required."
        )

    saved_files: list[tuple[Path, str]] = []
    with tempfile.TemporaryDirectory() as tmp_dir:
        for upload in files:
            orig_name = Path(upload.filename or "lecture.pdf").name
            suffix = Path(orig_name).suffix.lower()
            if suffix not in {".pdf", ".pptx", ".txt"}:
                raise ApiDomainError(
                    422,
                    "VALIDATION_ERROR",
                    f"Unsupported lecture file type '{suffix}'. Allowed: .pdf, .pptx.",
                )
            dest = Path(tmp_dir) / orig_name
            with dest.open("wb") as out:
                shutil.copyfileobj(upload.file, out)
            saved_files.append((dest, orig_name))

        return _finalize_course_lecture_ingestion(
            course_code=norm_code,
            saved_files=saved_files,
            index_for_rag=index_for_rag,
            container=container,
        )


@router.post("/api/v1/admin/courses/{course_code}/lectures-ingest-drive")
def ingest_course_lectures_from_drive(
    course_code: str,
    payload: AdminDriveIngestRequest,
    container: AppContainer = Depends(get_container),
) -> dict[str, Any]:
    """Download official course lectures from Google Drive URLs, extract priors, and index for RAG."""
    norm_code = normalize_course_code(course_code)
    if container.repo.get_course(norm_code) is None:
        raise ApiDomainError(
            404,
            "COURSE_NOT_FOUND",
            f"Course '{course_code}' not found in courses_master.json.",
        )

    saved_files: list[tuple[Path, str]] = []
    with tempfile.TemporaryDirectory() as tmp_dir:
        file_counter = 0
        for drive_url in payload.drive_urls:
            parsed_res = parse_google_drive_url(drive_url)
            if parsed_res.resource_kind == "folder":
                listing = list_google_drive_folder_entries(
                    drive_url,
                    http_client=container.rag_drive_http_client,
                )
                for entry in listing.entries:
                    dl_dir = Path(tmp_dir) / f"item_{file_counter}"
                    file_counter += 1
                    downloaded = download_google_drive_file(
                        entry.share_url,
                        dl_dir,
                        override_file_name=entry.title,
                        max_bytes=container.rag_max_upload_bytes,
                        http_client=container.rag_drive_http_client,
                    )
                    saved_files.append((downloaded.file_path, downloaded.file_name))
            else:
                dl_dir = Path(tmp_dir) / f"item_{file_counter}"
                file_counter += 1
                downloaded = download_google_drive_file(
                    drive_url,
                    dl_dir,
                    max_bytes=container.rag_max_upload_bytes,
                    http_client=container.rag_drive_http_client,
                )
                saved_files.append((downloaded.file_path, downloaded.file_name))

        return _finalize_course_lecture_ingestion(
            course_code=norm_code,
            saved_files=saved_files,
            index_for_rag=payload.index_for_rag,
            container=container,
        )


@router.post("/api/v1/admin/ml/retrain")
def retrain_academic_ranker(
    payload: AdminRetrainRequest | None = None,
    container: AppContainer = Depends(get_container),
) -> dict[str, Any]:
    req = payload or AdminRetrainRequest()
    report = train_ranker(
        store=container.store,
        repo=container.repo,
        output_path=container.ranker_path,
        min_approved_rows=req.min_approved_rows,
        model_type=req.model_type,
    )
    if report.promoted:
        container.recommender.reload_ranker()
    return {"success": True, "data": report.model_dump()}


def _clean_optional_field(val: str | None) -> str | None:
    if val is None:
        return None
    stripped = val.strip()
    if not stripped or stripped.lower() == "string":
        return None
    return stripped


@router.post("/api/v1/admin/opportunities/ingest")
def ingest_opportunity(
    payload: AdminOpportunityIngestRequest,
    container: AppContainer = Depends(get_container),
) -> dict[str, Any]:
    source_url = _clean_optional_field(payload.source_url)
    raw_text = _clean_optional_field(payload.raw_text)
    html = _clean_optional_field(payload.html)
    overrides = (
        {
            k: v
            for k, v in payload.overrides.items()
            if k != "additionalProp1"
        }
        if payload.overrides
        else None
    ) or None

    if not raw_text and not html and not source_url:
        raise ApiDomainError(
            422,
            "VALIDATION_ERROR",
            "Provide at least one of source_url, html, or raw_text.",
        )

    if html:
        extracted = container.opp_extractor.extract_from_html(
            html, source_url=source_url, overrides=overrides
        )
    elif raw_text:
        extracted = container.opp_extractor.extract_from_text(
            raw_text, source_url=source_url, overrides=overrides
        )
    else:
        assert source_url is not None
        try:
            extracted = container.opp_extractor.extract_from_url(
                source_url, overrides=overrides
            )
        except Exception as exc:
            raise ApiDomainError(
                400,
                "OPPORTUNITY_FETCH_FAILED",
                f"Failed to fetch source_url: {exc}",
            ) from exc

    existing = container.list_opportunity_records_for_dedup()
    dup = container.opp_deduplicator.find_duplicate(extracted, existing)
    if dup is not None:
        raise ApiDomainError(
            409,
            "DUPLICATE_OPPORTUNITY",
            f"Opportunity duplicates existing record '{dup.matched_id}' ({dup.reason}, sim={dup.similarity}).",
        )

    clf_text = f"{extracted.title} {extracted.provider} {extracted.raw_text}".strip()
    matched_tracks, confidence, track_scores = container.opp_classifier.predict(clf_text)

    if not matched_tracks or confidence < 0.60:
        return {
            "success": True,
            "data": {
                "stored": False,
                "reason": "confidence_below_threshold",
                "confidence": confidence,
                "matched_tracks": [],
            },
        }

    opp = ClassifiedOpportunity(
        id=f"opp-{uuid.uuid4().hex[:8]}",
        title=extracted.title,
        provider=extracted.provider,
        duration=extracted.duration,
        kind=extracted.kind,
        level=extracted.level,
        source_url=extracted.source_url,
        deadline=extracted.deadline,
        is_free=extracted.is_free,
        matched_tracks=matched_tracks,
        track_scores=track_scores,
        confidence=confidence,
    )
    container.save_opportunity(opp, raw_text=extracted.raw_text)

    all_prefs = container.list_all_student_preferences()
    targets = container.opp_matcher.find_students_to_notify(opp, all_prefs)

    return {
        "success": True,
        "data": {
            "stored": True,
            "opportunity": opp.model_dump(),
            "matched_students_count": len(targets),
            "fcm_target_student_ids": [t.student_id for t in targets],
        },
    }


@router.post("/api/v1/admin/opportunities/retrain")
def retrain_opportunities_model(
    container: AppContainer = Depends(get_container),
) -> dict[str, Any]:
    report = train_opportunity_classifier(
        opp_dir=container.opportunities_dir,
        output_path=container.opp_clf_path,
    )
    container.reload_opportunity_classifier()
    return {"success": True, "data": report.model_dump()}
