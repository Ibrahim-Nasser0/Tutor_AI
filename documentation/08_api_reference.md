# FastAPI Application & REST Reference (`api/`)

> **Responsibility**: Wires Phase 1 and Phase 2 services inside `AppContainer` ([api/dependencies.py](../api/dependencies.py)), enforces authentication & StudySync standard JSON error envelopes ([api/main.py](../api/main.py)), and exposes 23 HTTP/SSE endpoints across 6 modular routers.

---

## 1. Service Container & Auth (`api/dependencies.py`)

`AppContainer` initializes shared singletons cleanly and derives an isolated `rag_store` beside custom `db_path` directories during tests:
- Core: `repo` (`DatasetRepository`), `store` (`ModerationStore`), `aggregator` (`BayesianAggregator`), `clash_detector` (`ClashDetector`), `rule_engine` (`AcademicRuleEngine`), `recommender` (`CourseRecommender`), `track_classifier` (`TrackMultiLabelClassifier`).
- Opportunities: `opp_extractor`, `opp_deduplicator`, `opp_matcher`, `opp_classifier`.
- RAG: `rag_store` (`HybridLectureStore`), `rag_llm` (`LLMGateway`), `rag_pipeline` (`RagPipeline`), `study_pack_generator` (`StudyPackGenerator`).
- Chat: `intent_router` (`GuidedIntentRouter` linked with `rag_pipeline`).

### Authentication Helpers
- `resolve_student_identity(authorization=Header(None), explicit_hash=None, require_auth=False)`: Hashes Bearer tokens cleanly to `stu_<sha256[:20]>`; raises `401 UNAUTHORIZED` on malformed `Authorization` headers or when `require_auth=True` and unauthenticated.
- `verify_admin_access(...)`: When `STUDYSYNC_ADMIN_TOKEN` is configured, requires matching `X-Admin-Token` or `Authorization: Bearer <token>` on `/api/v1/admin/*` (`403 FORBIDDEN` otherwise).

---

## 2. Standard Error Contract (`api/main.py`)

All errors follow StudySync's envelope:
```json
{
  "success": false,
  "error": {
    "code": "ERROR_CODE",
    "message": "Human-readable description."
  }
}
```

Registered domain handlers cover:
- `401 UNAUTHORIZED` (`extract_bearer_token` / missing feedback auth)
- `403 FORBIDDEN` (`verify_admin_access`, `RagPermissionError`)
- `404 PROGRAM_NOT_FOUND` / `COURSE_NOT_FOUND` / `FEEDBACK_NOT_FOUND` / `DOCUMENT_NOT_FOUND`
- `409 DUPLICATE_FEEDBACK` / `DUPLICATE_OPPORTUNITY`
- `413 PAYLOAD_TOO_LARGE` (`> 15 MB` upload)
- `422 VALIDATION_ERROR` (`RequestValidationError`, `FeedbackValidationError`, `RagValidationError`)
- `429 RAG_QUOTA_EXCEEDED` (`> 20` personal student uploads)
- `500 INTERNAL_SERVER_ERROR`
- `502 DRIVE_FETCH_FAILED` (`RagExternalFetchError` on Google Drive network/HTTP 5xx errors)

---

## 3. Complete Endpoints & Examples

### Advisor & Intelligence (`api/routes/advisor.py`)
- `GET /health`: Service probe (`{"success": true, "data": {"status": "ok", "service": "studysync-tutor-ai"}}`).
- `GET /api/v1/advisor/programs`: Lists `cs`, `stat_cs`, `math` plans and group quotas.
- `POST /api/v1/advisor/recommendations?use_learned_ranker=false`: Body `StudentContext`; returns `RecommendationsDataDTO`.
- `GET /api/v1/courses/{course_code}/intelligence?program_id=...`: Returns merged prerequisites, Bayesian ratings, lecture priors, tracks, and S2 schedules (`alias /api/v1/advisor/courses/{course_code}/intelligence` kept hidden from OpenAPI schema).

### Guided Advisor Chat (`api/routes/chat.py`)
- `POST /api/v1/advisor/chat`: Body `ChatRequest` (`query` / `message`, optional `student`, `document_ids`, `drive_url`, `language`). Routes intents `1–8` deterministically and intent `9` (`lecture_rag_qa`) to `rag_pipeline` (auto-ingesting `drive_url` into student's personal store if provided).

### Feedback & Preferences & Opportunities (`api/routes/feedback.py`, `api/routes/opportunities.py`)
- `POST /api/v1/feedback/courses` *(201 Created)*: Requires Bearer token or `student_id_hash`; inserts into `pending_review`.
- `PATCH /api/v1/me/track-preferences`: Saves `selected_tracks`, `primary_track`, `alerts_enabled`, `alert_scope`.
- `GET /api/v1/tracks/opportunities?track=...&matched_only=false`: Lists stored opportunities (`confidence >= 0.60`).

### Lecture RAG Tutor (`api/routes/rag.py`)
- `POST /api/v1/rag/documents?course_code=...`: Multipart `.pdf`/`.pptx`/`.txt`/`.md` personal upload (`<= 15 MB`). Streams bytes to disk while checking size before indexing.
- `POST /api/v1/rag/documents/from-drive`: Body `RagDriveIngestRequest` (`drive_url` file or public folder URL, optional `course_code`, optional `file_name` to filter one file from a folder, `refresh`). Downloads & indexes as `personal` (`<= 15 MB`), skipping non-lecture extensions (e.g. `.xlsx`) inside folders.
- `GET /api/v1/rag/documents?course_code=...&scope=official|personal`: Lists authorized docs.
- `GET /api/v1/rag/documents/{document_id}`: Metadata for authorized doc (`403`/`404`).
- `DELETE /api/v1/rag/documents/{document_id}`: Deletes personal upload (or official upload if `X-Admin-Token` matches `admin_token`).
- `POST /api/v1/rag/ask`: Body `RagAskRequest` (`question`, optional `course_code`, `document_ids`, `drive_url`, `language`, `top_k`).
- `POST /api/v1/rag/ask/stream`: Returns `StreamingResponse(media_type="text/event-stream")` emitting `event: citations`, `event: token`, `event: done` (supports optional `drive_url`).
- `POST /api/v1/rag/documents/{document_id}/summarize`: Body `RagSummarizeRequest` (`mode`, `language`).
- `POST /api/v1/rag/documents/{document_id}/study-pack`: Body `RagStudyPackRequest` (`num_questions`, `num_flashcards`, `difficulty`, `language`).

### Admin & ML Operations (`api/routes/admin.py`)
- `GET /api/v1/admin/feedback?status=pending_review&course_code=...&limit=200`
- `PATCH /api/v1/admin/feedback/{feedback_id}`: Body `AdminFeedbackDecisionRequest` (`decision="approved"|"rejected"`, optional `moderated_advice` / `rejection_reason`).
- `POST /api/v1/admin/feedback/import-csv?term_id=...&checkpoint_phase=finalExam`: Imports survey CSV into `pending_review`.
- `POST /api/v1/admin/courses/{course_code}/lectures-ingest?index_for_rag=true`: Extracts syllabus priors/tracks AND indexes official lectures into `rag_store` when `index_for_rag=true`.
- `POST /api/v1/admin/courses/{course_code}/lectures-ingest-drive`: Body `AdminDriveIngestRequest` (`drive_urls`, `index_for_rag=true`); downloads official lectures from public Google Drive links, updates course priors, and indexes them as `scope="official"`.
- `POST /api/v1/admin/ml/retrain`: Body `AdminRetrainRequest` (`min_approved_rows`, `model_type="ridge"|"gbr"`).
- `POST /api/v1/admin/opportunities/ingest`: Body `AdminOpportunityIngestRequest` (`source_url`, `raw_text`, `html`, `overrides`). Returns `409 DUPLICATE_OPPORTUNITY` on duplicates or `{stored: false, reason: "confidence_below_threshold"}` below `0.60`.
- `POST /api/v1/admin/opportunities/retrain`: Retrains `OpportunityTrackClassifier` and hot-reloads it in `AppContainer`.
