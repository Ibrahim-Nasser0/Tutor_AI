# StudySync Tutor AI — Academic Advisor, ML Ranker & Bilingual Lecture RAG

> **One-liner**: Hybrid AI backend for **Suez Canal University — Faculty of Science (Credit Hours)** combining a **100% deterministic academic bylaw & timetable clash engine** (Phase 1) with a **CPU-friendly bilingual Arabic/English Lecture RAG Tutor** supporting page citations, SSE streaming, Map-Reduce summarization, and structured MCQ/Flashcard generation (Phase 2).

> **Deep-Dive Module Docs**: Browse per-module architecture, formulas, and code references in [documentation/README.md](documentation/README.md).

---

## Core Features

| Module | What It Does | Implementation |
|---|---|---|
| **Academic Rule Engine** | Enforces credit caps (`146` total, `21`/`24`/`9` Summer), single vs. multi-prereq exceptions, graduation co-requisites, and elective quotas (`FACOP`, `UNOP`, `COOP4`) | 100% Deterministic Logic (`engine/rule_engine.py`) |
| **Clash-Free Schedule Solver** | Detects day/hour overlaps (`09:00–18:00`) across `cs`, `stat_cs`, and `math` S2 schedules and finds clash-free elective bundles | Interval Overlap Solver (`engine/clash_detector.py`) |
| **Self-Improving Recommender** | Ranks electives by `gpa_boost`, `track_focus`, or `balanced`, decoupling course difficulty from instructor strictness | Cold-Start Priors + Admin-Approved Bayesian Smoothing + Ranker (`ml/recommender.py`) |
| **Guided Advisor Chat (9 Intents)** | Answers 8 deterministic advisor intents (`bylaw_faq`, `exam_conduct`, `schedule_timing`, `prereq_eligibility`, `course_brief`, `easiest_electives`, `track_course_fit`, `career_track_advice`) + routes lecture explanations to the 9th intent (`lecture_rag_qa`) | Arabic Normalizer + Hybrid Router (`chat/intent_router.py`) |
| **Bilingual Lecture RAG Tutor** | Ingests `.pdf`, `.pptx` (text, tables, speaker notes), `.txt`, `.md`; runs hybrid **ChromaDB (`FastEmbed ONNX`) + BM25 RRF** search with SQLite `rag_cache`, strict tenant isolation, `<lecture_context>` injection defense, and `Gemini -> Groq -> OpenRouter -> Extractive` fallback | Modular Pipeline (`rag/chunker.py`, `rag/vector_store.py`, `rag/llm_client.py`, `rag/pipeline.py`, `rag/quiz_generator.py`) |
| **Career Opportunity Classifier** | Extracts text/HTML posts, deduplicates URLs & near-duplicate content, classifies into StudySync's **15 canonical career tracks**, and matches student alert preferences | Multi-Label Classifier (`opportunities/classifier.py`, `opportunities/deduplicator.py`) |
| **Admin Moderation Gate** | Holds student feedback & Google Form CSV imports in `pending_review` until Admin approval before updating course posteriors or retraining models | SQLite Queue (`feedback/moderation_store.py`) |

---

## Quick Start (< 5 Minutes)

### 1. Create Environment & Install Dependencies (Windows PowerShell)
```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 2. Configure Environment (`.env`)
Create a `.env` file in the project root (automatically loaded by `config/settings.py`):
```dotenv
# LLM Providers for Lecture RAG (Phase 2)
GEMINI_API_KEY=your_gemini_key_here
GROQ_API_KEY=your_groq_key_here
OPENROUTER_API_KEY=your_openrouter_key_here

# Optional Admin API protection
STUDYSYNC_ADMIN_TOKEN=your_secret_admin_token
```
> Only configure the keys you use; if all external LLM providers are unavailable or rate-limited (`429`), the RAG pipeline automatically falls back cleanly to deterministic **extractive** answers and quizzes with page citations.

### 3. Validate Canonical Datasets & Run Tests
```powershell
.\.venv\Scripts\python.exe dataset/scripts/validate_dataset.py
.\.venv\Scripts\python.exe -m pytest -v
```
Expected baseline:
- `DATASET VALIDATION PASSED!` (`124` master courses, `180` S2 schedule sessions, `15` exam conduct rules, `44` gold + `1,364` silver opportunity samples).
- `63 passed` across unit, pipeline, and FastAPI contract tests (tests run offline using `LocalHashEmbeddingBackend`, `httpx.MockTransport`, and mock LLM adapters).

### 4. Start the FastAPI Server
```powershell
.\.venv\Scripts\python.exe -m uvicorn api.main:app --reload
```
Open Swagger UI at **http://127.0.0.1:8000/docs** (or health probe at **http://127.0.0.1:8000/health**).
> On the very first real online RAG upload/query using `FastEmbedBackend`, `fastembed` downloads and caches `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` (`~0.22 GB`, 384-dim multilingual ONNX model) automatically.

---

## Configuration

| Environment Variable | Default | Purpose |
|---|---|---|
| `GEMINI_API_KEY` | *(unset)* | Primary LLM provider (`gemini-2.5-flash` via `google-genai`) |
| `GROQ_API_KEY` | *(unset)* | First fallback LLM provider (`llama-3.3-70b-versatile` via `groq`) |
| `OPENROUTER_API_KEY` | *(unset)* | Secondary fallback LLM provider via OpenRouter HTTP API |
| `GEMINI_MODEL` | `gemini-2.5-flash` | Override primary Gemini model ID |
| `GROQ_MODEL` | `llama-3.3-70b-versatile` | Override Groq fallback model ID |
| `OPENROUTER_MODEL` | `openrouter/free` | Override OpenRouter fallback model ID |
| `RAG_LLM_TIMEOUT_SECONDS` | `30.0` | Timeout in seconds for Groq/OpenRouter HTTP calls |
| `STUDYSYNC_RAG_STORE_DIR` | `./rag_store` | Directory holding `rag_meta.db` (SQLite) and `chroma/` vectors |
| `STUDYSYNC_RAG_EMBED_MODEL` | `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` | FastEmbed ONNX multilingual embedding model |
| `STUDYSYNC_ADMIN_TOKEN` | *(unset)* | Token checked via `X-Admin-Token` or Bearer auth on `/api/v1/admin/*` |
| `STUDYSYNC_DB_PATH` | `./tutor_feedback.db` | SQLite database for moderation, stats, priors, preferences & opportunities |
| `STUDYSYNC_DATASET_DIR` | `./dataset/canonical` | Canonical bylaw, courses, plans, FAQs & schedule JSON directory |
| `STUDYSYNC_OPPORTUNITIES_DATASET_DIR` | `./dataset/opportunities` | Seed & silver datasets for external track opportunities |
| `STUDYSYNC_SURVEYS_DIR` | `./dataset/surveys` | Google Form guides & survey CSV templates |
| `STUDYSYNC_ARTIFACTS_DIR` | `./artifacts` | Persisted `.joblib` ML models (`track_classifier.joblib`, `opportunity_classifier.joblib`, optional `ranker.joblib`) |

Additional RAG safeguards configured in [config/settings.py](config/settings.py):
- Max upload size: **`15 MB`** (`rag_max_upload_bytes`)
- Max personal uploads per student: **`20` documents** (`rag_max_personal_docs_per_student`)
- Hierarchical Map-Reduce threshold: triggered automatically above **`25` pages/chunks** (`RagPipeline.map_reduce_page_threshold`)

---

## API Reference

### Authentication & Tenant Isolation
- **Student Routes**: Pass `Authorization: Bearer <token>`. The token is SHA-256 hashed deterministically to `stu_<hash20>`.
  - `POST /api/v1/feedback/courses` requires either `Authorization: Bearer <token>` or `student_id_hash` (`401 UNAUTHORIZED` if missing).
  - `PATCH /api/v1/me/track-preferences` and `/api/v1/rag/*` isolate data strictly per resolved student ID (defaulting to `"me"` if unauthenticated). Student A can read `official` lectures and **only** Student A's `personal` uploads (`403 FORBIDDEN` on Student B's personal documents).
- **Admin Routes (`/api/v1/admin/*`)**: When `STUDYSYNC_ADMIN_TOKEN` is set, requests must supply a matching `X-Admin-Token` or `Authorization: Bearer <token>` header (`403 FORBIDDEN` otherwise).

### Endpoints Overview

| Group | Method & Path | Description |
|---|---|---|
| **Health** | `GET /health` | Service health check |
| **Advisor** | `GET /api/v1/advisor/programs` | List academic programs (`cs`, `stat_cs`, `math`), group quotas & coverage |
| **Advisor** | `POST /api/v1/advisor/recommendations` | Eligible courses, credit cap checks, clash report & ranked electives (`?use_learned_ranker=false`) |
| **Advisor** | `GET /api/v1/courses/{course_code}/intelligence` | Course stats, prerequisites, approved tips, lecture priors & S2 schedules (`?program_id=cs`) |
| **Chat** | `POST /api/v1/advisor/chat` | Bilingual 9-intent router (`query`/`message`, optional `student`, `document_ids`, `language`) |
| **Feedback** | `POST /api/v1/feedback/courses` | Submit course review into `pending_review` moderation queue (`201 Created`) |
| **Opportunities** | `PATCH /api/v1/me/track-preferences` | Save student track selections and alert scope |
| **Opportunities** | `GET /api/v1/tracks/opportunities` | List classified opportunities (`?track=ai_ml` or `?matched_only=true`) |
| **Lecture RAG** | `POST /api/v1/rag/documents` | Upload personal `.pdf`/`.pptx`/`.txt`/`.md` lecture (`?course_code=CS301`) |
| **Lecture RAG** | `POST /api/v1/rag/documents` | Upload personal `.pdf`/`.pptx`/`.txt`/`.md` lecture (`?course_code=CS301`) |
| **Lecture RAG** | `POST /api/v1/rag/documents/from-drive` | Download & index public Google Drive file, Slides, Docs, or public Folder (`file_name` filters folder or omitted indexes all lectures) |
| **Lecture RAG** | `GET /api/v1/rag/documents` | List authorized `official` + requester's `personal` documents (`?course_code=...&scope=...`) |
| **Lecture RAG** | `GET /api/v1/rag/documents/{document_id}` | Fetch authorized lecture document metadata |
| **Lecture RAG** | `DELETE /api/v1/rag/documents/{document_id}` | Delete student's own personal upload (or official lecture with valid `X-Admin-Token`) |
| **Lecture RAG** | `POST /api/v1/rag/ask` | Grounded Q&A (supports optional one-shot `drive_url`) with page citations & caching |
| **Lecture RAG** | `POST /api/v1/rag/ask/stream` | `text/event-stream` SSE streaming (`citations` -> `token` -> `done`, optional `drive_url`) |
| **Lecture RAG** | `POST /api/v1/rag/documents/{document_id}/summarize` | Cached lecture summary (`mode`: `"quick" \| "detailed" \| "exam_revision"`) |
| **Lecture RAG** | `POST /api/v1/rag/documents/{document_id}/study-pack` | Structured 4-choice MCQs + Flashcards (`num_questions`, `num_flashcards`, `difficulty`) |
| **Admin** | `GET /api/v1/admin/feedback` | List feedback queue (`?status=pending_review\|approved\|rejected\|all`) |
| **Admin** | `PATCH /api/v1/admin/feedback/{feedback_id}` | Approve or reject feedback and recompute Bayesian posteriors |
| **Admin** | `POST /api/v1/admin/feedback/import-csv` | Bulk import Google Sheet feedback CSV (ignores `sample_ignore`, enforces `pending_review`) |
| **Admin** | `POST /api/v1/admin/courses/{course_code}/lectures-ingest` | Extract syllabus priors/topics and index official lectures into RAG (`?index_for_rag=true`) |
| **Admin** | `POST /api/v1/admin/courses/{course_code}/lectures-ingest-drive` | Ingest official course lectures directly from public Google Drive links |
| **Admin** | `POST /api/v1/admin/ml/retrain` | Retrain personalized course ranker (promoted only if rows >= threshold & NDCG@5 gate passes) |
| **Admin** | `POST /api/v1/admin/opportunities/ingest` | Extract, deduplicate (`409` on duplicate), and classify external opportunity (`raw_text`/`html`/`source_url`) |
| **Admin** | `POST /api/v1/admin/opportunities/retrain` | Retrain the 15-track external opportunities classifier |

---

### Request & Response Examples

#### 1. Grounded Lecture Q&A (`POST /api/v1/rag/ask`)
```bash
curl -X POST "http://127.0.0.1:8000/api/v1/rag/ask" \
  -H "Authorization: Bearer student-token-123" \
  -H "Content-Type: application/json" \
  -d '{
    "question": "اشرحلي خوارزمية البحث الثنائي من السلايدات",
    "course_code": "CS301",
    "language": "ar",
    "top_k": 5
  }'
```
Response:
```json
{
  "success": true,
  "data": {
    "answer_ar": "خوارزمية Binary Search تعمل فقط على المصفوفات المرتبة بتعقيد O(log n) (ص 2).",
    "citations": [
      {
        "document_id": "doc-a1b2c3d4e5f6",
        "file_name": "cs301_week2.pptx",
        "course_code": "CS301",
        "page_or_slide_num": 2,
        "section_title": "2. Binary Search",
        "snippet": "Binary Search runs in O(log n) on sorted arrays...",
        "score": 0.032787
      }
    ],
    "provider_used": "gemini",
    "cache_hit": false,
    "grounded": true
  }
}
```

#### 2. Streaming Lecture Q&A (`POST /api/v1/rag/ask/stream`)
Emits Server-Sent Events (`text/event-stream`) formatted cleanly for Flutter / web clients:
```text
event: citations
data: {"citations": [{"document_id": "doc-a1b2c3d4e5f6", "page_or_slide_num": 2, ...}], "grounded": true}

event: token
data: {"text": "خوارزمية البحث الثنائي "}

event: done
data: {"answer_ar": "...", "provider_used": "gemini", "cache_hit": false, "grounded": true}
```

#### 3. Academic Advising Recommendation (`POST /api/v1/advisor/recommendations`)
```bash
curl -X POST "http://127.0.0.1:8000/api/v1/advisor/recommendations" \
  -H "Content-Type: application/json" \
  -d '{
    "program_id": "cs",
    "level": 3,
    "term_type": "regular",
    "completed_credits": 76,
    "passed_courses": ["MT103", "MT104", "MT231", "MT261", "MT263", "MT264"],
    "chosen_courses": ["MT365", "MT367", "MT380"],
    "goal": "track_focus",
    "selected_tracks": ["ai_ml", "backend"]
  }'
```

---

### Standard Error Handling

Every API failure returns a consistent StudySync error envelope:
```json
{
  "success": false,
  "error": {
    "code": "FORBIDDEN",
    "message": "Requester 'stu_...' cannot access document 'doc-...'."
  }
}
```

| HTTP Status | Error `code` | Common Triggers |
|---|---|---|
| `400` | `BAD_REQUEST` / `OPPORTUNITY_FETCH_FAILED` / `RAG_STORE_ERROR` | Invalid UTF-8 CSV, empty multipart files, unreachable `source_url` |
| `401` | `UNAUTHORIZED` | Malformed `Authorization: Bearer` header or missing auth on feedback submit |
| `403` | `FORBIDDEN` | Invalid/missing `X-Admin-Token`, non-admin uploading `official` doc, Student A accessing/deleting Student B's personal file |
| `404` | `COURSE_NOT_FOUND` / `PROGRAM_NOT_FOUND` / `FEEDBACK_NOT_FOUND` / `DOCUMENT_NOT_FOUND` | Unknown course code, unknown program ID, nonexistent feedback or RAG document ID |
| `409` | `DUPLICATE_FEEDBACK` / `DUPLICATE_OPPORTUNITY` | Duplicate `(student, course, term, phase)` review or duplicate opportunity URL/content |
| `413` | `PAYLOAD_TOO_LARGE` | Uploaded RAG lecture exceeds `15 MB` limit |
| `422` | `VALIDATION_ERROR` | Invalid fields, blank RAG query, unsupported file extension, image-only empty PDF |
| `429` | `RAG_QUOTA_EXCEEDED` | Student reached the `20` personal uploaded lecture limit |
| `500` | `INTERNAL_SERVER_ERROR` | Unhandled server exception |
| `502` | `DRIVE_FETCH_FAILED` | Upstream HTTP failure/timeout reaching Google Drive |

---

## Project Structure

```text
Tutor AI/
├── README.md
├── requirements.txt
├── pytest.ini
├── docs/
│   ├── AI_MODEL_IMPLEMENTATION_GUIDE.md   # Phase 1 blueprint, ML math & REST contract
│   └── StudySync_Tutor_AI_Summary.pdf
├── documentation/                         # Detailed module-by-module markdown documentation
│   ├── README.md                          # Index, Mermaid architecture diagram & ADRs
│   ├── 01_config_and_dataset.md
│   ├── 02_academic_rule_engine.md
│   ├── 03_ml_recommender_and_tracks.md
│   ├── 04_feedback_moderation.md
│   ├── 05_advisor_chat_router.md
│   ├── 06_opportunities_pipeline.md
│   ├── 07_lecture_rag_system.md
│   └── 08_api_reference.md
├── config/
│   └── settings.py                        # Runtime settings, .env loader, Bayesian & RAG limits
├── dataset/
│   ├── canonical/                         # Bylaw, master courses, exam rules, FAQs, plans & S2 schedules
│   ├── opportunities/                     # Seed & silver datasets + track skill lexicon
│   ├── surveys/                           # Google Form guide & CSV import templates
│   └── scripts/                           # Dataset build & validation scripts
├── engine/                                # 100% deterministic academic rule & timetable solver
│   ├── schemas.py
│   ├── dataset_loader.py
│   ├── rule_engine.py
│   └── clash_detector.py
├── ml/                                    # Priors, Bayesian smoothing, track classification & ranker
│   ├── track_taxonomy.py
│   ├── text_utils.py
│   ├── lecture_extractor.py
│   ├── track_classifier.py
│   ├── bayesian_aggregator.py
│   ├── recommender.py
│   └── trainer.py
├── chat/                                  # 9-intent Arabic/English advisor router
│   ├── arabic_normalizer.py
│   └── intent_router.py
├── feedback/                              # SQLite Admin moderation queue & CSV importer
│   ├── moderation_store.py
│   └── csv_importer.py
├── opportunities/                         # Career opportunity extraction, dedup, classification & matching
│   ├── extractor.py
│   ├── deduplicator.py
│   ├── classifier.py
│   ├── matcher.py
│   └── trainer.py
├── rag/                                   # Phase 2 Bilingual Lecture RAG subsystem
│   ├── schemas.py
│   ├── chunker.py
│   ├── drive_loader.py                    # Public Google Drive / Docs / Slides safe downloader
│   ├── vector_store.py
│   ├── llm_client.py
│   ├── pipeline.py
│   └── quiz_generator.py
├── api/
│   ├── main.py                            # FastAPI app, CORS & error handlers
│   ├── dependencies.py                    # AppContainer, auth helpers & SQLite/RAG wiring
│   ├── dto.py                             # Pydantic API request/response schemas
│   └── routes/
│       ├── advisor.py
│       ├── chat.py
│       ├── rag.py
│       ├── feedback.py
│       ├── opportunities.py
│       └── admin.py
├── artifacts/                             # Trained .joblib artifacts
└── tests/                                 # 63 unit, RAG pipeline & API contract tests
    ├── test_rule_engine.py
    ├── test_clash_detector.py
    ├── test_bayesian_aggregator.py
    ├── test_track_classifier.py
    ├── test_recommender_and_trainer.py
    ├── test_opportunities_pipeline.py
    ├── test_moderation_store.py
    ├── test_intent_router.py
    ├── test_rag_pipeline.py
    └── test_api_contract.py
```

---

## Core Architectural Invariants

1. **Zero LLM in Hard Bylaw Constraints**: Credit limits (`21` / `24` / `9`), prerequisite eligibility, timetable overlap detection, and the 8 core chat advisor intents run strictly deterministically in `engine/` and `chat/` without calling any LLM.
2. **Mandatory Admin Moderation**: Post-exam student reviews and CSV imports always start as `pending_review` and never affect `course_intelligence_stats` or ML training until explicitly approved via `PATCH /api/v1/admin/feedback/{feedback_id}`.
3. **Strict Tenant Isolation & Prompt Security**: Personal RAG uploads belong exclusively to their resolved `owner_id`, retrieved chunks are isolated inside sanitized `<lecture_context>` XML blocks, and out-of-scope questions trigger the grounding guardrail without hallucination.
4. **Canonical Track Taxonomy**: Keep all 15 StudySync track slugs unchanged across classifiers, recommender, and opportunities (`ml/track_taxonomy.py`).
