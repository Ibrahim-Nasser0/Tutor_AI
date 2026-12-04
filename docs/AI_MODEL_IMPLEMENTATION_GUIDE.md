# StudySync Tutor AI — Complete Implementation & Model Specification

> **Purpose**: Authoritative technical blueprint for building the Python **Rule Engine, ML Course Recommender, Lecture Content Classifier, Guided Arabic/English Chat Router, Feedback Moderation Pipeline, and FastAPI Backend** inside `E:\StudySync Project\Tutor` — ready for integration with the **StudySync** Flutter app.

---

## 1. System Architecture Overview

StudySync Tutor splits **non-negotiable academic regulations** from **adaptive ML ranking**:

```mermaid
flowchart LR
  DS["dataset/canonical/*.json"] --> LOADER["engine/dataset_loader.py"]
  LOADER --> RULES["engine/rule_engine.py + clash_detector.py"]
  LECS["Course Lectures (PDF/PPTX)"] --> EXT["ml/lecture_extractor.py + track_classifier.py"]
  EXT --> MASTER["Cold-Start Priors + 15-Track Weights"]
  SHEETS["Google Sheet CSV / In-App Post-Exam Feedback"] --> MOD["feedback/moderation_store.py (pending -> approved)"]
  MOD --> BAYES["ml/bayesian_aggregator.py"]
  MASTER & BAYES --> REC["ml/recommender.py + ml/trainer.py"]
  RULES & REC --> API["api/main.py (FastAPI /api/v1)"]
  LOADER & REC --> CHAT["chat/intent_router.py"]
```

### Phase Scope
- **Phase 1 (Current Target — Zero Paid LLM API)**:
  - Deterministic Bylaw & Prerequisite Solver (`cs` full 4-level plan; `stat_cs` & `math` S2 schedule-derived plans; zero-code extensibility to other departments).
  - Timetable Clash Checker (`180` verified S2 2025–2026 sessions).
  - Lecture Slide Extractor + 15-Track Multi-Label Classifier.
  - Bayesian Self-Improving Recommender (`course_difficulty`, `doctor_strictness`, `gpa_friendliness`) + Batch Ranker.
  - Guided Arabic/English Intent + Course Entity Chat Router.
  - Admin Moderation Queue + Google Sheet CSV Importer.
- **Phase 2 (Explicitly Deferred)**: Open-ended user-uploaded PDF summarization / freeform LLM quiz generation.

---

## 2. Included Unified Dataset (`dataset/`) & Known Edge Cases

Every JSON file under `dataset/canonical/` is pre-cleaned and verified by `dataset/scripts/validate_dataset.py`:

| File | Contents | Key Facts & Known Quirks to Handle in Code |
|---|---|---|
| [courses_master.json](../dataset/canonical/courses_master.json) | `124` unique courses (`54` pre-tagged with track weights), `doctors_observed_s2_2026`, `assistants_observed_s2_2026` | Courses from Math/Stat-CS schedules outside the CS export currently have `"credit_hours": null, "credits_verified": false`. Always check `credits_verified` before summing hours! |
| [program_plans.json](../dataset/canonical/program_plans.json) | Curriculum mappings for `cs` (`107` entries), `stat_cs` (`34`), `math` (`28`) | `MT380` & `MT368` are `mandatory_major` in `cs` yet `elective_major` in `stat_cs`. Always resolve `requirement_type` from `program_plans.json`, never globally. `MT313` has a `prerequisites_override` (`MT210`, `MT104` in `COOP4`). |
| [bylaw_rules.json](../dataset/canonical/bylaw_rules.json) | `146` graduation credits, load caps (`21`/`24`/`9`), prereq exceptions, dates (`2026-2027 S1`, `Summer 2026`), Week 3/6 rules | Read rules dynamically from JSON instead of hardcoding magic numbers where thresholds may evolve. |
| [exam_rules.json](../dataset/canonical/exam_rules.json) | `15` verbatim SCU Exam Conduct rules transcribed from scanned PDF | Filtered by `applies_to` (`quiz`, `practical`, `oral`, `midterm`, `finalExam`). |
| [term_schedules_s2_2026.json](../dataset/canonical/term_schedules_s2_2026.json) | `180` weekly slots (`09:00-18:00`, Sun–Thu) for Math (`p.18-21`), CS (`p.22-25`), Stat/CS (`p.26-29`) | **Edge case 1**: `نظرية التقريب` (Math L3 Wed) has `"course_code": null` (omitted in PDF `p.20`). **Edge case 2**: `MT424` appears for both *موضوعات مختارة 2* and *بحث ومقال* on Math `p.21`. **Edge case 3**: `13:00-14:00` is reserved for `نشاط طلابي`. |
| [faq_regulations.json](../dataset/canonical/faq_regulations.json) | `7` bilingual regulation FAQs + intent tags | Used by `chat/intent_router.py` for instant bylaw & Ibn Al-Haytham answers. |
| [opportunities_seed.json](../dataset/canonical/opportunities_seed.json) | Startup funding grant (`"مشروعك... شركتك الناشئة"`, up to `125,000 EGP`) | Target Level 4 graduating students (`target_level: 4`). |
| [track_skill_lexicon.json](../dataset/opportunities/track_skill_lexicon.json) | Bilingual EN/AR skill lexicon across all 15 track slugs | Weak-supervision mapping + feature enrichment rules. |
| [opportunities_gold_seed.json](../dataset/opportunities/opportunities_gold_seed.json) | `44` gold-labeled bilingual resources (StudySync + Egyptian ITI/DEPI/NTI/ECPC/ISF) | Used as Gold validation & fine-tuning anchor (`label_quality: "gold"`). |
| [opportunities_silver_train.jsonl](../dataset/opportunities/opportunities_silver_train.jsonl) | `1,364` deduplicated silver rows mapped from Coursera 2024, NxtGenIntern IT Jobs, & ArabJobs | Covers all 15 track slugs; keep strictly separate from academic course ranker. |
| [student_rating_survey_template.csv](../dataset/surveys/student_rating_survey_template.csv) | Pre-launch Google Sheet CSV schema | Sample row has `moderation_status = "sample_ignore"`; importer MUST ignore `sample_ignore`. |

---

## 3. Exact Module & File Specifications

### 3.1 `config/settings.py`
Central runtime configuration:
- `DATASET_DIR = Path("dataset/canonical")`
- `ARTIFACTS_DIR = Path("artifacts")`
- `DB_PATH = Path("tutor_feedback.db")` (SQLite for MVP; Postgres-ready via SQLAlchemy/Repository)
- `BAYESIAN_PRIOR_WEIGHT = 5.0` ($m$, virtual review weight for lecture priors)
- `BATCH_ML_MIN_APPROVED_ROWS = 500`
- `PHASE_WEIGHTS = {"quiz": 0.25, "practical": 0.40, "oral": 0.40, "midterm": 0.55, "finalExam": 1.00}`

---

### 3.2 Deterministic Engine (`engine/`)

#### File: `engine/schemas.py`
Pydantic v2 models shared by the engine and API:
- `StudentContext`: `program_id` (`cs | stat_cs | math`), `level` (`1..4`), `completed_credits` (`int`), `term_type` (`regular | summer`), `is_at_risk_dismissal` (`bool`), `has_taken_new_summer_before` (`bool`), `passed_courses` (`list[str]`), `failed_courses` (`list[str]`), `enrolled_or_chosen_courses` (`list[str]`), `goal` (`gpa_boost | track_focus | balanced`), `selected_tracks` (`list[str]`).
- `EligibilityStatus` enum: `eligible`, `conditional_multi_prereq`, `graduation_coreq_exception`, `blocked_missing_prereq`, `already_passed`, `quota_exceeded`.
- `CourseEvaluation`: `course_code`, `title_ar`, `credit_hours`, `requirement_type`, `elective_group`, `eligibility_status`, `is_retake`, `missing_prerequisites`, `bylaw_warnings_ar`, `scores` (`track_fit`, `difficulty`, `doctor_strictness`, `gpa_ease`, `final_rank_score`), `reason_ar`.

#### File: `engine/dataset_loader.py`
- Class `DatasetRepository`: loads all JSONs from `dataset/canonical/` once at startup, normalizes codes (`re.sub(r"[^A-Z0-9]", "", code.upper())`), indexes `courses_by_code`, `plan_by_program`, and `sessions_by_program_course`.

#### File: `engine/rule_engine.py`
Implements `AcademicRuleEngine.evaluate(student: StudentContext) -> RecommendationBundle`:
1. **`compute_credit_cap(student)`**:
   - If `term_type == "summer"`: max `9` credits; enforce failed-course rule vs `is_at_risk_dismissal` vs graduating rule (`not has_taken_new_summer_before`) vs new-student `9 cr` lifetime scope.
   - Else if `completed_credits >= 122`: `max_credits = 24`, `allows_coreq = True`.
   - Else if `101 <= completed_credits <= 103`: `max_credits = 21`, `allows_coreq = False`.
   - Else: standard regular cap (read from config / default `18`, warning if over).
2. **`check_prerequisites(course, student, allows_coreq)`**:
   - Resolve prerequisites from `program_plan.entry.prerequisites_override` if set, else `course.default_prerequisites`.
   - Missing set $F = \{p \in P : p \notin \text{passed\_courses}\}$.
   - $|F| = 0 \implies \text{eligible}$.
   - $|P| = 1 \land |F| = 1$: if `allows_coreq` $\implies$ `graduation_coreq_exception` (*سجل المادة ومتطلبها معاً في فصل التخرج فقط*), else `blocked_missing_prereq`.
   - $|P| \ge 2 \land |F| = 1$: if the single missing prereq $p \in \text{failed\_courses}$ $\implies$ `conditional_multi_prereq` (*مسموح بالرسوب في متطلب واحد بشرط اجتياز الباقي — عبر المرشد ووحدة IT*), else `blocked_missing_prereq`.
   - $|F| \ge 2 \implies \text{blocked\_missing\_prereq}$.
3. **`check_higher_level_rule`** (`**` footnote): Courses with `recommended_level > student.level` are eligible to complete load **only** when $|F| = 0$.
4. **`check_elective_quotas`** (`*` footnote): Track remaining required slots in `FACOP (4)`, `UNOP (1)`, `COOP4` from `passed_courses` + `chosen_courses`.

#### File: `engine/clash_detector.py`
- `find_clashes(program_id: str, course_codes: list[str]) -> list[ClashConflict]`:
  - Iterates pairwise over all sessions (`lecture`, `practical`, `tutorial`, `seminar`) in `term_schedules_s2_2026.json` for `program_id`.
  - Conflict exists when `a.day == b.day` and `max(a.start_min, b.start_min) < min(a.end_min, b.end_min)`.
- `suggest_clash_free_electives(program_id, chosen_mandatory, ranked_electives, target_slots) -> list[list[str]]`:
  - Lightweight backtracking search returning top `3` conflict-free combinations ordered by total rank score.

---

### 3.3 Machine Learning & Lecture NLP Pipeline (`ml/`)

#### File: `ml/track_taxonomy.py`
**MANDATORY CONTRACT**: Every ML output MUST use ONLY these exact 15 canonical `slug` identifiers:

| # | `slug` | Domain | Primary Signal Keywords |
|---|---|---|---|
| 1 | `mobile` | Mobile Development | Flutter, Dart, Android, Kotlin, iOS, Swift |
| 2 | `frontend` | Frontend Web | React, Next.js, Angular, Vue, TypeScript, CSS, HTML |
| 3 | `backend` | Backend & APIs | Node.js, FastAPI, Django, .NET, REST, Databases, SQL |
| 4 | `fullstack` | Full-Stack Web | MERN, Web Architecture, Frontend + Backend |
| 5 | `game_dev` | Game Development | Unity, Unreal, C#, OpenGL, Computer Graphics, Vectors |
| 6 | `embedded_iot` | Embedded & IoT | C/C++, Computer Organization, Architecture, OS, RTOS |
| 7 | `ai_ml` | AI & Machine Learning | ML, Neural Networks, Deep Learning, NLP, Computer Vision |
| 8 | `data_science` | Data Science & Analytics | Statistics, Regression, Probability, Pandas, NumPy |
| 9 | `data_engineering` | Data Engineering | SQL, Database Design, ETL, Warehousing, Distributed Systems |
| 10 | `cybersecurity` | Cybersecurity | Cryptography, Network Security, OS, Access Control |
| 11 | `cloud_devops` | Cloud & DevOps | Operating Systems, Distributed Systems, Docker, Queuing |
| 12 | `networking` | Networking & Systems | Computer Networks, Routing, Protocols, Linux |
| 13 | `ui_ux` | UI/UX & Product Design | Systems Design, Prototyping, User Flows, Graphics |
| 14 | `qa_testing` | QA & Software Testing | Software Engineering, SDLC, Verification, Unit Testing |
| 15 | `problem_solving` | Algorithms & Competitive Prog. | Data Structures, Algorithms, Discrete Math, Complexity |

#### File: `ml/lecture_extractor.py`
Extracts structured features from uploaded `.pdf` (via PyMuPDF `fitz`) and `.pptx` (`python-pptx`) lecture packs:
- `extract_course_lecture_profile(file_paths: list[Path]) -> LectureProfile`:
  - Computes `avg_slides_per_lecture`, `code_density` (fraction of lines containing syntax/code tokens `{`, `}`, `;`, `def `, `class `, `SELECT `, `#include`), `math_density` (equations, integrals, summation, Greek symbols, proof terms), `memorization_density` (`1.0 - code_density - math_density`).
  - Computes deterministic cold-start priors (`[1.0, 5.0]`):
    $$\mu_{\text{diff}} = \text{clip}(2.0 + 1.8 \cdot \text{math\_density} + 1.2 \cdot \text{code\_density} + 0.015 \cdot \text{avg\_slides}, 1.0, 5.0)$$
    $$\mu_{\text{gpa\_ease}} = \text{clip}(5.8 - \mu_{\text{diff}}, 1.0, 5.0)$$
  - Extracts top TF-IDF n-grams (`1..2`) as candidate `topics[]` + Arabic brief draft (`brief_ar`).

#### File: `ml/track_classifier.py`
Multi-label text classifier mapping cleaned course/lecture text -> `dict[slug, float]` over the 15 canonical tracks:
- `TrackMultiLabelClassifier`: `TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)` + `OneVsRestClassifier(LogisticRegression(class_weight="balanced"))` trained on track taxonomy seed keywords + labeled course descriptions (`54` track-tagged courses in `courses_master.json` as baseline ground truth).
- Saves/loads `artifacts/track_classifier.joblib`. Outputs weights filtered by threshold $\ge 0.25$.

#### File: `ml/bayesian_aggregator.py`
Updates course statistics **ONLY from `approved` feedback rows**, cleanly separating **Syllabus Difficulty** from **Instructor Strictness**:

$$\text{Posterior}_{\text{metric}}(c) = \frac{m \cdot \mu_{\text{prior}}(c) + \sum_{i \in \text{Approved}(c)} w_{\text{phase}}(i) \cdot r_i}{m + \sum_{i \in \text{Approved}(c)} w_{\text{phase}}(i)}$$

- **Metrics computed**: `difficulty_posterior`, `gpa_ease_posterior`, plus global & per-instructor `doctor_strictness_posterior` inside `instructor_ratings[doctor_name]`.
- **Recency / Instructor Isolation**: If the active instructor in `term_schedules` differs from a historical rating's `doctor_name`, down-weight or exclude the old `doctor_strictness` from the active strictness estimate while keeping syllabus `course_difficulty` intact!

#### File: `ml/recommender.py`
Scores eligible electives (when `student_reviews` $< 500$, uses Bayesian hybrid formula; when trained `ranker.joblib` exists and passes NDCG validation, switches to learned predictions):
- **`gpa_boost` mode**:
  $$\text{Score} = 0.45 \cdot \text{GPAEase} + 0.25 \cdot (6 - \text{CourseDifficulty}) + 0.20 \cdot (6 - \text{ActiveDoctorStrictness}) + 0.10 \cdot \text{TrackFit}$$
- **`track_focus` mode**:
  $$\text{Score} = 0.65 \cdot \text{TrackFit} + 0.20 \cdot \text{GPAEase} + 0.15 \cdot \text{ClashFreeBonus}$$
- **`balanced` mode**:
  $$\text{Score} = 0.35 \cdot \text{TrackFit} + 0.30 \cdot \text{GPAEase} + 0.20 \cdot (6 - \text{Difficulty}) + 0.15 \cdot \text{ClashFreeBonus}$$
- Always builds an explainable Arabic rationale string `reason_ar` (e.g., *"متطابقة بنسبة 98% مع تراك AI & ML، وسهولة التقدير 4.1/5 بناءً على 14 تقييم معتمد"*).

#### File: `ml/trainer.py`
Scheduled batch job (`POST /api/v1/admin/ml/retrain` or CLI `python -m ml.trainer`):
1. Queries ONLY `moderation_status == "approved"` records (`>= BATCH_ML_MIN_APPROVED_ROWS`).
2. Builds feature matrix $X$: `[credit_hours, math_density, code_density, prereq_depth, difficulty_posterior, doctor_strictness_posterior, gpa_ease_posterior, student_gpa, track_cosine_similarity]`. Target $y$: normalized satisfaction / grade ease.
3. Evaluates via `GroupKFold` (grouped by `course_code` so unseen courses aren't leaked) and compares `NDCG@5` against baseline heuristic.
4. **Safety Gate**: Only overwrites `artifacts/ranker.joblib` if trained model outperforms baseline (`ndcg_trained >= ndcg_baseline`).

---

### 3.4 Guided Arabic/English Chat Router (`chat/`)

- **`chat/arabic_normalizer.py`**:
  - Unifies `أ/إ/آ -> ا`, `ى -> ي`, `ة -> ه`, strips diacritics (`تشكيل`), and normalizes codes (`mt 387` / `MT-387` -> `MT387`).
- **`chat/intent_router.py`**:
  - Extracts entity `course_code` (regex + fuzzy course title match across `courses_master.json`) and optional `track_slug`.
  - Classifies query into 1 of 8 intents (`course_brief`, `easiest_electives`, `track_course_fit`, `prereq_eligibility`, `schedule_timing`, `bylaw_faq`, `exam_conduct`, `career_track_advice`) via keyword scoring + fallback `TfidfVectorizer` classifier.
  - Returns structured answer in Egyptian Arabic + `quick_actions` chips matching StudySync's UI.

---

### 3.5 Feedback Queue & Google Sheet Importer (`feedback/`)

- **`feedback/moderation_store.py`**:
  - Enforces composite uniqueness `(student_id_hash, course_code, term_id, checkpoint_phase)`.
  - Forces initial `moderation_status = "pending_review"`.
  - `approve(feedback_id, edited_advice?)` marks `approved` and triggers `bayesian_aggregator.recompute_course(course_code)`.
  - `reject(feedback_id, reason)` marks `rejected` (permanently excluded from model & stats).
- **`feedback/csv_importer.py`**:
  - CLI & service reading exported Google Sheet CSV matching `dataset/surveys/student_rating_survey_template.csv`.
  - Validates `course_code` against `courses_master.json`, validates bounds (`1..5`), skips `sample_ignore`, deduplicates row hashes, inserts rows into `pending_review`.

---

### 3.6 Career Opportunity Classification Pipeline (`opportunities/`)

> **Architectural Separation Rule**: Shares `ml/track_taxonomy.py` (15 canonical slugs) and runs in the same FastAPI server, **but maintains its own trained artifact (`artifacts/opportunity_classifier.joblib`)** separately from academic course advising (`artifacts/ranker.joblib`), because market job/training postings have different vocabulary and schema (`deadline`, `is_free`, `kind`) than university lecture slides.

- **`opportunities/extractor.py`**:
  - Fetches or cleans Admin-submitted URLs / raw post text using `BeautifulSoup`, stripping nav/footer noise.
  - Extracts structured metadata: `title`, `provider`, `duration`, `kind` (`course | training | internship`), `level` (`beginner | intermediate | advanced`), `deadline` (`YYYY-MM-DD?`), `is_free` (`bool`), `source_url`.
- **`opportunities/deduplicator.py`**:
  - Canonicalizes URLs (strip UTM query params, trailing slashes) and compares TF-IDF cosine similarity (`>= 0.88`) against stored opportunities so cross-posted ITI/LinkedIn/Facebook announcements produce a single record.
- **`opportunities/classifier.py`**:
  - Multi-label classifier (`TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)` + `OneVsRestClassifier(LogisticRegression(class_weight="balanced"))` / probability calibration).
  - Predicts `1–3` matching canonical track slugs with threshold `confidence >= 0.60`. Maps Arabic mixed text using `chat/arabic_normalizer.py` + `track_skill_lexicon.json`.
- **`opportunities/matcher.py`**:
  - Matches classified opportunities to students where: `alerts_enabled == true`, `any(slug in student.selected_tracks for slug in opp.matched_tracks)`, and `opp.kind` satisfies `alert_scope` (`all | courses | trainings` where `trainings` covers `training` and `internship`).
- **`opportunities/trainer.py`**:
  - CLI (`python -m opportunities.trainer`) training on `dataset/opportunities/opportunities_silver_train.jsonl` (`weight=0.7`) + `opportunities_gold_seed.json` (`weight=2.0`), evaluated cleanly via stratified/multilabel holdout on Gold bilingual Egyptian items (`micro-F1` & `macro-F1`) before saving `artifacts/opportunity_classifier.joblib`.

---

## 4. FastAPI REST Contract (`/api/v1`)

### Conventions
- Headers expected from StudySync Flutter app: `Authorization: Bearer <jwt>`, `Accept-Language: ar|en`.
- Success envelope: `{ "success": true, "data": { ... } }`
- Error envelope (`400`, `401`, `403`, `404`, `409`, `422`):
```json
{
  "success": false,
  "error": {
    "code": "VALIDATION_ERROR",
    "message": "Invalid course_code or rating out of 1..5 range."
  }
}
```

### Core Endpoints & Examples

#### 1) `POST /api/v1/advisor/recommendations`
Runs `rule_engine.py` + `clash_detector.py` + `recommender.py`.
```json
// Request
{
  "program_id": "cs",
  "level": 3,
  "term_type": "regular",
  "completed_credits": 76,
  "passed_courses": ["MT103", "MT104", "MT231", "MT261", "MT263", "MT264"],
  "failed_courses": [],
  "chosen_courses": ["MT365", "MT367", "MT380"],
  "goal": "track_focus",
  "selected_tracks": ["ai_ml", "backend"]
}
```
```json
// Response 200 OK
{
  "success": true,
  "data": {
    "credit_cap": 18,
    "selected_credits": 9,
    "bylaw_alerts_ar": [
      "التسجيل يتم على برنامج ابن الهيثم ولازم المرشد يضغط حفظ.",
      "مسموح التسجيل من مستوى أعلى بشرط اجتياز المتطلب السابق."
    ],
    "recommended_electives": [
      {
        "course_code": "MT387",
        "title_ar": "الشبكات العصبية",
        "credit_hours": 3,
        "elective_group": "COOP4",
        "eligibility_status": "blocked_missing_prereq",
        "missing_prerequisites": ["MT364"],
        "track_fit": 0.98,
        "difficulty_posterior": null,
        "doctor_strictness_posterior": null,
        "has_schedule_clash": false,
        "clashing_with": []
      }
    ],
    "clash_report": []
  }
}
```

#### 2) `POST /api/v1/feedback/courses`
Submits event-driven post-exam feedback (`quiz`, `midterm`, `practical`, `oral`, `finalExam`). Returns `409 Conflict` if duplicate `(student_id_hash, course_code, term_id, checkpoint_phase)`.
```json
// Request
{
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
  "one_line_advice": "مهم تطبق أمثلة المعمل بإيدك قبل الميد."
}
// Response 201 Created -> { "success": true, "data": { "id": "fb-101", "status": "pending_review" } }
```

#### 3) Admin & ML Operations Endpoints
- `GET /api/v1/admin/feedback?status=pending_review` — Fetch moderation queue.
- `PATCH /api/v1/admin/feedback/{feedbackId}` — Body `{ "decision": "approved" | "rejected", "moderated_advice": "..." }` -> updates Bayesian stats immediately when `approved`.
- `POST /api/v1/admin/feedback/import-csv` — Upload exported Google Sheet CSV into `pending_review`.
- `POST /api/v1/admin/courses/{courseCode}/lectures-ingest` — Upload slides (`.pdf` / `.pptx`) -> extract features + predict 15-track weights.
- `POST /api/v1/admin/ml/retrain` — Trigger scheduled batch retrain + NDCG validation gate.
- `GET /api/v1/advisor/programs`, `GET /api/v1/courses/{courseCode}/intelligence`, `POST /api/v1/advisor/chat`.

#### 4) Career Tracks & Classified Opportunities Endpoints
- `PATCH /api/v1/me/track-preferences` — Sync student preferences `{ "selected_tracks": ["mobile", "ai_ml"], "primary_track": "mobile", "alerts_enabled": true, "alert_scope": "all" }`.
- `GET /api/v1/tracks/opportunities` — Returns ML-classified items (`confidence >= 0.60`):
```json
{
  "success": true,
  "data": [
    {
      "id": "opp-9421",
      "title": "Applied GenAI & LLM Engineering Cohort",
      "provider": "ITI / Tech Hub",
      "duration": "6w",
      "kind": "training",
      "level": "intermediate",
      "source_url": "https://example.com/opportunities/9421",
      "deadline": "2026-12-20",
      "is_free": true,
      "matched_tracks": ["ai_ml", "backend"],
      "confidence": 0.91
    }
  ]
}
```
- `POST /api/v1/admin/opportunities/ingest` — Admin submits URL/post text -> runs `extractor` + `classifier` + `deduplicator` -> stores & notifies matched students (`FCM`).
- `POST /api/v1/admin/opportunities/retrain` — Retrains `artifacts/opportunity_classifier.joblib` on updated Gold + Silver datasets.

---

## 5. Implementation Roadmap & Quality Checklist

### Build Milestones
1. **Milestone 1 (Core Deterministic Brain)**: Implement `config/settings.py`, `engine/schemas.py`, `engine/dataset_loader.py`, `engine/rule_engine.py`, `engine/clash_detector.py` + `pytest` suite (`100%` test pass on all SCU bylaw edge cases).
2. **Milestone 2 (Feedback & Google Sheet Gate)**: Implement `feedback/moderation_store.py`, `feedback/csv_importer.py`, `ml/bayesian_aggregator.py` + duplicate/poisoning tests.
3. **Milestone 3 (Academic ML & Ranker)**: Implement `ml/track_taxonomy.py`, `ml/lecture_extractor.py`, `ml/track_classifier.py`, `ml/recommender.py`, `ml/trainer.py`.
4. **Milestone 4 (Opportunities Pipeline — Separate Model)**: Implement `opportunities/` (`extractor.py`, `deduplicator.py`, `classifier.py`, `matcher.py`, `trainer.py`) using `dataset/opportunities/*` and verify `confidence >= 0.60` filter.
5. **Milestone 5 (Guided Chat Router)**: Implement `chat/arabic_normalizer.py`, `chat/intent_router.py` covering all 8 intents + `faq_regulations.json` + `exam_rules.json`.
6. **Milestone 6 (FastAPI Exposure & Contract Tests)**: Wire `api/main.py` + all routes (`advisor`, `chat`, `feedback`, `opportunities`, `admin`) and verify OpenAPI `/docs` + `tests/test_api_contract.py`.

### Quality Checklist
- [ ] `python dataset/scripts/validate_dataset.py` passes with exit code `0`.
- [ ] `blocked_missing_prereq`, `conditional_multi_prereq`, and `graduation_coreq_exception` (`>=122 cr`) are verified by unit tests.
- [ ] Schedule clash detection prevents overlapping `(day, start_time, end_time)` slots.
- [ ] Pending feedback rows NEVER alter `difficulty_posterior`, `doctor_strictness_posterior`, or `gpa_ease_posterior` until Admin approval.
- [ ] `ml/trainer.py` rejects model updates if `GroupKFold` NDCG@5 drops below baseline.
- [ ] `opportunities/classifier.py` outputs only the 15 canonical slugs and drops predictions `< 0.60`.
- [ ] All error responses strictly conform to `{ "success": false, "error": { "code", "message" } }`.
