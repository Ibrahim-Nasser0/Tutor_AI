# StudySync Tutor AI — Academic Advisor, ML Ranker & Schedule Engine

> **One-liner**: Zero-paid-LLM hybrid intelligence service for **Suez Canal University — Faculty of Science (Credit Hours)** combining a 100% deterministic academic bylaw & timetable clash engine with a self-improving ML recommender trained on lecture materials and Admin-approved student feedback.

---

## Core Capabilities

| Module | What It Does | Approach |
|---|---|---|
| **Academic Rule Engine** | Credit caps (`146` total, `21`/`24`/`9` Summer), single vs. multi-prereq exceptions, graduation co-requisites, elective group quotas (`FACOP`, `UNOP`, `COOP4`) | 100% Deterministic Logic (`engine/rule_engine.py`) |
| **Clash-Free Schedule Builder** | Detects day/hour overlaps (`09:00-18:00`) across `cs`, `stat_cs`, `math` S2 schedules and outputs StudySync-ready sessions | Interval Overlap Solver (`engine/clash_detector.py`) |
| **Lecture Track Classifier** | Extracts topics, math/code density & maps courses to StudySync's **15 Canonical Career Tracks** | Python ETL + TF-IDF / Linear Classifier (`ml/track_classifier.py`) |
| **Self-Improving Recommender** | Ranks electives by **GPA Boost**, **Track Focus**, or **Balanced**, decoupling `course_difficulty` from `doctor_strictness` | Cold-Start Lecture Priors + Admin-Approved Bayesian Smoothing + Periodic Batch Ranker (`ml/recommender.py`) |
| **Guided Advisor Chat** | Answers bilingual (Arabic/English) course, bylaw, exam conduct, and track questions without paid LLM APIs | Arabic Normalizer + Intent/Entity Router (`chat/intent_router.py`) |
| **Opportunity Classifier Pipeline** | Extracts & multi-label classifies external courses, trainings & internships onto the 15 tracks, deduplicates URLs, and matches alert preferences | Dedicated Multi-Label Classifier (`opportunities/classifier.py`) |
| **Feedback Moderation Gate** | Collects Google Sheet CSV seeds & post-exam micro-feedback (`quiz`, `midterm`, `practical`, `oral`, `finalExam`) in `pending_review` until Admin approval | SQLite/DB Queue + Batch Sync (`feedback/moderation_store.py`) |

---

## Quick Start (< 5 Minutes)

### 1. Validate the Included Dataset
```powershell
python dataset/scripts/validate_dataset.py
```
Expected output: `DATASET VALIDATION PASSED!` (`124` master courses, `180` schedule sessions, `15` exam conduct rules, `44` gold + `1,364` silver opportunity samples).

### 2. Create Environment & Install Starter Dependencies
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install fastapi uvicorn pydantic scikit-learn pandas numpy joblib pymupdf python-pptx beautifulsoup4 pytest httpx
```

### 3. Build Order (Target Project File Tree)
Follow [docs/AI_MODEL_IMPLEMENTATION_GUIDE.md](docs/AI_MODEL_IMPLEMENTATION_GUIDE.md) to implement modules in this exact structure:

```text
Tutor_AI/
├── README.md
├── docs/
│   └── AI_MODEL_IMPLEMENTATION_GUIDE.md   # Full implementation blueprint, ML math & REST API contract
├── dataset/
│   ├── canonical/                         # Cleaned Single Source of Truth JSON files
│   │   ├── bylaw_rules.json
│   │   ├── courses_master.json
│   │   ├── exam_rules.json
│   │   ├── faq_regulations.json
│   │   ├── opportunities_seed.json
│   │   ├── program_plans.json
│   │   └── term_schedules_s2_2026.json
│   ├── opportunities/                     # Career Tracks & ML Opportunity datasets (Gold + Silver HF maps)
│   │   ├── opportunities_gold_seed.json
│   │   ├── opportunities_silver_train.jsonl
│   │   ├── opportunities_dataset_summary.json
│   │   └── track_skill_lexicon.json
│   ├── surveys/                           # Google Form guide & CSV import templates
│   │   ├── GOOGLE_FORM_GUIDE.md
│   │   ├── form_dropdown_options_cs_stat_math.csv
│   │   └── student_rating_survey_template.csv
│   └── scripts/
│       ├── build_opportunities_dataset.py
│       └── validate_dataset.py
├── config/
│   └── settings.py                        # Paths, Bayesian prior weight (m=5.0), min_batch_rows (500)
├── engine/
│   ├── __init__.py
│   ├── schemas.py                         # Typed domain models (StudentContext, EligibilityItem, ClashReport)
│   ├── dataset_loader.py                  # Loads & indexes dataset/canonical/*.json in memory
│   ├── rule_engine.py                     # 8 deterministic Faculty of Science bylaw rules
│   └── clash_detector.py                  # Slot collision check & clash-free timetable search
├── ml/
│   ├── __init__.py
│   ├── track_taxonomy.py                  # Exact 15 StudySync canonical track slugs & seed keywords
│   ├── lecture_extractor.py               # PDF/PPTX text extraction -> math/code/text ratios + priors
│   ├── track_classifier.py                # Multi-label course -> 15 career track classifier
│   ├── bayesian_aggregator.py             # Phase-weighted posterior updates (course vs doctor strictness)
│   ├── recommender.py                     # Goal-based scoring (gpa_boost | track_focus | balanced)
│   └── trainer.py                         # Scheduled batch LightGBM/Ridge ranker retrain + NDCG@5 gate
├── chat/
│   ├── __init__.py
│   ├── arabic_normalizer.py               # Arabic char normalization & course code regex extractor
│   └── intent_router.py                   # Intent classification + dataset-backed Arabic replies & chips
├── feedback/
│   ├── __init__.py
│   ├── moderation_store.py                # Pending queue, uniqueness enforcement, Admin approval state
│   └── csv_importer.py                    # Google Form/Sheet CSV ingestion -> pending_review
├── opportunities/                         # Separate Model Pipeline for Career Tracks & External Opportunities
│   ├── __init__.py
│   ├── extractor.py                       # Cleans HTML/posts -> title, provider, kind, level, deadline, is_free
│   ├── deduplicator.py                    # URL normalization + cosine/MinHash near-duplicate filtering
│   ├── classifier.py                      # Dedicated 15-track multi-label classifier (threshold >= 0.60)
│   ├── matcher.py                         # Filters by selected_tracks, alerts_enabled & alert_scope
│   └── trainer.py                         # Trains opportunity_classifier.joblib on Gold + Silver HF datasets
├── api/
│   ├── __init__.py
│   ├── main.py                            # FastAPI app, CORS, standard StudySync error envelope handler
│   ├── dependencies.py                    # Singleton DatasetLoader, ModerationStore, Recommender
│   ├── dto.py                             # Pydantic request/response contracts matching Flutter client
│   └── routes/
│       ├── advisor.py                     # /api/v1/advisor/programs, /recommendations, /courses/{code}/intelligence
│       ├── chat.py                        # /api/v1/advisor/chat
│       ├── feedback.py                    # /api/v1/feedback/courses
│       ├── opportunities.py               # /api/v1/tracks/opportunities, /me/track-preferences
│       └── admin.py                       # /api/v1/admin/feedback, /lectures-ingest, /opportunities/ingest, /ml/retrain
├── artifacts/                             # Separate artifacts: course_track_clf.joblib, ranker.joblib, opportunity_classifier.joblib
└── tests/
    ├── test_rule_engine.py
    ├── test_clash_detector.py
    ├── test_bayesian_aggregator.py
    ├── test_track_classifier.py
    ├── test_opportunities_pipeline.py
    ├── test_intent_router.py
    ├── test_moderation_store.py
    └── test_api_contract.py
```

---

## Key Rules Before Writing Any Model Code

1. **Never put ML in hard constraints**: Credit limits (`21` / `24` / `9`), prerequisite eligibility, and timetable overlaps must stay inside `engine/rule_engine.py` and `engine/clash_detector.py`.
2. **Never bypass Admin moderation**: Unreviewed student ratings and Google Sheet imports ALWAYS enter `moderation_status = "pending_review"` and never touch `course_intelligence_stats` or training splits until `approved`.
3. **Never change StudySync canonical track slugs**: Keep exact spelling (`ai_ml`, `backend`, `cybersecurity`, etc.) listed in Section 4 of [docs/AI_MODEL_IMPLEMENTATION_GUIDE.md](docs/AI_MODEL_IMPLEMENTATION_GUIDE.md).
