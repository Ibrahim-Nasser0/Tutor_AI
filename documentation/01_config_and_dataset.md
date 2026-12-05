# Configuration & Canonical Datasets (`config/` & `dataset/`)

> **Responsibility**: Centralizes runtime configuration ([config/settings.py](../config/settings.py)), loads `.env` secrets safely, stores Suez Canal University — Faculty of Science canonical data, and validates data integrity before server startup or training.

---

## 1. Configuration (`config/settings.py`)

`config/settings.py` automatically calls `dotenv.load_dotenv(BASE_DIR / ".env")` on import (if `python-dotenv` is installed) and exposes an immutable dataclass singleton `SETTINGS: Settings`.

### Settings & Defaults

| Field / Attribute | Environment Override | Default Value |
|---|---|---|
| `base_dir` | *(computed)* | Repository root (`Path(__file__).resolve().parent.parent`) |
| `dataset_dir` | `STUDYSYNC_DATASET_DIR` | `dataset/canonical` |
| `opportunities_dataset_dir` | `STUDYSYNC_OPPORTUNITIES_DATASET_DIR` | `dataset/opportunities` |
| `surveys_dir` | `STUDYSYNC_SURVEYS_DIR` | `dataset/surveys` |
| `artifacts_dir` | `STUDYSYNC_ARTIFACTS_DIR` | `artifacts` |
| `db_path` | `STUDYSYNC_DB_PATH` | `tutor_feedback.db` |
| `rag_store_dir` | `STUDYSYNC_RAG_STORE_DIR` | `rag_store` |
| `rag_embedding_model` | `STUDYSYNC_RAG_EMBED_MODEL` | `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` |
| `rag_max_upload_bytes` | *(constant)* | `15 * 1024 * 1024` (15 MB) |
| `rag_max_personal_docs_per_student` | *(constant)* | `20` |
| `gemini_model` | `GEMINI_MODEL` | `gemini-2.5-flash` |
| `groq_model` | `GROQ_MODEL` | `llama-3.3-70b-versatile` |
| `openrouter_model` | `OPENROUTER_MODEL` | `openrouter/free` |
| `rag_llm_timeout_seconds` | `RAG_LLM_TIMEOUT_SECONDS` | `30.0` |
| `bayesian_prior_weight` | *(constant)* | `5.0` (`m` smoothing constant) |
| `batch_ml_min_approved_rows` | *(constant)* | `500` |
| `phase_weights` | *(constant)* | `quiz: 0.25`, `practical: 0.40`, `oral: 0.40`, `midterm: 0.55`, `finalExam: 1.00` |
| `default_regular_max_credits` | *(constant)* | `18` |
| `default_summer_max_credits` | *(constant)* | `9` |
| `daily_activity_break_start` / `end` | *(constant)* | `13:00` – `14:00` |

> **Security Note**: API keys (`GEMINI_API_KEY`, `GROQ_API_KEY`, `OPENROUTER_API_KEY`, `STUDYSYNC_ADMIN_TOKEN`) are read dynamically via `os.getenv(...)` inside `rag/llm_client.py` and `api/dependencies.py` rather than stored on `SETTINGS` fields, preventing accidental exposure in logs or `repr(SETTINGS)`.

---

## 2. Dataset Layout (`dataset/`)

### `dataset/canonical/` (Single Source of Truth)
| File | Contents | Key Records Verified |
|---|---|---|
| `bylaw_rules.json` | Credit graduation total (`146`), term credit caps (`21`/`24`/`9`), co-req exception rules, drop/add (week 3) & withdrawal (week 6) | `graduation.total_required_credits = 146` |
| `courses_master.json` | Master catalog with Arabic/English titles, credit hours, verification flags, prereqs, topics, briefs & track weights | `124` courses (`54` pre-tagged with track weights) |
| `program_plans.json` | Level-by-level curriculum plans and elective group quotas (`FACOP`, `UNOP`, `COOP4`) | `3` programs: `cs`, `stat_cs`, `math` |
| `term_schedules_s2_2026.json` | Second-semester weekly slots (`09:00–18:00`), rooms, instructors & activity break | `180` sessions (`2` omitted PDF codes handled gracefully) |
| `exam_rules.json` | Official SCU examination conduct, device prohibition, attendance & disciplinary rules | `15` rules |
| `faq_regulations.json` | Arabic bilingual FAQ bank linked to advisor intents & bylaw procedures | `7` FAQs |
| `opportunities_seed.json` | Startup focus domains & fourth-year graduation/funding incentives | `6` focus domains |

### `dataset/opportunities/`
- `opportunities_gold_seed.json`: `44` curated real bilingual opportunities (`ar`, `en`, `mixed`), seeded into SQLite by `AppContainer` on first run.
- `opportunities_silver_train.jsonl`: `1,364` silver training examples used by `opportunities/trainer.py`.
- `track_skill_lexicon.json`: Bilingual (`high_weight`, `medium_weight`) keyword weights mapped to the 15 canonical track slugs.
- `opportunities_dataset_summary.json`: Summary statistics for the opportunities dataset.

### `dataset/surveys/`
- `GOOGLE_FORM_GUIDE.md`: Instructions for setting up the student evaluation Google Form.
- `form_dropdown_options_cs_stat_math.csv`: Controlled course dropdown values for `cs`, `stat_cs`, and `math`.
- `student_rating_survey_template.csv`: Ready-to-import CSV template (includes a `sample_ignore` marker row).

---

## 3. Dataset Validation (`dataset/scripts/validate_dataset.py`)

Run before committing dataset edits or deploying:

```powershell
.\.venv\Scripts\python.exe dataset/scripts/validate_dataset.py
```

The validator checks:
1. No duplicate `course_code` keys in `courses_master.json`, track weights in `[0.0, 1.0]`, and valid canonical slugs & prerequisites.
2. No orphan `course_code` references in `program_plans.json` or non-null `term_schedules_s2_2026.json` sessions.
3. Valid CSV headers/rows in `dataset/surveys/` and intact opportunity seed/train JSON/JSONL files.

Expected output: `DATASET VALIDATION PASSED!`.
