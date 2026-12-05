# Feedback Moderation Gate & CSV Importer (`feedback/`)

> **Responsibility**: Manages persistent storage of student course reviews and lecture priors in SQLite, enforcing an Admin-only approval gate so unmoderated feedback never alters course intelligence statistics or ML training data.

---

## 1. Moderation Store (`feedback/moderation_store.py`)

`ModerationStore(db_path: Path | str | None = None, repo: DatasetRepository | None = None)` initializes SQLite tables (with `PRAGMA journal_mode = WAL`):

| Table | Purpose | Key Constraints |
|---|---|---|
| `course_feedback` | Student ratings (`course_difficulty`, `doctor_strictness`, `gpa_friendliness` in `1..5`) | Starts strictly as `moderation_status = 'pending_review'`; `UNIQUE(student_id_hash, course_code, term_id, checkpoint_phase)` & `UNIQUE(row_hash)` |
| `course_intelligence_stats` | Cached approved counts, Bayesian posteriors, per-instructor stats JSON, approved tips JSON | Recomputed only after `approve()` or revoking an approved record via `reject()` |
| `course_priors` | Lecture-derived priors (`prior_difficulty`, `prior_gpa_ease`, `prior_doctor_strictness`) | Written by `save_course_prior(...)` |
| `course_lecture_profiles` | Extracted densities, topics JSON, Arabic brief & predicted tracks JSON | Written by `save_lecture_profile(...)` |

### Domain Exceptions & Lifecycle
- `FeedbackValidationError`: Invalid `course_code`, unknown `checkpoint_phase` (`quiz`, `practical`, `oral`, `midterm`, `finalExam`), out-of-range ratings, or invalid `recommended_track_slug`.
- `DuplicateFeedbackError`: Violates uniqueness `(student_id_hash, course_code, term_id, checkpoint_phase)` or CSV `row_hash`.
- `FeedbackNotFoundError`: `feedback_id` missing from `course_feedback`.

```mermaid
stateDiagram-v2
    [*] --> pending_review: submit_feedback() / CSV import
    pending_review --> approved: approve(feedback_id, moderated_advice) -> triggers recompute
    pending_review --> rejected: reject(feedback_id, reason)
    approved --> rejected: reject(feedback_id, reason) -> triggers recompute
```

---

## 2. Google Form / Sheet CSV Importer (`feedback/csv_importer.py`)

`CsvFeedbackImporter(store, repo, default_term_id="google_form_seed", default_checkpoint_phase="finalExam")` ingests exported UTF-8/UTF-8-BOM surveys cleanly:

- **Template Row Filtering**: Skips any row where `moderation_status == "sample_ignore"` (`skipped_sample_ignore`).
- **Status-Poisoning Defense**: Completely ignores `"approved"` values inside incoming CSV columns — all imported rows enter `pending_review` cleanly.
- **Content Deduplication**: Computes SHA-256 `row_hash` over canonical survey columns and skips duplicates (`skipped_duplicates`) while recording row-level validation failures cleanly in `CsvImportReport`.

### Example
```python
from engine.dataset_loader import DatasetRepository
from feedback.csv_importer import CsvFeedbackImporter
from feedback.moderation_store import ModerationStore

repo = DatasetRepository()
store = ModerationStore(db_path="tutor_feedback.db", repo=repo)
importer = CsvFeedbackImporter(store=store, repo=repo)
report = importer.import_file("dataset/surveys/student_rating_survey_template.csv")
print(report.model_dump())
```
