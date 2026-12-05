# Academic Rule Engine & Timetable Solver (`engine/`)

> **Responsibility**: Implements all **100% deterministic** Faculty of Science academic regulations, course prerequisites, elective group quotas, and S2 timetable collision detection. **Zero ML or LLM logic runs in this package.**

---

## 1. Domain Schemas (`engine/schemas.py`)

### Key Helpers
- `normalize_course_code(code: str) -> str`: Uppercases and strips non-alphanumeric characters (`"mt-387"` -> `"MT387"`).
- `parse_hhmm_to_minutes(hhmm: str) -> int` & `format_minutes_to_hhmm(total_minutes: int) -> str`: Converts `HH:MM` strings for exact interval arithmetic.

### Core Models
- `StudentContext`: Student input payload accepting `program_id`, `level` (`1..4`), `completed_credits`, `term_type` (`"regular" | "summer"`), `is_at_risk_dismissal`, `has_taken_new_summer_before`, `summer_new_credits_taken`, `passed_courses`, `failed_courses`, `enrolled_or_chosen_courses` (alias `chosen_courses`), `goal` (`"gpa_boost" | "track_focus" | "balanced"`), `selected_tracks`, and optional `student_gpa`.
- `EligibilityStatus` (`str` Enum):
  - `eligible`
  - `conditional_multi_prereq`
  - `graduation_coreq_exception`
  - `blocked_missing_prereq`
  - `already_passed`
  - `quota_exceeded`
- `RecommendationBundle`: Top-level evaluation containing `credit_cap`, `allows_coreq`, `credit_cap_rule_id`, `selected_credits`, `unverified_credit_courses`, `bylaw_alerts_ar`, `quota_status`, `evaluations`, `recommended_electives`, `clash_report`, and `clash_free_suggestions`.

---

## 2. Canonical Data Indexer (`engine/dataset_loader.py`)

`DatasetRepository(dataset_dir: Path | None = None)` loads all JSON files from `dataset/canonical/` once at startup and builds O(1) lookup maps:
- `courses_by_code`: Normalized `course_code -> CourseRecord`.
- `programs_by_id`, `plan_by_program`, `plan_entries_by_program`: Preserves **multiple curriculum entries** for dual-listed courses (e.g., `MT313` in `cs` appearing in both `FACOP` and `COOP4`).
- `sessions_by_program_course`: S2 weekly sessions keyed by `(program_id, course_code)`.
- `unassigned_sessions_by_program`: Stores schedule slots whose `course_code` is `None` in source PDFs without breaking clash checks.
- `UnknownProgramError`: Raised when `get_program(program_id)` receives an unknown program ID (mapped to HTTP `404 PROGRAM_NOT_FOUND`).

---

## 3. Bylaw Evaluator (`engine/rule_engine.py`)

Entry point: `AcademicRuleEngine.evaluate(student: StudentContext) -> RecommendationBundle`.

### Enforced Academic Rules
| Rule Area | Implemented Behavior |
|---|---|
| **Regular Credit Cap** | `18` credits default (`standard_regular_18cr`); `21` credits when `101 <= completed_credits <= 103` (`rule_pre_grad_21cr`); `24` credits when `completed_credits >= 122` (`rule_grad_term_24cr`). |
| **Summer Credit Cap** | Max `9` credits (`summer_semester_9cr`), enforces lifetime budget (`summer_new_credits_taken <= 9`) for first-time courses, and flags graduation-window restrictions if `has_taken_new_summer_before=True`. |
| **Unverified Credits** | Courses with `credits_verified = False` or `credit_hours = None` are listed in `unverified_credit_courses` with an Arabic warning instead of crashing or guessing hours. |
| **Single-Prereq & Graduation Co-req** | Missing the sole prerequisite results in `blocked_missing_prereq`, unless `allows_coreq=True` (`completed_credits >= 122`), which yields `graduation_coreq_exception`. |
| **Multi-Prereq Conditional Rule** | When `len(prereqs) >= 2` and **exactly 1** prerequisite is missing **and** that missing prerequisite is in `student.failed_courses`, returns `conditional_multi_prereq` (advisor + IT registration); if taking from a **higher level** (`recommended_level > student.level`), all prereqs must be passed first. |
| **Elective Group Quotas** | Tracks `completed_or_chosen` counts per group (`FACOP`, `UNOP`, `COOP4`) in `check_elective_quotas(...)`. Unchosen courses in full groups are marked `quota_exceeded`. |
| **Dual-Entry De-duplication** | Dual-listed courses like `MT313` are assigned cleanly to one eligible group (`_assign_dual_course_group`), preferring an open capped group (`FACOP` at Level 2) or major electives (`COOP4` at higher levels) without double counting. |

---

## 4. Schedule Clash Solver (`engine/clash_detector.py`)

`ClashDetector(repo: DatasetRepository)` operates on weekly time intervals `[start_min, end_min)`:

- **Strict Half-Open Overlap** (`sessions_overlap`): Overlaps iff `a.day == b.day` and `max(a.start_min, b.start_min) < min(a.end_min, b.end_min)`. Back-to-back sessions (`09:00–11:00` and `11:00–13:00`) do **not** clash.
- **Null Code Safety**: `unassigned_sessions_by_program` (`course_code=None`) are safely skipped by course-level clash comparisons.
- **Conflict Discovery**:
  - `find_clashes(program_id, course_codes) -> list[ClashConflict]`
  - `courses_conflict(program_id, code_a, code_b) -> bool`
  - `clashes_with_selection(program_id, candidate_code, selected_codes) -> list[str]`
- **Branch-and-Bound Bundle Search**:
  - `suggest_clash_free_electives(program_id, chosen_mandatory, ranked_electives, target_slots=1, top_k=3, require_scheduled=False) -> list[list[str]]`
  - Precomputes pairwise conflict edges among non-clashing candidates and prunes suboptimal branches using suffix score upper bounds to return the top-scoring clash-free combinations.

---

## Usage Example

```python
from engine.dataset_loader import DatasetRepository
from engine.rule_engine import AcademicRuleEngine
from engine.schemas import StudentContext

repo = DatasetRepository()
engine = AcademicRuleEngine(repo)

student = StudentContext(
    program_id="cs",
    level=3,
    completed_credits=76,
    passed_courses=["MT103", "MT104", "MT231", "MT261", "MT263", "MT264"],
    chosen_courses=["MT365", "MT367", "MT380"],
    selected_tracks=["ai_ml"],
)
bundle = engine.evaluate(student)
print(bundle.credit_cap, bundle.clash_report, bundle.clash_free_suggestions)
```
