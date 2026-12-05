# Guided Bilingual Advisor Chat Router (`chat/`)

> **Responsibility**: Normalizes Egyptian Arabic / English student queries, extracts course codes and titles, classifies **9 user intents** (8 zero-LLM deterministic advisor intents + 1 lecture RAG Q&A intent), and returns structured replies with clickable `quick_actions` and citations.

---

## 1. Arabic Normalizer & Entity Extraction (`chat/arabic_normalizer.py`)

- `normalize_digits(text: str) -> str`: Converts Arabic-Indic numerals (`٠-٩`) to ASCII digits (`0-9`).
- `normalize_chat_text(text: str) -> str`: Applies digit conversion followed by `normalize_arabic_chars` (`أ/إ/آ -> ا`, `ى -> ي`, `ة -> ه`, diacritic stripping, NFKC).
- `extract_course_codes(text, valid_codes=None) -> list[str]`: Matches spaced/hyphenated codes (`"mt 387"`, `"MT-380"`, `"CH١٠١"`, plus special code `"500"`) and validates against canonical catalog keys when supplied.
- `fuzzy_match_course_title(text, repo, min_score=0.68) -> str | None`: Strips common Arabic prefixes (`وال`, `بال`, `كال`, `فال`, `لل`, `ال`) and combines exact containment, token overlap, and `SequenceMatcher` against `courses_master.json`.

---

## 2. 9-Intent Hybrid Router (`chat/intent_router.py`)

`GuidedIntentRouter(repo, store=None, recommender=None, rule_engine=None, rag_pipeline=None)` handles `route(query, student=None, *, requester_id=None, document_ids=None, language="ar") -> ChatResponse`.

### Supported Intents

| # | Intent (`IntentName`) | Handling Path | Backed Sources |
|---|---|---|---|
| 1 | `course_brief` | Deterministic | Credits, prereqs, doctors, topics, track weights, approved Bayesian ratings |
| 2 | `easiest_electives` | Deterministic | `CourseRecommender(..., goal="gpa_boost")` respecting bylaw eligibility |
| 3 | `track_course_fit` | Deterministic | Course-to-track percentage fit or top track-matching courses |
| 4 | `prereq_eligibility` | Deterministic | `AcademicRuleEngine` eligibility, graduation co-req & multi-prereq conditional checks |
| 5 | `schedule_timing` | Deterministic | `DatasetRepository.get_sessions` S2 schedule days, hours, rooms & instructors |
| 6 | `bylaw_faq` | Deterministic | Keyword matching over `faq_regulations.json` & `bylaw_rules.json` (`146` credits, drop/add, summer) |
| 7 | `exam_conduct` | Deterministic | Official rules from `exam_rules.json` (phones, IDs, attendance timing, penalties) |
| 8 | `career_track_advice` | Deterministic | Track skills from lexicon, related university courses & seeded gold opportunities |
| 9 | `lecture_rag_qa` | **Phase 2 RAG** | Routes to `RagPipeline.answer_question(...)` (or returns `rag_enabled=False` message if unbound) |

### Routing Priority & Precedence Rules
1. Explicit keyword scoring runs first; a TF-IDF (`ngram_range=(1, 2)`) + balanced `LogisticRegression` classifier trained on `INTENT_TRAINING_SAMPLES` + FAQs handles low-signal fallback (`score < 3`).
2. **Schedule vs. Lecture Guard**: Word `"محاضره"` maps to `schedule_timing` only when accompanied by timing cues (`ميعاد`, `امتى`, `جدول`, `الساعة`, `مدرج`, `when`, `room`) so lecture-explanation requests (`"اشرحلي محاضرة..."`) reach `lecture_rag_qa` cleanly.
3. **Phase 1 Protection Guard**: Generic `"اشرح"` / `"explain"` cues never hijack strong deterministic `bylaw_faq`, `exam_conduct`, `prereq_eligibility`, or `schedule_timing` questions unless explicit slide/lecture-file words (`سلايد`, `سلايدات`, `slide`, `slides`, `lecture notes`) are present.
4. Passing non-empty `document_ids` explicitly routes directly to `lecture_rag_qa`.

### Example
```python
from chat.intent_router import GuidedIntentRouter
from engine.dataset_loader import DatasetRepository

router = GuidedIntentRouter(repo=DatasetRepository())
res = router.route("ميعاد محاضرة MT387 إمتى؟")
print(res.intent, res.detected_course_code, res.citations)
```
