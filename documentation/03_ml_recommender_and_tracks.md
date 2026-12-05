# Machine Learning Recommender, Priors & Career Tracks (`ml/`)

> **Responsibility**: Computes cold-start course priors from lecture files, maps courses to StudySync's 15 canonical career tracks, aggregates approved feedback via phase-weighted Bayesian smoothing, ranks electives according to student goal, and safely retrains the learned ranker behind a `GroupKFold` NDCG@5 gate.

---

## 1. Canonical Track Taxonomy & Shared Text Normalization

### `ml/track_taxonomy.py`
Defines the immutable tuple `CANONICAL_TRACKS` (`15` canonical StudySync slugs):
`mobile`, `frontend`, `backend`, `fullstack`, `game_dev`, `embedded_iot`, `ai_ml`, `data_science`, `data_engineering`, `cybersecurity`, `cloud_devops`, `networking`, `ui_ux`, `qa_testing`, `problem_solving`.

- `TRACK_METADATA`: English domain labels, Arabic titles, and curated seed keywords per slug.
- `load_track_skill_lexicon(...)`: Loads bilingual skill keywords (`high_weight`, `medium_weight`) from `dataset/opportunities/track_skill_lexicon.json`.

### `ml/text_utils.py`
- `normalize_arabic_chars(text: str) -> str`: Applies Unicode `NFKC` (normalizing PDF Arabic presentation forms), strips Arabic diacritics/tatweel (`[\u064B-\u065F\u0670\u0640]`), unifies `أ/إ/آ -> ا`, `ى -> ي`, `ة -> ه`, and collapses whitespace.
- `normalize_bilingual_text(text: str) -> str`: Normalizes Arabic characters and lowercases for TF-IDF, BM25, and deduplication.

---

## 2. Lecture Prior Extractor & Track Classifier

### `ml/lecture_extractor.py`
`extract_course_lecture_profile(file_paths, top_k_topics=8) -> LectureProfile` parses `.pdf` (via `pymupdf`), `.pptx` (text + tables), and `.txt`/`.md` decks:
- Computes `code_density` (`CODE_LINE_PATTERN`) and `math_density` (`MATH_LINE_PATTERN`) per non-empty line, plus `memorization_density = max(0, 1 - code_density - math_density)`.
- Cold-start prior formulas:
  $$\text{prior\_difficulty} = \text{clip}\!\left(2.0 + 1.8 \cdot \text{math\_density} + 1.2 \cdot \text{code\_density} + 0.015 \cdot \text{avg\_slides},\; 1.0,\; 5.0\right)$$
  $$\text{prior\_gpa\_ease} = \text{clip}\!\left(5.8 - \text{prior\_difficulty},\; 1.0,\; 5.0\right)$$
- Extracts top TF-IDF unigrams/bigrams (`topics`) and builds an explanatory Arabic summary (`brief_ar`).

### `ml/track_classifier.py`
`TrackMultiLabelClassifier(threshold=0.25)` uses a bilingual TF-IDF (`ngram_range=(1, 2)`) + `OneVsRestClassifier(LogisticRegression(class_weight="balanced"))` trained via `fit_from_repository(repo)` on taxonomy seeds + track-tagged courses in `courses_master.json`, saved to `artifacts/track_classifier.joblib`.

---

## 3. Phase-Weighted Bayesian Smoothing (`ml/bayesian_aggregator.py`)

`BayesianAggregator(store, repo, prior_weight=5.0)` attaches a recompute callback to `ModerationStore` so `approve()` and previously-approved `reject()` calls recalculate stats immediately using **only** `moderation_status = 'approved'` rows:

$$\text{posterior} = \frac{m \cdot \mu_{\text{prior}} + \sum_{i} w_i \cdot r_i}{m + \sum_{i} w_i}$$

- Phase weights (`SETTINGS.phase_weights`): `quiz=0.25`, `practical=0.40`, `oral=0.40`, `midterm=0.55`, `finalExam=1.00`.
- **Instructor Isolation**: `difficulty_posterior` and `gpa_ease_posterior` aggregate over **all** approved reviews for the syllabus, whereas `doctor_strictness_posterior` aggregates only over reviews whose normalized doctor name (`normalize_doctor_name`) matches active S2 2026 instructors when known (`instructor_ratings` still breaks down per-instructor metrics).

---

## 4. Goal-Based Recommender (`ml/recommender.py`)

`CourseRecommender.recommend(student, use_learned_ranker=False)` first calls `AcademicRuleEngine.evaluate(student)` — never relaxing any hard bylaw constraint or schedule clash — then ranks `evaluations` & `recommended_electives`.

### Heuristic Mode (Default / Cold-Start)
- `gpa_boost`: `0.45 * (gpa_ease/5) + 0.25 * ((6 - diff)/5) + 0.20 * ((6 - strict)/5) + 0.10 * track_fit`
- `track_focus`: `0.65 * track_fit + 0.20 * (gpa_ease/5) + 0.15 * clash_free_bonus`
- `balanced`: `0.35 * track_fit + 0.30 * (gpa_ease/5) + 0.20 * ((6 - diff)/5) + 0.15 * clash_free_bonus`

### Learned Model Mode (`artifacts/ranker.joblib`)
Activated when `use_learned_ranker=True` (if model exists) or `approved_reviews_count >= 500`, using the exact 9-feature vector `RANKER_FEATURE_NAMES`:
`credit_hours`, `math_density`, `code_density`, `prereq_depth`, `difficulty_posterior`, `doctor_strictness_posterior`, `gpa_ease_posterior`, `student_gpa`, `track_cosine_similarity`.

---

## 5. Batch Retraining & NDCG@5 Gate (`ml/trainer.py`)

`train_ranker(store, repo, output_path, min_approved_rows=None, model_type="ridge" | "gbr")` trains `StandardScaler` + `Ridge` or `HistGradientBoostingRegressor` on `approved` feedback normalized target `(gpa_friendliness - 1) / 4`:
- Skips with `skipped_insufficient_data` if rows `< min_approved_rows` (default `500`), or `skipped_insufficient_groups` if unique courses `< 2`.
- Runs `GroupKFold` grouped by `course_code` comparing `ndcg_trained` vs `ndcg_baseline` (`k <= 5`); rejects (`rejected_below_baseline`) if `ndcg_trained < ndcg_baseline` instead of overwriting the production artifact.
