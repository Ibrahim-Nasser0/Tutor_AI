# Career Opportunities Pipeline (`opportunities/`)

> **Responsibility**: Extracts structured metadata from external courses, trainings, and Egyptian university/hub posts, eliminates URL and semantic duplicates, classifies into StudySync's 15 canonical tracks with a strict `>= 0.60` confidence threshold, and filters alerts per student preference.

---

## 1. Metadata Extractor (`opportunities/extractor.py`)

`OpportunityExtractor` parses HTML pages (`extract_from_html`), fetched URLs (`extract_from_url`), or raw social-media posts (`extract_from_text`) cleanly into `ExtractedOpportunity`:
- **URL Canonicalization (`canonicalize_url`)**: Lowercases scheme/host, removes `www.`, strips trailing slashes, and removes tracking params (`utm_*`, `__cft__*`, `fbclid`, `gclid`, `mc_cid`, `mc_eid`, `igshid`, `__tn__`).
- **Noise Removal**: Strips `<nav>`, `<footer>`, `<aside>`, `<script>`, `<style>`, `See more`/`عرض أقل` suffixes, and Markdown tracking links cleanly before inferring `title`, `provider`, `duration`, `kind` (`course` | `training` | `internship`), `level` (`beginner` | `intermediate` | `advanced`), `is_free`, and `deadline` (supports ISO dates, `DD/MM/YYYY`, and Arabic months).
- Recognizes local/global tech hubs (`ITI`, `DEPI`, `NTI`, `ISF`, `Creativa Hub` including `#CreativaHub*`, `ICPC / ECPC`, `Coursera`, `Udacity`, `Google`, `Microsoft`).

---

## 2. Deduplicator (`opportunities/deduplicator.py`)

`OpportunityDeduplicator(similarity_threshold=0.88)` performs two-stage duplicate detection against existing SQLite opportunities (`find_duplicate` & `deduplicate_batch`):
1. Exact `canonicalize_url(...)` match (`reason="canonical_url_match"`, `similarity=1.0`).
2. Normalized bilingual TF-IDF (`ngram_range=(1, 2)`) cosine similarity `>= 0.88` (`reason="cosine_near_duplicate"`).

---

## 3. Track Classifier & Trainer (`opportunities/classifier.py` & `opportunities/trainer.py`)

- `OpportunityTrackClassifier(threshold=0.60, max_tracks=3)`: Combines a 12k-feature bilingual TF-IDF matrix with compiled `track_skill_lexicon.json` keyword hit features (`hstack([tfidf_mat, lex_mat])`), feeding 15 independent `LogisticRegression(class_weight="balanced", C=3.0)` models.
- **Confidence Gate**: `predict(text)` keeps top `1–3` canonical tracks passing `prob >= 0.60`; anything below `0.60` returns `([], 0.0, {})` so non-tech spam/noise is never stored or pushed to students.
- `train_opportunity_classifier(...)` trains on weighted Silver (`0.7 * confidence_prior`) + Gold English (`2.0`) + Lexicon Anchors (`1.5`), evaluates holdout micro/macro F1 on bilingual (`ar`/`mixed`) Gold opportunities, and persists `artifacts/opportunity_classifier.joblib`.

---

## 4. Preference Matcher (`opportunities/matcher.py`)

`OpportunityMatcher` matches `ClassifiedOpportunity` objects against `StudentTrackPreferences`:
- Enforces `alerts_enabled`, `confidence >= 0.60`, track overlap with `selected_tracks`, and `alert_scope` (`"all"`, `"courses"`, or `"trainings"` covering `training` + `internship`).
- `filter_for_student(...)` prioritizes items matching `primary_track`, sorted descending by `confidence`.
- `find_students_to_notify(...)` determines target student IDs on new admin opportunity ingestion.
