import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CANONICAL = ROOT / "dataset" / "canonical"
SURVEYS = ROOT / "dataset" / "surveys"
OPPORTUNITIES = ROOT / "dataset" / "opportunities"

CANONICAL_TRACKS = {
    "mobile", "frontend", "backend", "fullstack", "game_dev",
    "embedded_iot", "ai_ml", "data_science", "data_engineering",
    "cybersecurity", "cloud_devops", "networking", "ui_ux",
    "qa_testing", "problem_solving"
}

def load_json(name):
    with open(CANONICAL / name, "r", encoding="utf-8") as f:
        return json.load(f)

def main():
    bylaws = load_json("bylaw_rules.json")
    exams = load_json("exam_rules.json")
    faqs = load_json("faq_regulations.json")
    opps = load_json("opportunities_seed.json")
    master_doc = load_json("courses_master.json")
    plans_doc = load_json("program_plans.json")
    sched_doc = load_json("term_schedules_s2_2026.json")

    courses_by_code = {c["course_code"]: c for c in master_doc["courses"]}
    errors = []

    # 1. Verify no duplicate codes in courses_master and valid track slugs
    if len(courses_by_code) != len(master_doc["courses"]):
        errors.append("Duplicate course_code entries in courses_master.json")
    for c in master_doc["courses"]:
        for slug, w in c.get("track_weights", {}).items():
            if slug not in CANONICAL_TRACKS:
                errors.append(f"Invalid track slug '{slug}' on {c['course_code']}")
            if not (0.0 <= w <= 1.0):
                errors.append(f"Track weight out of range on {c['course_code']}.{slug}")
        for p in c.get("default_prerequisites", []):
            if p not in courses_by_code:
                errors.append(f"Unknown prerequisite '{p}' on {c['course_code']}")

    # 2. Verify all program plan references exist in courses_master
    for prog in plans_doc["programs"]:
        for e in prog["entries"]:
            if e["course_code"] not in courses_by_code:
                errors.append(f"Orphan course '{e['course_code']}' in program '{prog['program_id']}'")

    # 3. Verify all non-null schedule course codes exist in courses_master
    omitted_codes = 0
    for s in sched_doc["sessions"]:
        if s["course_code"] is None:
            omitted_codes += 1
        elif s["course_code"] not in courses_by_code:
            errors.append(f"Orphan schedule course '{s['course_code']}' ({s['program_id']} L{s['level']})")

    # 4. Verify CSV files exist and parse cleanly
    for csv_name in ["student_rating_survey_template.csv", "form_dropdown_options_cs_stat_math.csv"]:
        with open(SURVEYS / csv_name, "r", encoding="utf-8-sig") as f:
            rows = list(csv.reader(f))
            if len(rows) < 2:
                errors.append(f"CSV '{csv_name}' has no data rows")

    # 5. Verify Opportunities Gold + Silver datasets if present
    gold_count = 0
    silver_count = 0
    if OPPORTUNITIES.exists():
        lexicon = json.loads((OPPORTUNITIES / "track_skill_lexicon.json").read_text(encoding="utf-8"))
        if set(lexicon["tracks"].keys()) != CANONICAL_TRACKS:
            errors.append("Lexicon tracks do not match CANONICAL_TRACKS")
        gold_rows = json.loads((OPPORTUNITIES / "opportunities_gold_seed.json").read_text(encoding="utf-8"))
        gold_count = len(gold_rows)
        seen_ids = set()
        for row in gold_rows:
            if not row.get("id") or row["id"] in seen_ids:
                errors.append(f"Duplicate/empty gold opportunity id: {row.get('id')}")
            seen_ids.add(row.get("id"))
            if not row.get("matched_tracks") or not set(row["matched_tracks"]).issubset(CANONICAL_TRACKS):
                errors.append(f"Invalid tracks in gold opportunity: {row.get('id')}")
        with open(OPPORTUNITIES / "opportunities_silver_train.jsonl", "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                silver_count += 1
                if not row.get("title") or not row.get("matched_tracks"):
                    errors.append(f"Malformed silver row: {row.get('id')}")
                elif not set(row["matched_tracks"]).issubset(CANONICAL_TRACKS):
                    errors.append(f"Invalid track slug in silver row: {row.get('id')}")

    if errors:
        print("VALIDATION FAILED:")
        for err in errors:
            print(" -", err)
        raise SystemExit(1)

    print("DATASET VALIDATION PASSED!")
    print(f" - Bylaw graduation credits: {bylaws['graduation']['total_required_credits']}")
    print(f" - Exam conduct rules: {len(exams['rules'])}")
    print(f" - Regulation FAQs: {len(faqs['faqs'])}")
    print(f" - Master courses: {len(courses_by_code)} (track-tagged: {sum(1 for c in master_doc['courses'] if c['track_weights'])})")
    print(f" - Programs in plans: {[p['program_id'] for p in plans_doc['programs']]}")
    print(f" - S2 2025-2026 schedule sessions: {len(sched_doc['sessions'])} (omitted PDF codes: {omitted_codes})")
    print(f" - Startup focus domains: {len(opps['focus_domains'])}")
    if OPPORTUNITIES.exists():
        print(f" - Opportunities Gold rows: {gold_count}, Silver HF rows: {silver_count}")

if __name__ == "__main__":
    main()
