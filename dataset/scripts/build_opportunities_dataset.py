import hashlib
import json
import re
from collections import Counter
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OPP_DIR = ROOT / "dataset" / "opportunities"
LEXICON_PATH = OPP_DIR / "track_skill_lexicon.json"
OUT_SILVER_PATH = OPP_DIR / "opportunities_silver_train.jsonl"
OUT_SUMMARY_PATH = OPP_DIR / "opportunities_dataset_summary.json"

DEFAULT_CACHE = Path(
    r"C:\Users\IBRAHIM\.gemini\antigravity\brain\006b0946-6508-4409-a48f-792975899e31\scratch\hf_cache"
)


def clean_coursera_desc(text: str) -> str:
    if not isinstance(text, str):
        return ""
    text = re.split(r"About the instructor:|Week\s+1:|Module\s+1:", text, maxsplit=1)[0]
    text = re.sub(r"\b\d+\s+(?:videos?|readings?|assignments?|quizzes?|discussion prompts?)\b", " ", text, flags=re.I)
    return re.sub(r"\s+", " ", text).strip()[:700]


def normalize_level(raw: str) -> str:
    low = str(raw or "").lower()
    if "beginner" in low or "intro" in low:
        return "beginner"
    if "advanced" in low:
        return "advanced"
    return "intermediate"


def normalize_url(url: str) -> str:
    if not url or not isinstance(url, str):
        return ""
    return re.sub(r"\?.*$", "", url.strip().lower()).rstrip("/")


def dedup_hash(title: str, url: str = "") -> str:
    key = normalize_url(url) or re.sub(r"[^a-z0-9\u0600-\u06FF]+", "", title.lower())
    return hashlib.sha1(key.encode("utf-8")).hexdigest()[:16]


def compile_lexicon(lexicon: dict) -> dict:
    compiled = {}
    for slug, cfg in lexicon["tracks"].items():
        patterns = []
        for kw in cfg["high_weight"]:
            pat = re.compile(rf"(?<!\w){re.escape(kw.lower())}(?!\w)", re.U)
            patterns.append((pat, 3, kw))
        for kw in cfg["medium_weight"]:
            # Avoid noisy 2-letter generic tokens unless matched with skills
            if len(kw) <= 2 and kw.lower() in {"ai", "r"}:
                continue
            pat = re.compile(rf"(?<!\w){re.escape(kw.lower())}(?!\w)", re.U)
            patterns.append((pat, 1, kw))
        compiled[slug] = patterns
    return compiled


def score_tracks(title: str, skills_text: str, desc: str, compiled_lexicon: dict) -> tuple[list[str], float, dict]:
    title_low = (title or "").lower()
    skills_low = (skills_text or "").lower()
    desc_low = (desc or "").lower()[:500]
    scores = {}
    matched_kws = {}

    for slug, pats in compiled_lexicon.items():
        total = 0
        hits = []
        for pat, weight, kw in pats:
            in_title_or_skills = bool(pat.search(title_low) or pat.search(skills_low))
            in_desc = bool(pat.search(desc_low))
            if in_title_or_skills:
                total += weight * 2
                hits.append(kw)
            elif in_desc:
                total += weight
                hits.append(kw)
        if total >= 4:
            scores[slug] = total
            matched_kws[slug] = sorted(set(hits))

    if not scores:
        return [], 0.0, {}

    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    top_score = ranked[0][1]
    selected = [slug for slug, sc in ranked[:3] if sc >= max(4, top_score * 0.45)]
    confidence = round(min(0.98, 0.55 + top_score / 24.0), 2)
    return selected, confidence, {s: matched_kws[s] for s in selected}


def parse_coursera_skills(raw: str) -> str:
    if not isinstance(raw, str) or raw.strip() in ("", "[]", "nan"):
        return ""
    s = raw.strip()
    if s.startswith("[") and s.endswith("]"):
        items = re.findall(r"'([^']+)'|\"([^\"]+)\"", s)
        return ", ".join(a or b for a, b in items)
    return s


def main(cache_dir: Path = DEFAULT_CACHE, max_per_track: int = 160):
    lexicon = json.loads(LEXICON_PATH.read_text(encoding="utf-8"))
    compiled = compile_lexicon(lexicon)

    seen_hashes = set()
    rows_out = []
    track_counts = Counter()

    # 1) NxtGenIntern IT Job Titles & Skills (pure tech roles)
    jobs_csv = cache_dir / "new_jobs.csv"
    if jobs_csv.exists():
        df_jobs = pd.read_csv(jobs_csv)
        for idx, r in df_jobs.iterrows():
            title = str(r.get("Job Title", "")).strip()
            skills = str(r.get("Skills", "")).strip()
            desc = str(r.get("Job Description", "")).strip()
            tracks, conf, kws = score_tracks(title, skills, desc, compiled)
            if not tracks:
                continue
            dkey = dedup_hash(title)
            if dkey in seen_hashes:
                continue
            seen_hashes.add(dkey)
            rows_out.append({
                "id": f"hf-itjob-{idx}",
                "source_dataset": "NxtGenIntern/job_titles_and_descriptions",
                "language": "en",
                "kind": "training",
                "level": "intermediate",
                "title": title.title(),
                "provider": "Tech Career Taxonomy",
                "description": desc,
                "skills": [x.strip() for x in skills.split(",") if x.strip()],
                "matched_tracks": tracks,
                "confidence_prior": conf,
                "matched_keywords": kws,
                "source_url": None,
                "is_free": True,
                "label_quality": "silver",
            })
            for t in tracks:
                track_counts[t] += 1

    # 2) Coursera 2024 Courses (strictly tech-filtered, balanced cap per primary track)
    coursera_csv = cache_dir / "coursera_2024.csv"
    if coursera_csv.exists():
        df_c = pd.read_csv(coursera_csv)
        per_track_c = Counter()
        for idx, r in df_c.iterrows():
            title = str(r.get("title", "")).strip()
            skills = parse_coursera_skills(r.get("Skills", ""))
            desc = clean_coursera_desc(str(r.get("Description", "")))
            url = str(r.get("URL", "")).strip()
            org = str(r.get("Organization", "")).strip()
            lvl = normalize_level(r.get("Level", ""))
            sched = str(r.get("Schedule", "")).strip()
            tracks, conf, kws = score_tracks(title, skills, desc, compiled)
            if not tracks or conf < 0.72:
                continue
            primary = tracks[0]
            if per_track_c[primary] >= max_per_track:
                continue
            dkey = dedup_hash(title, url)
            if dkey in seen_hashes:
                continue
            seen_hashes.add(dkey)
            per_track_c[primary] += 1
            rows_out.append({
                "id": f"hf-coursera-{idx}",
                "source_dataset": "azrai99/coursera-course-dataset",
                "language": "en",
                "kind": "course",
                "level": lvl,
                "title": title,
                "provider": org if org and org != "nan" else "Coursera",
                "duration": sched if sched and sched != "nan" else None,
                "description": desc,
                "skills": [x.strip() for x in skills.split(",") if x.strip()][:12],
                "matched_tracks": tracks,
                "confidence_prior": conf,
                "matched_keywords": kws,
                "source_url": normalize_url(url) or None,
                "is_free": False,
                "label_quality": "silver",
            })
            for t in tracks:
                track_counts[t] += 1

    # 3) drelhaj/ArabJobs (strictly tech/IT/design Arabic & bilingual MENA roles)
    arab_csv = cache_dir / "ArabJobs.csv"
    if arab_csv.exists():
        df_ar = pd.read_csv(arab_csv)
        tech_mask = df_ar["job_category"].isin(["تكنولوجيا المعلومات", "إعلام وتصميم", "هندسة"])
        for idx, r in df_ar[tech_mask].iterrows():
            title = str(r.get("job_title", "")).strip()
            desc = str(r.get("description", "")).strip()
            prof = str(r.get("profession", "")).strip()
            tracks, conf, kws = score_tracks(title, prof, desc, compiled)
            # Only retain rows matching concrete software/data/security/design tech skills
            if not tracks:
                continue
            dkey = dedup_hash(title + desc[:40])
            if dkey in seen_hashes:
                continue
            seen_hashes.add(dkey)
            has_ar = bool(re.search(r"[\u0600-\u06FF]", title + " " + desc))
            has_en = bool(re.search(r"[a-zA-Z]{2,}", title + " " + desc))
            lang = "mixed" if (has_ar and has_en) else ("ar" if has_ar else "en")
            rows_out.append({
                "id": f"hf-arabjobs-{idx}",
                "source_dataset": "drelhaj/ArabJobs",
                "language": lang,
                "kind": "training",
                "level": "intermediate",
                "title": title,
                "provider": f"MENA Market ({r.get('country', 'Egypt')})",
                "description": desc[:500],
                "skills": [prof] if prof and prof != "nan" else [],
                "matched_tracks": tracks,
                "confidence_prior": conf,
                "matched_keywords": kws,
                "source_url": None,
                "is_free": True,
                "label_quality": "silver",
            })
            for t in tracks:
                track_counts[t] += 1

    with open(OUT_SILVER_PATH, "w", encoding="utf-8") as f:
        for row in rows_out:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    summary = {
        "total_silver_rows": len(rows_out),
        "by_source": dict(Counter(r["source_dataset"] for r in rows_out)),
        "by_kind": dict(Counter(r["kind"] for r in rows_out)),
        "by_language": dict(Counter(r["language"] for r in rows_out)),
        "track_coverage": dict(sorted(track_counts.items())),
    }
    OUT_SUMMARY_PATH.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
