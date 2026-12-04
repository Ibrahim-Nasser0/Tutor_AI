"""Arabic character normalization, course-code extraction, and fuzzy course title matching."""

from __future__ import annotations

import re
from difflib import SequenceMatcher

from engine.dataset_loader import DatasetRepository
from engine.schemas import normalize_course_code
from ml.text_utils import normalize_arabic_chars

ARABIC_INDIC_TRANS = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")

COURSE_CODE_RE = re.compile(
    r"\b([a-zA-Z]{2,4})\s*[-\s]?\s*(\d{2,3})\b"
)
CODE_500_RE = re.compile(r"(?:^|\s)(500)(?=\s|$|[؟?!.,])")


def normalize_digits(text: str) -> str:
    """Convert Arabic-Indic digits (٠-٩) into ASCII digits (0-9)."""
    return text.translate(ARABIC_INDIC_TRANS)


def normalize_chat_text(text: str) -> str:
    """Normalize Arabic characters, digits, and spacing for chat intent & entity extraction."""
    if not text:
        return ""
    ascii_digits = normalize_digits(text)
    return normalize_arabic_chars(ascii_digits)


def extract_course_codes(
    text: str,
    valid_codes: set[str] | frozenset[str] | None = None,
) -> list[str]:
    """Extract normalized SCU course codes (e.g. 'mt 387', 'MT-387' -> 'MT387')."""
    cleaned = normalize_digits(text or "")
    found: list[str] = []
    seen: set[str] = set()

    for match in COURSE_CODE_RE.finditer(cleaned):
        candidate = normalize_course_code(f"{match.group(1)}{match.group(2)}")
        if valid_codes is not None and candidate not in valid_codes:
            continue
        if candidate not in seen:
            seen.add(candidate)
            found.append(candidate)

    if CODE_500_RE.search(cleaned):
        if valid_codes is None or "500" in valid_codes:
            if "500" not in seen:
                seen.add("500")
                found.append("500")

    return found


def _strip_arabic_prefixes(token: str) -> str:
    t = token.strip()
    for prefix in ("وال", "بال", "كال", "فال", "لل", "ال"):
        if t.startswith(prefix) and len(t) > len(prefix) + 2:
            return t[len(prefix) :]
    return t


def fuzzy_match_course_title(
    text: str,
    repo: DatasetRepository,
    min_score: float = 0.68,
) -> str | None:
    """Match an Arabic course title fragment in query text to a canonical course_code."""
    norm_query = normalize_chat_text(text).lower()
    if not norm_query:
        return None

    # Ignore generic filler words when comparing course titles
    query_tokens = {
        _strip_arabic_prefixes(tok)
        for tok in re.findall(r"[\w]+", norm_query)
        if tok not in {"ماده", "مادة", "كورس", "مقرر", "ايه", "عن", "ميعاد", "متطلب"}
    }

    best_code: str | None = None
    best_score = 0.0

    for code, course in repo.courses_by_code.items():
        norm_title = normalize_chat_text(course.title_ar).lower()
        clean_title = re.sub(r"[()\-]", " ", norm_title).strip()
        clean_title = re.sub(r"\s+", " ", clean_title)
        if not clean_title:
            continue

        # Strong exact title containment
        if clean_title in norm_query:
            return code

        title_tokens = {
            _strip_arabic_prefixes(tok)
            for tok in re.findall(r"[\w]+", clean_title)
            if len(tok) >= 3
        }
        if not title_tokens:
            continue

        overlap = len(title_tokens & query_tokens) / len(title_tokens)
        seq_ratio = SequenceMatcher(None, clean_title, norm_query).ratio()
        score = max(overlap, seq_ratio)
        if overlap >= 0.67:
            score = max(score, 0.75 + 0.2 * overlap)

        if score > best_score:
            best_score = score
            best_code = code

    return best_code if best_score >= min_score else None
