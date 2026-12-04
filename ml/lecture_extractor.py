"""Extract structured lecture features, cold-start priors, and topics from PDF/PPTX."""

from __future__ import annotations

import re
from collections.abc import Sequence
from pathlib import Path

import pymupdf
import numpy as np
from pptx import Presentation
from pydantic import BaseModel, Field
from sklearn.feature_extraction.text import TfidfVectorizer

CODE_LINE_PATTERN = re.compile(
    r"(^\s*(def|class|import|from|for|while|if|elif|else|return|public|private|void|int|float|double|SELECT|CREATE|INSERT|#include)\b)"
    r"|(\{|\}|;\s*$|=>|->|printf\(|print\(|console\.log\()",
    re.IGNORECASE,
)

MATH_LINE_PATTERN = re.compile(
    r"([∑∫∏∂∇√≤≥≠≈∈∀∃αβγδεζηθλμπρστφψωΣΠΔΘΩ])"
    r"|(\b(theorem|lemma|proof|corollary|derivative|integral|matrix|eigenvalue|eigenvector|variance|probability|gradient)\b)"
    r"|(نظرية|برهان|إثبات|تكامل|تفاضل|مصفوفة|معادلة|احتمال|انحدار)"
    r"|(\w+\s*=\s*[\w\d\(\)\+\-\*/\^]+)"
    r"|(\^\s*[\{\d\w]+)",
    re.IGNORECASE,
)

BASIC_STOPWORDS: frozenset[str] = frozenset(
    {
        "the", "and", "for", "with", "that", "this", "from", "are", "was", "were",
        "have", "has", "will", "can", "into", "using", "used", "use", "about",
        "slide", "lecture", "chapter", "week", "page", "introduction", "overview",
        "في", "من", "على", "إلى", "عن", "مع", "هذا", "هذه", "التي", "الذي", "أو",
        "ما", "تم", "كل", "بين", "حيث", "كما", "بعد", "قبل", "محاضرة", "الفصل",
    }
)


class LectureProfile(BaseModel):
    """Structured NLP summary and cold-start priors extracted from course lectures."""

    files_processed: int = 0
    total_pages_or_slides: int = 0
    avg_slides_per_lecture: float = 0.0
    code_density: float = 0.0
    math_density: float = 0.0
    memorization_density: float = 1.0
    prior_difficulty: float = 2.0
    prior_gpa_ease: float = 3.8
    topics: list[str] = Field(default_factory=list)
    brief_ar: str = ""
    extracted_text: str = ""


def _read_pdf_units(path: Path) -> list[str]:
    units: list[str] = []
    with pymupdf.open(path) as doc:
        for page in doc:
            text = page.get_text("text") or ""
            if text.strip():
                units.append(text)
    return units


def _read_pptx_units(path: Path) -> list[str]:
    units: list[str] = []
    pres = Presentation(str(path))
    for slide in pres.slides:
        parts: list[str] = []
        for shape in slide.shapes:
            if shape.has_text_frame:
                parts.append(shape.text_frame.text)
            if shape.has_table:
                for row in shape.table.rows:
                    parts.append(" ".join(cell.text for cell in row.cells))
        text = "\n".join(p for p in parts if p.strip())
        if text.strip():
            units.append(text)
    return units


def _read_text_units(path: Path) -> list[str]:
    content = path.read_text(encoding="utf-8", errors="ignore")
    if not content.strip():
        return []
    chunks = [chunk.strip() for chunk in content.split("\n\n") if chunk.strip()]
    return chunks or [content.strip()]


def _extract_top_topics(units: list[str], top_k: int = 8) -> list[str]:
    cleaned_units = [
        " ".join(
            tok
            for tok in re.findall(r"[\w\+\#\-]{3,}", unit.lower())
            if tok not in BASIC_STOPWORDS and not tok.isdigit()
        )
        for unit in units
    ]
    non_empty = [u for u in cleaned_units if u.strip()]
    if not non_empty:
        return []

    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        max_features=300,
        sublinear_tf=True,
        token_pattern=r"(?u)\b[\w\+\#\-]{3,}\b",
    )
    try:
        matrix = vectorizer.fit_transform(non_empty)
    except ValueError:
        return []

    scores = np.asarray(matrix.mean(axis=0)).ravel()
    terms = vectorizer.get_feature_names_out()
    ranked_indices = np.argsort(scores)[::-1]

    topics: list[str] = []
    seen_tokens: set[str] = set()
    for idx in ranked_indices:
        term = str(terms[idx]).strip()
        if not term or term in BASIC_STOPWORDS:
            continue
        words = term.split()
        if any(w in BASIC_STOPWORDS for w in words):
            continue
        if term not in seen_tokens:
            seen_tokens.add(term)
            topics.append(term)
        if len(topics) >= top_k:
            break
    return topics


def _build_arabic_brief(
    topics: list[str],
    math_density: float,
    code_density: float,
    memorization_density: float,
) -> str:
    if code_density >= math_density and code_density >= 0.20:
        nature = "محتوى يغلب عليه التطبيق البرمجي والأكواد العملية"
    elif math_density >= 0.20:
        nature = "محتوى يعتمد على المعادلات الرياضية والإثباتات"
    elif memorization_density >= 0.70:
        nature = "محتوى نظري يعتمد بشكل أساسي على المفاهيم والاستيعاب"
    else:
        nature = "محتوى متوازن بين الشرح المفاهيمي والتطبيقات"

    if topics:
        topics_preview = "، ".join(topics[:5])
        return f"{nature}، وتركز المحاضرات على: {topics_preview}."
    return f"{nature}."


def extract_course_lecture_profile(
    file_paths: Sequence[Path | str],
    top_k_topics: int = 8,
) -> LectureProfile:
    """Parse .pdf/.pptx lecture decks and compute densities, priors, and topics."""
    paths = [Path(p) for p in file_paths]
    if not paths:
        raise ValueError("At least one lecture file path must be provided.")

    all_units: list[str] = []
    files_processed = 0

    for path in paths:
        if not path.exists():
            raise FileNotFoundError(f"Lecture file not found: {path}")
        suffix = path.suffix.lower()
        if suffix == ".pdf":
            units = _read_pdf_units(path)
        elif suffix == ".pptx":
            units = _read_pptx_units(path)
        elif suffix in {".txt", ".md"}:
            units = _read_text_units(path)
        else:
            raise ValueError(
                f"Unsupported lecture file extension '{path.suffix}'. Expected .pdf or .pptx."
            )
        files_processed += 1
        all_units.extend(units)

    total_units = len(all_units)
    avg_slides = total_units / files_processed if files_processed > 0 else 0.0

    lines = [
        line.strip()
        for unit in all_units
        for line in unit.splitlines()
        if line.strip()
    ]
    total_lines = len(lines)

    code_lines = 0
    math_lines = 0
    for line in lines:
        if CODE_LINE_PATTERN.search(line):
            code_lines += 1
        elif MATH_LINE_PATTERN.search(line):
            math_lines += 1

    if total_lines > 0:
        code_density = round(code_lines / total_lines, 4)
        math_density = round(math_lines / total_lines, 4)
        memorization_density = round(max(0.0, 1.0 - code_density - math_density), 4)
    else:
        code_density = 0.0
        math_density = 0.0
        memorization_density = 1.0

    raw_diff = (
        2.0
        + 1.8 * math_density
        + 1.2 * code_density
        + 0.015 * avg_slides
    )
    prior_difficulty = round(float(np.clip(raw_diff, 1.0, 5.0)), 4)
    prior_gpa_ease = round(float(np.clip(5.8 - prior_difficulty, 1.0, 5.0)), 4)

    topics = _extract_top_topics(all_units, top_k=top_k_topics)
    brief_ar = _build_arabic_brief(
        topics=topics,
        math_density=math_density,
        code_density=code_density,
        memorization_density=memorization_density,
    )

    return LectureProfile(
        files_processed=files_processed,
        total_pages_or_slides=total_units,
        avg_slides_per_lecture=round(avg_slides, 2),
        code_density=code_density,
        math_density=math_density,
        memorization_density=memorization_density,
        prior_difficulty=prior_difficulty,
        prior_gpa_ease=prior_gpa_ease,
        topics=topics,
        brief_ar=brief_ar,
        extracted_text="\n".join(all_units),
    )
