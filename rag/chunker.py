"""Slide- and page-aware bilingual chunker preserving code blocks and math equations."""

from __future__ import annotations

import hashlib
import math
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import pymupdf
from pptx import Presentation

from engine.schemas import normalize_course_code
from ml.lecture_extractor import CODE_LINE_PATTERN, MATH_LINE_PATTERN
from rag.schemas import LectureChunk, RagScope

WHITESPACE_COLLAPSE_RE = re.compile(r"[ \t]+")


@dataclass(frozen=True)
class RawSlidePageUnit:
    """Extracted text unit representing a single PDF page or PPTX slide."""

    page_or_slide_num: int
    raw_text: str
    section_title: str = ""


def compute_file_hash(file_path: Path) -> str:
    h = hashlib.sha256()
    with file_path.open("rb") as handle:
        for block in iter(lambda: handle.read(65536), b""):
            h.update(block)
    return h.hexdigest()


def compute_text_hash(text: str) -> str:
    normalized = re.sub(r"\s+", " ", text.strip())
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:24]


def _normalize_extracted_line(line: str) -> str:
    """Normalize PDF/PPTX presentation forms (NFKC) and collapse horizontal whitespace."""
    return WHITESPACE_COLLAPSE_RE.sub(" ", unicodedata.normalize("NFKC", line)).strip()


def _find_repeated_boilerplate_lines(
    unit_line_lists: list[list[str]],
    edge_only_lists: list[list[str]] | None = None,
) -> set[str]:
    """Identify repeated running headers/footers across pages or slides."""
    num_units = len(unit_line_lists)
    if num_units < 3:
        return set()

    edge_threshold = max(2, math.ceil(num_units * 0.6))
    body_threshold = max(3, math.ceil(num_units * 0.7))
    edge_counts: Counter[str] = Counter()
    body_counts: Counter[str] = Counter()

    for idx, lines in enumerate(unit_line_lists):
        if not lines:
            continue
        edges = set(edge_only_lists[idx]) if edge_only_lists is not None else {lines[0], lines[-1]}
        for ln in edges:
            if 0 < len(ln) <= 80:
                edge_counts[ln] += 1
        for ln in set(lines):
            if 0 < len(ln) <= 80:
                body_counts[ln] += 1

    repeated = {ln for ln, cnt in edge_counts.items() if cnt >= edge_threshold}
    repeated.update(ln for ln, cnt in body_counts.items() if cnt >= body_threshold)
    return repeated


def _extract_pdf_units(path: Path) -> list[RawSlidePageUnit]:
    raw_pages: list[tuple[int, list[str]]] = []

    with pymupdf.open(path) as doc:
        for idx, page in enumerate(doc, start=1):
            text = page.get_text("text") or ""
            lines = [
                cleaned
                for ln in text.splitlines()
                if (cleaned := _normalize_extracted_line(ln))
            ]
            if lines:
                raw_pages.append((idx, lines))

    edge_lists = [
        [lines[0], lines[-1]] if len(lines) >= 3 else []
        for _, lines in raw_pages
    ]
    repeated = _find_repeated_boilerplate_lines(
        [lines for _, lines in raw_pages],
        edge_only_lists=edge_lists,
    )

    units: list[RawSlidePageUnit] = []
    for page_num, lines in raw_pages:
        cleaned_lines = [ln for ln in lines if ln not in repeated] or lines
        first_line = cleaned_lines[0]
        section_title = (
            first_line
            if len(first_line) <= 100 and not CODE_LINE_PATTERN.search(first_line)
            else ""
        )
        units.append(
            RawSlidePageUnit(
                page_or_slide_num=page_num,
                raw_text="\n".join(cleaned_lines),
                section_title=section_title,
            )
        )
    return units


def _extract_pptx_units(path: Path) -> list[RawSlidePageUnit]:
    raw_slides: list[tuple[int, str, list[str], str]] = []
    edge_lists: list[list[str]] = []
    prs = Presentation(str(path))

    for idx, slide in enumerate(prs.slides, start=1):
        title = ""
        body_lines: list[str] = []
        slide_edges: list[str] = []

        if slide.shapes.title and slide.shapes.title.has_text_frame:
            title = _normalize_extracted_line(slide.shapes.title.text_frame.text)

        for shape in slide.shapes:
            if shape.has_text_frame:
                shape_lines = [
                    cleaned
                    for ln in shape.text_frame.text.splitlines()
                    if (cleaned := _normalize_extracted_line(ln))
                ]
                if shape_lines:
                    body_lines.extend(shape_lines)
                    if len(shape_lines) >= 2:
                        slide_edges.extend([shape_lines[0], shape_lines[-1]])
            if shape.has_table:
                for row in shape.table.rows:
                    row_txt = " | ".join(
                        cleaned
                        for cell in row.cells
                        if (cleaned := _normalize_extracted_line(cell.text))
                    )
                    if row_txt:
                        body_lines.append(row_txt)

        notes = ""
        if slide.has_notes_slide and slide.notes_slide.notes_text_frame:
            notes = "\n".join(
                cleaned
                for ln in slide.notes_slide.notes_text_frame.text.splitlines()
                if (cleaned := _normalize_extracted_line(ln))
            )

        if body_lines or notes:
            raw_slides.append((idx, title[:100], body_lines, notes))
            edge_lists.append(slide_edges)

    repeated = _find_repeated_boilerplate_lines(
        [body_lines for _, _, body_lines, _ in raw_slides],
        edge_only_lists=edge_lists,
    )

    units: list[RawSlidePageUnit] = []
    for slide_num, title, body_lines, notes in raw_slides:
        cleaned_body = [ln for ln in body_lines if ln not in repeated] or body_lines
        parts = list(cleaned_body)
        if notes:
            parts.append(f"[Speaker Notes]\n{notes}")
        combined = "\n".join(parts).strip()
        if combined:
            units.append(
                RawSlidePageUnit(
                    page_or_slide_num=slide_num,
                    raw_text=combined,
                    section_title=title,
                )
            )
    return units


def _extract_text_units(path: Path) -> list[RawSlidePageUnit]:
    content = path.read_text(encoding="utf-8", errors="ignore").strip()
    if not content:
        return []
    raw_sections = re.split(r"\n\s*---+\s*\n|\f", content)
    units: list[RawSlidePageUnit] = []
    for idx, sec in enumerate(raw_sections, start=1):
        cleaned = sec.strip()
        if not cleaned:
            continue
        first_line = cleaned.splitlines()[0].strip()
        section_title = first_line[:100] if len(first_line) <= 100 else ""
        units.append(
            RawSlidePageUnit(
                page_or_slide_num=idx,
                raw_text=cleaned,
                section_title=section_title,
            )
        )
    return units


def extract_page_units(file_path: Path | str) -> list[RawSlidePageUnit]:
    """Extract clean page/slide units from .pdf, .pptx, or .txt/.md files."""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Lecture file not found: {path}")
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return _extract_pdf_units(path)
    if suffix == ".pptx":
        return _extract_pptx_units(path)
    if suffix in {".txt", ".md"}:
        return _extract_text_units(path)
    raise ValueError(
        f"Unsupported lecture file extension '{path.suffix}'. Allowed: .pdf, .pptx, .txt, .md."
    )


def _split_unit_into_blocks(text: str) -> list[str]:
    """Group consecutive code or prose lines so code blocks are never cut mid-function."""
    lines = text.splitlines()
    blocks: list[str] = []
    current_lines: list[str] = []
    in_code_block = False

    for raw_line in lines:
        line = raw_line.rstrip()
        stripped = line.strip()
        is_code = bool(CODE_LINE_PATTERN.search(stripped))

        if not stripped:
            if current_lines and not in_code_block:
                blocks.append("\n".join(current_lines))
                current_lines = []
            elif current_lines and in_code_block:
                # End code block on blank line after non-indented closing or empty gap
                blocks.append("\n".join(current_lines))
                current_lines = []
                in_code_block = False
            continue

        if is_code and not in_code_block and current_lines:
            blocks.append("\n".join(current_lines))
            current_lines = [line]
            in_code_block = True
        else:
            if is_code:
                in_code_block = True
            current_lines.append(line)

    if current_lines:
        blocks.append("\n".join(current_lines))
    return blocks


def _split_oversized_block(block: str, max_chars: int) -> list[str]:
    """Split a single long non-blank-line block along line boundaries (needed for PDF text)."""
    if len(block) <= max_chars:
        return [block]

    units: list[str] = []
    for line in block.splitlines():
        if len(line) <= max_chars:
            units.append(line)
            continue
        words = line.split()
        buf: list[str] = []
        buf_len = 0
        for word in words:
            add_len = len(word) + (1 if buf else 0)
            if buf and buf_len + add_len > max_chars:
                units.append(" ".join(buf))
                buf = [word]
                buf_len = len(word)
            else:
                buf.append(word)
                buf_len += add_len
        if buf:
            units.append(" ".join(buf))

    parts: list[str] = []
    cur: list[str] = []
    cur_len = 0
    for item in units:
        add_len = len(item) + (1 if cur else 0)
        if cur and cur_len + add_len > max_chars:
            parts.append("\n".join(cur))
            overlap = [cur[-1]] if len(cur[-1]) <= 200 and len(cur[-1]) + len(item) + 1 <= max_chars else []
            cur = overlap + [item]
            cur_len = sum(len(x) for x in cur) + max(len(cur) - 1, 0)
        else:
            cur.append(item)
            cur_len += add_len
    if cur:
        parts.append("\n".join(cur))
    return parts


def _split_large_unit(text: str, max_chars: int = 1600) -> list[str]:
    if len(text) <= max_chars:
        return [text]

    blocks: list[str] = []
    for raw_block in _split_unit_into_blocks(text):
        blocks.extend(_split_oversized_block(raw_block, max_chars))

    chunks: list[str] = []
    current: list[str] = []
    current_len = 0

    for block in blocks:
        block_len = len(block)
        if current and current_len + block_len + 2 > max_chars:
            chunks.append("\n\n".join(current))
            # Keep last non-huge block as overlap context for continuity
            overlap = (
                [current[-1]]
                if len(current[-1]) <= 300 and len(current[-1]) + block_len + 2 <= max_chars
                else []
            )
            current = overlap + [block]
            current_len = sum(len(b) for b in current) + 2 * max(len(current) - 1, 0)
        else:
            current.append(block)
            current_len += block_len + (2 if len(current) > 1 else 0)

    if current:
        chunks.append("\n\n".join(current))
    return chunks


def _detect_code_and_math(text: str) -> tuple[bool, bool]:
    has_code = False
    has_math = False
    for line in text.splitlines():
        s = line.strip()
        if not s:
            continue
        if CODE_LINE_PATTERN.search(s):
            has_code = True
        if MATH_LINE_PATTERN.search(s):
            has_math = True
        if has_code and has_math:
            break
    return has_code, has_math


def chunk_lecture_file(
    file_path: Path | str,
    document_id: str,
    scope: RagScope,
    owner_id: str,
    course_code: str | None = None,
    display_file_name: str | None = None,
    max_chars: int = 1600,
) -> tuple[list[LectureChunk], int, str]:
    """Parse and chunk a lecture file into metadata-rich LectureChunk items.

    Returns (chunks, total_pages_or_slides, file_hash).
    """
    path = Path(file_path)
    file_hash = compute_file_hash(path)
    units = extract_page_units(path)
    norm_course = normalize_course_code(course_code) if course_code else None
    file_name = display_file_name or path.name

    chunks: list[LectureChunk] = []
    chunk_counter = 0

    for unit in units:
        sub_texts = _split_large_unit(unit.raw_text, max_chars=max_chars)
        for sub_txt in sub_texts:
            cleaned = sub_txt.strip()
            if not cleaned:
                continue
            has_code, has_math = _detect_code_and_math(cleaned)
            chunks.append(
                LectureChunk(
                    chunk_id=f"{document_id}_p{unit.page_or_slide_num}_c{chunk_counter}",
                    document_id=document_id,
                    course_code=norm_course,
                    scope=scope,
                    owner_id=owner_id,
                    file_name=file_name,
                    page_or_slide_num=unit.page_or_slide_num,
                    chunk_index=chunk_counter,
                    section_title=unit.section_title,
                    text=cleaned,
                    has_code=has_code,
                    has_math=has_math,
                    text_hash=compute_text_hash(cleaned),
                )
            )
            chunk_counter += 1

    return chunks, len(units), file_hash
