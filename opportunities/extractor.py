"""HTML and post-text metadata extractor for external courses, trainings, and internships."""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import Any, Literal
from urllib.parse import urlsplit

import httpx
from bs4 import BeautifulSoup
from pydantic import BaseModel

OpportunityKind = Literal["course", "training", "internship"]
OpportunityLevel = Literal["beginner", "intermediate", "advanced"]

ISO_DATE_RE = re.compile(r"\b(20\d{2}-\d{2}-\d{2})\b")
SLASH_DATE_RE = re.compile(r"\b(\d{1,2})[/-](\d{1,2})[/-](20\d{2})\b")
DURATION_RE = re.compile(
    r"\b(\d+)\s*(weeks?|wks?|w|hours?|hrs?|h|months?|mos?|days?|d|أسابيع|أسبوع|ساعات|ساعة|أشهر|شهر)\b",
    re.IGNORECASE,
)
PROVIDER_LINE_RE = re.compile(
    r"(?:provider|offered by|organized by|by|مقدم من|مقدمة من|الجهة)\s*[:\-]\s*([^\n,|]+)",
    re.IGNORECASE,
)

KNOWN_PROVIDERS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bITI\b|معهد تكنولوجيا المعلومات", re.I), "ITI"),
    (re.compile(r"\bDEPI\b|مبادرة رواد مصر الرقمية|رواد مصر", re.I), "DEPI"),
    (re.compile(r"\bNTI\b|المعهد القومي للاتصالات", re.I), "NTI"),
    (re.compile(r"\bISF\b|صندوق رعاية المبتكرين", re.I), "ISF"),
    (re.compile(r"\bECPC\b|\bICPC\b", re.I), "ICPC / ECPC"),
    (re.compile(r"\bCoursera\b", re.I), "Coursera"),
    (re.compile(r"\bUdacity\b", re.I), "Udacity"),
    (re.compile(r"\bUdemy\b", re.I), "Udemy"),
    (re.compile(r"\bGoogle\b", re.I), "Google"),
    (re.compile(r"\bMicrosoft\b", re.I), "Microsoft"),
)


class ExtractedOpportunity(BaseModel):
    """Structured opportunity metadata extracted from HTML or raw text."""

    id: str | None = None
    title: str
    provider: str = "Unknown Provider"
    duration: str | None = None
    kind: OpportunityKind = "course"
    level: OpportunityLevel = "intermediate"
    deadline: str | None = None
    is_free: bool = True
    source_url: str | None = None
    raw_text: str = ""


def _normalize_duration(match: re.Match[str]) -> str:
    num = match.group(1)
    unit = match.group(2).lower()
    if unit in {"week", "weeks", "wk", "wks", "w", "أسبوع", "أسابيع"}:
        return f"{num}w"
    if unit in {"hour", "hours", "hr", "hrs", "h", "ساعة", "ساعات"}:
        return f"{num}h"
    if unit in {"month", "months", "mo", "mos", "شهر", "أشهر"}:
        return f"{num}mo"
    return f"{num}d"


def _extract_deadline(text: str) -> str | None:
    iso_match = ISO_DATE_RE.search(text)
    if iso_match:
        return iso_match.group(1)
    slash_match = SLASH_DATE_RE.search(text)
    if slash_match:
        day, month, year = (
            int(slash_match.group(1)),
            int(slash_match.group(2)),
            int(slash_match.group(3)),
        )
        if 1 <= month <= 12 and 1 <= day <= 31:
            return f"{year:04d}-{month:02d}-{day:02d}"
    return None


def _detect_kind(text: str) -> OpportunityKind:
    low = text.lower()
    if any(
        kw in low
        for kw in (
            "internship",
            "intern ",
            "summer intern",
            "تدريب صيفي",
            "تدريب خريجين",
        )
    ):
        return "internship"
    if any(
        kw in low
        for kw in (
            "training",
            "bootcamp",
            "cohort",
            "workshop",
            "fellowship",
            "grant",
            "تدريب",
            "معسكر",
            "ورشة عمل",
            "منحة",
        )
    ):
        return "training"
    return "course"


def _detect_level(text: str) -> OpportunityLevel:
    low = text.lower()
    if any(
        kw in low
        for kw in (
            "beginner",
            "from scratch",
            "introductory",
            "fundamentals",
            "مبتدئ",
            "من الصفر",
            "أساسيات",
        )
    ):
        return "beginner"
    if any(
        kw in low
        for kw in (
            "advanced",
            "expert",
            "senior",
            "production-grade",
            "متقدم",
            "احتراف",
        )
    ):
        return "advanced"
    return "intermediate"


def _detect_is_free(text: str) -> bool:
    low = text.lower()
    has_free = any(
        kw in low
        for kw in ("free", "100% free", "scholarship", "مجاني", "مجاناً", "مجانا", "منحة")
    )
    has_paid = any(
        kw in low
        for kw in ("paid", "tuition", "price:", "cost:", "egp", "usd", "$", "مدفوع", "رسوم")
    )
    if has_free and not ("not free" in low or "غير مجاني" in low):
        return True
    if has_paid:
        return False
    return True


def _detect_provider(text: str, source_url: str | None = None) -> str:
    match = PROVIDER_LINE_RE.search(text)
    if match:
        return match.group(1).strip()[:80]
    for pattern, name in KNOWN_PROVIDERS:
        if pattern.search(text):
            return name
    if source_url:
        host = urlsplit(source_url).netloc.lower().removeprefix("www.")
        if host:
            return host
    return "Unknown Provider"


class OpportunityExtractor:
    """Extracts structured fields from raw announcement text, HTML, or URLs."""

    def extract_from_text(
        self,
        text: str,
        source_url: str | None = None,
        overrides: dict[str, Any] | None = None,
    ) -> ExtractedOpportunity:
        cleaned = re.sub(r"\r\n?", "\n", text or "").strip()
        lines = [line.strip() for line in cleaned.splitlines() if line.strip()]
        ov = overrides or {}

        title = str(ov.get("title") or (lines[0] if lines else "Untitled Opportunity"))
        title = re.sub(r"\s+", " ", title).strip()[:200]

        dur_match = DURATION_RE.search(cleaned)
        duration = str(ov.get("duration")) if ov.get("duration") else (
            _normalize_duration(dur_match) if dur_match else None
        )

        provider = str(ov.get("provider") or _detect_provider(cleaned, source_url))
        kind = ov.get("kind") or _detect_kind(cleaned)
        level = ov.get("level") or _detect_level(cleaned)
        deadline = ov.get("deadline") if "deadline" in ov else _extract_deadline(cleaned)
        is_free = bool(ov["is_free"]) if "is_free" in ov else _detect_is_free(cleaned)

        return ExtractedOpportunity(
            title=title,
            provider=provider,
            duration=duration,
            kind=kind,
            level=level,
            deadline=deadline,
            is_free=is_free,
            source_url=source_url,
            raw_text=re.sub(r"\s+", " ", cleaned).strip(),
        )

    def extract_from_html(
        self,
        html: str,
        source_url: str | None = None,
        overrides: dict[str, Any] | None = None,
    ) -> ExtractedOpportunity:
        soup = BeautifulSoup(html or "", "html.parser")
        for tag in soup(["script", "style", "noscript", "nav", "footer", "aside"]):
            tag.decompose()

        title_candidates: list[str] = []
        og_title = soup.find("meta", property="og:title")
        if og_title and og_title.get("content"):
            title_candidates.append(str(og_title["content"]).strip())
        h1 = soup.find("h1")
        if h1 and h1.get_text(strip=True):
            title_candidates.append(h1.get_text(" ", strip=True))
        if soup.title and soup.title.string:
            title_candidates.append(soup.title.string.strip())

        provider_override = None
        og_site = soup.find("meta", property="og:site_name")
        if og_site and og_site.get("content"):
            provider_override = str(og_site["content"]).strip()

        body_text = soup.get_text("\n", strip=True)
        merged_overrides = dict(overrides or {})
        if title_candidates and "title" not in merged_overrides:
            merged_overrides["title"] = title_candidates[0]
        if provider_override and "provider" not in merged_overrides:
            merged_overrides["provider"] = provider_override

        return self.extract_from_text(
            body_text, source_url=source_url, overrides=merged_overrides
        )

    def extract_from_url(
        self,
        url: str,
        timeout: float = 10.0,
        fetcher: Callable[[str], str] | None = None,
        overrides: dict[str, Any] | None = None,
    ) -> ExtractedOpportunity:
        if fetcher is not None:
            html = fetcher(url)
        else:
            resp = httpx.get(url, follow_redirects=True, timeout=timeout)
            resp.raise_for_status()
            html = resp.text
        return self.extract_from_html(html, source_url=url, overrides=overrides)
