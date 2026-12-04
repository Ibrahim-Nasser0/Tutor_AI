"""HTML and post-text metadata extractor for external courses, trainings, and internships."""

from __future__ import annotations

import re
from collections.abc import Callable
from datetime import datetime
from typing import Any, Literal
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

import httpx
from bs4 import BeautifulSoup
from pydantic import BaseModel

TRACKING_QUERY_PARAMS: frozenset[str] = frozenset(
    {
        "fbclid",
        "gclid",
        "mc_cid",
        "mc_eid",
        "ref",
        "ref_src",
        "si",
        "feature",
        "igshid",
        "__tn__",
    }
)


def canonicalize_url(url: str | None) -> str:
    """Normalize URLs by stripping UTM/tracking params, fragments, and trailing slashes."""
    if not url or not url.strip():
        return ""
    parsed = urlsplit(url.strip())
    scheme = parsed.scheme.lower() or "https"
    netloc = parsed.netloc.lower().removeprefix("www.")
    path = parsed.path.rstrip("/") or ""
    kept_params = [
        (k, v)
        for k, v in parse_qsl(parsed.query, keep_blank_values=False)
        if not k.lower().startswith("utm_")
        and not k.lower().startswith("__cft__")
        and k.lower() not in TRACKING_QUERY_PARAMS
    ]
    kept_params.sort()
    query = urlencode(kept_params)
    return urlunsplit((scheme, netloc, path, query, ""))

OpportunityKind = Literal["course", "training", "internship"]
OpportunityLevel = Literal["beginner", "intermediate", "advanced"]

ISO_DATE_RE = re.compile(r"\b(20\d{2}-\d{2}-\d{2})\b")
SLASH_DATE_RE = re.compile(r"\b(\d{1,2})[/-](\d{1,2})[/-](20\d{2})\b")
ARABIC_MONTHS: dict[str, int] = {
    "يناير": 1,
    "فبراير": 2,
    "مارس": 3,
    "ابريل": 4,
    "أبريل": 4,
    "مايو": 5,
    "يونيو": 6,
    "يوليو": 7,
    "أغسطس": 8,
    "اغسطس": 8,
    "سبتمبر": 9,
    "أكتوبر": 10,
    "اكتوبر": 10,
    "نوفمبر": 11,
    "ديسمبر": 12,
}
ARABIC_MONTH_DATE_RE = re.compile(
    r"(?:من\s+\d{1,2}\s+(?:إلى|الى)\s+)?(\d{1,2})\s+("
    + "|".join(ARABIC_MONTHS.keys())
    + r")(?:\s+(20\d{2}))?"
)
MARKDOWN_LINK_RE = re.compile(r"\[([^\]]+)\]\((https?://[^)\s]+)\)")
RAW_URL_RE = re.compile(r"https?://[^\s\])<>]+")
UI_NOISE_RE = re.compile(r"(?:عرض\s+أقل|عرض\s+المزيد|See\s+more|See\s+less)\s*$", re.IGNORECASE)
DURATION_RE = re.compile(
    r"\b(\d+)\s*(weeks?|wks?|w|hours?|hrs?|h|months?|mos?|days?|d|أسابيع|أسبوع|اسبوع|ساعات|ساعة|ساعه|أشهر|شهر|أيام|ايام|يوم)\b",
    re.IGNORECASE,
)
PROVIDER_LINE_RE = re.compile(
    r"(?:provider|offered by|organized by|by|مقدم من|مقدمة من|الجهة)\s*[:\-]\s*([^\n,|]+)",
    re.IGNORECASE,
)
HASHTAG_HUB_RE = re.compile(r"#(Creativa[A-Za-z0-9_]*|GDSC[A-Za-z0-9_]*|IEEE[A-Za-z0-9_]*)", re.I)

KNOWN_PROVIDERS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bITI\b|معهد تكنولوجيا المعلومات", re.I), "ITI"),
    (re.compile(r"\bDEPI\b|مبادرة رواد مصر الرقمية|رواد مصر", re.I), "DEPI"),
    (re.compile(r"\bNTI\b|المعهد القومي للاتصالات", re.I), "NTI"),
    (re.compile(r"\bISF\b|صندوق رعاية المبتكرين", re.I), "ISF"),
    (re.compile(r"\bECPC\b|\bICPC\b", re.I), "ICPC / ECPC"),
    (re.compile(r"Creativa|كريتيفا|إبداع مصر", re.I), "Creativa Hub"),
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
    if unit in {"week", "weeks", "wk", "wks", "w", "أسبوع", "اسبوع", "أسابيع"}:
        return f"{num}w"
    if unit in {"hour", "hours", "hr", "hrs", "h", "ساعة", "ساعه", "ساعات"}:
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
    ar_match = ARABIC_MONTH_DATE_RE.search(text)
    if ar_match:
        day = int(ar_match.group(1))
        month = ARABIC_MONTHS.get(ar_match.group(2), 0)
        year = int(ar_match.group(3)) if ar_match.group(3) else datetime.now().year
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
            "ورشة",
            "منحة",
            "حاضنة",
            "احتضان",
            "incubator",
            "accelerator",
            "على مدار",
            "سجل دلوقتي",
            "قدّم دلوقتي",
            "قدم دلوقتي",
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
            "ازاي تتعلم",
            "ازاى تتعلم",
            "إزاي تتعلم",
        )
    ):
        return "beginner"
    if re.search(
        r"\badvanced\b|\bexpert\b|\bsenior\b|production-grade|مستوى\s+متقدم|للمحترفين",
        low,
    ):
        return "advanced"
    return "intermediate"


def _detect_is_free(text: str) -> bool:
    low = text.lower()
    has_free = any(
        kw in low
        for kw in (
            "free",
            "100% free",
            "scholarship",
            "grant",
            "funding",
            "incubator",
            "accelerator",
            "مجاني",
            "مجاناً",
            "مجانا",
            "منحة",
            "دعم مالي",
            "تمويل",
            "حاضنة",
        )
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
    hub_match = HASHTAG_HUB_RE.search(text)
    if hub_match:
        tag = hub_match.group(1)
        return re.sub(r"([a-z])([A-Z])", r"\1 \2", tag).replace("_", " ").strip()
    for pattern, name in KNOWN_PROVIDERS:
        if pattern.search(text):
            return name
    if source_url:
        host = urlsplit(source_url).netloc.lower().removeprefix("www.")
        if host:
            return host
    return "Unknown Provider"


def _clean_social_text_and_extract_url(text: str) -> tuple[str, str | None]:
    """Strip Facebook markdown wrappers/tracking noise and extract primary info/form URL."""
    extracted_url: str | None = None

    def _replace_md_link(m: re.Match[str]) -> str:
        nonlocal extracted_url
        label = m.group(1).strip()
        href = m.group(2).strip()
        if "/hashtag/" in href or label.startswith("#"):
            return label
        if extracted_url is None:
            extracted_url = canonicalize_url(href)
        if label.startswith("http"):
            return canonicalize_url(label)
        return label

    cleaned = MARKDOWN_LINK_RE.sub(_replace_md_link, text or "")
    if extracted_url is None:
        for raw_match in RAW_URL_RE.finditer(cleaned):
            candidate = raw_match.group(0)
            if "/hashtag/" not in candidate:
                extracted_url = canonicalize_url(candidate)
                break
    cleaned = UI_NOISE_RE.sub("", cleaned).strip()
    return cleaned, extracted_url


class OpportunityExtractor:
    """Extracts structured fields from raw announcement text, HTML, or URLs."""

    def extract_from_text(
        self,
        text: str,
        source_url: str | None = None,
        overrides: dict[str, Any] | None = None,
    ) -> ExtractedOpportunity:
        cleaned_raw, detected_url = _clean_social_text_and_extract_url(text or "")
        effective_url = source_url or detected_url
        cleaned = re.sub(r"\r\n?", "\n", cleaned_raw).strip()
        lines = [line.strip() for line in cleaned.splitlines() if line.strip()]
        ov = overrides or {}

        title = str(ov.get("title") or (lines[0] if lines else "Untitled Opportunity"))
        title = re.sub(r"\s+", " ", title).strip()[:200]

        dur_match = DURATION_RE.search(cleaned)
        duration = str(ov.get("duration")) if ov.get("duration") else (
            _normalize_duration(dur_match) if dur_match else None
        )

        provider = str(ov.get("provider") or _detect_provider(cleaned, effective_url))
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
            source_url=effective_url,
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
