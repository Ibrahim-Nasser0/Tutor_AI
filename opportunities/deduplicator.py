"""URL canonicalization and TF-IDF cosine near-duplicate filtering."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from pydantic import BaseModel
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from ml.text_utils import normalize_bilingual_text
from opportunities.extractor import ExtractedOpportunity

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
        if not k.lower().startswith("utm_") and k.lower() not in TRACKING_QUERY_PARAMS
    ]
    kept_params.sort()
    query = urlencode(kept_params)
    return urlunsplit((scheme, netloc, path, query, ""))


class DuplicateMatch(BaseModel):
    """Information about a detected duplicate or near-duplicate opportunity."""

    matched_id: str | None = None
    matched_title: str
    reason: str
    similarity: float


def _item_text(item: ExtractedOpportunity | dict[str, Any] | str) -> str:
    if isinstance(item, str):
        return item
    if isinstance(item, ExtractedOpportunity):
        return f"{item.title} {item.provider} {item.raw_text}".strip()
    return " ".join(
        str(item.get(k, "") or "")
        for k in ("title", "provider", "description", "raw_text")
    ).strip()


def _item_url(item: ExtractedOpportunity | dict[str, Any] | str) -> str:
    if isinstance(item, str):
        return ""
    if isinstance(item, ExtractedOpportunity):
        return item.source_url or ""
    return str(item.get("source_url") or "")


def _item_id(item: ExtractedOpportunity | dict[str, Any] | str) -> str | None:
    if isinstance(item, str):
        return None
    if isinstance(item, ExtractedOpportunity):
        return item.id
    val = item.get("id")
    return str(val) if val is not None else None


def _item_title(item: ExtractedOpportunity | dict[str, Any] | str) -> str:
    if isinstance(item, str):
        return item[:80]
    if isinstance(item, ExtractedOpportunity):
        return item.title
    return str(item.get("title") or "")


class OpportunityDeduplicator:
    """Detects identical canonical URLs and near-duplicate announcements (cosine >= 0.88)."""

    def __init__(self, similarity_threshold: float = 0.88) -> None:
        self.similarity_threshold = similarity_threshold

    def find_duplicate(
        self,
        candidate: ExtractedOpportunity | dict[str, Any] | str,
        existing: Sequence[ExtractedOpportunity | dict[str, Any] | str],
    ) -> DuplicateMatch | None:
        if not existing:
            return None

        cand_url = canonicalize_url(_item_url(candidate))
        if cand_url:
            for item in existing:
                ex_url = canonicalize_url(_item_url(item))
                if ex_url and cand_url == ex_url:
                    return DuplicateMatch(
                        matched_id=_item_id(item),
                        matched_title=_item_title(item),
                        reason="canonical_url_match",
                        similarity=1.0,
                    )

        cand_norm = normalize_bilingual_text(_item_text(candidate))
        existing_norms = [normalize_bilingual_text(_item_text(item)) for item in existing]
        if not cand_norm or not any(existing_norms):
            return None

        vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            sublinear_tf=True,
            token_pattern=r"(?u)\b[\w\+\#\.\-]+\b",
        )
        try:
            matrix = vectorizer.fit_transform([cand_norm, *existing_norms])
        except ValueError:
            return None

        sims = cosine_similarity(matrix[0:1], matrix[1:]).ravel()
        best_idx = int(sims.argmax())
        best_sim = float(sims[best_idx])
        if best_sim >= self.similarity_threshold:
            matched_item = existing[best_idx]
            return DuplicateMatch(
                matched_id=_item_id(matched_item),
                matched_title=_item_title(matched_item),
                reason="cosine_near_duplicate",
                similarity=round(best_sim, 4),
            )
        return None

    def deduplicate_batch(
        self, items: Sequence[ExtractedOpportunity]
    ) -> list[ExtractedOpportunity]:
        unique: list[ExtractedOpportunity] = []
        for item in items:
            if self.find_duplicate(item, unique) is None:
                unique.append(item)
        return unique
