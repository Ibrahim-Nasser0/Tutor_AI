"""Opportunity preference matcher and alert filter for StudySync students."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

from pydantic import BaseModel, Field, field_validator

from ml.track_taxonomy import is_valid_track_slug
from opportunities.extractor import OpportunityKind, OpportunityLevel

AlertScope = Literal["all", "courses", "trainings"]


class StudentTrackPreferences(BaseModel):
    """Persisted career-track and notification settings for a student."""

    student_id: str = "me"
    selected_tracks: list[str] = Field(default_factory=list)
    primary_track: str | None = None
    alerts_enabled: bool = True
    alert_scope: AlertScope = "all"

    @field_validator("selected_tracks")
    @classmethod
    def _validate_selected_tracks(cls, values: list[str]) -> list[str]:
        cleaned: list[str] = []
        seen: set[str] = set()
        for raw in values:
            slug = raw.strip().lower()
            if not is_valid_track_slug(slug):
                raise ValueError(f"Invalid canonical track slug: '{raw}'")
            if slug not in seen:
                seen.add(slug)
                cleaned.append(slug)
        return cleaned

    @field_validator("primary_track")
    @classmethod
    def _validate_primary_track(cls, value: str | None) -> str | None:
        if value is None or not value.strip():
            return None
        slug = value.strip().lower()
        if not is_valid_track_slug(slug):
            raise ValueError(f"Invalid canonical primary_track slug: '{value}'")
        return slug


class ClassifiedOpportunity(BaseModel):
    """Classified external opportunity matching StudySync API response schema."""

    id: str
    title: str
    provider: str
    duration: str | None = None
    kind: OpportunityKind
    level: OpportunityLevel
    source_url: str | None = None
    deadline: str | None = None
    is_free: bool = True
    matched_tracks: list[str] = Field(default_factory=list)
    track_scores: dict[str, float] = Field(default_factory=dict)
    confidence: float = 0.0


def kind_matches_scope(kind: OpportunityKind, alert_scope: AlertScope) -> bool:
    if alert_scope == "all":
        return True
    if alert_scope == "courses":
        return kind == "course"
    if alert_scope == "trainings":
        return kind in {"training", "internship"}
    return False


class OpportunityMatcher:
    """Matches classified opportunities against student track & alert preferences."""

    def matches_student(
        self,
        opp: ClassifiedOpportunity,
        prefs: StudentTrackPreferences,
        min_confidence: float = 0.60,
        require_alerts_enabled: bool = True,
    ) -> bool:
        if require_alerts_enabled and not prefs.alerts_enabled:
            return False
        if not opp.matched_tracks or opp.confidence < min_confidence:
            return False
        if not prefs.selected_tracks:
            return False
        if not any(slug in prefs.selected_tracks for slug in opp.matched_tracks):
            return False
        return kind_matches_scope(opp.kind, prefs.alert_scope)

    def filter_for_student(
        self,
        opportunities: Sequence[ClassifiedOpportunity],
        prefs: StudentTrackPreferences,
        min_confidence: float = 0.60,
        require_alerts_enabled: bool = True,
    ) -> list[ClassifiedOpportunity]:
        matched = [
            opp
            for opp in opportunities
            if self.matches_student(
                opp,
                prefs,
                min_confidence=min_confidence,
                require_alerts_enabled=require_alerts_enabled,
            )
        ]
        matched.sort(
            key=lambda opp: (
                bool(prefs.primary_track and prefs.primary_track in opp.matched_tracks),
                opp.confidence,
            ),
            reverse=True,
        )
        return matched

    def find_students_to_notify(
        self,
        opp: ClassifiedOpportunity,
        student_prefs_list: Sequence[StudentTrackPreferences],
        min_confidence: float = 0.60,
    ) -> list[StudentTrackPreferences]:
        return [
            prefs
            for prefs in student_prefs_list
            if self.matches_student(
                opp,
                prefs,
                min_confidence=min_confidence,
                require_alerts_enabled=True,
            )
        ]
