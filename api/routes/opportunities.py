"""Career track preferences and ML-classified external opportunities endpoints."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, Header, Query

from api.dependencies import (
    ApiDomainError,
    AppContainer,
    get_container,
    resolve_student_identity,
)
from api.dto import TrackPreferencesUpdateRequest
from ml.track_taxonomy import is_valid_track_slug
from opportunities.matcher import StudentTrackPreferences

router = APIRouter(tags=["Career Tracks & Opportunities"])


@router.patch("/api/v1/me/track-preferences")
def update_track_preferences(
    payload: TrackPreferencesUpdateRequest,
    authorization: str | None = Header(default=None),
    container: AppContainer = Depends(get_container),
) -> dict[str, Any]:
    student_id = resolve_student_identity(
        authorization=authorization, require_auth=False
    )
    try:
        prefs = StudentTrackPreferences(
            student_id=student_id,
            selected_tracks=payload.selected_tracks,
            primary_track=payload.primary_track,
            alerts_enabled=payload.alerts_enabled,
            alert_scope=payload.alert_scope,
        )
    except ValueError as exc:
        raise ApiDomainError(422, "VALIDATION_ERROR", str(exc)) from exc

    saved = container.save_student_preferences(prefs)
    return {"success": True, "data": saved.model_dump()}


@router.get("/api/v1/tracks/opportunities")
def list_classified_opportunities(
    track: str | None = Query(default=None),
    matched_only: bool = Query(default=False),
    authorization: str | None = Header(default=None),
    container: AppContainer = Depends(get_container),
) -> dict[str, Any]:
    all_opps = container.list_opportunities(min_confidence=0.60)

    if track is not None:
        slug = track.strip().lower()
        if not is_valid_track_slug(slug):
            raise ApiDomainError(
                422,
                "VALIDATION_ERROR",
                f"Invalid canonical track slug: '{track}'.",
            )
        all_opps = [opp for opp in all_opps if slug in opp.matched_tracks]
    elif matched_only:
        student_id = resolve_student_identity(
            authorization=authorization, require_auth=False
        )
        prefs = container.get_student_preferences(student_id)
        if prefs and prefs.selected_tracks:
            all_opps = container.opp_matcher.filter_for_student(
                all_opps,
                prefs,
                min_confidence=0.60,
                require_alerts_enabled=False,
            )

    return {
        "success": True,
        "data": [opp.model_dump() for opp in all_opps],
    }
