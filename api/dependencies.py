"""Singleton service container, SQLite preferences/opportunities store, and auth helpers."""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterator

from fastapi import Header, Request

from chat.intent_router import GuidedIntentRouter
from config.settings import SETTINGS
from engine.clash_detector import ClashDetector
from engine.dataset_loader import DatasetRepository
from engine.rule_engine import AcademicRuleEngine
from feedback.moderation_store import ModerationStore
from ml.bayesian_aggregator import BayesianAggregator
from ml.recommender import DEFAULT_RANKER_PATH, CourseRecommender
from ml.track_classifier import (
    DEFAULT_TRACK_CLASSIFIER_PATH,
    TrackMultiLabelClassifier,
)
from opportunities.classifier import (
    DEFAULT_OPPORTUNITY_CLASSIFIER_PATH,
    OpportunityTrackClassifier,
)
from opportunities.deduplicator import OpportunityDeduplicator, canonicalize_url
from opportunities.extractor import OpportunityExtractor
from opportunities.matcher import (
    ClassifiedOpportunity,
    OpportunityMatcher,
    StudentTrackPreferences,
)
from opportunities.trainer import train_opportunity_classifier
from rag.llm_client import LLMGateway
from rag.pipeline import RagPipeline
from rag.quiz_generator import StudyPackGenerator
from rag.vector_store import EmbeddingBackend, HybridLectureStore


class ApiDomainError(Exception):
    """Typed HTTP error converted cleanly into StudySync's standard error envelope."""

    def __init__(self, status_code: int, code: str, message: str) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.message = message


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


class AppContainer:
    """Holds initialized domain engines, ML models, and persistence helpers."""

    def __init__(
        self,
        dataset_dir: Path | None = None,
        opportunities_dir: Path | None = None,
        db_path: Path | None = None,
        artifacts_dir: Path | None = None,
        admin_token: str | None = None,
        seed_gold_opportunities: bool = True,
        rag_store_dir: Path | None = None,
        rag_embedder: EmbeddingBackend | None = None,
        rag_llm: LLMGateway | None = None,
        rag_max_upload_bytes: int | None = None,
        rag_max_personal_docs_per_student: int | None = None,
        rag_drive_http_client: Any | None = None,
    ) -> None:
        self.rag_drive_http_client = rag_drive_http_client
        self.dataset_dir = Path(dataset_dir or SETTINGS.dataset_dir)
        self.opportunities_dir = Path(
            opportunities_dir or SETTINGS.opportunities_dataset_dir
        )
        self.db_path = Path(db_path or SETTINGS.db_path)
        self.artifacts_dir = Path(artifacts_dir or SETTINGS.artifacts_dir)
        self.admin_token = (
            admin_token
            if admin_token is not None
            else os.getenv("STUDYSYNC_ADMIN_TOKEN")
        )
        if rag_store_dir is not None:
            self.rag_store_dir = Path(rag_store_dir)
        elif db_path is not None and Path(db_path) != SETTINGS.db_path:
            self.rag_store_dir = self.db_path.parent / "rag_store"
        else:
            self.rag_store_dir = SETTINGS.rag_store_dir
        self.rag_max_upload_bytes = (
            rag_max_upload_bytes
            if rag_max_upload_bytes is not None
            else SETTINGS.rag_max_upload_bytes
        )

        self.repo = DatasetRepository(self.dataset_dir)
        self.store = ModerationStore(db_path=self.db_path, repo=self.repo)
        self.aggregator = BayesianAggregator(store=self.store, repo=self.repo)
        self.clash_detector = ClashDetector(self.repo)
        self.rule_engine = AcademicRuleEngine(
            self.repo, clash_detector=self.clash_detector
        )

        ranker_path = self.artifacts_dir / DEFAULT_RANKER_PATH.name
        self.ranker_path = ranker_path
        self.recommender = CourseRecommender(
            repo=self.repo,
            store=self.store,
            rule_engine=self.rule_engine,
            ranker_path=ranker_path,
        )

        track_clf_path = self.artifacts_dir / DEFAULT_TRACK_CLASSIFIER_PATH.name
        self.track_clf_path = track_clf_path
        self.track_classifier = TrackMultiLabelClassifier.load_or_train(
            self.repo, path=track_clf_path, save_artifact=True
        )

        self.rag_store = HybridLectureStore(
            store_dir=self.rag_store_dir,
            embedder=rag_embedder,
            max_personal_docs_per_student=rag_max_personal_docs_per_student,
        )
        self.rag_llm = rag_llm or LLMGateway()
        self.rag_pipeline = RagPipeline(store=self.rag_store, llm=self.rag_llm)
        self.study_pack_generator = StudyPackGenerator(
            store=self.rag_store, llm=self.rag_llm
        )

        self.intent_router = GuidedIntentRouter(
            repo=self.repo,
            store=self.store,
            recommender=self.recommender,
            rule_engine=self.rule_engine,
            rag_pipeline=self.rag_pipeline,
        )

        self.opp_extractor = OpportunityExtractor()
        self.opp_deduplicator = OpportunityDeduplicator(similarity_threshold=0.88)
        self.opp_matcher = OpportunityMatcher()
        self.opp_clf_path = self.artifacts_dir / DEFAULT_OPPORTUNITY_CLASSIFIER_PATH.name
        if self.opp_clf_path.exists():
            self.opp_classifier = OpportunityTrackClassifier.load(self.opp_clf_path)
        else:
            train_opportunity_classifier(
                opp_dir=self.opportunities_dir,
                output_path=self.opp_clf_path,
            )
            self.opp_classifier = OpportunityTrackClassifier.load(self.opp_clf_path)

        self._init_extra_tables()
        if seed_gold_opportunities:
            self._seed_gold_opportunities_if_empty()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_extra_tables(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS student_track_preferences (
                    student_id TEXT PRIMARY KEY,
                    selected_tracks_json TEXT NOT NULL DEFAULT '[]',
                    primary_track TEXT,
                    alerts_enabled INTEGER NOT NULL DEFAULT 1,
                    alert_scope TEXT NOT NULL DEFAULT 'all',
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS classified_opportunities (
                    id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    provider TEXT NOT NULL,
                    duration TEXT,
                    kind TEXT NOT NULL,
                    level TEXT NOT NULL,
                    source_url TEXT,
                    canonical_url TEXT,
                    deadline TEXT,
                    is_free INTEGER NOT NULL DEFAULT 1,
                    matched_tracks_json TEXT NOT NULL DEFAULT '[]',
                    track_scores_json TEXT NOT NULL DEFAULT '{}',
                    confidence REAL NOT NULL DEFAULT 0.0,
                    raw_text TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL
                );
                """
            )

    def _seed_gold_opportunities_if_empty(self) -> None:
        gold_path = self.opportunities_dir / "opportunities_gold_seed.json"
        if not gold_path.exists():
            return
        with self._connect() as conn:
            count_row = conn.execute(
                "SELECT COUNT(*) AS cnt FROM classified_opportunities"
            ).fetchone()
            if count_row and int(count_row["cnt"]) > 0:
                return
            gold_items = json.loads(gold_path.read_text(encoding="utf-8"))
            now = _utc_now_iso()
            for item in gold_items:
                tracks = list(item.get("matched_tracks", []))
                scores = {t: 0.95 for t in tracks}
                url = item.get("source_url")
                conn.execute(
                    """
                    INSERT OR IGNORE INTO classified_opportunities (
                        id, title, provider, duration, kind, level,
                        source_url, canonical_url, deadline, is_free,
                        matched_tracks_json, track_scores_json, confidence,
                        raw_text, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        str(item["id"]),
                        str(item["title"]),
                        str(item.get("provider", "Unknown Provider")),
                        item.get("duration"),
                        str(item.get("kind", "course")),
                        str(item.get("level", "intermediate")),
                        url,
                        canonicalize_url(url),
                        item.get("deadline"),
                        1 if item.get("is_free", True) else 0,
                        json.dumps(tracks, ensure_ascii=False),
                        json.dumps(scores, ensure_ascii=False),
                        0.95,
                        str(item["title"]),
                        now,
                    ),
                )

    def save_student_preferences(
        self, prefs: StudentTrackPreferences
    ) -> StudentTrackPreferences:
        now = _utc_now_iso()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO student_track_preferences (
                    student_id, selected_tracks_json, primary_track,
                    alerts_enabled, alert_scope, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(student_id) DO UPDATE SET
                    selected_tracks_json = excluded.selected_tracks_json,
                    primary_track = excluded.primary_track,
                    alerts_enabled = excluded.alerts_enabled,
                    alert_scope = excluded.alert_scope,
                    updated_at = excluded.updated_at
                """,
                (
                    prefs.student_id,
                    json.dumps(prefs.selected_tracks, ensure_ascii=False),
                    prefs.primary_track,
                    1 if prefs.alerts_enabled else 0,
                    prefs.alert_scope,
                    now,
                ),
            )
        return prefs

    def get_student_preferences(self, student_id: str) -> StudentTrackPreferences | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM student_track_preferences WHERE student_id = ?",
                (student_id,),
            ).fetchone()
        if row is None:
            return None
        return StudentTrackPreferences(
            student_id=row["student_id"],
            selected_tracks=json.loads(row["selected_tracks_json"] or "[]"),
            primary_track=row["primary_track"],
            alerts_enabled=bool(row["alerts_enabled"]),
            alert_scope=row["alert_scope"],
        )

    def list_all_student_preferences(self) -> list[StudentTrackPreferences]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM student_track_preferences"
            ).fetchall()
        return [
            StudentTrackPreferences(
                student_id=r["student_id"],
                selected_tracks=json.loads(r["selected_tracks_json"] or "[]"),
                primary_track=r["primary_track"],
                alerts_enabled=bool(r["alerts_enabled"]),
                alert_scope=r["alert_scope"],
            )
            for r in rows
        ]

    def list_opportunities(
        self, min_confidence: float = 0.60
    ) -> list[ClassifiedOpportunity]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM classified_opportunities WHERE confidence >= ? ORDER BY confidence DESC, created_at DESC",
                (min_confidence,),
            ).fetchall()
        return [
            ClassifiedOpportunity(
                id=r["id"],
                title=r["title"],
                provider=r["provider"],
                duration=r["duration"],
                kind=r["kind"],
                level=r["level"],
                source_url=r["source_url"],
                deadline=r["deadline"],
                is_free=bool(r["is_free"]),
                matched_tracks=json.loads(r["matched_tracks_json"] or "[]"),
                track_scores=json.loads(r["track_scores_json"] or "{}"),
                confidence=float(r["confidence"]),
            )
            for r in rows
        ]

    def list_opportunity_records_for_dedup(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT id, title, provider, source_url, raw_text FROM classified_opportunities"
            ).fetchall()
        return [dict(r) for r in rows]

    def save_opportunity(
        self, opp: ClassifiedOpportunity, raw_text: str = ""
    ) -> ClassifiedOpportunity:
        now = _utc_now_iso()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO classified_opportunities (
                    id, title, provider, duration, kind, level,
                    source_url, canonical_url, deadline, is_free,
                    matched_tracks_json, track_scores_json, confidence,
                    raw_text, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    opp.id,
                    opp.title,
                    opp.provider,
                    opp.duration,
                    opp.kind,
                    opp.level,
                    opp.source_url,
                    canonicalize_url(opp.source_url),
                    opp.deadline,
                    1 if opp.is_free else 0,
                    json.dumps(opp.matched_tracks, ensure_ascii=False),
                    json.dumps(opp.track_scores, ensure_ascii=False),
                    opp.confidence,
                    raw_text or opp.title,
                    now,
                ),
            )
        return opp

    def reload_opportunity_classifier(self) -> None:
        self.opp_classifier = OpportunityTrackClassifier.load(self.opp_clf_path)


@lru_cache(maxsize=1)
def get_default_container() -> AppContainer:
    return AppContainer()


def get_container(request: Request) -> AppContainer:
    override = getattr(request.app.state, "container", None)
    if override is not None:
        return override
    return get_default_container()


def extract_bearer_token(authorization: str | None) -> str | None:
    if authorization is None:
        return None
    parts = authorization.strip().split(" ", 1)
    if len(parts) != 2 or parts[0].lower() != "bearer" or not parts[1].strip():
        raise ApiDomainError(
            401,
            "UNAUTHORIZED",
            "Invalid Authorization header. Expected 'Bearer <token>'.",
        )
    return parts[1].strip()


def resolve_student_identity(
    authorization: str | None = Header(default=None),
    explicit_hash: str | None = None,
    require_auth: bool = False,
) -> str:
    if explicit_hash and explicit_hash.strip():
        return explicit_hash.strip()
    token = extract_bearer_token(authorization)
    if token:
        digest = hashlib.sha256(token.encode("utf-8")).hexdigest()[:20]
        return f"stu_{digest}"
    if require_auth:
        raise ApiDomainError(
            401,
            "UNAUTHORIZED",
            "Missing Authorization Bearer token or student_id_hash.",
        )
    return "me"


def verify_admin_access(
    request: Request,
    authorization: str | None = Header(default=None),
    x_admin_token: str | None = Header(default=None),
) -> None:
    container = get_container(request)
    expected = container.admin_token
    if not expected:
        return
    token = extract_bearer_token(authorization) if authorization else None
    provided = x_admin_token or token
    if provided != expected:
        raise ApiDomainError(
            403,
            "FORBIDDEN",
            "Admin privileges required for this operation.",
        )
