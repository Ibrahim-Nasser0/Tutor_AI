"""SQLite-backed Admin moderation gate for post-exam and Google Sheet feedback."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Callable
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Literal

from pydantic import BaseModel, Field, field_validator

from config.settings import SETTINGS
from engine.dataset_loader import DatasetRepository
from engine.schemas import CourseIntelligenceStats, normalize_course_code
from ml.track_taxonomy import is_valid_track_slug

ModerationStatus = Literal["pending_review", "approved", "rejected"]


class FeedbackError(Exception):
    """Base domain error for feedback storage and moderation."""


class FeedbackValidationError(FeedbackError):
    """Raised when feedback fields fail domain validation."""


class DuplicateFeedbackError(FeedbackError):
    """Raised on duplicate (student_id_hash, course_code, term_id, checkpoint_phase) or row_hash."""


class FeedbackNotFoundError(FeedbackError):
    """Raised when a feedback_id does not exist in the moderation queue."""


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


class FeedbackSubmission(BaseModel):
    """Incoming post-exam or survey feedback payload before Admin moderation."""

    student_id_hash: str = Field(..., min_length=1)
    course_code: str = Field(..., min_length=1)
    doctor_name: str = Field(..., min_length=1)
    term_id: str = Field(..., min_length=1)
    checkpoint_phase: str = Field(..., min_length=1)
    course_difficulty: int = Field(..., ge=1, le=5)
    doctor_strictness: int = Field(..., ge=1, le=5)
    gpa_friendliness: int = Field(..., ge=1, le=5)
    workload_type: str | None = None
    exam_style: str | None = None
    recommended_track_slug: str | None = None
    one_line_advice: str | None = None
    student_level: str | None = None
    program_id: str | None = None

    @field_validator("course_code")
    @classmethod
    def _norm_code(cls, value: str) -> str:
        return normalize_course_code(value)

    @field_validator("student_id_hash", "doctor_name", "term_id", "checkpoint_phase")
    @classmethod
    def _strip_required(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Field cannot be blank")
        return cleaned

    @field_validator("recommended_track_slug")
    @classmethod
    def _norm_track(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip().lower()
        return cleaned or None


class FeedbackRecord(BaseModel):
    """Persisted feedback item stored in SQLite moderation queue."""

    feedback_id: str
    student_id_hash: str
    student_level: str | None = None
    program_id: str | None = None
    course_code: str
    doctor_name: str
    term_id: str
    checkpoint_phase: str
    course_difficulty: int
    doctor_strictness: int
    gpa_friendliness: int
    workload_type: str | None = None
    exam_style: str | None = None
    recommended_track_slug: str | None = None
    one_line_advice: str | None = None
    moderated_advice: str | None = None
    moderation_status: ModerationStatus = "pending_review"
    rejection_reason: str | None = None
    source: str = "app"
    created_at: str
    moderated_at: str | None = None


class ModerationStore:
    """Manages pending_review queue, duplicate prevention, and approved stats cache."""

    def __init__(
        self,
        db_path: Path | str | None = None,
        repo: DatasetRepository | None = None,
        on_recompute: Callable[[str], CourseIntelligenceStats] | None = None,
    ) -> None:
        self.db_path = Path(db_path or SETTINGS.db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.repo = repo
        self._on_recompute = on_recompute
        self._init_schema()

    def set_recompute_callback(
        self, callback: Callable[[str], CourseIntelligenceStats]
    ) -> None:
        self._on_recompute = callback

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

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                PRAGMA journal_mode = WAL;

                CREATE TABLE IF NOT EXISTS course_feedback (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    feedback_id TEXT UNIQUE NOT NULL,
                    student_id_hash TEXT NOT NULL,
                    student_level TEXT,
                    program_id TEXT,
                    course_code TEXT NOT NULL,
                    doctor_name TEXT NOT NULL,
                    term_id TEXT NOT NULL,
                    checkpoint_phase TEXT NOT NULL,
                    course_difficulty INTEGER NOT NULL CHECK(course_difficulty BETWEEN 1 AND 5),
                    doctor_strictness INTEGER NOT NULL CHECK(doctor_strictness BETWEEN 1 AND 5),
                    gpa_friendliness INTEGER NOT NULL CHECK(gpa_friendliness BETWEEN 1 AND 5),
                    workload_type TEXT,
                    exam_style TEXT,
                    recommended_track_slug TEXT,
                    one_line_advice TEXT,
                    moderated_advice TEXT,
                    moderation_status TEXT NOT NULL DEFAULT 'pending_review'
                        CHECK(moderation_status IN ('pending_review', 'approved', 'rejected')),
                    rejection_reason TEXT,
                    source TEXT NOT NULL DEFAULT 'app',
                    row_hash TEXT UNIQUE,
                    created_at TEXT NOT NULL,
                    moderated_at TEXT,
                    UNIQUE(student_id_hash, course_code, term_id, checkpoint_phase)
                );

                CREATE INDEX IF NOT EXISTS idx_feedback_status_course
                    ON course_feedback (moderation_status, course_code);

                CREATE TABLE IF NOT EXISTS course_intelligence_stats (
                    course_code TEXT PRIMARY KEY,
                    approved_reviews_count INTEGER NOT NULL DEFAULT 0,
                    difficulty_posterior REAL,
                    doctor_strictness_posterior REAL,
                    gpa_ease_posterior REAL,
                    instructor_ratings_json TEXT NOT NULL DEFAULT '{}',
                    approved_tips_json TEXT NOT NULL DEFAULT '[]',
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS course_priors (
                    course_code TEXT PRIMARY KEY,
                    prior_difficulty REAL NOT NULL,
                    prior_gpa_ease REAL NOT NULL,
                    prior_doctor_strictness REAL NOT NULL DEFAULT 3.0,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS course_lecture_profiles (
                    course_code TEXT PRIMARY KEY,
                    math_density REAL NOT NULL DEFAULT 0.0,
                    code_density REAL NOT NULL DEFAULT 0.0,
                    memorization_density REAL NOT NULL DEFAULT 1.0,
                    topics_json TEXT NOT NULL DEFAULT '[]',
                    brief_ar TEXT,
                    predicted_tracks_json TEXT NOT NULL DEFAULT '{}',
                    updated_at TEXT NOT NULL
                );
                """
            )

    def _validate_submission(self, submission: FeedbackSubmission) -> None:
        if self.repo is not None and submission.course_code not in self.repo.courses_by_code:
            raise FeedbackValidationError(
                f"Unknown course_code '{submission.course_code}'."
            )
        if submission.checkpoint_phase not in SETTINGS.phase_weights:
            valid = ", ".join(sorted(SETTINGS.phase_weights.keys()))
            raise FeedbackValidationError(
                f"Invalid checkpoint_phase '{submission.checkpoint_phase}'. Allowed: {valid}."
            )
        if submission.recommended_track_slug and not is_valid_track_slug(
            submission.recommended_track_slug
        ):
            raise FeedbackValidationError(
                f"Invalid canonical track slug '{submission.recommended_track_slug}'."
            )

    @staticmethod
    def _row_to_record(row: sqlite3.Row) -> FeedbackRecord:
        return FeedbackRecord(
            feedback_id=row["feedback_id"],
            student_id_hash=row["student_id_hash"],
            student_level=row["student_level"],
            program_id=row["program_id"],
            course_code=row["course_code"],
            doctor_name=row["doctor_name"],
            term_id=row["term_id"],
            checkpoint_phase=row["checkpoint_phase"],
            course_difficulty=int(row["course_difficulty"]),
            doctor_strictness=int(row["doctor_strictness"]),
            gpa_friendliness=int(row["gpa_friendliness"]),
            workload_type=row["workload_type"],
            exam_style=row["exam_style"],
            recommended_track_slug=row["recommended_track_slug"],
            one_line_advice=row["one_line_advice"],
            moderated_advice=row["moderated_advice"],
            moderation_status=row["moderation_status"],
            rejection_reason=row["rejection_reason"],
            source=row["source"],
            created_at=row["created_at"],
            moderated_at=row["moderated_at"],
        )

    def submit_feedback(
        self,
        submission: FeedbackSubmission,
        source: str = "app",
        row_hash: str | None = None,
    ) -> FeedbackRecord:
        """Insert a feedback item strictly into pending_review state."""
        self._validate_submission(submission)
        created_at = _utc_now_iso()
        advice = submission.one_line_advice.strip() if submission.one_line_advice else None
        workload = submission.workload_type.strip() if submission.workload_type else None
        exam_style = submission.exam_style.strip() if submission.exam_style else None
        program_id = (
            submission.program_id.strip().lower() if submission.program_id else None
        )
        student_level = (
            submission.student_level.strip() if submission.student_level else None
        )

        with self._connect() as conn:
            try:
                cursor = conn.execute(
                    """
                    INSERT INTO course_feedback (
                        feedback_id, student_id_hash, student_level, program_id,
                        course_code, doctor_name, term_id, checkpoint_phase,
                        course_difficulty, doctor_strictness, gpa_friendliness,
                        workload_type, exam_style, recommended_track_slug,
                        one_line_advice, moderation_status, source, row_hash, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'pending_review', ?, ?, ?)
                    """,
                    (
                        "fb-pending-id",
                        submission.student_id_hash,
                        student_level,
                        program_id,
                        submission.course_code,
                        submission.doctor_name,
                        submission.term_id,
                        submission.checkpoint_phase,
                        submission.course_difficulty,
                        submission.doctor_strictness,
                        submission.gpa_friendliness,
                        workload,
                        exam_style,
                        submission.recommended_track_slug,
                        advice,
                        source,
                        row_hash,
                        created_at,
                    ),
                )
                row_id = int(cursor.lastrowid)
                feedback_id = f"fb-{row_id}"
                conn.execute(
                    "UPDATE course_feedback SET feedback_id = ? WHERE id = ?",
                    (feedback_id, row_id),
                )
                row = conn.execute(
                    "SELECT * FROM course_feedback WHERE id = ?", (row_id,)
                ).fetchone()
            except sqlite3.IntegrityError as exc:
                raise DuplicateFeedbackError(
                    "Duplicate feedback for (student_id_hash, course_code, term_id, checkpoint_phase) or CSV row."
                ) from exc

        return self._row_to_record(row)

    def get_feedback(self, feedback_id: str) -> FeedbackRecord:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM course_feedback WHERE feedback_id = ?",
                (feedback_id.strip(),),
            ).fetchone()
        if row is None:
            raise FeedbackNotFoundError(f"Feedback '{feedback_id}' not found.")
        return self._row_to_record(row)

    def list_feedback(
        self,
        status: ModerationStatus | None = "pending_review",
        course_code: str | None = None,
        limit: int = 200,
    ) -> list[FeedbackRecord]:
        clauses: list[str] = []
        params: list[Any] = []
        if status is not None:
            clauses.append("moderation_status = ?")
            params.append(status)
        if course_code is not None:
            clauses.append("course_code = ?")
            params.append(normalize_course_code(course_code))

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(max(1, limit))

        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT * FROM course_feedback {where_sql} ORDER BY id DESC LIMIT ?",
                tuple(params),
            ).fetchall()
        return [self._row_to_record(r) for r in rows]

    def list_approved_feedback(
        self, course_code: str | None = None
    ) -> list[FeedbackRecord]:
        clauses = ["moderation_status = 'approved'"]
        params: list[Any] = []
        if course_code is not None:
            clauses.append("course_code = ?")
            params.append(normalize_course_code(course_code))
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT * FROM course_feedback WHERE {' AND '.join(clauses)} ORDER BY id ASC",
                tuple(params),
            ).fetchall()
        return [self._row_to_record(r) for r in rows]

    def count_approved_feedback(self) -> int:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT COUNT(*) AS cnt FROM course_feedback WHERE moderation_status = 'approved'"
            ).fetchone()
        return int(row["cnt"]) if row else 0

    def has_row_hash(self, row_hash: str) -> bool:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT 1 FROM course_feedback WHERE row_hash = ?", (row_hash,)
            ).fetchone()
        return row is not None

    def approve(
        self,
        feedback_id: str,
        moderated_advice: str | None = None,
    ) -> FeedbackRecord:
        """Mark feedback approved and immediately recompute course Bayesian stats."""
        existing = self.get_feedback(feedback_id)
        final_advice = (
            moderated_advice.strip()
            if moderated_advice is not None
            else existing.one_line_advice
        )
        now = _utc_now_iso()
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE course_feedback
                SET moderation_status = 'approved',
                    moderated_advice = ?,
                    rejection_reason = NULL,
                    moderated_at = ?
                WHERE feedback_id = ?
                """,
                (final_advice, now, existing.feedback_id),
            )
            row = conn.execute(
                "SELECT * FROM course_feedback WHERE feedback_id = ?",
                (existing.feedback_id,),
            ).fetchone()
        updated = self._row_to_record(row)
        self._trigger_recompute(updated.course_code)
        return updated

    def reject(self, feedback_id: str, reason: str = "") -> FeedbackRecord:
        """Mark feedback permanently rejected; recompute only if it was previously approved."""
        existing = self.get_feedback(feedback_id)
        was_approved = existing.moderation_status == "approved"
        now = _utc_now_iso()
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE course_feedback
                SET moderation_status = 'rejected',
                    rejection_reason = ?,
                    moderated_at = ?
                WHERE feedback_id = ?
                """,
                (reason.strip() or None, now, existing.feedback_id),
            )
            row = conn.execute(
                "SELECT * FROM course_feedback WHERE feedback_id = ?",
                (existing.feedback_id,),
            ).fetchone()
        updated = self._row_to_record(row)
        if was_approved:
            self._trigger_recompute(updated.course_code)
        return updated

    def _trigger_recompute(self, course_code: str) -> None:
        if self._on_recompute is not None:
            self._on_recompute(course_code)
            return
        from ml.bayesian_aggregator import BayesianAggregator

        BayesianAggregator(self, repo=self.repo).recompute_course(course_code)

    def save_course_prior(
        self,
        course_code: str,
        prior_difficulty: float,
        prior_gpa_ease: float,
        prior_doctor_strictness: float = 3.0,
    ) -> None:
        code = normalize_course_code(course_code)
        now = _utc_now_iso()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO course_priors (
                    course_code, prior_difficulty, prior_gpa_ease,
                    prior_doctor_strictness, updated_at
                ) VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(course_code) DO UPDATE SET
                    prior_difficulty = excluded.prior_difficulty,
                    prior_gpa_ease = excluded.prior_gpa_ease,
                    prior_doctor_strictness = excluded.prior_doctor_strictness,
                    updated_at = excluded.updated_at
                """,
                (code, prior_difficulty, prior_gpa_ease, prior_doctor_strictness, now),
            )

    def get_course_prior(self, course_code: str) -> tuple[float, float, float]:
        """Return (prior_difficulty, prior_gpa_ease, prior_doctor_strictness)."""
        code = normalize_course_code(course_code)
        with self._connect() as conn:
            row = conn.execute(
                "SELECT prior_difficulty, prior_gpa_ease, prior_doctor_strictness FROM course_priors WHERE course_code = ?",
                (code,),
            ).fetchone()
        if row is None:
            return (3.0, 3.0, 3.0)
        return (
            float(row["prior_difficulty"]),
            float(row["prior_gpa_ease"]),
            float(row["prior_doctor_strictness"]),
        )

    def save_course_stats(
        self, course_code: str, stats: CourseIntelligenceStats
    ) -> None:
        code = normalize_course_code(course_code)
        now = _utc_now_iso()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO course_intelligence_stats (
                    course_code, approved_reviews_count,
                    difficulty_posterior, doctor_strictness_posterior,
                    gpa_ease_posterior, instructor_ratings_json,
                    approved_tips_json, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(course_code) DO UPDATE SET
                    approved_reviews_count = excluded.approved_reviews_count,
                    difficulty_posterior = excluded.difficulty_posterior,
                    doctor_strictness_posterior = excluded.doctor_strictness_posterior,
                    gpa_ease_posterior = excluded.gpa_ease_posterior,
                    instructor_ratings_json = excluded.instructor_ratings_json,
                    approved_tips_json = excluded.approved_tips_json,
                    updated_at = excluded.updated_at
                """,
                (
                    code,
                    stats.approved_reviews_count,
                    stats.difficulty_posterior,
                    stats.doctor_strictness_posterior,
                    stats.gpa_ease_posterior,
                    json.dumps(stats.instructor_ratings, ensure_ascii=False),
                    json.dumps(stats.approved_tips, ensure_ascii=False),
                    now,
                ),
            )

    def get_course_stats(self, course_code: str) -> CourseIntelligenceStats:
        code = normalize_course_code(course_code)
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM course_intelligence_stats WHERE course_code = ?",
                (code,),
            ).fetchone()
        if row is None:
            return CourseIntelligenceStats()
        return CourseIntelligenceStats(
            approved_reviews_count=int(row["approved_reviews_count"]),
            difficulty_posterior=row["difficulty_posterior"],
            doctor_strictness_posterior=row["doctor_strictness_posterior"],
            gpa_ease_posterior=row["gpa_ease_posterior"],
            instructor_ratings=json.loads(row["instructor_ratings_json"] or "{}"),
            approved_tips=json.loads(row["approved_tips_json"] or "[]"),
        )

    def save_lecture_profile(
        self,
        course_code: str,
        math_density: float,
        code_density: float,
        memorization_density: float,
        topics: list[str],
        brief_ar: str,
        predicted_tracks: dict[str, float] | None = None,
    ) -> None:
        code = normalize_course_code(course_code)
        now = _utc_now_iso()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO course_lecture_profiles (
                    course_code, math_density, code_density, memorization_density,
                    topics_json, brief_ar, predicted_tracks_json, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(course_code) DO UPDATE SET
                    math_density = excluded.math_density,
                    code_density = excluded.code_density,
                    memorization_density = excluded.memorization_density,
                    topics_json = excluded.topics_json,
                    brief_ar = excluded.brief_ar,
                    predicted_tracks_json = excluded.predicted_tracks_json,
                    updated_at = excluded.updated_at
                """,
                (
                    code,
                    math_density,
                    code_density,
                    memorization_density,
                    json.dumps(topics, ensure_ascii=False),
                    brief_ar,
                    json.dumps(predicted_tracks or {}, ensure_ascii=False),
                    now,
                ),
            )

    def get_lecture_profile(self, course_code: str) -> dict[str, Any] | None:
        code = normalize_course_code(course_code)
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM course_lecture_profiles WHERE course_code = ?",
                (code,),
            ).fetchone()
        if row is None:
            return None
        return {
            "course_code": row["course_code"],
            "math_density": float(row["math_density"]),
            "code_density": float(row["code_density"]),
            "memorization_density": float(row["memorization_density"]),
            "topics": json.loads(row["topics_json"] or "[]"),
            "brief_ar": row["brief_ar"],
            "predicted_tracks": json.loads(row["predicted_tracks_json"] or "{}"),
            "updated_at": row["updated_at"],
        }
