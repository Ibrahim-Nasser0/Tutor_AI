"""Central runtime settings and bylaw/ML constants for StudySync Tutor AI."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

try:
    from dotenv import load_dotenv

    load_dotenv(BASE_DIR / ".env")
except ImportError:
    pass


@dataclass(frozen=True)
class Settings:
    """Immutable application settings with environment variable overrides."""

    base_dir: Path = BASE_DIR
    dataset_dir: Path = Path(
        os.getenv("STUDYSYNC_DATASET_DIR", str(BASE_DIR / "dataset" / "canonical"))
    )
    opportunities_dataset_dir: Path = Path(
        os.getenv(
            "STUDYSYNC_OPPORTUNITIES_DATASET_DIR",
            str(BASE_DIR / "dataset" / "opportunities"),
        )
    )
    surveys_dir: Path = Path(
        os.getenv("STUDYSYNC_SURVEYS_DIR", str(BASE_DIR / "dataset" / "surveys"))
    )
    artifacts_dir: Path = Path(
        os.getenv("STUDYSYNC_ARTIFACTS_DIR", str(BASE_DIR / "artifacts"))
    )
    db_path: Path = Path(
        os.getenv("STUDYSYNC_DB_PATH", str(BASE_DIR / "tutor_feedback.db"))
    )
    rag_store_dir: Path = Path(
        os.getenv("STUDYSYNC_RAG_STORE_DIR", str(BASE_DIR / "rag_store"))
    )
    rag_embedding_model: str = os.getenv(
        "STUDYSYNC_RAG_EMBED_MODEL",
        "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
    )
    rag_max_upload_bytes: int = 15 * 1024 * 1024
    rag_max_personal_docs_per_student: int = 20
    gemini_model: str = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
    groq_model: str = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
    openrouter_model: str = os.getenv("OPENROUTER_MODEL", "openrouter/free")
    rag_llm_timeout_seconds: float = float(os.getenv("RAG_LLM_TIMEOUT_SECONDS", "30.0"))
    rag_min_semantic_threshold: float = 0.015

    # Bayesian smoothing and batch ML thresholds (AI_MODEL_IMPLEMENTATION_GUIDE.md Section 3.1)
    bayesian_prior_weight: float = 5.0
    batch_ml_min_approved_rows: int = 500
    phase_weights: dict[str, float] = field(
        default_factory=lambda: {
            "quiz": 0.25,
            "practical": 0.40,
            "oral": 0.40,
            "midterm": 0.55,
            "finalExam": 1.00,
        }
    )

    # Default regular term credit cap when not in pre-graduation or graduation windows
    default_regular_max_credits: int = 18
    default_summer_max_credits: int = 9
    daily_activity_break_start: str = "13:00"
    daily_activity_break_end: str = "14:00"


SETTINGS = Settings()

# Module-level constants matching docs/AI_MODEL_IMPLEMENTATION_GUIDE.md
DATASET_DIR = SETTINGS.dataset_dir
OPPORTUNITIES_DATASET_DIR = SETTINGS.opportunities_dataset_dir
SURVEYS_DIR = SETTINGS.surveys_dir
ARTIFACTS_DIR = SETTINGS.artifacts_dir
DB_PATH = SETTINGS.db_path
BAYESIAN_PRIOR_WEIGHT = SETTINGS.bayesian_prior_weight
BATCH_ML_MIN_APPROVED_ROWS = SETTINGS.batch_ml_min_approved_rows
PHASE_WEIGHTS = dict(SETTINGS.phase_weights)
REGULAR_MAX_CREDITS = SETTINGS.default_regular_max_credits
SUMMER_MAX_CREDITS = SETTINGS.default_summer_max_credits
