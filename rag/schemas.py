"""Pydantic v2 domain models for RAG documents, chunks, citations, answers, and study packs."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

RagScope = Literal["official", "personal"]
SummaryMode = Literal["quick", "detailed", "exam_revision"]


class RagDocumentRecord(BaseModel):
    """Metadata record for an indexed official or personal lecture file."""

    document_id: str
    course_code: str | None = None
    scope: RagScope
    owner_id: str
    file_name: str
    file_hash: str
    total_pages_or_slides: int = 0
    chunks_count: int = 0
    has_code: bool = False
    has_math: bool = False
    created_at: str


class LectureChunk(BaseModel):
    """Single slide/page-aware chunk stored in ChromaDB and BM25 metadata."""

    chunk_id: str
    document_id: str
    course_code: str | None = None
    scope: RagScope
    owner_id: str
    file_name: str
    page_or_slide_num: int = Field(..., ge=1)
    chunk_index: int = Field(..., ge=0)
    section_title: str = ""
    text: str
    has_code: bool = False
    has_math: bool = False
    text_hash: str


class RetrievedChunk(BaseModel):
    """Search result combining dense cosine, BM25 lexical, and RRF fusion scores."""

    chunk: LectureChunk
    dense_score: float = 0.0
    bm25_score: float = 0.0
    rrf_score: float = 0.0


class CitationItem(BaseModel):
    """Source slide/page reference returned alongside RAG answers and quizzes."""

    document_id: str
    file_name: str
    course_code: str | None = None
    page_or_slide_num: int
    section_title: str = ""
    snippet: str
    score: float


class RagAnswer(BaseModel):
    """Grounded explanation or summary response from the RAG pipeline."""

    answer_ar: str
    citations: list[CitationItem] = Field(default_factory=list)
    provider_used: str = "extractive"
    cache_hit: bool = False
    grounded: bool = True


class QuizQuestion(BaseModel):
    """Validated MCQ item generated from lecture chunks."""

    question: str
    options: list[str] = Field(..., min_length=4, max_length=4)
    correct_index: int = Field(..., ge=0, le=3)
    explanation_ar: str
    source_page: int = Field(..., ge=1)
    file_name: str = ""


class Flashcard(BaseModel):
    """Study flashcard generated from lecture definitions and key concepts."""

    front: str
    back: str
    source_page: int = Field(..., ge=1)
    file_name: str = ""


class StudyPack(BaseModel):
    """Combined MCQ quiz + flashcards study pack for a lecture document."""

    document_id: str
    file_name: str
    course_code: str | None = None
    questions: list[QuizQuestion] = Field(default_factory=list)
    flashcards: list[Flashcard] = Field(default_factory=list)
    provider_used: str = "extractive"
    cache_hit: bool = False
