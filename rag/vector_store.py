"""Hybrid ChromaDB + FastEmbed ONNX + BM25 vector store with strict tenant isolation."""

from __future__ import annotations

import json
import math
import re
import sqlite3
import uuid
from collections import Counter
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import chromadb
from chromadb.config import Settings as ChromaSettings
from pydantic import BaseModel
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.preprocessing import normalize as sklearn_normalize

from config.settings import SETTINGS
from engine.schemas import normalize_course_code
from ml.lecture_extractor import BASIC_STOPWORDS
from ml.text_utils import normalize_bilingual_text
from rag.chunker import chunk_lecture_file, compute_file_hash
from rag.schemas import LectureChunk, RagDocumentRecord, RagScope, RetrievedChunk

TOKEN_PATTERN = re.compile(r"[a-z0-9_\u0600-\u06ff]+")
CHROMA_UPSERT_BATCH_SIZE = 64


class RagStoreError(Exception):
    """Base domain error for the lecture RAG vector and metadata store."""


class RagValidationError(RagStoreError):
    """Raised when an uploaded lecture file or search argument is invalid."""


class RagPermissionError(RagStoreError):
    """Raised when a requester accesses or deletes an unauthorized document."""


class RagQuotaExceededError(RagStoreError):
    """Raised when a student exceeds the allowed personal document limit."""


class RagNotFoundError(RagStoreError):
    """Raised when a requested document ID does not exist."""


class RagPayloadTooLargeError(RagStoreError):
    """Raised when an uploaded or Drive-fetched lecture exceeds maximum byte size."""


class RagExternalFetchError(RagStoreError):
    """Raised when an external Drive HTTP request fails due to network or upstream 5xx."""


class RagIngestResult(BaseModel):
    """Outcome of ingesting a lecture file into the hybrid RAG store."""

    document: RagDocumentRecord
    deduplicated: bool = False


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def tokenize_bilingual(text: str, *, drop_stopwords: bool = False) -> list[str]:
    """Tokenize Arabic and English lecture text for BM25 lexical matching."""
    normalized = normalize_bilingual_text(text)
    if not normalized:
        return []
    tokens: list[str] = []
    for raw_token in TOKEN_PATTERN.findall(normalized):
        cleaned = raw_token.strip("_")
        if not cleaned:
            continue
        tokens.append(cleaned)
        if "_" in cleaned:
            for part in cleaned.split("_"):
                if len(part) >= 2:
                    tokens.append(part)
    if not drop_stopwords or not tokens:
        return tokens
    filtered = [tok for tok in tokens if tok not in _NORMALIZED_QUERY_STOPWORDS]
    return filtered or tokens


_NORMALIZED_QUERY_STOPWORDS: frozenset[str] = frozenset(
    normalize_bilingual_text(w)
    for w in (
        set(BASIC_STOPWORDS)
        | {
            "what", "how", "why", "when", "where", "which", "who", "whom",
            "explain", "summarize", "summary", "please", "define", "is", "are",
            "was", "were", "do", "does", "did", "a", "an", "of", "to", "in",
            "on", "at", "by", "or", "as", "it", "be",
            "ايه", "ازاي", "ليه", "امتى", "فين", "هل", "كيف", "متى", "أين",
            "لماذا", "كم", "هو", "هي", "هم", "ان", "أن", "إن", "او", "و",
            "اشرح", "لخص", "ملخص", "شرح", "عايز", "ممكن", "قولي", "عرف",
        }
    )
)


@runtime_checkable
class EmbeddingBackend(Protocol):
    """Protocol for dense text embedding backends used by HybridLectureStore."""

    model_name: str

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed document/chunk passages into dense float vectors."""

    def embed_query(self, text: str) -> list[float]:
        """Embed a search query into a dense float vector."""


class FastEmbedBackend:
    """CPU-friendly ONNX embedding backend backed by FastEmbed."""

    def __init__(
        self,
        model_name: str | None = None,
        cache_dir: str | Path | None = None,
    ) -> None:
        self.model_name = model_name or SETTINGS.rag_embedding_model
        self.cache_dir = str(cache_dir) if cache_dir is not None else None
        self._model: Any = None

    def _get_model(self) -> Any:
        if self._model is None:
            from fastembed import TextEmbedding

            kwargs: dict[str, Any] = {"model_name": self.model_name}
            if self.cache_dir is not None:
                kwargs["cache_dir"] = self.cache_dir
            self._model = TextEmbedding(**kwargs)
        return self._model

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        items = list(texts)
        if not items:
            return []
        model = self._get_model()
        vectors = model.passage_embed(items)
        return [
            vec.tolist() if hasattr(vec, "tolist") else [float(x) for x in vec]
            for vec in vectors
        ]

    def embed_query(self, text: str) -> list[float]:
        model = self._get_model()
        vec = next(iter(model.query_embed([text])))
        return vec.tolist() if hasattr(vec, "tolist") else [float(x) for x in vec]


class LocalHashEmbeddingBackend:
    """Deterministic zero-network L2-normalized embedding backend for offline tests."""

    def __init__(self, dim: int = 384) -> None:
        if dim <= 0:
            raise ValueError("Embedding dimension must be positive.")
        self.dim = dim
        self.model_name = f"local-hash-{dim}"
        self._word_vec = HashingVectorizer(
            n_features=dim,
            analyzer="word",
            token_pattern=r"(?u)\b\w+\b",
            ngram_range=(1, 2),
            alternate_sign=False,
            norm=None,
        )
        self._char_vec = HashingVectorizer(
            n_features=dim,
            analyzer="char_wb",
            ngram_range=(3, 4),
            alternate_sign=False,
            norm=None,
        )

    def _encode(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        normalized = [normalize_bilingual_text(t) or " " for t in texts]
        combined = self._word_vec.transform(normalized) + (
            0.5 * self._char_vec.transform(normalized)
        )
        dense = sklearn_normalize(combined, norm="l2", axis=1).toarray()
        result: list[list[float]] = []
        for row in dense:
            vec = [float(x) for x in row]
            if not any(vec):
                vec[0] = 1.0
            result.append(vec)
        return result

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return self._encode(texts)

    def embed_query(self, text: str) -> list[float]:
        return self._encode([text])[0]


class HybridLectureStore:
    """Hybrid dense (ChromaDB) + lexical (BM25) store with SQLite metadata and tenant isolation."""

    def __init__(
        self,
        store_dir: Path | str | None = None,
        embedder: EmbeddingBackend | None = None,
        collection_name: str = "study_sync_lectures",
        max_personal_docs_per_student: int | None = None,
    ) -> None:
        self.store_dir = Path(store_dir) if store_dir is not None else SETTINGS.rag_store_dir
        self.store_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.store_dir / "rag_meta.db"
        self.chroma_dir = self.store_dir / "chroma"
        self.chroma_dir.mkdir(parents=True, exist_ok=True)

        self.embedder: EmbeddingBackend = embedder or FastEmbedBackend()
        self.collection_name = collection_name
        self.max_personal_docs = (
            max_personal_docs_per_student
            if max_personal_docs_per_student is not None
            else SETTINGS.rag_max_personal_docs_per_student
        )

        self._init_schema()
        self._chroma_client = chromadb.PersistentClient(
            path=str(self.chroma_dir),
            settings=ChromaSettings(anonymized_telemetry=False),
        )
        self._collection = self._chroma_client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def close(self) -> None:
        """Close underlying ChromaDB client handles cleanly."""
        if hasattr(self._chroma_client, "close"):
            self._chroma_client.close()

    def __enter__(self) -> HybridLectureStore:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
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
                PRAGMA foreign_keys = ON;

                CREATE TABLE IF NOT EXISTS rag_documents (
                    document_id TEXT PRIMARY KEY,
                    course_code TEXT,
                    scope TEXT NOT NULL CHECK(scope IN ('official', 'personal')),
                    owner_id TEXT NOT NULL,
                    file_name TEXT NOT NULL,
                    file_hash TEXT NOT NULL,
                    total_pages_or_slides INTEGER NOT NULL DEFAULT 0,
                    chunks_count INTEGER NOT NULL DEFAULT 0,
                    has_code INTEGER NOT NULL DEFAULT 0,
                    has_math INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_rag_docs_scope_owner_course
                    ON rag_documents (scope, owner_id, course_code);

                CREATE INDEX IF NOT EXISTS idx_rag_docs_hash
                    ON rag_documents (file_hash);

                CREATE TABLE IF NOT EXISTS rag_chunks (
                    chunk_id TEXT PRIMARY KEY,
                    document_id TEXT NOT NULL REFERENCES rag_documents(document_id) ON DELETE CASCADE,
                    course_code TEXT,
                    scope TEXT NOT NULL CHECK(scope IN ('official', 'personal')),
                    owner_id TEXT NOT NULL,
                    file_name TEXT NOT NULL,
                    page_or_slide_num INTEGER NOT NULL,
                    chunk_index INTEGER NOT NULL,
                    section_title TEXT NOT NULL DEFAULT '',
                    text TEXT NOT NULL,
                    has_code INTEGER NOT NULL DEFAULT 0,
                    has_math INTEGER NOT NULL DEFAULT 0,
                    text_hash TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_rag_chunks_doc_page
                    ON rag_chunks (document_id, page_or_slide_num, chunk_index);

                CREATE TABLE IF NOT EXISTS rag_cache (
                    cache_key TEXT PRIMARY KEY,
                    kind TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                """
            )

    @staticmethod
    def _clean_required_id(value: str, field_name: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise RagValidationError(f"{field_name} cannot be blank.")
        return cleaned

    @staticmethod
    def _normalize_optional_course(course_code: str | None) -> str | None:
        if course_code is None or not course_code.strip():
            return None
        normalized = normalize_course_code(course_code)
        return normalized or None

    @staticmethod
    def _can_read(doc: RagDocumentRecord, requester_id: str) -> bool:
        if doc.scope == "official":
            return True
        return doc.owner_id == requester_id

    @staticmethod
    def _row_to_document(row: sqlite3.Row) -> RagDocumentRecord:
        return RagDocumentRecord(
            document_id=row["document_id"],
            course_code=row["course_code"],
            scope=row["scope"],
            owner_id=row["owner_id"],
            file_name=row["file_name"],
            file_hash=row["file_hash"],
            total_pages_or_slides=int(row["total_pages_or_slides"]),
            chunks_count=int(row["chunks_count"]),
            has_code=bool(row["has_code"]),
            has_math=bool(row["has_math"]),
            created_at=row["created_at"],
        )

    @staticmethod
    def _row_to_chunk(row: sqlite3.Row) -> LectureChunk:
        return LectureChunk(
            chunk_id=row["chunk_id"],
            document_id=row["document_id"],
            course_code=row["course_code"],
            scope=row["scope"],
            owner_id=row["owner_id"],
            file_name=row["file_name"],
            page_or_slide_num=int(row["page_or_slide_num"]),
            chunk_index=int(row["chunk_index"]),
            section_title=row["section_title"],
            text=row["text"],
            has_code=bool(row["has_code"]),
            has_math=bool(row["has_math"]),
            text_hash=row["text_hash"],
        )

    @staticmethod
    def _visibility_filter_sql(
        requester_id: str,
        *,
        course_code: str | None = None,
        scope: RagScope | None = None,
        document_ids: Sequence[str] | None = None,
    ) -> tuple[str, list[Any]]:
        clauses = ["(scope = 'official' OR (scope = 'personal' AND owner_id = ?))"]
        params: list[Any] = [requester_id]
        if course_code is not None:
            clauses.append("course_code = ?")
            params.append(course_code)
        if scope is not None:
            clauses.append("scope = ?")
            params.append(scope)
        if document_ids is not None:
            placeholders = ", ".join("?" for _ in document_ids)
            clauses.append(f"document_id IN ({placeholders})")
            params.extend(document_ids)
        return " AND ".join(clauses), params

    def _embed_in_batches(self, texts: Sequence[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for start in range(0, len(texts), CHROMA_UPSERT_BATCH_SIZE):
            batch = texts[start : start + CHROMA_UPSERT_BATCH_SIZE]
            vectors.extend(self.embedder.embed_documents(batch))
        return vectors

    def ingest_file(
        self,
        *,
        file_path: Path | str,
        scope: RagScope,
        owner_id: str,
        course_code: str | None = None,
        display_file_name: str | None = None,
        is_admin: bool = False,
        document_id: str | None = None,
    ) -> RagIngestResult:
        """Chunk, embed, and store an official or personal lecture file cleanly."""
        if scope not in ("official", "personal"):
            raise RagValidationError(f"Unsupported RAG scope '{scope}'.")
        cleaned_owner = self._clean_required_id(owner_id, "owner_id")
        if scope == "official" and not is_admin:
            raise RagPermissionError("Only admins may ingest official course lectures.")

        path = Path(file_path)
        if not path.is_file():
            raise RagValidationError(f"Lecture file not found: {path}")

        norm_course = self._normalize_optional_course(course_code)
        file_hash = compute_file_hash(path)

        with self._connect() as conn:
            existing = conn.execute(
                """
                SELECT * FROM rag_documents
                WHERE file_hash = ?
                  AND scope = ?
                  AND owner_id = ?
                  AND COALESCE(course_code, '') = ?
                LIMIT 1
                """,
                (file_hash, scope, cleaned_owner, norm_course or ""),
            ).fetchone()
            if existing is not None:
                return RagIngestResult(
                    document=self._row_to_document(existing),
                    deduplicated=True,
                )

            if scope == "personal":
                personal_count = conn.execute(
                    "SELECT COUNT(*) FROM rag_documents WHERE scope = 'personal' AND owner_id = ?",
                    (cleaned_owner,),
                ).fetchone()[0]
                if int(personal_count) >= self.max_personal_docs:
                    raise RagQuotaExceededError(
                        f"Personal lecture limit ({self.max_personal_docs}) reached for '{cleaned_owner}'."
                    )

        doc_id = (
            self._clean_required_id(document_id, "document_id")
            if document_id is not None
            else f"doc-{uuid.uuid4().hex[:12]}"
        )

        try:
            chunks, total_pages, file_hash = chunk_lecture_file(
                path,
                document_id=doc_id,
                scope=scope,
                owner_id=cleaned_owner,
                course_code=norm_course,
                display_file_name=display_file_name,
            )
        except ValueError as exc:
            raise RagValidationError(str(exc)) from exc

        if not chunks:
            raise RagValidationError(
                "No extractable text found in lecture file (image-only PDFs without selectable text are not supported)."
            )

        embeddings = self._embed_in_batches([chunk.text for chunk in chunks])
        if len(embeddings) != len(chunks):
            raise RagStoreError("Embedding count mismatch while indexing lecture chunks.")

        record = RagDocumentRecord(
            document_id=doc_id,
            course_code=norm_course,
            scope=scope,
            owner_id=cleaned_owner,
            file_name=(display_file_name or path.name).strip() or path.name,
            file_hash=file_hash,
            total_pages_or_slides=total_pages,
            chunks_count=len(chunks),
            has_code=any(c.has_code for c in chunks),
            has_math=any(c.has_math for c in chunks),
            created_at=_utc_now_iso(),
        )

        # Chroma metadata forbids None values, so store empty string for general uploads.
        for start in range(0, len(chunks), CHROMA_UPSERT_BATCH_SIZE):
            batch_chunks = chunks[start : start + CHROMA_UPSERT_BATCH_SIZE]
            batch_vecs = embeddings[start : start + CHROMA_UPSERT_BATCH_SIZE]
            self._collection.upsert(
                ids=[c.chunk_id for c in batch_chunks],
                embeddings=batch_vecs,
                documents=[c.text for c in batch_chunks],
                metadatas=[
                    {
                        "document_id": c.document_id,
                        "course_code": c.course_code or "",
                        "scope": c.scope,
                        "owner_id": c.owner_id,
                        "file_name": c.file_name,
                        "page_or_slide_num": int(c.page_or_slide_num),
                        "chunk_index": int(c.chunk_index),
                        "section_title": c.section_title,
                        "has_code": int(c.has_code),
                        "has_math": int(c.has_math),
                    }
                    for c in batch_chunks
                ],
            )

        try:
            with self._connect() as conn:
                conn.execute(
                    """
                    INSERT INTO rag_documents (
                        document_id, course_code, scope, owner_id, file_name,
                        file_hash, total_pages_or_slides, chunks_count,
                        has_code, has_math, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        record.document_id,
                        record.course_code,
                        record.scope,
                        record.owner_id,
                        record.file_name,
                        record.file_hash,
                        record.total_pages_or_slides,
                        record.chunks_count,
                        int(record.has_code),
                        int(record.has_math),
                        record.created_at,
                    ),
                )
                conn.executemany(
                    """
                    INSERT INTO rag_chunks (
                        chunk_id, document_id, course_code, scope, owner_id, file_name,
                        page_or_slide_num, chunk_index, section_title, text,
                        has_code, has_math, text_hash
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    [
                        (
                            c.chunk_id,
                            c.document_id,
                            c.course_code,
                            c.scope,
                            c.owner_id,
                            c.file_name,
                            c.page_or_slide_num,
                            c.chunk_index,
                            c.section_title,
                            c.text,
                            int(c.has_code),
                            int(c.has_math),
                            c.text_hash,
                        )
                        for c in chunks
                    ],
                )
        except Exception:
            self._collection.delete(where={"document_id": doc_id})
            raise

        return RagIngestResult(document=record, deduplicated=False)

    def get_document(self, document_id: str, requester_id: str) -> RagDocumentRecord:
        """Fetch a single authorized document record or raise 404/403 domain error."""
        cleaned_doc_id = self._clean_required_id(document_id, "document_id")
        cleaned_requester = self._clean_required_id(requester_id, "requester_id")
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM rag_documents WHERE document_id = ? LIMIT 1",
                (cleaned_doc_id,),
            ).fetchone()
        if row is None:
            raise RagNotFoundError(f"Lecture document '{cleaned_doc_id}' not found.")
        doc = self._row_to_document(row)
        if not self._can_read(doc, cleaned_requester):
            raise RagPermissionError(
                f"Requester '{cleaned_requester}' cannot access document '{cleaned_doc_id}'."
            )
        return doc

    def get_document_chunks(
        self,
        document_id: str,
        requester_id: str,
        *,
        max_chunks: int | None = None,
    ) -> list[LectureChunk]:
        """Return ordered slide/page chunks for a single authorized document."""
        doc = self.get_document(document_id, requester_id)
        sql = (
            "SELECT * FROM rag_chunks WHERE document_id = ? "
            "ORDER BY page_or_slide_num ASC, chunk_index ASC"
        )
        params: list[Any] = [doc.document_id]
        if max_chunks is not None:
            if max_chunks <= 0:
                raise RagValidationError("max_chunks must be >= 1.")
            sql += " LIMIT ?"
            params.append(max_chunks)
        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [self._row_to_chunk(row) for row in rows]

    def list_documents(
        self,
        requester_id: str,
        *,
        course_code: str | None = None,
        scope: RagScope | None = None,
    ) -> list[RagDocumentRecord]:
        """List official lectures and only the requester's own personal uploads."""
        cleaned_requester = self._clean_required_id(requester_id, "requester_id")
        norm_course = self._normalize_optional_course(course_code)
        where_sql, params = self._visibility_filter_sql(
            cleaned_requester,
            course_code=norm_course,
            scope=scope,
        )
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT * FROM rag_documents WHERE {where_sql} "
                "ORDER BY created_at DESC, document_id ASC",
                params,
            ).fetchall()
        return [self._row_to_document(row) for row in rows]

    def delete_document(
        self,
        document_id: str,
        requester_id: str,
        *,
        is_admin: bool = False,
    ) -> None:
        """Delete a document and its vectors/chunks if authorized."""
        cleaned_doc_id = self._clean_required_id(document_id, "document_id")
        cleaned_requester = self._clean_required_id(requester_id, "requester_id")
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM rag_documents WHERE document_id = ? LIMIT 1",
                (cleaned_doc_id,),
            ).fetchone()
            if row is None:
                raise RagNotFoundError(f"Lecture document '{cleaned_doc_id}' not found.")
            doc = self._row_to_document(row)
            if doc.scope == "official" and not is_admin:
                raise RagPermissionError("Only admins can delete official course lectures.")
            if doc.scope == "personal" and doc.owner_id != cleaned_requester:
                raise RagPermissionError(
                    f"Requester '{cleaned_requester}' cannot delete another student's document."
                )

            self._collection.delete(where={"document_id": cleaned_doc_id})
            conn.execute(
                "DELETE FROM rag_documents WHERE document_id = ?",
                (cleaned_doc_id,),
            )

    def _compute_bm25_scores(
        self,
        chunks: Sequence[LectureChunk],
        query_tokens: Sequence[str],
    ) -> list[float]:
        if not chunks or not query_tokens:
            return [0.0] * len(chunks)

        tokenized_corpus = [
            tokenize_bilingual(f"{chunk.section_title} {chunk.text}")
            for chunk in chunks
        ]
        if not any(tokenized_corpus):
            return [0.0] * len(chunks)

        bm25 = BM25Okapi(tokenized_corpus)
        # Use non-negative Lucene BM25 IDF so small decks (2-3 slides) still rank matches > 0.
        num_docs = len(tokenized_corpus)
        doc_freqs: Counter[str] = Counter()
        for doc_tokens in tokenized_corpus:
            doc_freqs.update(set(doc_tokens))
        bm25.idf = {
            token: math.log(1.0 + (num_docs - df + 0.5) / (df + 0.5))
            for token, df in doc_freqs.items()
        }
        return [max(0.0, float(score)) for score in bm25.get_scores(list(query_tokens))]

    def search(
        self,
        *,
        query: str,
        requester_id: str,
        course_code: str | None = None,
        document_ids: Sequence[str] | None = None,
        top_k: int = 5,
        rrf_k: int = 60,
    ) -> list[RetrievedChunk]:
        """Retrieve top-k chunks via tenant-isolated dense + BM25 Reciprocal Rank Fusion."""
        cleaned_query = self._clean_required_id(query, "query")
        cleaned_requester = self._clean_required_id(requester_id, "requester_id")
        if top_k <= 0:
            raise RagValidationError("top_k must be >= 1.")
        if rrf_k <= 0:
            raise RagValidationError("rrf_k must be >= 1.")
        if document_ids is not None and len(document_ids) == 0:
            return []

        norm_course = self._normalize_optional_course(course_code)
        where_sql, params = self._visibility_filter_sql(
            cleaned_requester,
            course_code=norm_course,
            document_ids=list(document_ids) if document_ids is not None else None,
        )

        with self._connect() as conn:
            doc_rows = conn.execute(
                f"SELECT document_id FROM rag_documents WHERE {where_sql} "
                "ORDER BY created_at DESC, document_id ASC",
                params,
            ).fetchall()
            authorized_doc_ids = [row["document_id"] for row in doc_rows]
            if not authorized_doc_ids:
                return []

            placeholders = ", ".join("?" for _ in authorized_doc_ids)
            chunk_rows = conn.execute(
                f"SELECT * FROM rag_chunks WHERE document_id IN ({placeholders}) "
                "ORDER BY document_id ASC, page_or_slide_num ASC, chunk_index ASC",
                authorized_doc_ids,
            ).fetchall()

        candidate_chunks = [self._row_to_chunk(row) for row in chunk_rows]
        if not candidate_chunks:
            return []

        chunks_by_id = {chunk.chunk_id: chunk for chunk in candidate_chunks}

        # 1. Dense search strictly constrained to authorized_doc_ids inside ChromaDB.
        chroma_where: dict[str, Any] = (
            {"document_id": authorized_doc_ids[0]}
            if len(authorized_doc_ids) == 1
            else {"document_id": {"$in": authorized_doc_ids}}
        )
        candidate_n = min(len(candidate_chunks), max(top_k * 4, 20))
        query_vec = self.embedder.embed_query(cleaned_query)
        dense_raw = self._collection.query(
            query_embeddings=[query_vec],
            n_results=candidate_n,
            where=chroma_where,
            include=["distances"],
        )

        dense_scores: dict[str, float] = {}
        dense_ranks: dict[str, int] = {}
        raw_ids = (dense_raw.get("ids") or [[]])[0]
        raw_dists = (dense_raw.get("distances") or [[]])[0]
        for rank_idx, (chunk_id, dist) in enumerate(zip(raw_ids, raw_dists), start=1):
            if chunk_id in chunks_by_id:
                dense_scores[chunk_id] = max(0.0, 1.0 - float(dist))
                dense_ranks[chunk_id] = rank_idx

        # 2. Lexical BM25 search strictly over authorized candidate chunks.
        query_tokens = tokenize_bilingual(cleaned_query, drop_stopwords=True)
        raw_bm25 = self._compute_bm25_scores(candidate_chunks, query_tokens)
        bm25_scores = {
            chunk.chunk_id: score
            for chunk, score in zip(candidate_chunks, raw_bm25)
            if score > 0.0
        }
        sorted_bm25 = sorted(
            bm25_scores.items(),
            key=lambda item: (
                -item[1],
                chunks_by_id[item[0]].page_or_slide_num,
                chunks_by_id[item[0]].chunk_index,
                item[0],
            ),
        )[:candidate_n]
        bm25_ranks = {
            chunk_id: rank_idx
            for rank_idx, (chunk_id, _) in enumerate(sorted_bm25, start=1)
        }

        # 3. Reciprocal Rank Fusion over union of top dense and top BM25 candidates.
        candidate_ids = set(dense_ranks) | set(bm25_ranks)
        fused: list[RetrievedChunk] = []
        for chunk_id in candidate_ids:
            r_dense = dense_ranks.get(chunk_id)
            r_bm25 = bm25_ranks.get(chunk_id)
            rrf = (1.0 / (rrf_k + r_dense) if r_dense is not None else 0.0) + (
                1.0 / (rrf_k + r_bm25) if r_bm25 is not None else 0.0
            )
            fused.append(
                RetrievedChunk(
                    chunk=chunks_by_id[chunk_id],
                    dense_score=round(dense_scores.get(chunk_id, 0.0), 6),
                    bm25_score=round(bm25_scores.get(chunk_id, 0.0), 6),
                    rrf_score=round(rrf, 6),
                )
            )

        fused.sort(
            key=lambda item: (
                -item.rrf_score,
                -item.bm25_score,
                -item.dense_score,
                item.chunk.page_or_slide_num,
                item.chunk.chunk_index,
                item.chunk.chunk_id,
            )
        )
        return fused[:top_k]

    def get_cache(self, cache_key: str) -> dict[str, Any] | None:
        """Read a cached generated JSON payload (summary/study-pack) if present."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT payload_json FROM rag_cache WHERE cache_key = ? LIMIT 1",
                (cache_key,),
            ).fetchone()
        if row is None:
            return None
        return json.loads(row["payload_json"])

    def set_cache(self, cache_key: str, kind: str, payload: dict[str, Any]) -> None:
        """Persist a JSON payload in rag_cache, replacing any existing entry for cache_key."""
        serialized = json.dumps(payload, ensure_ascii=False)
        now_iso = _utc_now_iso()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO rag_cache (cache_key, kind, payload_json, created_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(cache_key) DO UPDATE SET
                    kind = excluded.kind,
                    payload_json = excluded.payload_json,
                    created_at = excluded.created_at
                """,
                (cache_key, kind, serialized, now_iso),
            )
