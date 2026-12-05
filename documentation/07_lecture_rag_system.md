# Bilingual Lecture RAG System (`rag/`)

> **Responsibility**: Provides CPU-friendly Arabic/English lecture ingestion, hybrid vector + lexical retrieval with strict tenant isolation, resilient multi-provider LLM routing (`Gemini -> Groq -> OpenRouter -> Extractive`), SSE streaming, Map-Reduce summarization, and structured MCQ/Flashcard generation.

---

## Architecture Flow

```mermaid
flowchart LR
    FILE[".pdf / .pptx / .txt / .md"] --> CHUNK["rag/chunker.py"]
    CHUNK --> STORE["rag/vector_store.py (ChromaDB + SQLite + BM25)"]
    QUERY["Student Question / Summary / StudyPack"] --> STORE
    STORE --> GATE{"Grounding & Cache Gate"}
    GATE -->|"Out of scope"| GUARD["guardrail (grounded=False, 0 Tokens)"]
    GATE -->|"Cache Hit"| CACHE["rag_cache (< 15 ms, 0 Tokens)"]
    GATE -->|"Cache Miss"| LLM["rag/llm_client.py: Gemini -> Groq -> OpenRouter"]
    LLM -->|"All 429 / Down"| EXT["Extractive Fallback + Citations"]
    LLM --> OUT["Cited RagAnswer / SSE / StudyPack"]
```

---

## 1. Schemas (`rag/schemas.py`)

- `RagScope = Literal["official", "personal"]`
- `SummaryMode = Literal["quick", "detailed", "exam_revision"]`
- `RagDocumentRecord`, `LectureChunk`, `RetrievedChunk`, `CitationItem`, `RagAnswer`, `QuizQuestion` (strict `len(options) == 4`, `0 <= correct_index <= 3`, `source_page >= 1`), `Flashcard`, `StudyPack`.

---

## 2. Slide- & Page-Aware Chunker (`rag/chunker.py`)

`chunk_lecture_file(file_path, document_id, scope, owner_id, course_code=None, display_file_name=None, max_chars=1600) -> tuple[list[LectureChunk], int, str]`:

- **Supported Formats**: `.pdf` (`pymupdf`), `.pptx` (`python-pptx` including title shapes, body text, tables, and `notes_slide` speaker notes), `.txt`, `.md`.
- **Arabic PDF Hygiene**: Applies Unicode `NFKC` normalization (`_normalize_extracted_line`) so Arabic PDF presentation forms are stored as clean canonical Arabic letters.
- **Boilerplate Removal**: `_find_repeated_boilerplate_lines` strips headers/footers repeated across `>= 60%` edges or `>= 70%` pages/slides (`>= 3` pages/slides).
- **Code/Math & Long Page Splitting**: Detects `has_code` and `has_math` independently (so LaTeX equations containing `{...}` still set `has_math=True`), groups code lines in `_split_unit_into_blocks`, and splits long PDF prose pages lacking blank lines via `_split_oversized_block` cleanly with line overlap while retaining exact `page_or_slide_num`.

---

## 3. Hybrid Vector Store & Tenant Isolation (`rag/vector_store.py`)

`HybridLectureStore(store_dir=..., embedder=..., collection_name="study_sync_lectures", max_personal_docs_per_student=20)`:

### Storage Engines (`rag_store/`)
1. **SQLite (`rag_meta.db`, WAL + `foreign_keys = ON`)**:
   - `rag_documents`: `file_hash` SHA-256 deduplication per `(scope, owner_id, course_code)` and personal document quota tracking (`20` max).
   - `rag_chunks`: Full chunk metadata and text for deterministic ordering and per-tenant BM25 scoring.
   - `rag_cache`: Persistent JSON cache for grounded Q&A, summaries, and study packs.
2. **ChromaDB (`chroma/` via `PersistentClient`)**:
   - Cosine collection (`hnsw:space: cosine`, `anonymized_telemetry=False`).
   - Empty string `""` stored for `course_code=None` metadata (Chroma forbids `None` metadata values).

### Embedding Backends (`EmbeddingBackend`)
- `FastEmbedBackend`: Lazy-loaded CPU ONNX `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` (`0.22 GB`, 384 dims) calling `passage_embed` and `query_embed`.
- `LocalHashEmbeddingBackend`: Zero-network deterministic L2-normalized word + `char_wb` `HashingVectorizer` for fast offline unit tests.

### Hybrid Retrieval (`search`) + Reciprocal Rank Fusion
1. Queries SQLite first with `_visibility_filter_sql`: `(scope = 'official' OR (scope = 'personal' AND owner_id = ?))`. **Student A never retrieves or deletes Student B's personal chunks.**
2. Runs Chroma dense query constrained to `{"document_id": {"$in": authorized_doc_ids}}`.
3. Runs `BM25Okapi` with non-negative Lucene IDF strictly over authorized chunks using `tokenize_bilingual(query, drop_stopwords=True)`.
4. Fuses dense rank `r_dense` and BM25 rank `r_bm25` using `1/(60 + r_dense) + 1/(60 + r_bm25)`.

### Store Exceptions
`RagValidationError` (`422`), `RagPermissionError` (`403`), `RagNotFoundError` (`404`), `RagQuotaExceededError` (`429`), `RagStoreError` (`400`).

---

## 4. Resilient Multi-Provider LLM Gateway (`rag/llm_client.py`)

`LLMGateway(providers=[GeminiProvider(), GroqProvider(), OpenRouterProvider()])`:

- Dynamically inspects API keys via `os.getenv(...)` cleanly per call without logging secrets.
- `generate(...)`: Falls through on HTTP `429`, timeouts, or errors in exact chain priority.
- `generate_json(..., schema)`: Strips markdown ` ```json ` blocks via `extract_json_payload(...)` and validates against Pydantic schema; malformed output from a free model triggers fallback to the next provider.
- `stream_tokens(...)`: Switches cleanly to fallback providers if a stream fails **before** yielding its first token.
- Raises `AllLLMProvidersUnavailableError` when no configured provider succeeds.

---

## 5. Grounded Q&A, Summarizer & SSE Streaming (`rag/pipeline.py`)

`RagPipeline(store, llm=None, *, min_dense_threshold=None, map_reduce_page_threshold=25, map_batch_chunks=8)`:

- **Two-Layer Anti-Hallucination Guardrail**:
  1. Pre-LLM Retrieval Gate: Rejects zero-BM25 results below `min_dense_threshold` (`0.77` for E5, `0.45` for local hash) at `0` LLM tokens (`provider_used="guardrail"`, `grounded=False`).
  2. Prompt Security & Refusal Detection: Wraps slides in `<lecture_context>` escaping literal `</lecture_context>` strings inside PDFs, enforces inline slide citations, and marks `grounded=False` if the model outputs the refusal marker (`REFUSAL_AR` / `REFUSAL_EN`).
- **Hierarchical Map-Reduce (`summarize_document`)**: Documents exceeding `25` pages/chunks run batched Map summaries before a final Reduce synthesis (`quick`, `detailed`, or `exam_revision`), cached by `(document_id, file_hash, mode, language)`.
- **SSE Wire Streaming (`stream_answer` + `format_sse_event`)**: Emits `event: citations`, then `event: token` deltas, then `event: done`.

---

## 6. Structured StudyPack Generator (`rag/quiz_generator.py`)

`StudyPackGenerator(store, llm=None, max_context_chunks=16)`:

- `generate_study_pack(document_id, requester_id, num_questions=5, num_flashcards=6, difficulty="medium", language="ar") -> StudyPack`
- Samples representative chunks across long decks (`_select_representative_chunks`), enforces semantic Pydantic validation on `_RawStudyPackPayload` (4 unique options per MCQ, non-blank explanations & cards), clamps out-of-range `source_page` numbers to real document pages, caches LLM packs in `rag_cache`, and provides a complete deterministic `_extractive_study_pack_fallback` offline.

---

## 7. Google Drive / Docs / Slides Loader (`rag/drive_loader.py`)

`parse_google_drive_url(raw_url)` and `ingest_drive_url_into_store(...)`:

- **Supported Links**:
  - Share / download links: `drive.google.com/file/d/<ID>/...`, `drive.google.com/open?id=<ID>`, `drive.google.com/uc?id=<ID>`, `drive.usercontent.google.com/download?id=<ID>`
  - Public Folders: `drive.google.com/drive/folders/<ID>` -> expands supported lecture files (`.pdf`, `.pptx`, `.txt`, `.md`, Google Slides/Docs), skips unsupported extensions (e.g. `.xlsx`) and subfolders, and filters to a single matching filename when `file_name` is provided (`normalize_drive_file_name` cleanly unwraps `file:///.../%20...` paths and ignores Swagger `"string"` placeholders).
  - Google Slides: `docs.google.com/presentation/d/<ID>/...` -> exported cleanly via `/export/pptx`
  - Google Docs: `docs.google.com/document/d/<ID>/...` -> exported cleanly via `/export?format=pdf`
- **Large-File Virus-Scan Confirmation**: Automatically parses Drive HTML virus-scan confirmation forms (`<form id="download-form">`) before streaming file bytes.
- **Security & Size Caps**:
  - Allowlists only `drive.google.com`, `docs.google.com`, and `drive.usercontent.google.com` entry hosts (plus `*.google.com` / `*.googleusercontent.com` redirects) to prevent SSRF.
  - Rejects Google Sheets links, private files/folders redirecting to `accounts.google.com`, `401`/`403` errors, and streams > `15 MB` (`413 RagPayloadTooLargeError`).
- **Format Inference & Caching**: Infers format from `Content-Disposition`, export route, or magic-byte / OOXML Zip inspection (`%PDF-`, `ppt/presentation.xml`, UTF-8 text), and caches `canonical_key` -> `document_id` in `rag_cache` (auto-re-downloading if the cached document is later deleted).
