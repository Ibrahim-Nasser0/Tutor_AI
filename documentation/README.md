# StudySync Tutor AI — Module Documentation

Welcome to the technical documentation for **StudySync Tutor AI**, structured per module for fast onboarding and accurate maintenance.

---

## System Architecture

```mermaid
flowchart LR
    subgraph Phase1["Phase 1: Deterministic Core & ML Ranker"]
        DS["dataset/ (Canonical JSON, Opportunities, Surveys)"] --> LOADER["engine/dataset_loader.py"]
        LOADER --> ENGINE["engine/rule_engine.py & clash_detector.py"]
        FEED["feedback/moderation_store.py & csv_importer.py"] --> BAYES["ml/bayesian_aggregator.py"]
        BAYES --> REC["ml/recommender.py & ml/trainer.py"]
        ENGINE --> REC
        OPP["opportunities/ (Extractor, Classifier, Dedup, Matcher)"]
    end

    subgraph Phase2["Phase 2: Bilingual Lecture RAG"]
        CHUNK["rag/chunker.py (PDF/PPTX/TXT/MD)"] --> VDB["rag/vector_store.py (ChromaDB + BM25 + SQLite)"]
        VDB --> PIPE["rag/pipeline.py & quiz_generator.py"]
        LLM["rag/llm_client.py (Gemini -> Groq -> OpenRouter)"] --> PIPE
    end

    CHAT["chat/intent_router.py (9 Intents)"] -->|Intents 1-8| ENGINE
    CHAT -->|Intent 9: lecture_rag_qa| PIPE
    API["api/ (FastAPI REST + SSE)"] --> REC
    API --> CHAT
    API --> FEED
    API --> OPP
    API --> PIPE
```

---

## Documentation Index

| File | Scope | Source Directories |
|---|---|---|
| [01_config_and_dataset.md](01_config_and_dataset.md) | Environment settings, `.env` variables, canonical academic JSONs, opportunity seeds, CSV templates & validator | `config/`, `dataset/` |
| [02_academic_rule_engine.md](02_academic_rule_engine.md) | Typed schemas, repository indexer, 8 deterministic bylaw rules, elective quotas & interval clash solver | `engine/` |
| [03_ml_recommender_and_tracks.md](03_ml_recommender_and_tracks.md) | 15 canonical tracks, lecture priors, Bayesian smoothing with instructor isolation, recommender & NDCG@5 gate | `ml/` |
| [04_feedback_moderation.md](04_feedback_moderation.md) | Pending moderation queue, SQLite schema, Admin approval transitions & Google Sheet CSV importer | `feedback/` |
| [05_advisor_chat_router.md](05_advisor_chat_router.md) | Arabic normalization, course code/title extraction & hybrid 9-intent router (`8` deterministic + `lecture_rag_qa`) | `chat/` |
| [06_opportunities_pipeline.md](06_opportunities_pipeline.md) | Post/HTML metadata extraction, canonical URL & cosine deduplication, 15-track classifier & preference matcher | `opportunities/` |
| [07_lecture_rag_system.md](07_lecture_rag_system.md) | Slide/page chunking, Chroma + FastEmbed + BM25 RRF, tenant isolation, multi-LLM fallback, Map-Reduce, SSE & MCQ packs | `rag/` |
| [08_api_reference.md](08_api_reference.md) | `AppContainer`, auth dependencies, all 21 FastAPI routes, SSE protocol, DTO schemas & error codes | `api/` |

---

## Core Architectural Decisions (ADRs)

1. **Strict Phase 1 / Phase 2 Separation**: All bylaw checks (`AcademicRuleEngine`), schedule clash solving (`ClashDetector`), and core advisor chat intents `1–8` stay 100% deterministic with zero LLM dependency.
2. **Moderation Before Statistics**: Raw student reviews and imported CSV rows start as `pending_review` in `ModerationStore`; neither Bayesian posteriors nor batch ranker training include unapproved rows.
3. **Zero-GPU Resource Budget**: Both ML classifiers (`scikit-learn` TF-IDF + LogisticRegression) and RAG embeddings (`fastembed` ONNX `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` + ChromaDB `PersistentClient`) run cleanly on CPU within 4–8 GB RAM.
4. **Defense-in-Depth Security**: Personal student RAG documents are strictly isolated by `owner_id`, slide chunks are wrapped in sanitized `<lecture_context>` XML tags, and off-topic questions are blocked by both retrieval guardrails and prompt instructions.
