"""Milestone 7 tests for bilingual lecture chunking, hybrid Chroma+BM25 retrieval, and tenant isolation."""

from __future__ import annotations

from pathlib import Path

import pymupdf
import pytest
from pptx import Presentation
from pptx.util import Inches

from rag.chunker import chunk_lecture_file
from rag.vector_store import (
    HybridLectureStore,
    LocalHashEmbeddingBackend,
    RagNotFoundError,
    RagPermissionError,
    RagQuotaExceededError,
    RagValidationError,
)


def _create_bilingual_pptx(path: Path) -> Path:
    prs = Presentation()
    blank_layout = prs.slide_layouts[1]

    slides_data = [
        (
            "1. المقدمة - Arrays & Time Complexity",
            "Cairo University CS301\nالمصفوفات Arrays access is O(1) constant time.\nAll Rights Reserved",
            "Speaker Note: Big O complexity matters for technical interviews.",
        ),
        (
            "2. خوارزمية البحث الثنائي Binary Search",
            "Cairo University CS301\ndef binary_search(arr, target):\n    return mid\nAll Rights Reserved",
            "ملاحظة المحاضر: خوارزمية البحث الثنائي تعمل فقط على البيانات المرتبة sorted arrays.",
        ),
        (
            "3. Complexities Table",
            "Cairo University CS301\nSummary comparison\nAll Rights Reserved",
            "Compare array and binary search.",
        ),
    ]

    for idx, (title_text, body_text, notes_text) in enumerate(slides_data):
        slide = prs.slides.add_slide(blank_layout)
        slide.shapes.title.text = title_text
        slide.placeholders[1].text = body_text
        if idx == 2:
            table_shape = slide.shapes.add_table(2, 3, Inches(1), Inches(3), Inches(6), Inches(1.5))
            table = table_shape.table
            headers = ["Algorithm", "Best", "Worst"]
            row_vals = ["Binary Search", "O(1)", "O(log n)"]
            for col_idx, val in enumerate(headers):
                table.cell(0, col_idx).text = val
            for col_idx, val in enumerate(row_vals):
                table.cell(1, col_idx).text = val
        notes_frame = slide.notes_slide.notes_text_frame
        notes_frame.text = notes_text

    prs.save(str(path))
    return path


def _create_cs_pdf(path: Path) -> Path:
    doc = pymupdf.open()
    long_paragraphs = "\n\n".join(
        f"Paragraph {i}: Virtual memory paging maps logical frames to physical RAM blocks cleanly."
        for i in range(1, 26)
    )
    pages = [
        "CS402 Operating Systems\nDeadlock Conditions\nMutual exclusion holds when sum_{i=1}^n R_i <= Available.\nFooter CS402",
        "CS402 Operating Systems\nProcess Creation in C\nint fork_process() { return 0; }\nFooter CS402",
        f"CS402 Operating Systems\nVirtual Memory Paging\n{long_paragraphs}\nFooter CS402",
    ]
    for page_text in pages:
        page = doc.new_page()
        page.insert_text((50, 60), page_text)
    doc.save(str(path))
    doc.close()
    return path


def test_chunk_bilingual_pptx_with_tables_and_notes(tmp_path: Path) -> None:
    pptx_path = _create_bilingual_pptx(tmp_path / "cs301_week2.pptx")
    chunks, total_slides, file_hash = chunk_lecture_file(
        pptx_path,
        document_id="doc-pptx-1",
        scope="official",
        owner_id="admin",
        course_code="cs-301",
    )

    assert total_slides == 3
    assert len(file_hash) == 64
    assert len(chunks) == 3
    assert [c.page_or_slide_num for c in chunks] == [1, 2, 3]
    assert len({c.chunk_id for c in chunks}) == 3

    combined_all = "\n".join(c.text for c in chunks)
    # Repeated headers/footers across all 3 slides should be stripped cleanly.
    assert "Cairo University CS301" not in combined_all
    assert "All Rights Reserved" not in combined_all

    # Speaker notes, code detection, and table extraction should be preserved.
    assert "technical interviews" in chunks[0].text
    assert chunks[1].has_code is True
    assert "البيانات المرتبة" in chunks[1].text
    assert "Binary Search" in chunks[2].text
    assert "O(log n)" in chunks[2].text
    assert chunks[0].course_code == "CS301"


def test_chunk_pdf_extracts_pages_code_math_and_splits_long_pages(tmp_path: Path) -> None:
    pdf_path = _create_cs_pdf(tmp_path / "cs402_os.pdf")
    chunks, total_pages, _ = chunk_lecture_file(
        pdf_path,
        document_id="doc-pdf-1",
        scope="official",
        owner_id="admin",
        course_code="CS402",
        max_chars=700,
    )

    assert total_pages == 3
    page1 = [c for c in chunks if c.page_or_slide_num == 1]
    page2 = [c for c in chunks if c.page_or_slide_num == 2]
    page3 = [c for c in chunks if c.page_or_slide_num == 3]

    assert page1 and page1[0].has_math is True
    assert page2 and page2[0].has_code is True
    assert len(page3) >= 2
    p3_indices = [c.chunk_index for c in page3]
    assert p3_indices == list(range(p3_indices[0], p3_indices[0] + len(page3)))
    assert all("CS402 Operating Systems" not in c.text for c in chunks)
    assert all("Footer CS402" not in c.text for c in chunks)


def test_hybrid_store_ingestion_dedup_quota_and_bilingual_rrf_search(tmp_path: Path) -> None:
    pptx_path = _create_bilingual_pptx(tmp_path / "cs301_binary_search.pptx")
    note_a1 = tmp_path / "note_a1.md"
    note_a1.write_text("# Linked Lists\nالقوائم المتصلة Linked Lists allow O(1) head insertion.\n", encoding="utf-8")
    note_a2 = tmp_path / "note_a2.txt"
    note_a2.write_text("Recursion requires a clear base case to prevent stack overflow.", encoding="utf-8")
    note_a3 = tmp_path / "note_a3.txt"
    note_a3.write_text("Dynamic programming memoizes overlapping subproblems.", encoding="utf-8")

    with HybridLectureStore(
        store_dir=tmp_path / "rag_store",
        embedder=LocalHashEmbeddingBackend(dim=256),
        max_personal_docs_per_student=2,
    ) as store:
        with pytest.raises(RagPermissionError):
            store.ingest_file(
                file_path=pptx_path,
                scope="official",
                owner_id="student-a",
                course_code="CS301",
                is_admin=False,
            )

        official_res = store.ingest_file(
            file_path=pptx_path,
            scope="official",
            owner_id="admin",
            course_code="cs-301",
            is_admin=True,
        )
        assert official_res.deduplicated is False
        assert official_res.document.course_code == "CS301"
        assert official_res.document.total_pages_or_slides == 3

        dup_official = store.ingest_file(
            file_path=pptx_path,
            scope="official",
            owner_id="admin",
            course_code="CS301",
            is_admin=True,
        )
        assert dup_official.deduplicated is True
        assert dup_official.document.document_id == official_res.document.document_id

        res_a1 = store.ingest_file(
            file_path=note_a1,
            scope="personal",
            owner_id="student-a",
            course_code="CS301",
        )
        res_a2 = store.ingest_file(
            file_path=note_a2,
            scope="personal",
            owner_id="student-a",
        )
        assert res_a1.deduplicated is False
        assert res_a2.deduplicated is False

        # Re-uploading an already-ingested personal file deduplicates even at quota limit.
        dup_a1 = store.ingest_file(
            file_path=note_a1,
            scope="personal",
            owner_id="student-a",
            course_code="CS301",
        )
        assert dup_a1.deduplicated is True

        # Uploading a 3rd distinct personal file exceeds quota=2.
        with pytest.raises(RagQuotaExceededError):
            store.ingest_file(
                file_path=note_a3,
                scope="personal",
                owner_id="student-a",
            )

        # Arabic query matches Slide 2 ("البحث الثنائي" / "البيانات المرتبة").
        ar_hits = store.search(
            query="كيف يعمل البحث الثنائي على البيانات المرتبة؟",
            requester_id="student-a",
            course_code="CS301",
            top_k=3,
        )
        assert ar_hits
        assert ar_hits[0].chunk.page_or_slide_num == 2
        assert ar_hits[0].bm25_score > 0.0
        assert ar_hits[0].rrf_score > 0.0

        # English table/complexity query matches Slide 3 or Slide 2 inside top results.
        en_hits = store.search(
            query="Binary Search Worst O(log n) table",
            requester_id="student-a",
            course_code="CS301",
            top_k=3,
        )
        assert any(hit.chunk.page_or_slide_num == 3 for hit in en_hits)

        # Personal note retrieval works when course_code filter is omitted.
        personal_hits = store.search(
            query="base case stack overflow recursion",
            requester_id="student-a",
            top_k=3,
        )
        assert personal_hits
        assert personal_hits[0].chunk.document_id == res_a2.document.document_id


def test_tenant_isolation_and_safe_deletion(tmp_path: Path) -> None:
    official_file = tmp_path / "official_cs301.txt"
    official_file.write_text("Official CS301 Lecture 1: Asymptotic notation and Big-O bounds.", encoding="utf-8")
    secret_a = tmp_path / "notes_a.txt"
    secret_a.write_text("Student A private note SECRET_ALPHA_KERNEL_TOKEN about semaphores.", encoding="utf-8")
    secret_b = tmp_path / "notes_b.txt"
    secret_b.write_text("Student B private note SECRET_BETA_QUANTUM_TOKEN about qubits.", encoding="utf-8")

    with HybridLectureStore(
        store_dir=tmp_path / "rag_store",
        embedder=LocalHashEmbeddingBackend(dim=256),
    ) as store:
        official_doc = store.ingest_file(
            file_path=official_file,
            scope="official",
            owner_id="admin",
            course_code="CS301",
            is_admin=True,
        ).document
        doc_a = store.ingest_file(
            file_path=secret_a,
            scope="personal",
            owner_id="student-a",
            course_code="CS301",
        ).document
        doc_b = store.ingest_file(
            file_path=secret_b,
            scope="personal",
            owner_id="student-b",
            course_code="CS301",
        ).document

        docs_for_a = {d.document_id for d in store.list_documents("student-a")}
        assert official_doc.document_id in docs_for_a
        assert doc_a.document_id in docs_for_a
        assert doc_b.document_id not in docs_for_a

        # Student A cannot find Student B's personal content via general or explicit search.
        assert (
            store.search(query="SECRET_BETA_QUANTUM_TOKEN", requester_id="student-a", top_k=5)
            == []
            or all(
                hit.chunk.document_id != doc_b.document_id
                for hit in store.search(query="SECRET_BETA_QUANTUM_TOKEN", requester_id="student-a", top_k=5)
            )
        )
        assert (
            store.search(
                query="SECRET_BETA_QUANTUM_TOKEN",
                requester_id="student-a",
                document_ids=[doc_b.document_id],
                top_k=5,
            )
            == []
        )

        # Direct read/chunks/delete by Student A against Student B's doc must raise RagPermissionError.
        with pytest.raises(RagPermissionError):
            store.get_document(doc_b.document_id, requester_id="student-a")
        with pytest.raises(RagPermissionError):
            store.get_document_chunks(doc_b.document_id, requester_id="student-a")
        with pytest.raises(RagPermissionError):
            store.delete_document(doc_b.document_id, requester_id="student-a")

        # Non-admin cannot delete official doc.
        with pytest.raises(RagPermissionError):
            store.delete_document(official_doc.document_id, requester_id="student-a", is_admin=False)

        # Owner Student B deletes doc_b; SQLite + Chroma vectors are both purged.
        store.delete_document(doc_b.document_id, requester_id="student-b")
        with pytest.raises(RagNotFoundError):
            store.get_document(doc_b.document_id, requester_id="student-b")
        chroma_left = store._collection.get(where={"document_id": doc_b.document_id})
        assert chroma_left["ids"] == []


def test_validation_errors_and_persistence_across_reopen(tmp_path: Path) -> None:
    empty_pdf = tmp_path / "scanned_empty.pdf"
    doc = pymupdf.open()
    doc.new_page()
    doc.save(str(empty_pdf))
    doc.close()

    bad_ext = tmp_path / "malware.exe"
    bad_ext.write_text("not a lecture", encoding="utf-8")

    notes = tmp_path / "graph_notes.txt"
    notes.write_text("Dijkstra shortest path algorithm uses a min-priority queue.", encoding="utf-8")

    store_dir = tmp_path / "persistent_store"
    with HybridLectureStore(
        store_dir=store_dir,
        embedder=LocalHashEmbeddingBackend(dim=128),
    ) as store:
        with pytest.raises(RagValidationError):
            store.ingest_file(file_path=empty_pdf, scope="personal", owner_id="student-1")
        with pytest.raises(RagValidationError):
            store.ingest_file(file_path=bad_ext, scope="personal", owner_id="student-1")
        with pytest.raises(RagValidationError):
            store.search(query="   ", requester_id="student-1")

        ingested = store.ingest_file(
            file_path=notes,
            scope="personal",
            owner_id="student-1",
            course_code="CS214",
        )
        store.set_cache("summary:cs214:v1", "summary", {"answer": "Dijkstra explanation"})

    # Reopen a fresh store on the same directory to verify SQLite + Chroma persistence.
    with HybridLectureStore(
        store_dir=store_dir,
        embedder=LocalHashEmbeddingBackend(dim=128),
    ) as reopened:
        assert reopened.get_cache("summary:cs214:v1") == {"answer": "Dijkstra explanation"}
        hits = reopened.search(query="Dijkstra shortest path", requester_id="student-1", top_k=2)
        assert hits
        assert hits[0].chunk.document_id == ingested.document.document_id
