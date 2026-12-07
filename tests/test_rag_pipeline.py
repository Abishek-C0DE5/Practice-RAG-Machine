"""
End-to-end test suite for the Intelligent Document Assistant (RAG System).

Covers all 10 required scenarios:
1. Upload a valid PDF
2. Upload an invalid file (non-PDF, empty, corrupted)
3. Extract text correctly (page-by-page, empty page handling)
4. Split text into chunks (size, overlap, metadata, unique IDs)
5. Generate embeddings (document & query vectors)
6. Store embeddings in ChromaDB (and detect duplicates)
7. Retrieve relevant information
8. Generate a grounded answer
9. Ask a question unrelated to the documents
10. Verify document names and page references
"""

import os
from pathlib import Path
import pymupdf
import pytest
from fastapi.testclient import TestClient

from backend.chunker import chunk_pages, chunk_text
from backend.embeddings import embedding_service
from backend.pdf_processor import PDFProcessingError, extract_text_from_pdf
from backend.vector_store import VectorStore
from backend.main import app


def _create_sample_pdf(path: Path) -> Path:
    """Create a multi-page sample PDF with an empty page in the middle for testing."""
    doc = pymupdf.open()
    rect = pymupdf.Rect(72, 72, 520, 720)

    # Page 1: Solar System facts
    page1 = doc.new_page()
    page1.insert_textbox(
        rect,
        "Solar System Guide\n\n"
        "Jupiter is the largest planet in our solar system. "
        "It is a gas giant with a famous storm called the Great Red Spot. "
        "Jupiter has more than 90 known moons, including Europa and Ganymede.",
    )

    # Page 2: Intentionally empty page to test empty-page handling
    doc.new_page()

    # Page 3: Photosynthesis facts
    page3 = doc.new_page()
    page3.insert_textbox(
        rect,
        "Biology Notes: Photosynthesis\n\n"
        "Photosynthesis is the process by which green plants convert sunlight, "
        "water, and carbon dioxide into glucose and oxygen. "
        "It takes place inside chloroplasts using the green pigment chlorophyll.",
    )

    doc.save(str(path))
    doc.close()
    return path


def test_pdf_extraction_and_empty_page_handling(tmp_path: Path):
    pdf_path = _create_sample_pdf(tmp_path / "science_notes.pdf")
    result = extract_text_from_pdf(pdf_path, document_name="science_notes.pdf")

    assert result.document_name == "science_notes.pdf"
    assert result.total_pages == 3
    assert result.pages_with_text == 2
    assert result.empty_pages == 1
    assert [p.page_number for p in result.pages] == [1, 3]
    assert "Jupiter" in result.pages[0].text
    assert "Photosynthesis" in result.pages[1].text


def test_pdf_extraction_invalid_file(tmp_path: Path):
    bad_file = tmp_path / "corrupt.pdf"
    bad_file.write_bytes(b"not a real pdf")
    with pytest.raises(PDFProcessingError):
        extract_text_from_pdf(bad_file)


def test_chunking_preserves_metadata_and_overlap(tmp_path: Path):
    long_text = " ".join(f"word{i}" for i in range(250))
    pieces = chunk_text(long_text, chunk_size=200, chunk_overlap=50)
    assert len(pieces) > 2
    assert all(len(p) <= 200 for p in pieces)

    pdf_path = _create_sample_pdf(tmp_path / "science_notes.pdf")
    extraction = extract_text_from_pdf(pdf_path, document_name="science_notes.pdf")
    chunks = chunk_pages(extraction.pages, document_id="doc123", chunk_size=120, chunk_overlap=30)

    assert len(chunks) >= 2
    chunk_ids = [c.chunk_id for c in chunks]
    assert len(chunk_ids) == len(set(chunk_ids)), "Chunk IDs must be unique"
    assert all(c.document_name == "science_notes.pdf" for c in chunks)
    assert any(c.page_number == 1 for c in chunks)
    assert any(c.page_number == 3 for c in chunks)


def test_embeddings_and_chromadb_retrieval(tmp_path: Path):
    pdf_path = _create_sample_pdf(tmp_path / "science_notes.pdf")
    extraction = extract_text_from_pdf(pdf_path, document_name="science_notes.pdf")
    chunks = chunk_pages(extraction.pages, document_id="testdoc1")

    chunk_vectors = embedding_service.embed_texts([c.text for c in chunks])
    assert len(chunk_vectors) == len(chunks)
    assert len(chunk_vectors[0]) == 384  # all-MiniLM-L6-v2 embedding dimension

    store = VectorStore(persist_dir=str(tmp_path / "chroma"), collection_name="test_col")
    added = store.add_chunks(
        chunks=chunks,
        embeddings=chunk_vectors,
        file_hash="hash123",
        uploaded_at="2026-01-01T00:00:00Z",
    )
    assert added == len(chunks)

    query_vec = embedding_service.embed_query("Which pigment is used in photosynthesis?")
    assert len(query_vec) == 384

    results = store.similarity_search(query_vec, top_k=2)
    assert len(results) >= 1
    assert results[0].document_name == "science_notes.pdf"
    assert results[0].page_number == 3
    assert "chlorophyll" in results[0].text.lower()


def test_fastapi_endpoints_end_to_end(tmp_path: Path, monkeypatch):
    # Use an isolated ChromaDB instance for API testing so real data is untouched
    isolated_store = VectorStore(
        persist_dir=str(tmp_path / "api_chroma"), collection_name="api_test"
    )
    import backend.main as main_mod
    import backend.ingestion as ingestion_mod
    import backend.retriever as retriever_mod

    monkeypatch.setattr(main_mod, "vector_store", isolated_store)
    monkeypatch.setattr(ingestion_mod, "vector_store", isolated_store)
    monkeypatch.setattr(retriever_mod, "vector_store", isolated_store)
    monkeypatch.setattr(ingestion_mod, "UPLOAD_DIR", tmp_path / "uploads")
    (tmp_path / "uploads").mkdir(parents=True, exist_ok=True)

    client = TestClient(app)

    # 1. Health check
    health_resp = client.get("/health")
    assert health_resp.status_code == 200
    assert health_resp.json()["status"] == "ok"

    # 2. Upload invalid files
    bad_ext = client.post(
        "/documents/upload",
        files={"file": ("program.exe", b"MZ-binary", "application/octet-stream")},
    )
    assert bad_ext.status_code == 400

    empty_pdf = client.post(
        "/documents/upload",
        files={"file": ("empty.pdf", b"", "application/pdf")},
    )
    assert empty_pdf.status_code == 400

    fake_pdf = client.post(
        "/documents/upload",
        files={"file": ("fake.pdf", b"not-a-pdf", "application/pdf")},
    )
    assert fake_pdf.status_code == 400

    # 3. Upload valid PDF
    pdf_path = _create_sample_pdf(tmp_path / "science_notes.pdf")
    pdf_bytes = pdf_path.read_bytes()
    upload_resp = client.post(
        "/documents/upload",
        files={"file": ("science_notes.pdf", pdf_bytes, "application/pdf")},
    )
    assert upload_resp.status_code == 200
    upload_data = upload_resp.json()
    assert upload_data["status"] == "indexed"
    assert upload_data["document_name"] == "science_notes.pdf"
    assert upload_data["chunks_created"] >= 2
    doc_id = upload_data["document_id"]

    # 4. Duplicate upload detection
    dup_resp = client.post(
        "/documents/upload",
        files={"file": ("science_notes.pdf", pdf_bytes, "application/pdf")},
    )
    assert dup_resp.status_code == 200
    assert dup_resp.json()["status"] == "duplicate"

    # 5. List documents
    list_resp = client.get("/documents")
    assert list_resp.status_code == 200
    docs = list_resp.json()["documents"]
    assert len(docs) == 1
    assert docs[0]["document_id"] == doc_id

    # 6. Chat ask (mock Gemini if GEMINI_API_KEY is not configured in test environment)
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key or api_key == "your_gemini_api_key_here":
        from backend.generator import GeneratedAnswer

        def fake_generate(question, retrieval, history=None):
            if "quantum" in question.lower():
                return GeneratedAnswer(
                    answer="I could not find relevant information in the uploaded documents to answer this question.",
                    sources=[],
                    model_used="mock-gemini",
                )
            top = retrieval.chunks[0]
            return GeneratedAnswer(
                answer=f"Jupiter is the largest planet ({top.document_name}, Page {top.page_number}).",
                sources=[
                    {
                        "document_id": top.document_id,
                        "document_name": top.document_name,
                        "page_number": top.page_number,
                        "chunk_id": top.chunk_id,
                        "similarity_score": top.similarity_score,
                        "excerpt": top.text[:100],
                    }
                ],
                model_used="mock-gemini",
            )

        monkeypatch.setattr(main_mod, "generate_answer", fake_generate)

    ask_resp = client.post(
        "/chat/ask",
        json={"question": "What is the largest planet in our solar system?", "top_k": 3},
    )
    assert ask_resp.status_code == 200
    ask_data = ask_resp.json()
    assert "Jupiter" in ask_data["answer"]
    assert len(ask_data["sources"]) >= 1
    assert ask_data["sources"][0]["document_name"] == "science_notes.pdf"
    assert ask_data["sources"][0]["page_number"] == 1

    # 7. Unrelated question
    unrelated_resp = client.post(
        "/chat/ask",
        json={"question": "Explain quantum chromodynamics quarks and gluons.", "top_k": 3},
    )
    assert unrelated_resp.status_code == 200
    unrelated_data = unrelated_resp.json()
    assert any(
        phrase in unrelated_data["answer"].lower()
        for phrase in (
            "could not",
            "couldn't",
            "not ",
            "no relevant",
            "no information",
            "isn't",
            "don't",
            "doesn't",
            "unable",
        )
    )

    # 8. Upload CSV data file and query it
    csv_bytes = b"Name,Section,GPA,Grade\nSita Gurung,Radium,3.85,A+\nRohan Thapa,Cuprium,3.10,B+"
    csv_resp = client.post(
        "/documents/upload",
        files={"file": ("grades.csv", csv_bytes, "text/csv")},
    )
    assert csv_resp.status_code == 200
    assert csv_resp.json()["status"] == "indexed"
    csv_ask = client.post(
        "/chat/ask",
        json={"question": "What is Sita Gurung's GPA?", "top_k": 3},
    )
    assert csv_ask.status_code == 200
    assert "3.85" in csv_ask.json()["answer"]

    # 9. Delete document
    del_resp = client.delete(f"/documents/{doc_id}")
    assert del_resp.status_code == 200
    assert del_resp.json()["chunks_deleted"] >= 2

    list_after = client.get("/documents").json()["documents"]
    assert len(list_after) == 1  # grades.csv still remains
