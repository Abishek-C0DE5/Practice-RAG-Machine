"""
Document ingestion pipeline.

Orchestrates:
1. File validation (PDF extension, PDF magic bytes, non-empty, size limit)
2. Duplicate detection (SHA-256 hash check against ChromaDB)
3. Saving the uploaded PDF to data/uploads/
4. Extracting text page-by-page with PyMuPDF
5. Splitting pages into overlapping chunks
6. Generating embeddings with Sentence Transformers
7. Storing chunks, embeddings, and metadata in ChromaDB
"""

from dataclasses import dataclass
from datetime import datetime, timezone
import csv
import hashlib
import io
import json
from pathlib import Path
import re
import uuid

from backend.config import MAX_FILE_SIZE_MB, UPLOAD_DIR
from backend.pdf_processor import PDFExtractionResult, PDFProcessingError, PageContent, extract_text_from_pdf
from backend.chunker import chunk_pages
from backend.embeddings import embedding_service
from backend.vector_store import vector_store

SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md", ".csv", ".json"}


class IngestionValidationError(Exception):
    """Raised when an uploaded file fails validation (type, size, empty)."""


@dataclass
class IngestionResult:
    """Result returned after attempting to ingest a PDF document."""

    status: str  # "indexed" or "duplicate"
    document_id: str
    document_name: str
    total_pages: int
    pages_with_text: int
    empty_pages: int
    chunks_created: int
    message: str


def _sanitize_filename(filename: str) -> str:
    """Keep only safe filename characters while preserving the original name as much as possible."""
    base_name = Path(filename).name
    cleaned = re.sub(r"[^A-Za-z0-9._ -]", "_", base_name).strip()
    return cleaned or "document.pdf"


def _extract_non_pdf_text(file_bytes: bytes, document_name: str, ext: str) -> PDFExtractionResult:
    """Extract structured text from .txt, .md, .csv, or .json files."""
    try:
        raw_text = file_bytes.decode("utf-8")
    except UnicodeDecodeError:
        raw_text = file_bytes.decode("latin-1", errors="replace")

    if not raw_text.strip():
        raise PDFProcessingError(f"Uploaded file '{document_name}' contains no text.")

    pages: list[PageContent] = []

    if ext == ".csv":
        reader = list(csv.reader(io.StringIO(raw_text)))
        if not reader:
            raise PDFProcessingError(f"CSV file '{document_name}' is empty.")
        headers = [h.strip() for h in reader[0]]
        data_rows = reader[1:] if len(reader) > 1 else []
        rows_per_page = 20
        if not data_rows:
            pages.append(
                PageContent(
                    document_name=document_name,
                    page_number=1,
                    text=" | ".join(headers),
                    metadata={"document_name": document_name, "page_number": 1},
                )
            )
        else:
            for idx in range(0, len(data_rows), rows_per_page):
                batch = data_rows[idx : idx + rows_per_page]
                lines = []
                for row in batch:
                    pairs = [
                        f"{headers[i] if i < len(headers) else f'Col{i+1}'}: {val.strip()}"
                        for i, val in enumerate(row)
                        if val.strip()
                    ]
                    if pairs:
                        lines.append(" | ".join(pairs))
                if lines:
                    page_num = (idx // rows_per_page) + 1
                    pages.append(
                        PageContent(
                            document_name=document_name,
                            page_number=page_num,
                            text="\n".join(lines),
                            metadata={"document_name": document_name, "page_number": page_num},
                        )
                    )
    elif ext == ".json":
        try:
            parsed = json.loads(raw_text)
            formatted = json.dumps(parsed, indent=2, ensure_ascii=False)
        except json.JSONDecodeError:
            formatted = raw_text
        pages.append(
            PageContent(
                document_name=document_name,
                page_number=1,
                text=formatted,
                metadata={"document_name": document_name, "page_number": 1},
            )
        )
    else:
        # .txt or .md
        pages.append(
            PageContent(
                document_name=document_name,
                page_number=1,
                text=raw_text.strip(),
                metadata={"document_name": document_name, "page_number": 1},
            )
        )

    if not pages:
        raise PDFProcessingError(f"No extractable content found in '{document_name}'.")

    return PDFExtractionResult(
        document_name=document_name,
        total_pages=len(pages),
        pages_with_text=len(pages),
        empty_pages=0,
        pages=pages,
        pdf_metadata={"title": document_name, "author": ""},
    )


def ingest_pdf_bytes(file_bytes: bytes, filename: str) -> IngestionResult:
    """
    Validate, process, embed, and store an uploaded document (.pdf, .txt, .md, .csv, .json).
    """
    ext = Path(filename).suffix.lower() if filename else ""
    if not filename or ext not in SUPPORTED_EXTENSIONS:
        raise IngestionValidationError(
            "Unsupported file type. Supported formats: PDF, TXT, MD, CSV, JSON."
        )

    if not file_bytes:
        raise IngestionValidationError(f"Uploaded file '{filename}' is empty.")

    max_bytes = MAX_FILE_SIZE_MB * 1024 * 1024
    if len(file_bytes) > max_bytes:
        raise IngestionValidationError(
            f"File '{filename}' exceeds the {MAX_FILE_SIZE_MB} MB size limit."
        )

    # Check PDF magic header (%PDF-) for PDFs
    if ext == ".pdf" and not file_bytes[:5].startswith(b"%PDF-"):
        raise IngestionValidationError(
            f"File '{filename}' does not appear to be a valid PDF file."
        )

    safe_name = _sanitize_filename(filename)
    file_hash = hashlib.sha256(file_bytes).hexdigest()

    # Prevent accidental duplicate indexing
    existing_meta = vector_store.find_document_by_hash(file_hash)
    if existing_meta is not None:
        existing_id = str(existing_meta.get("document_id", ""))
        existing_name = str(existing_meta.get("document_name", safe_name))
        return IngestionResult(
            status="duplicate",
            document_id=existing_id,
            document_name=existing_name,
            total_pages=0,
            pages_with_text=0,
            empty_pages=0,
            chunks_created=0,
            message=f"'{safe_name}' is already indexed (matches '{existing_name}').",
        )

    document_id = uuid.uuid4().hex[:12]
    saved_path = UPLOAD_DIR / f"{document_id}_{safe_name}"
    saved_path.write_bytes(file_bytes)

    try:
        # Step 1: Extract text page-by-page
        if ext == ".pdf":
            extraction = extract_text_from_pdf(saved_path, document_name=safe_name)
        else:
            extraction = _extract_non_pdf_text(file_bytes, safe_name, ext)

        # Step 2: Split pages into overlapping chunks
        chunks = chunk_pages(extraction.pages, document_id=document_id)
        if not chunks:
            raise PDFProcessingError(
                f"No text chunks could be created from '{safe_name}'."
            )

        # Step 3: Generate embeddings for all chunks
        chunk_texts = [c.text for c in chunks]
        embeddings = embedding_service.embed_texts(chunk_texts)

        # Step 4: Store in ChromaDB
        uploaded_at = datetime.now(timezone.utc).isoformat()
        added_count = vector_store.add_chunks(
            chunks=chunks,
            embeddings=embeddings,
            file_hash=file_hash,
            uploaded_at=uploaded_at,
        )

        return IngestionResult(
            status="indexed",
            document_id=document_id,
            document_name=safe_name,
            total_pages=extraction.total_pages,
            pages_with_text=extraction.pages_with_text,
            empty_pages=extraction.empty_pages,
            chunks_created=added_count,
            message=(
                f"Successfully indexed '{safe_name}': "
                f"{extraction.pages_with_text}/{extraction.total_pages} pages, "
                f"{added_count} chunks stored."
            ),
        )
    except Exception:
        # Clean up saved file if processing or indexing failed
        if saved_path.exists():
            saved_path.unlink(missing_ok=True)
        raise


def delete_uploaded_file(document_id: str) -> None:
    """Remove any stored PDF file in data/uploads/ matching the document_id prefix."""
    for path in UPLOAD_DIR.glob(f"{document_id}_*"):
        path.unlink(missing_ok=True)
