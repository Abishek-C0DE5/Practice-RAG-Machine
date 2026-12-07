"""
PDF text extraction module using PyMuPDF (imported as 'fitz').

Extracts text page-by-page while preserving 1-based page numbers and metadata.
Note: PyMuPDF extracts embedded text from digital PDFs. Scanned PDFs that
contain only images require OCR (Optical Character Recognition), which is not
included in this minimal pipeline.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Any
import pymupdf


class PDFProcessingError(Exception):
    """Raised when a PDF file cannot be opened, is encrypted, or has no extractable text."""


@dataclass
class PageContent:
    """Represents extracted text and metadata from a single PDF page."""

    document_name: str
    page_number: int  # 1-indexed page number for human-readable citations
    text: str
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class PDFExtractionResult:
    """Summary and extracted pages for a processed PDF document."""

    document_name: str
    total_pages: int
    pages_with_text: int
    empty_pages: int
    pages: List[PageContent]
    pdf_metadata: Dict[str, str]


def extract_text_from_pdf(file_path: Path, document_name: str | None = None) -> PDFExtractionResult:
    """
    Open a PDF file with PyMuPDF and extract text page by page.

    Args:
        file_path: Path to the PDF file on disk.
        document_name: Original filename to preserve in metadata. Defaults to file_path.name.

    Returns:
        PDFExtractionResult containing extracted PageContent objects and page statistics.

    Raises:
        PDFProcessingError: If the file does not exist, is invalid/corrupted,
                            is password-protected, or yields no text at all.
    """
    path = Path(file_path)
    doc_name = document_name or path.name

    if not path.exists() or not path.is_file():
        raise PDFProcessingError(f"PDF file not found: {doc_name}")

    if path.stat().st_size == 0:
        raise PDFProcessingError(f"Uploaded file '{doc_name}' is empty (0 bytes).")

    try:
        doc = pymupdf.open(path)
    except Exception as exc:
        raise PDFProcessingError(f"Failed to open '{doc_name}' as a valid PDF: {exc}") from exc

    try:
        if doc.is_encrypted:
            raise PDFProcessingError(
                f"'{doc_name}' is password-protected/encrypted and cannot be read."
            )

        total_pages = len(doc)
        if total_pages == 0:
            raise PDFProcessingError(f"'{doc_name}' contains 0 pages.")

        raw_meta = doc.metadata or {}
        pdf_metadata = {
            "title": str(raw_meta.get("title") or ""),
            "author": str(raw_meta.get("author") or ""),
        }

        pages: List[PageContent] = []
        empty_pages = 0

        for page_index in range(total_pages):
            page = doc.load_page(page_index)
            # Extract text with default layout order and normalize excessive whitespace
            raw_text = page.get_text("text") or ""
            cleaned_text = "\n".join(
                line.strip() for line in raw_text.splitlines() if line.strip()
            )

            if not cleaned_text:
                empty_pages += 1
                continue

            page_number = page_index + 1  # Convert 0-based index to 1-based page number
            pages.append(
                PageContent(
                    document_name=doc_name,
                    page_number=page_number,
                    text=cleaned_text,
                    metadata={
                        "document_name": doc_name,
                        "page_number": page_number,
                        "total_pages": total_pages,
                        "title": pdf_metadata["title"],
                        "author": pdf_metadata["author"],
                    },
                )
            )

        if not pages:
            raise PDFProcessingError(
                f"No extractable text found in '{doc_name}'. "
                "If this is a scanned PDF (images only), OCR is required."
            )

        return PDFExtractionResult(
            document_name=doc_name,
            total_pages=total_pages,
            pages_with_text=len(pages),
            empty_pages=empty_pages,
            pages=pages,
            pdf_metadata=pdf_metadata,
        )
    finally:
        doc.close()
