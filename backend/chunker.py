"""
Custom text chunking module.

Splits extracted PDF page text into overlapping chunks while preserving
document name, page number, and assigning unique chunk IDs.

Why chunk_size=800 and chunk_overlap=150?
- Embedding models like all-MiniLM-L6-v2 have a 256-token limit (~1,000 chars).
  800 characters (~140-180 words) fits comfortably inside that limit so no
  important text at the end of a chunk gets truncated.
- A 150-character overlap (~25-35 words) ensures that sentences or concepts
  crossing a chunk boundary appear intact in at least one chunk.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Any

from backend.config import CHUNK_SIZE, CHUNK_OVERLAP
from backend.pdf_processor import PageContent


@dataclass
class TextChunk:
    """A single text chunk ready for embedding and vector storage."""

    chunk_id: str
    document_id: str
    document_name: str
    page_number: int
    chunk_index: int
    text: str
    metadata: Dict[str, Any] = field(default_factory=dict)


def _find_split_point(text: str, start: int, end: int) -> int:
    """
    Find a clean split point near `end` (preferring paragraph, newline, sentence, or space)
    so we avoid cutting words in half when possible.
    """
    if end >= len(text):
        return len(text)

    window_start = start + (end - start) // 2  # Only look back up to half a chunk
    for sep in ("\n\n", "\n", ". ", " "):
        idx = text.rfind(sep, window_start, end)
        if idx != -1:
            return idx + len(sep)

    return end


def chunk_text(
    text: str,
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> List[str]:
    """
    Split a string into overlapping chunks of at most `chunk_size` characters.

    Args:
        text: Input text to split.
        chunk_size: Maximum characters per chunk (must be > 0).
        chunk_overlap: Number of overlapping characters between consecutive chunks
                       (must be >= 0 and < chunk_size).

    Returns:
        List of non-empty text chunks.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than 0.")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be >= 0 and strictly less than chunk_size.")

    cleaned = text.strip()
    if not cleaned:
        return []

    if len(cleaned) <= chunk_size:
        return [cleaned]

    chunks: List[str] = []
    start = 0
    text_len = len(cleaned)

    while start < text_len:
        raw_end = min(start + chunk_size, text_len)
        end = _find_split_point(cleaned, start, raw_end)

        chunk = cleaned[start:end].strip()
        if chunk:
            chunks.append(chunk)

        if end >= text_len:
            break

        # Move start forward, stepping back by chunk_overlap
        next_start = max(end - chunk_overlap, start + 1)
        start = next_start

    return chunks


def chunk_pages(
    pages: List[PageContent],
    document_id: str,
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> List[TextChunk]:
    """
    Chunk a list of PageContent objects while preserving document and page metadata.

    Args:
        pages: Extracted PDF pages.
        document_id: Unique identifier for the document (used in chunk IDs).
        chunk_size: Maximum characters per chunk.
        chunk_overlap: Overlap characters between consecutive chunks.

    Returns:
        List of TextChunk objects with unique IDs and metadata.
    """
    all_chunks: List[TextChunk] = []
    global_chunk_index = 0

    for page in pages:
        page_chunks = chunk_text(
            page.text, chunk_size=chunk_size, chunk_overlap=chunk_overlap
        )
        for text_piece in page_chunks:
            chunk_id = f"{document_id}_p{page.page_number}_c{global_chunk_index}"
            metadata = {
                "document_id": document_id,
                "document_name": page.document_name,
                "page_number": page.page_number,
                "chunk_index": global_chunk_index,
                "chunk_id": chunk_id,
            }
            all_chunks.append(
                TextChunk(
                    chunk_id=chunk_id,
                    document_id=document_id,
                    document_name=page.document_name,
                    page_number=page.page_number,
                    chunk_index=global_chunk_index,
                    text=text_piece,
                    metadata=metadata,
                )
            )
            global_chunk_index += 1

    return all_chunks
