"""
Retrieval module.

Converts a user's question into an embedding using the same SentenceTransformer
model, searches ChromaDB for the top-k most relevant chunks, and formats the
retrieved context + source references for the LLM.
"""

from dataclasses import dataclass
import re
from typing import List, Optional

from backend.config import TOP_K
from backend.embeddings import embedding_service
from backend.vector_store import SearchResult, vector_store

# Questions that require broader or full-document context (summaries, rankings, comparisons, counts)
_GLOBAL_QUERY_PATTERN = re.compile(
    r"\b(summarize|summary|overview|what is this|topics|highest|lowest|topper|top\b|best|worst|rank|ranking|average|total|how many|count|list all|all students|compare|comapre|percentage|gpa)\b",
    re.IGNORECASE,
)


@dataclass
class RetrievalOutput:
    """Holds retrieved chunks and the formatted context string for the LLM."""

    chunks: List[SearchResult]
    context_text: str


def retrieve_relevant_context(
    question: str,
    top_k: int = TOP_K,
    document_id: Optional[str] = None,
) -> RetrievalOutput:
    """
    Retrieve the most relevant document chunks using Smart Hybrid Search:
    1. For global/analytical questions (rankings, comparisons, counts, summaries),
       loads full document context (up to 120 chunks) in page order so calculations
       and rankings across all pages are accurate.
    2. For specific lookup questions, combines semantic vector search + exact keyword search.
    """
    is_global = bool(_GLOBAL_QUERY_PATTERN.search(question))

    if is_global:
        all_chunks = vector_store.get_all_chunks(document_id=document_id, limit=120)
        if all_chunks:
            results = all_chunks
        else:
            results = []
    else:
        query_vector = embedding_service.embed_query(question)
        vector_results = vector_store.similarity_search(
            query_embedding=query_vector,
            top_k=top_k,
            document_id=document_id,
        )
        keyword_results = vector_store.keyword_search(
            query=question,
            top_k=top_k,
            document_id=document_id,
        )

        # Merge keyword matches (prioritized for exact name/ID hits) and vector matches
        merged: List[SearchResult] = []
        seen_ids = set()
        for item in keyword_results + vector_results:
            if item.chunk_id in seen_ids:
                continue
            seen_ids.add(item.chunk_id)
            merged.append(item)
            if len(merged) >= top_k:
                break

        results = merged

    if not results:
        return RetrievalOutput(chunks=[], context_text="")

    context_blocks: List[str] = []
    for idx, item in enumerate(results, start=1):
        block = (
            f"[Source {idx}] Document: {item.document_name} | Page: {item.page_number} "
            f"(Similarity: {item.similarity_score:.2f})\n"
            f"{item.text}"
        )
        context_blocks.append(block)

    context_text = "\n\n---\n\n".join(context_blocks)
    return RetrievalOutput(chunks=results, context_text=context_text)
