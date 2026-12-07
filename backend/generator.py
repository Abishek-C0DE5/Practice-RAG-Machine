"""
Answer generation module using the official Google Gen AI Python SDK (google-genai).

Takes the user's question and retrieved document context, instructs Gemini
to answer strictly from that context, and returns grounded answers with
document name and page number citations.
"""

from dataclasses import dataclass
from typing import List, Dict, Any

from google import genai
from google.genai import types

from backend.config import GEMINI_API_KEY, GEMINI_MODEL
from backend.retriever import RetrievalOutput


class GenerationError(Exception):
    """Raised when Gemini API configuration or generation fails."""


SYSTEM_INSTRUCTION = """You are an Intelligent Document Assistant.
Your job is to answer the user's question using ONLY the provided document context.

Strict rules:
1. Base your answer strictly on the provided context excerpts. Do NOT invent facts, numbers, or claims not present in the context.
2. You MAY perform accurate comparisons, derived rankings, counts, averages, and summaries directly from the numbers and records present in the context (for example, if asked for a student's rank when no "Rank" column is printed, calculate their rank by comparing the percentages/totals of the students present in the context and state clearly that it was calculated from the document's scores).
3. If the provided context has partial information (for example, only some pages), share what is supported by the context and clearly state any limitation. Only say "I could not find relevant information in the uploaded documents to answer this question." when the context genuinely lacks information about the subject asked.
4. Always cite your sources inline using the document name and page number, e.g., (DocumentName.pdf, Page 3).
5. Do NOT claim an answer is verified if the context does not directly support it.
6. Keep your answer clear, accurate, and well-structured.
"""


@dataclass
class GeneratedAnswer:
    """Structured response containing the LLM answer and source references."""

    answer: str
    sources: List[Dict[str, Any]]
    model_used: str


def _format_sources(retrieval: RetrievalOutput) -> List[Dict[str, Any]]:
    """Build a clean, deduplicated list of source references from retrieved chunks."""
    seen = set()
    sources: List[Dict[str, Any]] = []
    for chunk in retrieval.chunks:
        key = (chunk.document_name, chunk.page_number, chunk.chunk_id)
        if key in seen:
            continue
        seen.add(key)
        snippet = chunk.text[:220] + ("..." if len(chunk.text) > 220 else "")
        sources.append(
            {
                "document_id": chunk.document_id,
                "document_name": chunk.document_name,
                "page_number": chunk.page_number,
                "chunk_id": chunk.chunk_id,
                "similarity_score": chunk.similarity_score,
                "excerpt": snippet,
            }
        )
    return sources


def generate_answer(question: str, retrieval: RetrievalOutput) -> GeneratedAnswer:
    """
    Generate a grounded answer from Gemini using the retrieved context.
    """
    if not retrieval.chunks or not retrieval.context_text.strip():
        return GeneratedAnswer(
            answer=(
                "I could not find any relevant information in the uploaded documents "
                "to answer this question. Please upload a relevant PDF or try rephrasing."
            ),
            sources=[],
            model_used=GEMINI_MODEL,
        )

    if not GEMINI_API_KEY or GEMINI_API_KEY == "your_gemini_api_key_here":
        raise GenerationError(
            "GEMINI_API_KEY is not configured. Please set it in your .env file."
        )

    prompt = (
        f"Context from uploaded documents:\n"
        f"{retrieval.context_text}\n\n"
        f"User Question: {question}\n\n"
        f"Answer using only the context above and cite document names and page numbers:"
    )

    models_to_try = [GEMINI_MODEL]
    for fb in ("gemini-3.5-flash", "gemini-3.8-flash"):
        if fb not in models_to_try:
            models_to_try.append(fb)

    client = genai.Client(api_key=GEMINI_API_KEY)
    last_exc: Exception | None = None
    answer_text = ""
    model_used = GEMINI_MODEL

    for candidate_model in models_to_try:
        try:
            response = client.models.generate_content(
                model=candidate_model,
                contents=prompt,
                config=types.GenerateContentConfig(
                    system_instruction=SYSTEM_INSTRUCTION,
                    temperature=0.2,
                ),
            )
            answer_text = (response.text or "").strip()
            model_used = candidate_model
            last_exc = None
            break
        except Exception as exc:
            last_exc = exc
            # Retry with next Flash model only on transient overload/503 errors
            if "503" in str(exc) or "UNAVAILABLE" in str(exc):
                continue
            break

    if last_exc is not None:
        # Avoid leaking raw API keys or internal stack traces to end users
        raise GenerationError(
            f"Failed to generate an answer from Gemini ({type(last_exc).__name__}). "
            "Please check your GEMINI_API_KEY and network connection."
        ) from last_exc

    if not answer_text:
        answer_text = (
            "The model returned an empty response. Please try asking your question again."
        )

    return GeneratedAnswer(
        answer=answer_text,
        sources=_format_sources(retrieval),
        model_used=model_used,
    )
