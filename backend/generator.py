"""Answer generation using Google Gemini."""

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from google import genai
from google.genai import types

from backend.config import GEMINI_API_KEY, GEMINI_MODEL
from backend.retriever import RetrievalOutput


class GenerationError(Exception):
    pass


SYSTEM_INSTRUCTION = """You are a helpful document assistant. Answer the user's question clearly and naturally using the provided document excerpts.

Guidelines:
- Talk like a clear, helpful human assistant — explain things in plain, easy-to-read language instead of stiff templates.
- Stick strictly to facts, numbers, and details present in the document excerpts. Do not make up information that isn't there.
- You can summarize, compare records, count items, and calculate rankings or averages directly from the data in the excerpts (if you calculate a rank or total yourself, mention that it's based on the uploaded data).
- Cite where the info came from naturally, like (filename.pdf, Page 3).
- If the answer isn't in the uploaded documents at all, just say so honestly."""


@dataclass
class GeneratedAnswer:
    answer: str
    sources: List[Dict[str, Any]]
    model_used: str


def _format_sources(retrieval: RetrievalOutput) -> List[Dict[str, Any]]:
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


def _format_history(history: Optional[List[Dict[str, str]]]) -> str:
    if not history:
        return ""
    lines = []
    for msg in history[-6:]:
        role = "User" if msg.get("role") == "user" else "Assistant"
        content = (msg.get("content") or "").strip()
        if content:
            lines.append(f"{role}: {content[:500]}")
    if not lines:
        return ""
    return "Recent conversation:\n" + "\n".join(lines) + "\n\n"


def generate_answer(
    question: str,
    retrieval: RetrievalOutput,
    history: Optional[List[Dict[str, str]]] = None,
) -> GeneratedAnswer:
    if not retrieval.chunks or not retrieval.context_text.strip():
        return GeneratedAnswer(
            answer="I couldn't find anything related to that in your uploaded documents. Try uploading a relevant file or rephrasing your question.",
            sources=[],
            model_used=GEMINI_MODEL,
        )

    if not GEMINI_API_KEY or GEMINI_API_KEY == "your_gemini_api_key_here":
        raise GenerationError(
            "GEMINI_API_KEY is not configured. Please set it in your .env file."
        )

    history_block = _format_history(history)
    prompt = (
        f"Document excerpts:\n{retrieval.context_text}\n\n"
        f"{history_block}"
        f"Question: {question}"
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
                    temperature=0.3,
                ),
            )
            answer_text = (response.text or "").strip()
            model_used = candidate_model
            last_exc = None
            break
        except Exception as exc:
            last_exc = exc
            if "503" in str(exc) or "UNAVAILABLE" in str(exc):
                continue
            break

    if last_exc is not None:
        raise GenerationError(
            f"Failed to generate an answer from Gemini ({type(last_exc).__name__}). "
            "Please check your GEMINI_API_KEY and network connection."
        ) from last_exc

    if not answer_text:
        answer_text = "The model returned an empty response. Please try asking again."

    return GeneratedAnswer(
        answer=answer_text,
        sources=_format_sources(retrieval),
        model_used=model_used,
    )
