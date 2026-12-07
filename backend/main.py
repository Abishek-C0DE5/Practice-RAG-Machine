"""
FastAPI backend for the Intelligent Document Assistant (RAG System).

Exposes REST endpoints for document management and question answering,
keeping the RAG engine completely independent of any frontend (Streamlit, React, Next.js).
"""

from typing import List, Optional
from fastapi import FastAPI, File, HTTPException, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from backend.config import EMBEDDING_MODEL, GEMINI_API_KEY, GEMINI_MODEL, TOP_K
from backend.generator import GenerationError, generate_answer
from backend.ingestion import (
    IngestionValidationError,
    delete_uploaded_file,
    ingest_pdf_bytes,
)
from backend.pdf_processor import PDFProcessingError
from backend.retriever import retrieve_relevant_context
from backend.vector_store import vector_store


app = FastAPI(
    title="Intelligent Document Assistant API",
    description="Modular RAG backend using PyMuPDF, Sentence Transformers, ChromaDB, and Google Gemini.",
    version="1.0.0",
)

# Allow frontend apps (Streamlit, React, Next.js) to call this API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# --- Pydantic Request / Response Models ---


class UploadResponse(BaseModel):
    status: str
    document_id: str
    document_name: str
    total_pages: int
    pages_with_text: int
    empty_pages: int
    chunks_created: int
    message: str


class DocumentInfo(BaseModel):
    document_id: str
    document_name: str
    chunk_count: int
    page_count: int
    uploaded_at: str


class DocumentListResponse(BaseModel):
    total_documents: int
    documents: List[DocumentInfo]


class DeleteResponse(BaseModel):
    status: str
    document_id: str
    chunks_deleted: int
    message: str


class ChatMessage(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    top_k: int = Field(default=TOP_K, ge=1, le=20)
    document_id: Optional[str] = None
    history: List[ChatMessage] = Field(default_factory=list)


class SourceReference(BaseModel):
    document_id: str
    document_name: str
    page_number: int
    chunk_id: str
    similarity_score: float
    excerpt: str


class ChatResponse(BaseModel):
    question: str
    answer: str
    sources: List[SourceReference]
    model_used: str


class HealthResponse(BaseModel):
    status: str
    embedding_model: str
    gemini_model: str
    gemini_api_key_configured: bool
    indexed_chunks: int


# --- API Endpoints ---


@app.get("/health", response_model=HealthResponse, tags=["System"])
def health_check() -> HealthResponse:
    """Check backend health, model configuration, and vector store count."""
    key_ok = bool(GEMINI_API_KEY and GEMINI_API_KEY != "your_gemini_api_key_here")
    return HealthResponse(
        status="ok",
        embedding_model=EMBEDDING_MODEL,
        gemini_model=GEMINI_MODEL,
        gemini_api_key_configured=key_ok,
        indexed_chunks=vector_store.count_chunks(),
    )


@app.post(
    "/documents/upload",
    response_model=UploadResponse,
    status_code=status.HTTP_200_OK,
    tags=["Documents"],
)
async def upload_document(file: UploadFile = File(...)) -> UploadResponse:
    """Upload a PDF document, extract text, chunk, embed, and store in ChromaDB."""
    try:
        file_bytes = await file.read()
        result = ingest_pdf_bytes(file_bytes=file_bytes, filename=file.filename or "")
        return UploadResponse(
            status=result.status,
            document_id=result.document_id,
            document_name=result.document_name,
            total_pages=result.total_pages,
            pages_with_text=result.pages_with_text,
            empty_pages=result.empty_pages,
            chunks_created=result.chunks_created,
            message=result.message,
        )
    except IngestionValidationError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))
    except PDFProcessingError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)
        )
    except Exception:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An unexpected error occurred while processing the PDF.",
        )


@app.get("/documents", response_model=DocumentListResponse, tags=["Documents"])
def list_documents() -> DocumentListResponse:
    """List all indexed PDF documents."""
    docs = vector_store.list_documents()
    return DocumentListResponse(
        total_documents=len(docs),
        documents=[DocumentInfo(**d) for d in docs],
    )


@app.delete(
    "/documents/{document_id}",
    response_model=DeleteResponse,
    tags=["Documents"],
)
def delete_document(document_id: str) -> DeleteResponse:
    """Delete a document and all of its chunks from ChromaDB and local storage."""
    deleted_chunks = vector_store.delete_document(document_id)
    if deleted_chunks == 0:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Document '{document_id}' was not found.",
        )

    delete_uploaded_file(document_id)
    return DeleteResponse(
        status="deleted",
        document_id=document_id,
        chunks_deleted=deleted_chunks,
        message=f"Deleted document '{document_id}' ({deleted_chunks} chunks removed).",
    )


@app.post("/chat/ask", response_model=ChatResponse, tags=["Chat"])
def ask_question(payload: ChatRequest) -> ChatResponse:
    """Retrieve relevant chunks and generate a grounded answer using Gemini."""
    cleaned_question = payload.question.strip()
    if not cleaned_question:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Question cannot be empty.",
        )

    try:
        # Include recent user question context for follow-ups like "what about his math marks?"
        search_query = cleaned_question
        if payload.history and len(cleaned_question.split()) <= 8:
            last_user = next(
                (m.content for m in reversed(payload.history) if m.role == "user"), ""
            )
            if last_user:
                search_query = f"{last_user} {cleaned_question}"

        retrieval = retrieve_relevant_context(
            question=search_query,
            top_k=payload.top_k,
            document_id=payload.document_id,
        )
        history_dicts = [{"role": m.role, "content": m.content} for m in payload.history]
        generated = generate_answer(
            question=cleaned_question,
            retrieval=retrieval,
            history=history_dicts,
        )
        return ChatResponse(
            question=cleaned_question,
            answer=generated.answer,
            sources=[SourceReference(**src) for src in generated.sources],
            model_used=generated.model_used,
        )
    except GenerationError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)
        )
    except Exception:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An unexpected error occurred while generating the answer.",
        )
