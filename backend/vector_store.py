"""
ChromaDB vector store module with persistent local storage.

Handles:
- Creating or loading a persistent ChromaDB collection
- Adding document chunks with embeddings and metadata
- Detecting duplicate documents via SHA-256 file hash
- Searching similar vectors
- Listing and deleting indexed documents
"""

from dataclasses import dataclass
import re
from typing import Any, Dict, List, Optional
import chromadb

from backend.config import CHROMA_DIR, CHROMA_COLLECTION_NAME
from backend.chunker import TextChunk


@dataclass
class SearchResult:
    """A single retrieved chunk and its similarity score."""

    chunk_id: str
    text: str
    document_id: str
    document_name: str
    page_number: int
    similarity_score: float
    metadata: Dict[str, Any]


class VectorStore:
    """Persistent ChromaDB wrapper for storing and searching document chunks."""

    def __init__(
        self,
        persist_dir: str = str(CHROMA_DIR),
        collection_name: str = CHROMA_COLLECTION_NAME,
    ) -> None:
        self.persist_dir = persist_dir
        self.collection_name = collection_name
        self._client = chromadb.PersistentClient(path=self.persist_dir)
        self._collection = self._client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def add_chunks(
        self,
        chunks: List[TextChunk],
        embeddings: List[List[float]],
        file_hash: str,
        uploaded_at: str,
    ) -> int:
        """
        Store chunks and their embeddings in ChromaDB.

        Returns the number of chunks added.
        """
        if not chunks:
            return 0
        if len(chunks) != len(embeddings):
            raise ValueError("Number of chunks must match number of embeddings.")

        ids = [chunk.chunk_id for chunk in chunks]
        documents = [chunk.text for chunk in chunks]
        metadatas = [
            {
                **chunk.metadata,
                "file_hash": file_hash,
                "uploaded_at": uploaded_at,
            }
            for chunk in chunks
        ]

        # Add in batches to stay well within ChromaDB batch limits
        batch_size = 200
        for i in range(0, len(ids), batch_size):
            self._collection.add(
                ids=ids[i : i + batch_size],
                embeddings=embeddings[i : i + batch_size],
                documents=documents[i : i + batch_size],
                metadatas=metadatas[i : i + batch_size],
            )

        return len(chunks)

    def find_document_by_hash(self, file_hash: str) -> Optional[Dict[str, Any]]:
        """Check if a document with the given SHA-256 hash is already indexed."""
        res = self._collection.get(
            where={"file_hash": file_hash},
            limit=1,
            include=["metadatas"],
        )
        metadatas = res.get("metadatas") or []
        if metadatas:
            return metadatas[0]
        return None

    def similarity_search(
        self,
        query_embedding: List[float],
        top_k: int = 5,
        document_id: Optional[str] = None,
    ) -> List[SearchResult]:
        """
        Search ChromaDB for the top-k most similar chunks to `query_embedding`.
        """
        total_count = self._collection.count()
        if total_count == 0:
            return []

        n_results = min(top_k, total_count)
        query_kwargs: Dict[str, Any] = {
            "query_embeddings": [query_embedding],
            "n_results": n_results,
            "include": ["documents", "metadatas", "distances"],
        }
        if document_id:
            query_kwargs["where"] = {"document_id": document_id}

        raw = self._collection.query(**query_kwargs)

        ids_list = (raw.get("ids") or [[]])[0]
        docs_list = (raw.get("documents") or [[]])[0]
        metas_list = (raw.get("metadatas") or [[]])[0]
        dists_list = (raw.get("distances") or [[]])[0]

        results: List[SearchResult] = []
        for chunk_id, text, meta, dist in zip(ids_list, docs_list, metas_list, dists_list):
            # For cosine distance in ChromaDB, distance = 1 - cosine_similarity
            similarity = max(0.0, round(1.0 - float(dist), 4))
            results.append(
                SearchResult(
                    chunk_id=chunk_id,
                    text=text,
                    document_id=str(meta.get("document_id", "")),
                    document_name=str(meta.get("document_name", "Unknown")),
                    page_number=int(meta.get("page_number", 0)),
                    similarity_score=similarity,
                    metadata=meta,
                )
            )
        return results

    def keyword_search(
        self,
        query: str,
        top_k: int = 5,
        document_id: Optional[str] = None,
    ) -> List[SearchResult]:
        """
        Lightweight keyword search over stored chunks.

        Complements vector similarity search for exact proper nouns, student names,
        symbol numbers, and tabular records where embeddings alone can miss exact terms.
        """
        total_count = self._collection.count()
        if total_count == 0:
            return []

        stopwords = {
            "about", "what", "who", "where", "when", "why", "how", "which",
            "tell", "show", "give", "find", "get", "details", "detail",
            "info", "information", "from", "the", "and", "for", "with",
            "are", "was", "were", "is", "in", "of", "on", "to", "a", "an",
            "me", "my", "please", "can", "you", "explain",
        }
        tokens = [
            t for t in re.findall(r"[a-z0-9]+", query.lower())
            if len(t) >= 2 and t not in stopwords
        ]
        if not tokens:
            return []

        get_kwargs: Dict[str, Any] = {"include": ["documents", "metadatas"]}
        if document_id:
            get_kwargs["where"] = {"document_id": document_id}

        raw = self._collection.get(**get_kwargs)
        ids_list = raw.get("ids") or []
        docs_list = raw.get("documents") or []
        metas_list = raw.get("metadatas") or []

        phrase = " ".join(tokens) if len(tokens) >= 2 else ""
        scored: List[tuple[float, SearchResult]] = []

        for chunk_id, text, meta in zip(ids_list, docs_list, metas_list):
            text_lower = text.lower()
            matched_tokens = sum(1 for t in tokens if t in text_lower)
            if matched_tokens == 0:
                continue

            # Base score: fraction of query keywords present in this chunk
            score = matched_tokens / len(tokens)
            # Bonus if the full multi-word phrase (e.g. "abishek shrestha") appears together
            if phrase and phrase in text_lower:
                score = min(1.0, score + 0.5)
            else:
                score = round(score * 0.9, 4)

            scored.append(
                (
                    score,
                    SearchResult(
                        chunk_id=chunk_id,
                        text=text,
                        document_id=str(meta.get("document_id", "")),
                        document_name=str(meta.get("document_name", "Unknown")),
                        page_number=int(meta.get("page_number", 0)),
                        similarity_score=round(score, 4),
                        metadata=meta,
                    ),
                )
            )

        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [item for _, item in scored[:top_k]]

    def get_all_chunks(
        self,
        document_id: Optional[str] = None,
        limit: int = 120,
    ) -> List[SearchResult]:
        """
        Return all stored chunks (up to `limit`) sorted by document and page order.
        Used for global/analytical queries (rankings, counts, full summaries).
        """
        total_count = self._collection.count()
        if total_count == 0:
            return []

        get_kwargs: Dict[str, Any] = {"include": ["documents", "metadatas"]}
        if document_id:
            get_kwargs["where"] = {"document_id": document_id}

        raw = self._collection.get(**get_kwargs)
        ids_list = raw.get("ids") or []
        docs_list = raw.get("documents") or []
        metas_list = raw.get("metadatas") or []

        results: List[SearchResult] = []
        for chunk_id, text, meta in zip(ids_list, docs_list, metas_list):
            results.append(
                SearchResult(
                    chunk_id=chunk_id,
                    text=text,
                    document_id=str(meta.get("document_id", "")),
                    document_name=str(meta.get("document_name", "Unknown")),
                    page_number=int(meta.get("page_number", 0)),
                    similarity_score=1.0,
                    metadata=meta,
                )
            )

        results.sort(
            key=lambda r: (
                r.document_name,
                r.page_number,
                int(r.metadata.get("chunk_index", 0)),
            )
        )
        return results[:limit]

    def list_documents(self) -> List[Dict[str, Any]]:
        """
        Aggregate chunk metadata to return a list of unique indexed documents.
        """
        total_count = self._collection.count()
        if total_count == 0:
            return []

        raw = self._collection.get(include=["metadatas"])
        metadatas = raw.get("metadatas") or []

        docs_map: Dict[str, Dict[str, Any]] = {}
        for meta in metadatas:
            doc_id = str(meta.get("document_id", ""))
            if not doc_id:
                continue
            if doc_id not in docs_map:
                docs_map[doc_id] = {
                    "document_id": doc_id,
                    "document_name": str(meta.get("document_name", "Unknown")),
                    "chunk_count": 0,
                    "pages": set(),
                    "uploaded_at": str(meta.get("uploaded_at", "")),
                }
            docs_map[doc_id]["chunk_count"] += 1
            page_num = meta.get("page_number")
            if page_num is not None:
                docs_map[doc_id]["pages"].add(int(page_num))

        documents: List[Dict[str, Any]] = []
        for doc_info in docs_map.values():
            documents.append(
                {
                    "document_id": doc_info["document_id"],
                    "document_name": doc_info["document_name"],
                    "chunk_count": doc_info["chunk_count"],
                    "page_count": len(doc_info["pages"]),
                    "uploaded_at": doc_info["uploaded_at"],
                }
            )

        documents.sort(key=lambda d: d["uploaded_at"], reverse=True)
        return documents

    def delete_document(self, document_id: str) -> int:
        """
        Delete all chunks belonging to `document_id`.

        Returns the number of chunks deleted.
        """
        existing = self._collection.get(
            where={"document_id": document_id},
            include=[],
        )
        ids = existing.get("ids") or []
        if not ids:
            return 0

        self._collection.delete(where={"document_id": document_id})
        return len(ids)

    def count_chunks(self) -> int:
        """Return total number of stored chunks in the collection."""
        return self._collection.count()


# Shared singleton instance
vector_store = VectorStore()
