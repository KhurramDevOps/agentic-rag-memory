"""Hybrid retriever combining ChromaDB dense vector search and BM25 lexical search."""

import os
import re
from dataclasses import dataclass
from typing import Any, Literal

import chromadb
from dotenv import load_dotenv
from google import genai
from rank_bm25 import BM25Okapi

load_dotenv()

SearchMode = Literal["vector", "keyword", "hybrid"]


@dataclass
class RetrievedChunk:
    """Normalized retrieval result with citation fields and relevance score."""

    chunk_id: str
    text: str
    source_file: str
    page: int
    score: float


def _tokenize(text: str) -> list[str]:
    """Tokenize text while preserving hyphenated codes like ERR-RATE-88."""
    return re.findall(r"[a-zA-Z0-9_-]+", text.lower())


class HybridRetriever:
    """Retrieves ranked document chunks using Vector, BM25, or Hybrid RRF fusion."""

    def __init__(
        self,
        chroma_dir: str | None = None,
        collection_name: str = "knowledge_base",
    ) -> None:
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise ValueError("Missing GEMINI_API_KEY in environment.")

        self.persist_path = chroma_dir or os.getenv("CHROMA_DIR", "chroma_db")
        self.embed_model = os.getenv("EMBEDDING_MODEL", "gemini-embedding-001")
        self.genai_client = genai.Client(api_key=api_key)
        self.chroma_client = chromadb.PersistentClient(path=self.persist_path)
        self.collection = self.chroma_client.get_or_create_collection(name=collection_name)

        self._corpus_ids: list[str] = []
        self._corpus_docs: list[str] = []
        self._corpus_metas: list[dict[str, Any]] = []
        self._bm25: BM25Okapi | None = None
        self.refresh_bm25()

    def refresh_bm25(self) -> None:
        """Re-bind the ChromaDB collection and rebuild the in-memory BM25 index."""
        self.collection = self.chroma_client.get_or_create_collection(name=self.collection.name)
        records = self.collection.get(include=["documents", "metadatas"])
        self._corpus_ids = records.get("ids", [])
        self._corpus_docs = records.get("documents", [])
        self._corpus_metas = records.get("metadatas", [])

        if self._corpus_docs:
            tokenized = [_tokenize(doc) for doc in self._corpus_docs]
            self._bm25 = BM25Okapi(tokenized)
        else:
            self._bm25 = None

    def _vector_search(
        self,
        query: str,
        top_k: int,
        source_filter: str | None = None,
    ) -> list[RetrievedChunk]:
        """Dense cosine similarity search via ChromaDB."""
        if not self._corpus_ids:
            return []

        q_emb = self.genai_client.models.embed_content(
            model=self.embed_model,
            contents=[query],
        ).embeddings[0].values

        where_clause = {"source_file": source_filter} if source_filter else None
        n_results = min(top_k, len(self._corpus_ids))

        res = self.collection.query(
            query_embeddings=[q_emb],
            n_results=n_results,
            where=where_clause,
            include=["documents", "metadatas", "distances"],
        )

        results: list[RetrievedChunk] = []
        for cid, doc, meta, dist in zip(
            res["ids"][0],
            res["documents"][0],
            res["metadatas"][0],
            res["distances"][0],
        ):
            similarity = max(0.0, 1.0 - float(dist))
            results.append(
                RetrievedChunk(
                    chunk_id=cid,
                    text=doc,
                    source_file=str(meta.get("source_file", "unknown")),
                    page=int(meta.get("page", 1)),
                    score=round(similarity, 4),
                )
            )
        return results

    def _keyword_search(
        self,
        query: str,
        top_k: int,
        source_filter: str | None = None,
    ) -> list[RetrievedChunk]:
        """Exact lexical search via BM25."""
        if not self._bm25 or not self._corpus_ids:
            return []

        scores = self._bm25.get_scores(_tokenize(query))
        ranked_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)

        results: list[RetrievedChunk] = []
        for idx in ranked_indices:
            if scores[idx] <= 0:
                continue
            meta = self._corpus_metas[idx]
            if source_filter and meta.get("source_file") != source_filter:
                continue
            results.append(
                RetrievedChunk(
                    chunk_id=self._corpus_ids[idx],
                    text=self._corpus_docs[idx],
                    source_file=str(meta.get("source_file", "unknown")),
                    page=int(meta.get("page", 1)),
                    score=round(float(scores[idx]), 4),
                )
            )
            if len(results) >= top_k:
                break
        return results

    def search(
        self,
        query: str,
        top_k: int = 4,
        mode: SearchMode = "hybrid",
        source_filter: str | None = None,
    ) -> list[RetrievedChunk]:
        """Retrieve top_k chunks using vector, keyword, or Reciprocal Rank Fusion (hybrid)."""
        if mode == "vector":
            return self._vector_search(query, top_k=top_k, source_filter=source_filter)
        if mode == "keyword":
            return self._keyword_search(query, top_k=top_k, source_filter=source_filter)

        # Reciprocal Rank Fusion (RRF) combining dense vector + BM25 keyword rankings
        candidate_k = max(top_k * 2, 6)
        vec_hits = self._vector_search(query, top_k=candidate_k, source_filter=source_filter)
        kw_hits = self._keyword_search(query, top_k=candidate_k, source_filter=source_filter)

        rrf_k = 60
        fused_scores: dict[str, float] = {}
        chunk_map: dict[str, RetrievedChunk] = {}

        for rank, item in enumerate(vec_hits, start=1):
            chunk_map[item.chunk_id] = item
            fused_scores[item.chunk_id] = fused_scores.get(item.chunk_id, 0.0) + 1.0 / (rrf_k + rank)

        for rank, item in enumerate(kw_hits, start=1):
            chunk_map[item.chunk_id] = item
            fused_scores[item.chunk_id] = fused_scores.get(item.chunk_id, 0.0) + 1.0 / (rrf_k + rank)

        sorted_ids = sorted(fused_scores, key=lambda cid: fused_scores[cid], reverse=True)[:top_k]
        return [
            RetrievedChunk(
                chunk_id=cid,
                text=chunk_map[cid].text,
                source_file=chunk_map[cid].source_file,
                page=chunk_map[cid].page,
                score=round(fused_scores[cid], 4),
            )
            for cid in sorted_ids
        ]