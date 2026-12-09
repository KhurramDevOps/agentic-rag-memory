"""Document ingestion pipeline: load, chunk with overlap, embed, and persist to ChromaDB."""

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import chromadb
from dotenv import load_dotenv
from google import genai
from pypdf import PdfReader

load_dotenv()


@dataclass
class DocumentChunk:
    """Represents a single chunk of text with source citation metadata."""

    chunk_id: str
    text: str
    metadata: dict[str, Any]


def load_file_pages(file_path: Path) -> list[tuple[int, str]]:
    """Extract (page_number, text) pairs from .md, .txt, or .pdf files."""
    suffix = file_path.suffix.lower()
    if suffix in {".md", ".txt"}:
        content = file_path.read_text(encoding="utf-8").strip()
        return [(1, content)] if content else []

    if suffix == ".pdf":
        reader = PdfReader(str(file_path))
        pages: list[tuple[int, str]] = []
        for idx, page in enumerate(reader.pages, start=1):
            text = (page.extract_text() or "").strip()
            if text:
                pages.append((idx, text))
        return pages

    return []


def chunk_text(text: str, chunk_size: int = 500, chunk_overlap: int = 100) -> list[str]:
    """Split text into overlapping character windows without dropping trailing content."""
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")

    chunks: list[str] = []
    start = 0
    step = chunk_size - chunk_overlap

    while start < len(text):
        piece = text[start : start + chunk_size].strip()
        if piece:
            chunks.append(piece)
        start += step

    return chunks


def build_chunks(
    docs_dir: Path,
    chunk_size: int = 500,
    chunk_overlap: int = 100,
) -> list[DocumentChunk]:
    """Read all supported files in docs_dir and split into metadata-tagged chunks."""
    all_chunks: list[DocumentChunk] = []

    for file_path in sorted(docs_dir.iterdir()):
        if not file_path.is_file():
            continue
        for page_num, page_text in load_file_pages(file_path):
            pieces = chunk_text(page_text, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
            for idx, piece in enumerate(pieces):
                chunk_id = f"{file_path.name}::p{page_num}::c{idx}"
                all_chunks.append(
                    DocumentChunk(
                        chunk_id=chunk_id,
                        text=piece,
                        metadata={
                            "source_file": file_path.name,
                            "page": page_num,
                            "chunk_index": idx,
                            "chunk_size": chunk_size,
                        },
                    )
                )
    return all_chunks


def embed_texts(texts: list[str], client: genai.Client, model: str) -> list[list[float]]:
    """Generate Gemini embeddings in batches of 50."""
    vectors: list[list[float]] = []
    batch_size = 50
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        response = client.models.embed_content(model=model, contents=batch)
        vectors.extend([emb.values for emb in response.embeddings])
    return vectors


def ingest_documents(
    docs_dir: str = "data/docs",
    chroma_dir: str | None = None,
    collection_name: str = "knowledge_base",
    chunk_size: int = 500,
    chunk_overlap: int = 100,
    reset: bool = True,
) -> int:
    """Ingest documents into a persistent ChromaDB collection and return chunk count."""
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise ValueError("Missing GEMINI_API_KEY in environment.")

    persist_path = chroma_dir or os.getenv("CHROMA_DIR", "chroma_db")
    embed_model = os.getenv("EMBEDDING_MODEL", "gemini-embedding-001")

    chunks = build_chunks(Path(docs_dir), chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    if not chunks:
        raise ValueError(f"No readable documents found in {docs_dir}")

    genai_client = genai.Client(api_key=api_key)
    chroma_client = chromadb.PersistentClient(path=persist_path)

    if reset:
        existing = [c.name for c in chroma_client.list_collections()]
        if collection_name in existing:
            chroma_client.delete_collection(name=collection_name)

    collection = chroma_client.get_or_create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"},
    )

    embeddings = embed_texts([c.text for c in chunks], genai_client, embed_model)
    collection.add(
        ids=[c.chunk_id for c in chunks],
        documents=[c.text for c in chunks],
        embeddings=embeddings,
        metadatas=[c.metadata for c in chunks],
    )
    return len(chunks)


if __name__ == "__main__":
    total = ingest_documents(chunk_size=500, chunk_overlap=100, reset=True)
    print(f"Successfully indexed {total} chunks into ChromaDB.")