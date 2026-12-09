"""Learning Tasks 2 & 4: Gemini Embeddings similarity & ChromaDB metadata query."""

import os
from pathlib import Path
import chromadb
import numpy as np
from dotenv import load_dotenv
from google import genai

load_dotenv()

SENTENCES = [
    ("S1", "policy", "Employees may work remotely up to three days per week with manager approval."),
    ("S2", "policy", "Staff members are permitted to work from home three days a week once approved."),
    ("S3", "security", "All production API keys must be rotated every 90 days using the vault."),
    ("S4", "security", "Multi-factor authentication is mandatory for SSH and database access."),
    ("S5", "finance", "Expense reports over $500 require itemized receipts and director sign-off."),
    ("S6", "finance", "Corporate travel bookings must be submitted at least 14 days in advance."),
    ("S7", "engineering", "Vector databases store dense embeddings for fast nearest-neighbor search."),
    ("S8", "engineering", "Chunk overlap prevents sentences from being cut in half during indexing."),
    ("S9", "support", "Standard enterprise SLA guarantees a response time under two hours."),
    ("S10", "support", "Critical Severity-1 outages trigger immediate on-call pager alerts."),
]


def cosine_similarity(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    """Compute cosine similarity between two 1D vectors."""
    denom = np.linalg.norm(vec_a) * np.linalg.norm(vec_b)
    return float(np.dot(vec_a, vec_b) / denom) if denom else 0.0


def main() -> None:
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise ValueError("Missing GEMINI_API_KEY in .env")

    client = genai.Client(api_key=api_key)
    model_name = os.getenv("EMBEDDING_MODEL", "gemini-embedding-001")

    texts = [item[2] for item in SENTENCES]
    response = client.models.embed_content(model=model_name, contents=texts)
    vectors = [np.array(emb.values, dtype=np.float32) for emb in response.embeddings]

    # Task 2: Find the most similar sentence pair
    best_score = -1.0
    best_pair = ("", "")
    for i in range(len(SENTENCES)):
        for j in range(i + 1, len(SENTENCES)):
            score = cosine_similarity(vectors[i], vectors[j])
            if score > best_score:
                best_score = score
                best_pair = (SENTENCES[i], SENTENCES[j])

    print("=== Learning Task 2: Most Similar Pair ===")
    print(f"Cosine Similarity: {best_score:.4f}")
    print(f"  1) [{best_pair[0][0]}] {best_pair[0][2]}")
    print(f"  2) [{best_pair[1][0]}] {best_pair[1][2]}\n")

    # Task 4: Store and query in ChromaDB with metadata
    chroma_client = chromadb.Client()
    collection = chroma_client.get_or_create_collection(name="learning_sentences")

    collection.add(
        ids=[item[0] for item in SENTENCES],
        documents=texts,
        embeddings=[vec.tolist() for vec in vectors],
        metadatas=[{"topic": item[1], "sentence_id": item[0]} for item in SENTENCES],
    )

    query_text = "How often do we need to change API credentials?"
    query_emb = client.models.embed_content(model=model_name, contents=[query_text]).embeddings[0].values

    results = collection.query(
        query_embeddings=[query_emb],
        n_results=2,
        where={"topic": "security"},
    )

    print("=== Learning Task 4: Chroma Filtered Metadata Query ===")
    print(f"Query: '{query_text}' (filter: topic='security')")
    for doc, meta, dist in zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0],
    ):
        print(f"  - Match [{meta['sentence_id']} | {meta['topic']}] (distance={dist:.4f}): {doc}")


if __name__ == "__main__":
    main()