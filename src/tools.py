"""Well-scoped, token-efficient tools for document retrieval and per-user memory."""

from typing import Any

from src.memory import UserMemoryStore
from src.retriever import HybridRetriever


class AssistantToolbox:
    """Binds retrieval and user-scoped memory operations into clean agent tools."""

    def __init__(
        self,
        user_id: str,
        retriever: HybridRetriever | None = None,
        memory_store: UserMemoryStore | None = None,
    ) -> None:
        self.user_id = user_id.strip().lower()
        self.retriever = retriever or HybridRetriever()
        self.memory_store = memory_store or UserMemoryStore()

    def search_documents(
        self,
        query: str,
        top_k: int = 4,
        mode: str = "hybrid",
        source_filter: str = "",
    ) -> dict[str, Any]:
        """Search indexed knowledge-base documents and return ranked chunks with citations.

        Args:
            query: Specific question, keyword, or reference code to search for.
            top_k: Number of top chunks to retrieve (bounded between 1 and 6).
            mode: Retrieval strategy: 'hybrid' (default), 'vector', or 'keyword'.
            source_filter: Optional exact filename filter (e.g., 'security_policy.md').
        """
        clean_query = query.strip()
        if not clean_query:
            return {"status": "error", "message": "Query cannot be empty. Provide keywords or a question."}

        bounded_k = max(1, min(int(top_k), 6))
        valid_mode = mode if mode in {"hybrid", "vector", "keyword"} else "hybrid"
        clean_filter = source_filter.strip() or None

        hits = self.retriever.search(
            query=clean_query,
            top_k=bounded_k,
            mode=valid_mode,  # type: ignore[arg-type]
            source_filter=clean_filter,
        )

        if not hits:
            return {
                "status": "no_matches",
                "message": "No matching passages found. Try broader keywords or clear source_filter.",
                "results": [],
            }

        return {
            "status": "ok",
            "mode_used": valid_mode,
            "count": len(hits),
            "results": [
                {
                    "citation": f"[{h.source_file}, p. {h.page}]",
                    "source_file": h.source_file,
                    "page": h.page,
                    "score": h.score,
                    "excerpt": h.text,
                }
                for h in hits
            ],
        }

    def remember_fact(self, fact: str, category: str = "general") -> dict[str, Any]:
        """Save a durable user fact, role, or preference to long-term SQLite memory.

        Args:
            fact: Concise statement to remember about the user (e.g., 'Prefers bullet points').
            category: Short label such as 'preference', 'role', 'project', or 'constraint'.
        """
        clean_fact = fact.strip()
        if len(clean_fact) < 3:
            return {"status": "error", "message": "Fact is too short to store."}

        record = self.memory_store.save_memory(
            user_id=self.user_id,
            fact=clean_fact,
            category=category,
        )
        return {
            "status": "saved",
            "memory_id": record.id,
            "user_id": record.user_id,
            "category": record.category,
            "fact": record.fact,
        }

    def recall_facts(self, keyword: str = "") -> dict[str, Any]:
        """Retrieve saved long-term memories for the active user, optionally filtered by keyword.

        Args:
            keyword: Optional keyword filter. Leave empty to list all memories for this user.
        """
        clean_kw = keyword.strip()
        records = (
            self.memory_store.search_memories(self.user_id, clean_kw)
            if clean_kw
            else self.memory_store.list_memories(self.user_id)
        )
        if not records:
            return {
                "status": "empty",
                "message": f"No saved memories found for user '{self.user_id}'.",
                "memories": [],
            }

        return {
            "status": "ok",
            "user_id": self.user_id,
            "memories": [
                {"id": r.id, "category": r.category, "fact": r.fact}
                for r in records
            ],
        }

    def forget_fact(self, memory_id: int) -> dict[str, Any]:
        """Delete a specific saved memory by its numeric ID for the active user.

        Args:
            memory_id: Numeric ID of the memory entry to remove.
        """
        deleted = self.memory_store.delete_memory(self.user_id, int(memory_id))
        if not deleted:
            return {
                "status": "not_found",
                "message": f"Memory ID {memory_id} was not found for user '{self.user_id}'.",
            }
        return {"status": "deleted", "memory_id": int(memory_id)}

    def as_callables(self) -> list[Any]:
        """Return tool methods for Gemini automatic function declaration."""
        return [
            self.search_documents,
            self.remember_fact,
            self.recall_facts,
            self.forget_fact,
        ]