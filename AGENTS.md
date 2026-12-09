# AGENTS.md — Engineering & Agent Rules

## Project Overview
`agentic-rag-memory` is a framework-free Python Document Assistant combining persistent ChromaDB hybrid retrieval (Vector + BM25), per-user SQLite long-term memory, and token-budgeted conversation compaction.

## Environment & Commands
- **Package Manager:** Always use `uv` (never raw `pip`).
- **Run Learning Lab:** `uv run python scripts/learning_lab.py`
- **Ingest Documents:** `uv run python -m src.ingest`
- **Run Evaluation:** `uv run python eval/run_eval.py`
- **Launch UI:** `uv run streamlit run app.py`
- **Run Tests:** `uv run pytest -v`

## Code Quality & Architecture Rules
1. **Strict Separation of Concerns:**
   - `src/ingest.py`: Document loading, chunking, and Chroma persistence only.
   - `src/retriever.py`: Hybrid search (dense embeddings + BM25 lexical matching) and formatting.
   - `src/memory.py`: SQLite per-user CRUD operations only; no LLM calls inside storage helpers.
   - `src/context_manager.py`: Token counting and conversation history compaction.
   - `src/tools.py`: Stateless, well-scoped tool functions with explicit type hints and docstrings.
   - `src/agent.py`: ReAct orchestration, citation enforcement, and refusal logic.
2. **Type Safety & Readability:** Use Python 3.12+ type annotations (`list[str]`, `dict[str, Any]`) and Pydantic models for structured outputs. Keep functions under 40 lines with single responsibilities.
3. **Never Hardcode Paths or Keys:** Load all configuration from `.env` via `os.getenv` with safe defaults.

## Tool Design Contracts
- **Compact Payloads:** Tools must return concise, structured dictionaries or truncated top-k chunks—never dump full documents into the context window.
- **Actionable Errors:** When a tool fails or finds zero matches, return a descriptive error string explaining why and what parameter to adjust so the agent can self-correct.
- **Grounding & Refusals:** Every factual answer about documents must cite `[source_file, p. X]`. If retrieved chunks do not contain the answer, refuse explicitly without guessing.