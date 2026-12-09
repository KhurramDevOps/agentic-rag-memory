# Week 2 Learning Phase Deliverables

## 1. Five Rules for Effective Agent Tools (Applied to This Project)

1. **Choose Few, High-Signal Tools Over Many Overlapping Ones:** Instead of exposing separate low-level file, embedding, and cosine tools, we expose one unified `search_documents` tool and three focused memory tools (`remember_fact`, `recall_facts`, `forget_fact`).
2. **Design Token-Efficient Outputs:** `search_documents` returns only the top-k relevant chunks with `source_file`, `page`, and relevance score—never raw multi-page files—protecting the context window.
3. **Write Unambiguous Names and Parameter Descriptions:** Every tool uses clear snake_case names, strict type hints, and docstrings explaining _when_ to call the tool and what each argument expects (e.g., `user_id`, `query`, `top_k`).
4. **Return Actionable Error Messages:** Instead of opaque tracebacks, tools return structured error hints (e.g., `"No chunks matched query; try broader keywords"`) so the model can refine its next call.
5. **Enforce Strict Input Validation & Safe Defaults:** Parameters like `top_k` are bounded (`1` to `8`) and SQLite queries use parameterized statements to prevent injection or runaway token usage.

## 2. Context Rot Explained (Three Sentences)

Context rot is the gradual degradation in an LLM's reasoning accuracy, instruction adherence, and retrieval recall as the conversation history grows longer. Even within a model's maximum context window, irrelevant older tool outputs and repetitive turns dilute attention across key facts and increase latency and cost. Proactive context engineering—such as compacting older turns into concise summaries and returning only high-signal tool results—prevents context rot and keeps accuracy stable over multi-turn sessions.

## 3. Embeddings Cosine Similarity & Chroma Metadata Lab

See `scripts/learning_lab.py` for the runnable verification script using `gemini-embedding-001` and `chromadb`.
