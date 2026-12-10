# Nexus DocAssistant — Agentic RAG, Per-User Memory & Context Compaction

[![Python 3.11](https://img.shields.io/badge/Python-3.11-blue.svg)](https://www.python.org/)
[![Package Manager: uv](https://img.shields.io/badge/Package%20Manager-uv-purple.svg)](https://docs.astral.sh/uv/)
[![Evaluation: 20/20 (100%)](https://img.shields.io/badge/Eval%20Score-20%2F20%20(100%25)-brightgreen.svg)](eval/questions.csv)
[![UI: Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B.svg)](app.py)

> Built on top of my framework-free Python ReAct agent from [`agent_loop`](https://github.com/KhurramDevOps/agent_loop), extended with **ChromaDB + BM25 Hybrid RAG**, **per-user SQLite long-term memory**, **token-budgeted conversation compaction**, **strict citation/refusal guardrails**, and a **Streamlit web interface**.

**Live App:** [https://agentic-rag-memory.streamlit.app/](https://agentic-rag-memory.streamlit.app/)

---

## Core Capabilities

| Capability | Implementation | Verification |
| :--- | :--- | :--- |
| **Hybrid Document Retrieval** | Dense embeddings (`gemini-embedding-001` in ChromaDB) + `BM25Okapi` keyword search merged via Reciprocal Rank Fusion (`k=60`) | **100% Recall@3** across 15 queries; **100% Top-1** on exact error/policy codes |
| **Grounded Citations** | Every factual claim cites exact document & page metadata (`[source_file, p. X]`) | Verified across all 15 grounded test cases in `eval/questions.csv` |
| **Strict Refusal Guardrail** | Refuses cleanly without guessing whenever retrieved excerpts lack explicit evidence | **5/5 (100%)** unanswerable traps refused with zero hallucinations |
| **Per-User SQLite Memory** | User-scoped `memory.db` (`user_id` isolated) loaded into the system prompt at session start + CRUD tools | Cross-session persistence & user isolation verified (`khurram` vs `guest`) |
| **Context Window Compaction** | Tracks active history tokens and summarizes older turns once `COMPACTION_TOKEN_LIMIT` is exceeded | Reduced active history by **60.9%–81.0%** (`2543 → 484` tokens in UI test) |

---

## System Architecture

```mermaid
flowchart TD
    %% Top: User Entry
    User(["<b>User</b><br/>Streamlit UI (app.py) / CLI"]) <-->|"1. Question & Cited Answer"| Agent["<b>DocumentAssistant</b><br/>Framework-Free ReAct Loop (src/agent.py)"]

    %% Middle: Agent Capabilities
    Agent <-->|"2. User Profile"| Mem[("<b>SQLite Memory</b><br/>memory.db (src/memory.py)")]
    Agent <-->|"3. Token Check"| Ctx["<b>ConversationManager</b><br/>Auto-Compaction (src/context_manager.py)"]
    Agent <-->|"4. Hybrid Search"| Hybrid["<b>HybridRetriever (RRF)</b><br/>src/retriever.py"]

    %% Bottom: Search Indexes & Ingestion
    Hybrid <-->|"Keyword"| BM25["<b>BM25Okapi</b><br/>Exact Code Index"]
    Hybrid <-->|"Semantic"| Chroma[("<b>ChromaDB</b><br/>Vector Store")]

    Docs["<b>Knowledge Base</b><br/>data/docs/ (.md, .txt, .pdf)"] -->|"Chunk (500) & Embed"| Chroma

    %% Minimal, high-contrast styling (works in both GitHub Light & Dark mode)
    style Agent stroke:#f59e0b,stroke-width:2.5px
    style Chroma stroke:#3b82f6,stroke-width:2px
    style Mem stroke:#10b981,stroke-width:2px
```
---

## Repository Structure

```text
agentic-rag-memory/
├── AGENTS.md                  # Engineering & tool design rules
├── LEARNING.md                # Research notes: 5 tool design rules & context rot analysis
├── app.py                     # Polished Streamlit UI (KPI cards, citations, memory manager)
├── pyproject.toml             # Project dependencies managed by uv
├── uv.lock                    # Deterministic dependency lockfile
├── data/docs/                 # 6 enterprise knowledge-base documents (Security, API, HR, Finance, SLA, Ops)
├── scripts/
│   ├── learning_lab.py        # Cosine similarity & ChromaDB metadata filtering lab
│   └── seed_docs.py           # Generates structured knowledge-base markdown documents
├── src/
│   ├── ingest.py              # Document loader, overlapping chunker, and ChromaDB indexer
│   ├── retriever.py           # Vector, BM25 keyword, and Hybrid RRF search engine
│   ├── memory.py              # Per-user SQLite long-term memory store (CRUD + prompt injection)
│   ├── context_manager.py     # Token counter & automated conversation history compaction
│   ├── tools.py               # 4 bounded, token-efficient agent tools
│   └── agent.py               # ReAct orchestration with citations, refusals & 503/429 retry handling
└── eval/
    ├── run_eval.py            # Automated 20-question eval + chunk-size & hybrid benchmarks
    └── questions.csv          # Evaluation dataset & verified 20/20 output log
```

---

## Quickstart & Setup (`uv`)

### 1. Clone & Install Dependencies
```bash
git clone https://github.com/KhurramDevOps/agentic-rag-memory.git
cd agentic-rag-memory
uv sync
```

### 2. Configure Environment Variables
```bash
cp .env.example .env
```
Add your Gemini API key inside `.env`:
```env
GEMINI_API_KEY=your_gemini_api_key_here
CHAT_MODEL=gemini-3.5-flash-lite
EMBEDDING_MODEL=gemini-embedding-001
COMPACTION_TOKEN_LIMIT=2500
```

### 3. Build the Persistent ChromaDB Vector Index
```bash
uv run python -m src.ingest
```

### 4. Launch the Application
```bash
# Option A: Streamlit Web Interface (Recommended)
uv run streamlit run app.py

# Option B: Interactive Terminal CLI
uv run python -m src.agent
```

### 5. Run the Evaluation & Benchmark Suite
```bash
uv run python -m eval.run_eval
```

---

## Quantitative Benchmarks & Evaluation

### 1. Chunk-Size Comparison Table
Measured across 15 grounded retrieval queries over the 6-document corpus (`Recall@3` and average retrieved context tokens per query):

| Chunk Size | Overlap | Total Chunks | Recall@3 | Avg Context Tokens | Engineering Trade-off |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `250 chars` | `50 chars` | 23 | 100.0% | ~174 tokens | Smallest token footprint, but splits multi-bullet policies across adjacent chunks. |
| **`500 chars` (Selected)** | **`100 chars`** | **12** | **100.0%** | **~281 tokens** | **Optimal balance: keeps complete policy rules intact with 43% fewer tokens than 1000-char chunks.** |
| `1000 chars` | `150 chars` | 6 | 100.0% | ~490 tokens | Highest token overhead per retrieval call; mixes unrelated document sections. |

### 2. Hybrid Search (BM25 + Vector RRF) vs. Vector-Only
Tested on 5 exact domain codes (`ERR-RATE-88`, `OPS-HOTFIX-9`, `FIN-DIR-500`, `SEC-901-A`, `INC-CRITICAL`):

| Retrieval Mode | Exact-Code Top-1 Accuracy | Mechanism |
| :--- | :--- | :--- |
| **Vector-Only** (`gemini-embedding-001`) | `100.0%` (5/5) | Semantic cosine similarity over dense embeddings |
| **Hybrid (`BM25` + `Vector` RRF)** | **`100.0%` (5/5)** | Reciprocal Rank Fusion combining exact keyword token matching (`BM25Okapi`) with dense semantic search |

### 3. End-to-End 20-Question Evaluation (`eval/questions.csv`)

| Category | Questions | Passed | Score | Verification Rule |
| :--- | :--- | :--- | :--- | :--- |
| **Grounded Document Queries** | 15 | 15 | **100.0%** | Accurate answer + valid `[source_file, p. X]` citation |
| **Unanswerable Trap Queries** | 5 | 5 | **100.0%** | Explicit refusal without hallucinating facts |
| **Total Suite** | **20** | **20** | **100.0%** | Saved in `eval/questions.csv` |

---

## Verified Test Runs

### Test 1: Exact Error Code Lookup with Grounded Citation
```text
User: What happens when error ERR-RATE-88 occurs?

Assistant:
When error ERR-RATE-88 occurs alongside HTTP 429 Too Many Requests, clients are required to apply an exponential backoff starting at 2 seconds with jitter, allowing for up to 5 retry attempts [api_architecture.md, p. 1].

Metadata:
- Status: GROUNDED ANSWER
- Tools Invoked: search_documents
- Citations Verified: api_architecture.md, p. 1
```

### Test 2: Strict Refusal on Out-of-Scope Question
```text
User: What is the company policy on bringing pet parrots to the office?

Assistant:
I cannot find information about pet parrots or office animal policies in the provided documents.

Metadata:
- Status: REFUSED • NO EVIDENCE
- Tools Invoked: search_documents
- Citations Verified: None
```

### Test 3: Per-User SQLite Memory Persistence & Isolation
```text
# Session 1 (Active User ID: 'khurram')
User: Remember that I am a Backend Lead and prefer short bullet points.
Assistant: I have saved those details to my long-term memory:
- Role: Backend Lead
- Preference: Short bullet points
Tools Invoked: remember_fact, remember_fact

# Session 2 (New browser session, Active User ID: 'khurram' loaded at startup)
User: What is the SEV-1 initial response time?
Assistant:
- Initial response within 15 minutes [support_sla.md, p. 1].
- Status updates provided every 30 minutes [support_sla.md, p. 1].

# Session 3 (Switched Active User ID: 'guest')
Sidebar SQLite Memory: "No saved memories for this user yet." (Complete user isolation)
```

### Test 4: Automated Context Window Compaction (Before vs. After Tokens)
```text
# CLI Benchmark (token_limit=120)
[COMPACTION] Before: 307 tokens -> After: 120 tokens (Saved 187 tokens / 60.9%)

# Live Streamlit Session (Multi-turn conversation)
[COMPACTION] Before: 2543 tokens -> After: 484 tokens (Saved 2059 tokens / 81.0%)
```

---

## Design Trade-offs & Known Limitations

* **Ephemeral Cloud Storage on Streamlit Community Cloud:** Local runs persist `chroma_db/` and `memory.db` on disk permanently, whereas Streamlit Community Cloud resets container storage when an app sleeps after inactivity (resolved automatically on startup by re-indexing `data/docs/`).
* **Token Estimation Heuristic:** `ConversationManager` uses a fast `~4 chars/token` deterministic estimator for zero-latency budget checks rather than an extra remote `count_tokens` API round-trip on every turn.