"""Polished Streamlit UI for the Document Assistant with RAG, SQLite Memory, and Token Compaction."""

import os
from pathlib import Path
import streamlit as st

st.set_page_config(
    page_title="Nexus DocAssistant | Hybrid RAG & Memory",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Bridge Streamlit Cloud Secrets into os.environ for src/ modules
try:
    for key in ("GEMINI_API_KEY", "CHAT_MODEL", "EMBEDDING_MODEL", "COMPACTION_TOKEN_LIMIT"):
        if key in st.secrets and key not in os.environ:
            os.environ[key] = str(st.secrets[key])
except Exception:
    pass

from src.agent import DocumentAssistant
from src.ingest import ingest_documents

# Custom CSS for clean top spacing, gradient hero card, accent borders, and badge pills
st.markdown(
    """
    <style>
    .block-container {
        padding-top: 3.2rem !important;
        padding-bottom: 2.5rem !important;
        max-width: 1220px;
    }
    section[data-testid="stSidebar"] .block-container {
        padding-top: 1.8rem !important;
    }
    .hero-card {
        background: linear-gradient(135deg, rgba(59, 130, 246, 0.12) 0%, rgba(16, 185, 129, 0.08) 100%);
        border: 1px solid rgba(148, 163, 184, 0.22);
        border-radius: 14px;
        padding: 1.25rem 1.5rem;
        margin-bottom: 1.1rem;
    }
    .hero-title {
        font-size: 1.65rem;
        font-weight: 700;
        margin: 0 0 0.25rem 0;
        letter-spacing: -0.02em;
    }
    .hero-sub {
        font-size: 0.92rem;
        opacity: 0.85;
        margin: 0;
    }
    .pill {
        display: inline-block;
        padding: 3px 10px;
        border-radius: 999px;
        font-size: 0.76rem;
        font-weight: 600;
        margin-right: 6px;
        margin-top: 6px;
    }
    .pill-green { background-color: rgba(16, 185, 129, 0.16); color: #34d399; border: 1px solid rgba(16, 185, 129, 0.35); }
    .pill-red { background-color: rgba(239, 68, 68, 0.16); color: #f87171; border: 1px solid rgba(239, 68, 68, 0.35); }
    .pill-blue { background-color: rgba(59, 130, 246, 0.16); color: #60a5fa; border: 1px solid rgba(59, 130, 246, 0.35); }
    .pill-purple { background-color: rgba(168, 85, 247, 0.16); color: #c084fc; border: 1px solid rgba(168, 85, 247, 0.35); }
    </style>
    """,
    unsafe_allow_html=True,
)


def get_assistant(user_id: str, mode: str, token_limit: int) -> DocumentAssistant:
    """Initialize or reuse a DocumentAssistant session per (user_id, mode, token_limit)."""
    key = f"assistant::{user_id}::{mode}::{token_limit}"
    if key not in st.session_state:
        st.session_state[key] = DocumentAssistant(
            user_id=user_id,
            retrieval_mode=mode,
            token_limit=token_limit,
        )
    return st.session_state[key]


# --- Sidebar: Session Controls, SQLite Memory & Knowledge Base ---
with st.sidebar:
    st.markdown("### 🧠 Nexus DocAssistant")
    st.caption("Hybrid RAG • SQLite Memory • Token Compaction")
    st.divider()

    st.markdown("#### 1. Session & Retrieval")
    user_id = (
        st.text_input(
            "Active User ID",
            value="khurram",
            help="Switch user IDs to isolate per-user SQLite memory.",
        )
        .strip()
        .lower()
        or "default_user"
    )
    retrieval_mode = st.selectbox(
        "Retrieval Strategy",
        options=["hybrid", "vector", "keyword"],
        index=0,
        help="Hybrid combines Gemini embeddings + BM25 lexical matching via RRF.",
    )
    token_limit = st.number_input(
        "Compaction Token Budget",
        min_value=150,
        max_value=8000,
        value=2500,
        step=100,
        help="Older turns auto-summarize once active history exceeds this budget.",
    )

    assistant = get_assistant(user_id, retrieval_mode, int(token_limit))
    if len(assistant.retriever._corpus_ids) == 0:
        with st.spinner("Initializing vector index from data/docs..."):
            ingest_documents(chunk_size=500, chunk_overlap=100, reset=True)
            assistant.retriever.refresh_bm25()

    st.divider()
    st.markdown(f"#### 2. User Memory (`{user_id}`)")

    with st.expander("➕ Add Memory Fact", expanded=False):
        with st.form("add_memory_form", clear_on_submit=True):
            new_fact = st.text_input("Fact or preference", placeholder="e.g., Prefer 2-line concise answers")
            new_cat = st.selectbox("Category", ["preference", "role", "project", "constraint", "general"])
            if st.form_submit_button("Save to SQLite", use_container_width=True):
                if new_fact.strip():
                    assistant.memory_store.save_memory(user_id, new_fact.strip(), new_cat)
                    st.rerun()

    memories = assistant.memory_store.list_memories(user_id)
    if memories:
        for m in memories:
            with st.container(border=True):
                col_txt, col_del = st.columns([4, 1], vertical_alignment="center")
                with col_txt:
                    st.markdown(f"**`{m.category.upper()}`** {m.fact}")
                with col_del:
                    if st.button("🗑️", key=f"del_mem_{user_id}_{m.id}", type="tertiary", help="Delete memory"):
                        assistant.memory_store.delete_memory(user_id, m.id)
                        st.rerun()
    else:
        st.info("No saved memories for this user yet.")
    

    st.divider()
    st.markdown("#### 3. Knowledge Base")
    doc_files = sorted([p.name for p in Path("data/docs").glob("*") if p.is_file()])
    with st.expander(f"Indexed Files ({len(doc_files)})", expanded=False):
        for fname in doc_files:
            st.markdown(f"- 📄 `{fname}`")

    uploaded = st.file_uploader("Upload .md, .txt, or .pdf", type=["md", "txt", "pdf"])
    if uploaded is not None and st.session_state.get("last_uploaded_file") != uploaded.name:
        save_path = Path("data/docs") / uploaded.name
        save_path.write_bytes(uploaded.getvalue())
        with st.spinner(f"Chunking & embedding {uploaded.name}..."):
            count = ingest_documents(chunk_size=500, chunk_overlap=100, reset=True)
            assistant.retriever.refresh_bm25()
        st.session_state["last_uploaded_file"] = uploaded.name
        st.success(f"Indexed `{uploaded.name}` ({count} total chunks).")
        st.rerun()

    st.divider()
    if st.button("🗑️ Reset Chat Session", use_container_width=True):
        assistant.history.messages.clear()
        assistant.history.running_summary = ""
        assistant.history.compaction_logs.clear()
        st.session_state[f"chat_log::{user_id}"] = []
        st.rerun()


# --- Main Workspace Hero Banner & Live Telemetry Cards ---
st.markdown(
    """
    <div class="hero-card">
        <div class="hero-title">Grounded Document Assistant & Persistent Memory</div>
        <p class="hero-sub">
            Hybrid ChromaDB + BM25 retrieval with verifiable <code>[file, p. X]</code> citations,
            strict out-of-scope refusals, per-user SQLite memory, and token-budgeted compaction.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

stats = assistant.history.stats()
total_chunks = len(assistant.retriever._corpus_ids)

kpi1, kpi2, kpi3 = st.columns(3)

with kpi1:
    with st.container(border=True):
        st.caption("👤 ACTIVE SESSION PROFILE")
        st.markdown(f"**User:** `{user_id}` &nbsp;•&nbsp; **Mode:** `{retrieval_mode.upper()}`")
        st.caption(f"{len(memories)} long-term memory item(s) loaded in prompt")

with kpi2:
    with st.container(border=True):
        st.caption("📚 HYBRID RAG KNOWLEDGE BASE")
        st.markdown(f"**{len(doc_files)} Documents** &nbsp;•&nbsp; **{total_chunks} Chunks**")
        st.caption("ChromaDB Cosine + BM25Okapi (RRF Fusion)")

with kpi3:
    with st.container(border=True):
        st.caption("⚡ CONTEXT WINDOW & COMPACTION")
        cur_tok = stats["current_tokens"]
        lim_tok = stats["token_limit"]
        ratio = min(1.0, cur_tok / max(1, lim_tok))
        st.markdown(f"**{cur_tok} / {lim_tok} tokens** ({int(ratio * 100)}%)")
        st.progress(ratio)
        if stats["last_compaction"]:
            ev = stats["last_compaction"]
            st.caption(f"✅ Compacted: {ev.before_tokens} → {ev.after_tokens} tok (-{ev.reduction_pct}%)")
        else:
            st.caption("Auto-compacts older turns when budget fills")

if assistant.history.running_summary:
    with st.expander("🗜️ View Active Compacted Conversation Summary", expanded=False):
        st.info(assistant.history.running_summary)

st.divider()

# --- Chat History & One-Click Starter Prompts ---
chat_key = f"chat_log::{user_id}"
if chat_key not in st.session_state:
    st.session_state[chat_key] = []

queued_prompt: str | None = None

if not st.session_state[chat_key]:
    st.markdown("#### Try a Quick Evaluation Prompt")
    st.caption("Click any button below to test exact code lookup, policy citations, strict refusals, or memory saving:")
    q_cols = st.columns(4)
    sample_prompts = [
        ("🔍 Exact Code Lookup", "What happens when error ERR-RATE-88 occurs?"),
        ("📑 Policy & Citation", "What approval code is required for expenses over $500?"),
        ("🚫 Refusal Guardrail", "What is the company policy on bringing pet parrots to the office?"),
        ("🧠 Save Preference", "Remember that I am a Backend Lead and prefer concise 2-line answers."),
    ]
    for col, (label, sample_text) in zip(q_cols, sample_prompts):
        with col:
            if st.button(label, use_container_width=True):
                queued_prompt = sample_text

for entry in st.session_state[chat_key]:
    with st.chat_message(entry["role"]):
        st.markdown(entry["content"])
        if entry["role"] == "assistant" and entry.get("details"):
            d = entry["details"]
            badges: list[str] = []
            if d.get("refused"):
                badges.append('<span class="pill pill-red">REFUSED • NO EVIDENCE</span>')
            else:
                badges.append('<span class="pill pill-green">GROUNDED ANSWER</span>')

            for cite in d.get("citations", []):
                badges.append(f'<span class="pill pill-blue">📄 {cite}</span>')

            if d.get("compaction"):
                c = d["compaction"]
                badges.append(
                    f'<span class="pill pill-purple">⚡ Compacted {c["before_tokens"]}→{c["after_tokens"]} tok (-{c["reduction_pct"]}%)</span>'
                )

            st.markdown("".join(badges), unsafe_allow_html=True)

            with st.expander("Execution Trace & Tools"):
                st.write(f"**Tools Invoked:** `{', '.join(d.get('tools', [])) or 'None (Answered from loaded memory)'}`")
                st.write(f"**Citations Verified:** `{', '.join(d.get('citations', [])) or 'None'}`")

# --- Chat Input Handling ---
user_input = st.chat_input("Ask a question about your documents or tell me a preference to remember...")
prompt = queued_prompt or user_input

if prompt:
    st.session_state[chat_key].append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        try:
            with st.status("Searching documents & checking memory...", expanded=False) as status:
                res = assistant.ask(prompt)
                status.update(
                    label=f"Completed using {len(res.tool_calls_used)} tool call(s)",
                    state="complete",
                )

            st.markdown(res.answer)
            st.session_state[chat_key].append(
                {
                    "role": "assistant",
                    "content": res.answer,
                    "details": {
                        "refused": res.refused,
                        "citations": res.citations,
                        "tools": res.tool_calls_used,
                        "compaction": res.compaction_event,
                    },
                }
            )
            st.rerun()
        except Exception as exc:
            if assistant.history.messages and assistant.history.messages[-1]["role"] == "user":
                assistant.history.messages.pop()
            if st.session_state[chat_key] and st.session_state[chat_key][-1]["role"] == "user":
                st.session_state[chat_key].pop()

            st.warning(
                f"Gemini API is temporarily busy (`{type(exc).__name__}`). "
                "Please wait a few seconds and try again."
            )