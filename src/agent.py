"""Core Document Assistant Agent with RAG citations, strict refusals, SQLite memory, and compaction."""
import time
import os
from dataclasses import dataclass, field
from typing import Any

from dotenv import load_dotenv
from google import genai
from google.genai import types
from pydantic import BaseModel, Field

from src.context_manager import CompactionEvent, ConversationManager
from src.memory import UserMemoryStore
from src.retriever import HybridRetriever
from src.tools import AssistantToolbox

load_dotenv()


class AgentResponse(BaseModel):
    """Structured final output returned by the Document Assistant."""

    answer: str = Field(description="Grounded answer with inline [source_file, p. X] citations, or clear refusal.")
    citations: list[str] = Field(
        default_factory=list,
        description="List of unique citations used, e.g. ['security_policy.md, p. 1'].",
    )
    refused: bool = Field(
        default=False,
        description="True if the knowledge base lacked evidence to answer the question.",
    )
    tool_calls_used: list[str] = Field(
        default_factory=list,
        description="Names of tools invoked during this turn.",
    )
    compaction_event: dict[str, Any] | None = Field(
        default=None,
        description="Before/after token stats if history compaction ran on this turn.",
    )


SYSTEM_INSTRUCTIONS = """You are a grounded Document Assistant with persistent per-user long-term memory.

Rules you MUST follow strictly:
1. **Always Search Before Answering Document Questions:** For any question about policies, APIs, SLAs, expenses, HR rules, or runbooks, call `search_documents` first.
2. **Mandatory Citations:** Every factual claim derived from documents MUST include an inline citation in the exact format `[source_file, p. X]` (for example, `[security_policy.md, p. 1]`).
3. **Strict Refusal Policy:** If `search_documents` returns no relevant passages or the retrieved excerpts do not explicitly contain the answer, you MUST refuse clearly (e.g., "I cannot find information about that in the provided documents.") and NEVER guess or rely on outside assumptions.
4. **Per-User Long-Term Memory:**
   - When the user shares personal preferences, role details, project context, or formatting instructions, call `remember_fact` so it persists across sessions.
   - Apply the user's loaded long-term memories (shown below) automatically in your responses.
   - If the user asks to remove a stored fact, call `forget_fact`.
5. **Concise & Clear:** Keep responses well-structured, accurate, and directly aligned with retrieved evidence.
"""


@dataclass
class DocumentAssistant:
    """Stateful session wrapper combining RAG, per-user SQLite memory, and token compaction."""

    user_id: str = "default_user"
    retrieval_mode: str = "hybrid"
    chroma_dir: str | None = None
    memory_db_path: str | None = None
    token_limit: int = field(
        default_factory=lambda: int(os.getenv("COMPACTION_TOKEN_LIMIT", "2500"))
    )

    def __post_init__(self) -> None:
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise ValueError("Missing GEMINI_API_KEY in environment.")

        self.model_name = os.getenv("CHAT_MODEL", "gemini-3.5-flash-lite")
        self.client = genai.Client(api_key=api_key)
        self.retriever = HybridRetriever(chroma_dir=self.chroma_dir)
        self.memory_store = UserMemoryStore(db_path=self.memory_db_path)
        self.toolbox = AssistantToolbox(
            user_id=self.user_id,
            retriever=self.retriever,
            memory_store=self.memory_store,
        )
        self.history = ConversationManager(
            token_limit=self.token_limit,
            model_name=self.model_name,
        )

    def _build_system_prompt(self) -> str:
        """Load per-user memories at session start / each turn and inject into system prompt."""
        user_memory_block = self.memory_store.format_for_system_prompt(self.user_id)
        return (
            f"{SYSTEM_INSTRUCTIONS}\n"
            f"Default retrieval mode for `search_documents`: '{self.retrieval_mode}'.\n\n"
            f"=== ACTIVE USER PROFILE & LONG-TERM MEMORY ===\n{user_memory_block}"
        )

    def ask(self, user_message: str, max_steps: int = 5) -> AgentResponse:
        """Execute a full ReAct turn with tool calls, citations, and automatic compaction."""
        self.history.add_message("user", user_message)
        compaction: CompactionEvent | None = self.history.maybe_compact()

        tool_map = {fn.__name__: fn for fn in self.toolbox.as_callables()}
        tool_calls_used: list[str] = []
        observed_citations: list[str] = []

        contents: list[types.Content] = [
            types.Content(
                role="user",
                parts=[types.Part.from_text(text=self.history.render_history_text())],
            )
        ]

        config = types.GenerateContentConfig(
            system_instruction=self._build_system_prompt(),
            tools=self.toolbox.as_callables(),
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
            temperature=0.1,
        )

        final_text = ""
        for _ in range(max_steps):
            response = None
            for attempt in range(4):
                try:
                    response = self.client.models.generate_content(
                        model=self.model_name,
                        contents=contents,
                        config=config,
                    )
                    break
                except Exception as exc:
                    err_text = str(exc)
                    status_code = getattr(exc, "code", None)
                    is_transient = (
                        status_code in {429, 500, 502, 503, 504}
                        or any(k in err_text for k in ("503", "429", "UNAVAILABLE", "high demand"))
                    )
                    if is_transient and attempt < 3:
                        time.sleep(3 * (attempt + 1))
                        continue
                    raise
            assert response is not None

            candidate = response.candidates[0]
            contents.append(candidate.content)

            fn_calls = [
                part.function_call
                for part in candidate.content.parts
                if part.function_call is not None
            ]

            if not fn_calls:
                final_text = (response.text or "").strip()
                break

            fn_response_parts: list[types.Part] = []
            for call in fn_calls:
                fn_name = call.name
                fn_args = dict(call.args or {})
                if fn_name == "search_documents" and "mode" not in fn_args:
                    fn_args["mode"] = self.retrieval_mode

                tool_calls_used.append(fn_name)
                if fn_name in tool_map:
                    try:
                        output = tool_map[fn_name](**fn_args)
                    except Exception as exc:
                        output = {"status": "error", "message": f"Tool execution error: {exc}"}
                else:
                    output = {"status": "error", "message": f"Unknown tool: {fn_name}"}

                if isinstance(output, dict) and output.get("status") == "ok":
                    for item in output.get("results", []):
                        cite = f"{item['source_file']}, p. {item['page']}"
                        if cite not in observed_citations:
                            observed_citations.append(cite)

                fn_response_parts.append(
                    types.Part.from_function_response(
                        name=fn_name,
                        response={"result": output},
                    )
                )

            contents.append(types.Content(role="user", parts=fn_response_parts))

        if not final_text:
            final_text = "I cannot find information about that in the provided documents."

        self.history.add_message("assistant", final_text)

        lower_ans = final_text.lower()
        refusal_phrases = (
            "cannot find information",
            "do not contain",
            "does not contain",
            "not mentioned in the provided",
            "no information about",
            "not covered in the provided",
        )
        is_refused = any(p in lower_ans for p in refusal_phrases)

        compaction_dict = None
        if compaction is not None:
            compaction_dict = {
                "before_tokens": compaction.before_tokens,
                "after_tokens": compaction.after_tokens,
                "saved_tokens": compaction.saved_tokens,
                "reduction_pct": compaction.reduction_pct,
            }

        return AgentResponse(
            answer=final_text,
            citations=[] if is_refused else observed_citations,
            refused=is_refused,
            tool_calls_used=tool_calls_used,
            compaction_event=compaction_dict,
        )


def main() -> None:
    """Interactive CLI runner for quick terminal testing."""
    user_id = input("Enter user_id (default: khurram): ").strip() or "khurram"
    assistant = DocumentAssistant(user_id=user_id)
    print(f"\nLoaded session for '{user_id}'. Type 'exit' to quit.\n")

    while True:
        query = input("You: ").strip()
        if not query or query.lower() in {"exit", "quit"}:
            break
        res = assistant.ask(query)
        print(f"\nAssistant: {res.answer}")
        print(f"Tools: {res.tool_calls_used} | Citations: {res.citations} | Refused: {res.refused}\n")


if __name__ == "__main__":
    main()