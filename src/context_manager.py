"""Short-term conversation memory with token counting and history compaction."""

import os
from dataclasses import dataclass, field
from typing import Any

from dotenv import load_dotenv
from google import genai

load_dotenv()


@dataclass
class CompactionEvent:
    """Records exact before/after token measurements when history is compacted."""

    before_tokens: int
    after_tokens: int
    turns_summarized: int

    @property
    def saved_tokens(self) -> int:
        return max(0, self.before_tokens - self.after_tokens)

    @property
    def reduction_pct(self) -> float:
        if self.before_tokens <= 0:
            return 0.0
        return round((self.saved_tokens / self.before_tokens) * 100.0, 1)


@dataclass
class ConversationManager:
    """Tracks chat history, measures token usage, and compacts old turns on budget overflow."""

    token_limit: int = field(
        default_factory=lambda: int(os.getenv("COMPACTION_TOKEN_LIMIT", "2500"))
    )
    keep_recent_messages: int = 4
    model_name: str = field(
        default_factory=lambda: os.getenv("CHAT_MODEL", "gemini-3.5-flash-lite")
    )
    messages: list[dict[str, str]] = field(default_factory=list)
    running_summary: str = ""
    compaction_logs: list[CompactionEvent] = field(default_factory=list)

    def __post_init__(self) -> None:
        api_key = os.getenv("GEMINI_API_KEY")
        self.client = genai.Client(api_key=api_key) if api_key else None

    def add_message(self, role: str, content: str) -> None:
        """Append a user or assistant turn to active short-term memory."""
        self.messages.append({"role": role, "content": content.strip()})

    def render_history_text(self) -> str:
        """Render running summary + recent verbatim messages as a single text block."""
        parts: list[str] = []
        if self.running_summary:
            parts.append(f"[Compacted Earlier Conversation Summary]\n{self.running_summary}")
        for msg in self.messages:
            parts.append(f"{msg['role'].upper()}: {msg['content']}")
        return "\n\n".join(parts)

    def count_tokens(self, text: str | None = None) -> int:
        """Measure exact token count via Gemini API with a 4-chars/token fallback."""
        payload = self.render_history_text() if text is None else text
        if not payload.strip():
            return 0

        if self.client is not None:
            try:
                res = self.client.models.count_tokens(
                    model=self.model_name,
                    contents=payload,
                )
                if res.total_tokens is not None:
                    return int(res.total_tokens)
            except Exception:
                pass

        return max(1, len(payload) // 4)

    def maybe_compact(self) -> CompactionEvent | None:
        """Compact older messages into a summary if current history exceeds token_limit."""
        before_tokens = self.count_tokens()
        if before_tokens <= self.token_limit or len(self.messages) <= self.keep_recent_messages:
            return None

        to_summarize = self.messages[: -self.keep_recent_messages]
        recent_kept = self.messages[-self.keep_recent_messages :]

        transcript = "\n".join(f"{m['role'].upper()}: {m['content']}" for m in to_summarize)
        prompt = (
            "Summarize the conversation turns below into concise bullet points preserving all "
            "user facts, document citations, IDs, numbers, and open questions. Do not invent facts.\n\n"
            f"Previous summary:\n{self.running_summary or 'None'}\n\n"
            f"New turns to fold in:\n{transcript}"
        )

        new_summary = ""
        if self.client is not None:
            try:
                response = self.client.models.generate_content(
                    model=self.model_name,
                    contents=prompt,
                )
                new_summary = (response.text or "").strip()
            except Exception:
                new_summary = ""

        if not new_summary:
            # Compact deterministic fallback: keep only first 45 chars of up to 4 turns
            snippets = [f"- {m['role']}: {m['content'][:45]}..." for m in to_summarize[:4]]
            new_summary = "\n".join(snippets)

        self.running_summary = new_summary
        self.messages = recent_kept
        after_tokens = self.count_tokens()

        event = CompactionEvent(
            before_tokens=before_tokens,
            after_tokens=after_tokens,
            turns_summarized=len(to_summarize),
        )
        self.compaction_logs.append(event)
        print(
            f"[COMPACTION] Before: {event.before_tokens} tokens -> "
            f"After: {event.after_tokens} tokens "
            f"(Saved {event.saved_tokens} tokens / {event.reduction_pct}%)"
        )
        return event

    def stats(self) -> dict[str, Any]:
        """Return current token budget stats for CLI/UI display."""
        current = self.count_tokens()
        return {
            "current_tokens": current,
            "token_limit": self.token_limit,
            "active_messages": len(self.messages),
            "compactions_triggered": len(self.compaction_logs),
            "last_compaction": self.compaction_logs[-1] if self.compaction_logs else None,
        }