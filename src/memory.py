"""Per-user long-term memory backed by SQLite."""

import os
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path


@dataclass
class MemoryRecord:
    """Represents a single stored user fact or preference."""

    id: int
    user_id: str
    category: str
    fact: str
    updated_at: str


class UserMemoryStore:
    """Manages persistent per-user facts in SQLite."""

    def __init__(self, db_path: str | None = None) -> None:
        self.db_path = db_path or os.getenv("MEMORY_DB_PATH", "memory.db")
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS user_memories (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id TEXT NOT NULL,
                    category TEXT NOT NULL DEFAULT 'general',
                    fact TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_user_memories_uid ON user_memories(user_id)"
            )

    def save_memory(self, user_id: str, fact: str, category: str = "general") -> MemoryRecord:
        """Insert a new memory or update an identical existing entry for user_id."""
        clean_uid = user_id.strip().lower()
        clean_fact = fact.strip()
        clean_cat = category.strip().lower() or "general"
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")

        with self._connect() as conn:
            existing = conn.execute(
                "SELECT id FROM user_memories WHERE user_id = ? AND LOWER(fact) = LOWER(?)",
                (clean_uid, clean_fact),
            ).fetchone()

            if existing:
                mem_id = int(existing["id"])
                conn.execute(
                    "UPDATE user_memories SET category = ?, updated_at = ? WHERE id = ?",
                    (clean_cat, now, mem_id),
                )
            else:
                cursor = conn.execute(
                    """
                    INSERT INTO user_memories (user_id, category, fact, updated_at)
                    VALUES (?, ?, ?, ?)
                    """,
                    (clean_uid, clean_cat, clean_fact, now),
                )
                mem_id = int(cursor.lastrowid)

        return MemoryRecord(
            id=mem_id,
            user_id=clean_uid,
            category=clean_cat,
            fact=clean_fact,
            updated_at=now,
        )

    def list_memories(self, user_id: str, limit: int = 20) -> list[MemoryRecord]:
        """Load all saved memories for a user at session start."""
        clean_uid = user_id.strip().lower()
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, user_id, category, fact, updated_at
                FROM user_memories
                WHERE user_id = ?
                ORDER BY id DESC
                LIMIT ?
                """,
                (clean_uid, limit),
            ).fetchall()

        return [
            MemoryRecord(
                id=int(r["id"]),
                user_id=str(r["user_id"]),
                category=str(r["category"]),
                fact=str(r["fact"]),
                updated_at=str(r["updated_at"]),
            )
            for r in rows
        ]

    def search_memories(self, user_id: str, keyword: str, limit: int = 10) -> list[MemoryRecord]:
        """Search a user's stored memories by keyword."""
        clean_uid = user_id.strip().lower()
        pattern = f"%{keyword.strip()}%"
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, user_id, category, fact, updated_at
                FROM user_memories
                WHERE user_id = ? AND (fact LIKE ? OR category LIKE ?)
                ORDER BY id DESC
                LIMIT ?
                """,
                (clean_uid, pattern, pattern, limit),
            ).fetchall()

        return [
            MemoryRecord(
                id=int(r["id"]),
                user_id=str(r["user_id"]),
                category=str(r["category"]),
                fact=str(r["fact"]),
                updated_at=str(r["updated_at"]),
            )
            for r in rows
        ]

    def delete_memory(self, user_id: str, memory_id: int) -> bool:
        """Delete a specific memory ID owned by user_id."""
        clean_uid = user_id.strip().lower()
        with self._connect() as conn:
            cursor = conn.execute(
                "DELETE FROM user_memories WHERE user_id = ? AND id = ?",
                (clean_uid, memory_id),
            )
            return cursor.rowcount > 0

    def format_for_system_prompt(self, user_id: str) -> str:
        """Format a user's stored memories as a compact system prompt block."""
        memories = self.list_memories(user_id)
        if not memories:
            return f"No prior saved memories for user '{user_id}'."

        lines = [f"Saved Long-Term Memory for user '{user_id}':"]
        for m in memories:
            lines.append(f"- [ID:{m.id} | {m.category}] {m.fact}")
        return "\n".join(lines)