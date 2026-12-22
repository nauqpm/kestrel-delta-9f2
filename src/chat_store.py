"""SQLite-backed conversation history and feedback store (stdlib only)."""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

DEFAULT_CHAT_DB_PATH = Path("./state/chat_history.db")


def _utc_iso(ts_ms: int) -> str:
    return datetime.fromtimestamp(ts_ms / 1000.0, tz=UTC).isoformat().replace("+00:00", "Z")


def _format_last_activity(ts_ms: int) -> str:
    dt = datetime.fromtimestamp(ts_ms / 1000.0)
    return f"Last activity: {dt.strftime('%m/%d/%Y, %I:%M:%S %p')}"


def _truncate_subject(text: str, max_len: int = 60) -> str:
    clean = " ".join(text.split()).strip()
    if not clean:
        return "New conversation"
    if len(clean) <= max_len:
        return clean
    return clean[: max_len - 1].rstrip() + "…"


class ChatStore:
    """Thread-safe SQLite persistence for chat conversations, messages, and feedback."""

    def __init__(self, db_path: Path | str = DEFAULT_CHAT_DB_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._lock, self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS conversations (
                    id TEXT PRIMARY KEY,
                    subject TEXT NOT NULL,
                    created_at INTEGER NOT NULL,
                    updated_at INTEGER NOT NULL
                );

                CREATE TABLE IF NOT EXISTS messages (
                    id TEXT PRIMARY KEY,
                    conversation_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    sources_json TEXT,
                    images_json TEXT,
                    created_at INTEGER NOT NULL,
                    FOREIGN KEY (conversation_id) REFERENCES conversations(id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_messages_conv_created
                    ON messages(conversation_id, created_at);

                CREATE TABLE IF NOT EXISTS feedback (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    message_id TEXT NOT NULL,
                    score INTEGER NOT NULL,
                    comment TEXT,
                    created_at INTEGER NOT NULL
                );
                """
            )

    def count_conversations(self) -> int:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT COUNT(*) AS cnt FROM conversations").fetchone()
            return int(row["cnt"]) if row else 0

    def upsert_conversation(
        self,
        conversation_id: str,
        subject_source: str,
        timestamp_ms: int | None = None,
    ) -> None:
        ts = timestamp_ms if timestamp_ms is not None else int(time.time() * 1000)
        subject = _truncate_subject(subject_source)
        with self._lock, self._connect() as conn:
            existing = conn.execute(
                "SELECT id FROM conversations WHERE id = ?",
                (conversation_id,),
            ).fetchone()
            if existing:
                conn.execute(
                    "UPDATE conversations SET updated_at = ? WHERE id = ?",
                    (ts, conversation_id),
                )
            else:
                conn.execute(
                    """
                    INSERT INTO conversations (id, subject, created_at, updated_at)
                    VALUES (?, ?, ?, ?)
                    """,
                    (conversation_id, subject, ts, ts),
                )

    def append_message(
        self,
        conversation_id: str,
        message_id: str,
        role: str,
        content: str,
        *,
        sources: list[dict[str, Any]] | None = None,
        images: list[dict[str, Any]] | None = None,
        created_at: int | None = None,
    ) -> None:
        ts = created_at if created_at is not None else int(time.time() * 1000)
        sources_json = json.dumps(sources, ensure_ascii=False) if sources else None
        images_json = json.dumps(images, ensure_ascii=False) if images else None
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO messages
                    (id, conversation_id, role, content, sources_json, images_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (message_id, conversation_id, role, content, sources_json, images_json, ts),
            )
            conn.execute(
                "UPDATE conversations SET updated_at = ? WHERE id = ?",
                (ts, conversation_id),
            )

    def list_conversations(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                """
                SELECT
                    c.id,
                    c.subject,
                    c.created_at,
                    c.updated_at,
                    COUNT(m.id) AS message_count
                FROM conversations c
                LEFT JOIN messages m ON m.conversation_id = c.id
                GROUP BY c.id
                ORDER BY c.updated_at DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()

        return [
            {
                "threadId": row["id"],
                "subject": row["subject"],
                "lastMessagePreview": _format_last_activity(int(row["updated_at"])),
                "messageCount": int(row["message_count"]),
                "createdAt": _utc_iso(int(row["created_at"])),
                "updatedAt": _utc_iso(int(row["updated_at"])),
            }
            for row in rows
        ]

    def get_conversation(self, conversation_id: str) -> dict[str, Any] | None:
        with self._lock, self._connect() as conn:
            conv = conn.execute(
                "SELECT id, subject, created_at, updated_at FROM conversations WHERE id = ?",
                (conversation_id,),
            ).fetchone()
            if not conv:
                return None

            msg_rows = conn.execute(
                """
                SELECT id, role, content, sources_json, images_json, created_at
                FROM messages
                WHERE conversation_id = ?
                ORDER BY created_at ASC, rowid ASC
                """,
                (conversation_id,),
            ).fetchall()

        messages: list[dict[str, Any]] = []
        for row in msg_rows:
            item: dict[str, Any] = {
                "id": row["id"],
                "role": row["role"],
                "content": row["content"],
                "createdAt": int(row["created_at"]),
            }
            if row["sources_json"]:
                item["sources"] = json.loads(row["sources_json"])
            if row["images_json"]:
                item["images"] = json.loads(row["images_json"])
            messages.append(item)

        return {
            "threadId": conv["id"],
            "subject": conv["subject"],
            "createdAt": _utc_iso(int(conv["created_at"])),
            "updatedAt": _utc_iso(int(conv["updated_at"])),
            "messages": messages,
        }

    def delete_conversation(self, conversation_id: str) -> bool:
        with self._lock, self._connect() as conn:
            cur = conn.execute(
                "DELETE FROM conversations WHERE id = ?",
                (conversation_id,),
            )
            return cur.rowcount > 0

    def save_feedback(
        self,
        message_id: str,
        score: int,
        comment: str | None = None,
        created_at: int | None = None,
    ) -> dict[str, Any]:
        ts = created_at if created_at is not None else int(time.time() * 1000)
        with self._lock, self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO feedback (message_id, score, comment, created_at)
                VALUES (?, ?, ?, ?)
                """,
                (message_id, score, comment, ts),
            )
            row_id = cur.lastrowid
        return {
            "id": row_id,
            "messageId": message_id,
            "score": score,
            "comment": comment,
            "createdAt": ts,
        }

    def list_feedback(self, message_id: str | None = None) -> list[dict[str, Any]]:
        with self._lock, self._connect() as conn:
            if message_id:
                rows = conn.execute(
                    "SELECT id, message_id, score, comment, created_at FROM feedback WHERE message_id = ? ORDER BY id ASC",
                    (message_id,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT id, message_id, score, comment, created_at FROM feedback ORDER BY id ASC"
                ).fetchall()
        return [
            {
                "id": int(r["id"]),
                "messageId": r["message_id"],
                "score": int(r["score"]),
                "comment": r["comment"],
                "createdAt": int(r["created_at"]),
            }
            for r in rows
        ]
