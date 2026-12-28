"""Локальная история диалога в SQLite.

Единственный писатель — Диспетчер. Методы используют короткие транзакции и
открывают соединение на операцию, чтобы не удерживать блокировку во время
потоковой генерации ответа.
"""

from __future__ import annotations

import asyncio
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

import aiosqlite

from a2a_core.contracts import (
    ChatOutcome,
    ConversationTurn,
    HistoryEventRecord,
    HistoryMessageRecord,
    HistoryResponse,
    utc_now,
)

SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    session_id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    event_id TEXT NOT NULL UNIQUE,
    session_id TEXT NOT NULL REFERENCES sessions(session_id) ON DELETE CASCADE,
    trace_id TEXT NOT NULL,
    kind TEXT NOT NULL,
    actor TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_events_session_id
    ON events(session_id, id);
CREATE INDEX IF NOT EXISTS idx_events_trace_id
    ON events(trace_id);
"""


class SessionNotFoundError(KeyError):
    """Сессия ещё не создана или не существует."""


class HistoryStore:
    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self._initialized = False
        self._init_lock = asyncio.Lock()

    async def initialize(self) -> None:
        if self._initialized:
            return
        async with self._init_lock:
            if self._initialized:
                return
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            db = await self._connect()
            try:
                await db.execute("PRAGMA journal_mode=WAL")
                await db.execute("PRAGMA foreign_keys=ON")
                await db.execute("PRAGMA busy_timeout=5000")
                await db.executescript(SCHEMA)
                await db.commit()
            finally:
                await db.close()
            self._initialized = True

    async def _connect(self) -> aiosqlite.Connection:
        db = await aiosqlite.connect(self.db_path)
        db.row_factory = aiosqlite.Row
        await db.execute("PRAGMA foreign_keys=ON")
        await db.execute("PRAGMA busy_timeout=5000")
        return db

    async def append_event(
        self,
        *,
        session_id: str,
        trace_id: str,
        kind: str,
        actor: str,
        payload: dict[str, Any],
        event_id: str | None = None,
        created_at: datetime | None = None,
    ) -> bool:
        """Добавляет событие. Повтор с тем же event_id ничего не меняет."""

        await self.initialize()
        timestamp = (created_at or utc_now()).astimezone(UTC).isoformat()
        event_identifier = event_id or f"evt-{uuid4().hex}"
        payload_json = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))

        db = await self._connect()
        try:
            await db.execute("BEGIN IMMEDIATE")
            await db.execute(
                """
                INSERT INTO sessions (session_id, created_at, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(session_id) DO UPDATE SET updated_at = excluded.updated_at
                """,
                (session_id, timestamp, timestamp),
            )
            cursor = await db.execute(
                """
                INSERT OR IGNORE INTO events
                    (event_id, session_id, trace_id, kind, actor, payload_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    event_identifier,
                    session_id,
                    trace_id,
                    kind,
                    actor,
                    payload_json,
                    timestamp,
                ),
            )
            inserted = cursor.rowcount > 0
            await db.commit()
            return inserted
        except Exception:
            await db.rollback()
            raise
        finally:
            await db.close()

    async def get_recent_messages(
        self,
        session_id: str,
        *,
        max_turns: int,
        max_chars: int,
    ) -> list[ConversationTurn]:
        """Последние реплики для промпта и передачи контекста.

        Служебные события и технические ошибки в выборку не попадают.
        """

        if max_turns <= 0 or max_chars <= 0:
            return []
        await self.initialize()
        db = await self._connect()
        try:
            cursor = await db.execute(
                """
                SELECT kind, payload_json
                FROM events
                WHERE session_id = ?
                  AND kind IN ('user_message', 'assistant_message')
                ORDER BY id DESC
                LIMIT ?
                """,
                (session_id, max_turns * 2),
            )
            rows = await cursor.fetchall()
        finally:
            await db.close()

        messages: list[ConversationTurn] = []
        for row in rows:
            payload = _load_payload(row["payload_json"])
            content = payload.get("content")
            if not isinstance(content, str) or not content:
                continue
            role = "user" if row["kind"] == "user_message" else "assistant"
            messages.append(ConversationTurn(role=role, content=content))

        messages.reverse()
        return _trim_to_budget(messages, max_chars)

    async def get_last_request_number(self, session_id: str) -> str | None:
        await self.initialize()
        db = await self._connect()
        try:
            cursor = await db.execute(
                """
                SELECT payload_json
                FROM events
                WHERE session_id = ? AND kind = 'handoff_sent'
                ORDER BY id DESC
                LIMIT 1
                """,
                (session_id,),
            )
            row = await cursor.fetchone()
        finally:
            await db.close()
        if row is None:
            return None
        payload = _load_payload(row["payload_json"])
        message = payload.get("message")
        if not isinstance(message, dict):
            return None
        number = message.get("request_number")
        return number if isinstance(number, str) and number.isdigit() else None

    async def get_history(self, session_id: str, *, limit: int = 200) -> HistoryResponse:
        await self.initialize()
        db = await self._connect()
        try:
            session_cursor = await db.execute(
                "SELECT 1 FROM sessions WHERE session_id = ?", (session_id,)
            )
            if await session_cursor.fetchone() is None:
                raise SessionNotFoundError(session_id)
            cursor = await db.execute(
                """
                SELECT id, event_id, session_id, trace_id, kind, actor,
                       payload_json, created_at
                FROM events
                WHERE session_id = ?
                ORDER BY id DESC
                LIMIT ?
                """,
                (session_id, limit),
            )
            rows = await cursor.fetchall()
        finally:
            await db.close()

        events: list[HistoryEventRecord] = []
        messages: list[HistoryMessageRecord] = []
        for row in reversed(rows):
            payload = _load_payload(row["payload_json"])
            created_at = datetime.fromisoformat(row["created_at"])
            events.append(
                HistoryEventRecord(
                    id=row["id"],
                    event_id=row["event_id"],
                    session_id=row["session_id"],
                    traceId=row["trace_id"],
                    kind=row["kind"],
                    actor=row["actor"],
                    payload=payload,
                    created_at=created_at,
                )
            )
            if row["kind"] == "user_message":
                messages.append(
                    HistoryMessageRecord(
                        role="user",
                        content=str(payload.get("content", "")),
                        traceId=row["trace_id"],
                        created_at=created_at,
                    )
                )
            elif row["kind"] == "assistant_message":
                raw_outcome = payload.get("outcome")
                try:
                    outcome = ChatOutcome(raw_outcome) if raw_outcome else None
                except ValueError:
                    outcome = None
                messages.append(
                    HistoryMessageRecord(
                        role="assistant",
                        content=str(payload.get("content", "")),
                        outcome=outcome,
                        traceId=row["trace_id"],
                        created_at=created_at,
                    )
                )

        return HistoryResponse(
            session_id=session_id,
            messages=messages,
            events=events,
        )

    async def get_events(self, session_id: str) -> list[HistoryEventRecord]:
        history = await self.get_history(session_id, limit=1000)
        return history.events


def _load_payload(raw: str) -> dict[str, Any]:
    value = json.loads(raw)
    return value if isinstance(value, dict) else {}


def _trim_to_budget(
    messages: list[ConversationTurn],
    max_chars: int,
) -> list[ConversationTurn]:
    selected: list[ConversationTurn] = []
    remaining = max_chars
    for message in reversed(messages):
        content = message.content
        if len(content) <= remaining:
            selected.append(message)
            remaining -= len(content)
        else:
            if not selected and remaining > 0:
                selected.append(
                    message.model_copy(update={"content": content[:remaining]})
                )
            break
    selected.reverse()
    return selected
