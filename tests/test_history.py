from __future__ import annotations

from pathlib import Path

import pytest

from a2a_core.contracts import ConversationTurn
from a2a_core.history import HistoryStore, SessionNotFoundError


async def _seed(store: HistoryStore, session_id: str) -> None:
    await store.append_event(
        session_id=session_id,
        trace_id="trace-1",
        kind="user_message",
        actor="client",
        payload={"content": "Заявка 7777", "role": "user"},
    )
    await store.append_event(
        session_id=session_id,
        trace_id="trace-1",
        kind="intent",
        actor="dispatcher",
        payload={"intent": "acquiring", "source": "llm"},
    )
    await store.append_event(
        session_id=session_id,
        trace_id="trace-1",
        kind="handoff_sent",
        actor="dispatcher",
        payload={
            "message": {
                "action": "check_acquiring_request",
                "request_number": "7777",
            },
            "reason": "Тема запроса — эквайринг",
        },
    )
    await store.append_event(
        session_id=session_id,
        trace_id="trace-1",
        kind="assistant_message",
        actor="acquiring_agent",
        payload={
            "content": "Заявка в обработке.",
            "outcome": "completed",
            "request_number": "7777",
        },
    )
    await store.append_event(
        session_id=session_id,
        trace_id="trace-1",
        kind="error",
        actor="dispatcher",
        payload={"code": "some_error", "message": "Сбой", "retryable": False},
    )


async def test_history_is_ordered_and_roles_are_correct(tmp_path: Path) -> None:
    store = HistoryStore(tmp_path / "history.sqlite3")
    await _seed(store, "session-1")

    recent = await store.get_recent_messages(
        "session-1", max_turns=5, max_chars=10_000
    )
    assert recent == [
        ConversationTurn(role="user", content="Заявка 7777"),
        ConversationTurn(role="assistant", content="Заявка в обработке."),
    ]

    history = await store.get_history("session-1")
    assert history.session_id == "session-1"
    assert [event.kind for event in history.events] == [
        "user_message",
        "intent",
        "handoff_sent",
        "assistant_message",
        "error",
    ]
    assert [message.role for message in history.messages] == ["user", "assistant"]
    assert history.messages[1].outcome == "completed"
    assert history.events[0].trace_id == "trace-1"
    assert await store.get_last_request_number("session-1") == "7777"


async def test_history_is_persisted_across_store_instances(tmp_path: Path) -> None:
    path = tmp_path / "history.sqlite3"
    first = HistoryStore(path)
    await _seed(first, "session-1")
    second = HistoryStore(path)
    history = await second.get_history("session-1")
    assert len(history.events) == 5


async def test_sessions_are_isolated(tmp_path: Path) -> None:
    store = HistoryStore(tmp_path / "history.sqlite3")
    await _seed(store, "session-1")
    await store.append_event(
        session_id="session-2",
        trace_id="trace-2",
        kind="user_message",
        actor="client",
        payload={"content": "Другой запрос"},
    )
    first = await store.get_recent_messages("session-1", max_turns=5, max_chars=10_000)
    second = await store.get_recent_messages("session-2", max_turns=5, max_chars=10_000)
    assert all("Другой запрос" not in item.content for item in first)
    assert second == [ConversationTurn(role="user", content="Другой запрос")]
    with pytest.raises(SessionNotFoundError):
        await store.get_history("missing")


async def test_history_budget_truncates_from_the_end(tmp_path: Path) -> None:
    store = HistoryStore(tmp_path / "history.sqlite3")
    for content in ("a" * 10, "b" * 10, "c" * 10):
        await store.append_event(
            session_id="session-1",
            trace_id="trace-1",
            kind="user_message",
            actor="client",
            payload={"content": content},
        )
    messages = await store.get_recent_messages(
        "session-1", max_turns=5, max_chars=15
    )
    assert [message.content for message in messages] == ["c" * 10]


async def test_duplicate_event_id_is_ignored(tmp_path: Path) -> None:
    store = HistoryStore(tmp_path / "history.sqlite3")
    await store.append_event(
        session_id="session-1",
        trace_id="trace-1",
        kind="user_message",
        actor="client",
        payload={"content": "one"},
        event_id="fixed-event",
    )
    inserted = await store.append_event(
        session_id="session-1",
        trace_id="trace-1",
        kind="user_message",
        actor="client",
        payload={"content": "two"},
        event_id="fixed-event",
    )
    assert inserted is False
    history = await store.get_history("session-1")
    assert len(history.events) == 1
    assert history.events[0].payload["content"] == "one"
