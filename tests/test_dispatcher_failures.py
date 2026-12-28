from __future__ import annotations

import json
from uuid import UUID

import httpx
import pytest

from a2a_core.config import Settings
from a2a_core.contracts import Intent
from a2a_core.history import HistoryStore
from a2a_core.sse import encode_sse
from dispatcher_agent import create_app as create_dispatcher_app
from tests.helpers import FakeLLM, collect_sse_json

RESPONSE_MESSAGE_ID = UUID("33333333-3333-4333-8333-333333333333")


def _correlation(handoff: dict) -> dict:
    return {
        "message_id": str(RESPONSE_MESSAGE_ID),
        "reply_to": handoff["message_id"],
        "session_id": handoff["session_id"],
        "traceId": handoff["traceId"],
    }


async def _send(app, message: str, session_id: str) -> list[tuple[str, dict]]:
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://dispatcher.test",
    ) as client, client.stream(
        "POST",
        "/chat/stream",
        json={"message": message, "session_id": session_id},
    ) as response:
        assert response.status_code == 200
        return await collect_sse_json(response.aiter_lines())


@pytest.mark.parametrize(
    ("handler", "expected_code"),
    [
        (
            lambda request: (_ for _ in ()).throw(
                httpx.ConnectError("agent is down", request=request)
            ),
            "agent_unavailable",
        ),
        (
            lambda request: httpx.Response(422, json={"detail": "bad handoff"}),
            "agent_rejected",
        ),
    ],
)
async def test_a2a_transport_failures_become_terminal_errors(
    settings: Settings,
    handler,
    expected_code: str,
) -> None:
    store = HistoryStore(settings.history_db_path)
    llm = FakeLLM(intent=Intent.ACQUIRING, chunks=("не используется",))
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(handler)
    ) as http_client:
        app = create_dispatcher_app(
            settings, llm=llm, http_client=http_client, store=store
        )
        events = await _send(app, "Не работает эквайринг", "session-transport")
    assert events[-1][0] == "error"
    assert events[-1][1]["code"] == expected_code
    assert not any(name == "handoff" and False for name, _ in events)
    history = await store.get_history("session-transport")
    assert any(event.kind == "error" for event in history.events)
    assert not any(
        event.kind == "assistant_message" for event in history.events
    )


async def test_agent_error_after_tokens_saves_partial_answer(
    settings: Settings,
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        handoff = json.loads(request.content)
        correlation = _correlation(handoff)
        accepted = {
            "protocol": "a2a-handoff/1.0",
            "type": "accepted",
            **correlation,
        }
        delta = {
            "protocol": "a2a-handoff/1.0",
            "type": "delta",
            **correlation,
            "text": "Частичный ответ",
        }
        error = {
            "protocol": "a2a-handoff/1.0",
            "type": "error",
            **correlation,
            "code": "stream_failed",
            "message": "Поток прервался",
            "retryable": True,
        }
        body = "".join(
            encode_sse(event["type"], event)
            for event in (accepted, delta, error)
        )
        return httpx.Response(
            200,
            content=body.encode(),
            headers={"content-type": "text/event-stream"},
        )

    store = HistoryStore(settings.history_db_path)
    llm = FakeLLM(intent=Intent.ACQUIRING)
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(handler)
    ) as http_client:
        app = create_dispatcher_app(
            settings, llm=llm, http_client=http_client, store=store
        )
        events = await _send(app, "Не работает эквайринг", "session-partial")

    assert events[-1][0] == "error"
    assert events[-1][1]["code"] == "stream_failed"
    assert any(
        name == "delta" and data["text"] == "Частичный ответ"
        for name, data in events
    )
    history = await store.get_history("session-partial")
    partial = next(
        event
        for event in history.events
        if event.kind == "assistant_message_partial"
    )
    assert partial.payload == {
        "content": "Частичный ответ",
        "status": "interrupted",
    }
    assert not any(
        event.kind == "assistant_message" for event in history.events
    )
