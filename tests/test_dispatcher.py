from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Any

import httpx

from a2a_core.config import Settings
from a2a_core.contracts import Intent
from a2a_core.history import HistoryStore
from a2a_core.llm import LLMOutputError, LLMUnavailableError
from acquiring_agent import create_app as create_acquiring_app
from dispatcher_agent import create_app as create_dispatcher_app
from mock_api import app as mock_app
from tests.helpers import (
    AppRouterTransport,
    FakeLLM,
    collect_sse_json,
)

ANSWER_CHUNKS = (
    "Заявка №7777 находится в обработке. ",
    "Специалист назначен и будет на месте 28.12.2026 в 13:00.",
)


@asynccontextmanager
async def build_stack(
    settings: Settings,
    *,
    classifier: FakeLLM | None = None,
    answer: FakeLLM | None = None,
    store: HistoryStore | None = None,
):
    classifier = classifier or FakeLLM(intent=Intent.ACQUIRING)
    answer = answer or FakeLLM(chunks=ANSWER_CHUNKS)

    acquiring_router = AppRouterTransport(
        {"mock.test": httpx.ASGITransport(app=mock_app)}
    )
    acquiring_http = httpx.AsyncClient(transport=acquiring_router)
    acquiring_app = create_acquiring_app(
        settings, llm=answer, http_client=acquiring_http
    )
    dispatcher_router = AppRouterTransport(
        {
            "acquiring.test": httpx.ASGITransport(app=acquiring_app),
        }
    )
    dispatcher_http = httpx.AsyncClient(transport=dispatcher_router)
    store = store or HistoryStore(settings.history_db_path)
    dispatcher_app = create_dispatcher_app(
        settings,
        llm=classifier,
        http_client=dispatcher_http,
        store=store,
    )
    try:
        yield dispatcher_app, classifier, answer, store
    finally:
        await dispatcher_http.aclose()
        await acquiring_http.aclose()


async def stream_chat(
    app,
    message: str,
    session_id: str | None = None,
) -> tuple[int, list[tuple[str, dict[str, Any]]], str]:
    payload: dict[str, Any] = {"message": message}
    if session_id is not None:
        payload["session_id"] = session_id
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://dispatcher.test",
    ) as client, client.stream("POST", "/chat/stream", json=payload) as response:
        if response.status_code != 200:
            body = (await response.aread()).decode()
            return response.status_code, [], body
        events = await collect_sse_json(response.aiter_lines())
        return response.status_code, events, ""


async def fetch_history(app, session_id: str) -> tuple[int, dict[str, Any]]:
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://dispatcher.test",
    ) as client:
        response = await client.get(f"/sessions/{session_id}/history")
        return response.status_code, response.json()


async def test_default_scenario_streams_answer_persists_history(
    settings: Settings,
) -> None:
    classifier = FakeLLM(intent=Intent.ACQUIRING)
    answer = FakeLLM(chunks=ANSWER_CHUNKS)
    async with build_stack(
        settings, classifier=classifier, answer=answer
    ) as (app, classifier, answer, _store):
        status, events, error = await stream_chat(app, "У меня не работает эквайринг")
        assert status == 200, error

    names = [name for name, _ in events]
    assert names[0] == "meta"
    assert "handoff" in names
    assert names[-1] == "done"
    assert "error" not in names
    meta = events[0][1]
    session_id = meta["session_id"]
    trace_id = meta["traceId"]
    assert session_id and trace_id

    handoff = next(data for name, data in events if name == "handoff")
    assert handoff["session_id"] == session_id
    assert handoff["traceId"] == trace_id
    assert handoff["reason"] == (
        "Тема запроса — эквайринг, требуется проверка заявки №7777"
    )
    assert handoff["message"] == {
        "action": "check_acquiring_request",
        "request_number": "7777",
    }

    deltas = [data["text"] for name, data in events if name == "delta"]
    assert deltas == list(ANSWER_CHUNKS)
    done = events[-1][1]
    assert done["outcome"] == "completed"
    assert done["request_number"] == "7777"
    assert done["traceId"] == trace_id

    statuses = {data["stage"] for name, data in events if name == "status"}
    assert {"classifying", "handoff", "context_lookup", "generating"} <= statuses
    assert classifier.classify_calls
    assert answer.stream_calls
    assert "28.12.2026" in answer.stream_calls[0]["details"]
    assert answer.stream_calls[0]["user_query"] == "У меня не работает эквайринг"

    history_status, history = await fetch_history(app, session_id)
    assert history_status == 200
    assert [message["role"] for message in history["messages"]] == [
        "user",
        "assistant",
    ]
    assert history["messages"][1]["content"] == "".join(ANSWER_CHUNKS)
    assert history["messages"][1]["outcome"] == "completed"
    kinds = [event["kind"] for event in history["events"]]
    assert kinds[:3] == ["user_message", "intent", "handoff_sent"]
    assert kinds[-1] == "assistant_message"
    assistant_event = history["events"][-1]
    assert assistant_event["traceId"] == trace_id
    assert assistant_event["payload"]["context"]["attempts"] == 1
    # Отдельных событий на каждый токен нет.
    assert kinds.count("assistant_message") == 1


async def test_classifier_fallback_still_routes_to_acquiring(
    settings: Settings,
) -> None:
    classifier = FakeLLM(classify_error=LLMOutputError("невалидный JSON"))
    async with build_stack(settings, classifier=classifier) as (
        app,
        _classifier,
        _answer,
        _store,
    ):
        status, events, _ = await stream_chat(
            app, "У меня не работает эквайринг", "session-fallback"
        )
    assert status == 200
    assert events[-1][0] == "done"
    assert events[-1][1]["outcome"] == "completed"
    assert any(name == "handoff" for name, _ in events)
    _status, history = await fetch_history(app, "session-fallback")
    intent_event = next(
        event for event in history["events"] if event["kind"] == "intent"
    )
    assert intent_event["payload"]["source"] == "keyword_fallback"
    assert intent_event["payload"]["intent"] == "acquiring"


async def test_classifier_outage_is_technical_error_without_handoff(
    settings: Settings,
) -> None:
    classifier = FakeLLM(classify_error=LLMUnavailableError("нет связи"))
    async with build_stack(settings, classifier=classifier) as (
        app,
        _classifier,
        answer,
        _store,
    ):
        status, events, _ = await stream_chat(
            app, "У меня не работает эквайринг", "session-outage"
        )
    assert status == 200
    assert events[-1][0] == "error"
    assert events[-1][1]["code"] == "classifier_unavailable"
    assert not any(name == "handoff" for name, _ in events)
    assert answer.stream_calls == []
    _status, history = await fetch_history(app, "session-outage")
    assert any(event["kind"] == "error" for event in history["events"])
    assert not any(
        event["kind"] == "assistant_message" for event in history["events"]
    )


async def test_out_of_scope_message_gets_static_reply_without_handoff(
    settings: Settings,
) -> None:
    classifier = FakeLLM(intent=Intent.OTHER)
    async with build_stack(settings, classifier=classifier) as (
        app,
        _classifier,
        answer,
        _store,
    ):
        status, events, _ = await stream_chat(
            app, "Какая сегодня погода?", "session-other"
        )
    assert status == 200
    assert events[-1][0] == "done"
    done = events[-1][1]
    assert done["outcome"] == "out_of_scope"
    assert not any(name == "handoff" for name, _ in events)
    assert answer.stream_calls == []
    _status, history = await fetch_history(app, "session-other")
    assistant = next(
        message for message in history["messages"] if message["role"] == "assistant"
    )
    assert assistant["outcome"] == "out_of_scope"
    assert "только с вопросами по эквайрингу" in assistant["content"]


async def test_404_result_from_agent_is_a_business_outcome(
    settings: Settings,
) -> None:
    classifier = FakeLLM(intent=Intent.ACQUIRING)
    async with build_stack(settings, classifier=classifier) as (
        app,
        _classifier,
        answer,
        _store,
    ):
        status, events, _ = await stream_chat(
            app, "Проверьте заявку 0000", "session-404"
        )
    assert status == 200
    done = events[-1][1]
    assert events[-1][0] == "done"
    assert done["outcome"] == "not_found"
    answer_text = "".join(data["text"] for name, data in events if name == "delta")
    assert "не найдена" in answer_text
    assert answer.stream_calls == []
    assert any(name == "handoff" for name, _ in events)


async def test_500_result_from_agent_is_reported_as_context_unavailable(
    settings: Settings,
) -> None:
    classifier = FakeLLM(intent=Intent.ACQUIRING)
    async with build_stack(settings, classifier=classifier) as (
        app,
        _classifier,
        answer,
        _store,
    ):
        status, events, _ = await stream_chat(
            app, "Проверьте заявку 5000", "session-500"
        )
    assert status == 200
    done = events[-1][1]
    assert events[-1][0] == "done"
    assert done["outcome"] == "context_unavailable"
    answer_text = "".join(data["text"] for name, data in events if name == "delta")
    assert "недоступен" in answer_text
    assert answer.stream_calls == []
    _status, history = await fetch_history(app, "session-500")
    assistant = next(
        event for event in history["events"] if event["kind"] == "assistant_message"
    )
    assert assistant["payload"]["context"]["attempts"] == 3


async def test_history_context_and_previous_request_number_are_used(
    settings: Settings,
) -> None:
    settings = settings.model_copy(update={"default_request_number": None})
    classifier = FakeLLM(intent=Intent.ACQUIRING)
    async with build_stack(settings, classifier=classifier) as (
        app,
        classifier,
        answer,
        _store,
    ):
        _status, first_events, _ = await stream_chat(
            app,
            "У меня не работает эквайринг, заявка 7777",
            "session-continue",
        )
        _status2, second_events, _ = await stream_chat(
            app,
            "А когда будет специалист?",
            "session-continue",
        )

    first_handoff = next(data for name, data in first_events if name == "handoff")
    second_handoff = next(data for name, data in second_events if name == "handoff")
    assert first_handoff["message"]["request_number"] == "7777"
    assert second_handoff["message"]["request_number"] == "7777"
    assert "7777" in second_handoff["reason"]
    assert second_events[-1][0] == "done"
    assert second_events[-1][1]["outcome"] == "completed"

    assert len(classifier.classify_calls) == 2
    second_history = classifier.classify_calls[1][1]
    assert len(second_history) == 2
    assert second_history[0].role == "user"
    assert second_history[1].role == "assistant"
    assert len(answer.stream_calls) == 2
    second_context = answer.stream_calls[1]["conversation_context"]
    assert [turn.role for turn in second_context] == ["user", "assistant"]


async def test_missing_number_without_default_asks_for_clarification(
    settings: Settings,
) -> None:
    settings = settings.model_copy(update={"default_request_number": None})
    async with build_stack(settings) as (app, _classifier, _answer, _store):
        status, events, _ = await stream_chat(
            app, "Не работает эквайринг", "session-no-number"
        )
    assert status == 200
    assert events[-1][0] == "done"
    assert events[-1][1]["outcome"] == "clarification"
    assert not any(name == "handoff" for name, _ in events)
    answer_text = "".join(data["text"] for name, data in events if name == "delta")
    assert "номер заявки" in answer_text


async def test_multiple_numbers_require_clarification(settings: Settings) -> None:
    async with build_stack(settings) as (app, _classifier, _answer, _store):
        status, events, _ = await stream_chat(
            app, "Эквайринг не работает, заявки 7777 и 8888", "session-multi"
        )
    assert status == 200
    assert events[-1][0] == "done"
    assert events[-1][1]["outcome"] == "clarification"
    assert not any(name == "handoff" for name, _ in events)


async def test_unknown_session_history_returns_404(settings: Settings) -> None:
    async with build_stack(settings) as (app, _classifier, _answer, _store):
        status, _body = await fetch_history(app, "does-not-exist")
    assert status == 404


async def test_invalid_session_id_is_rejected(settings: Settings) -> None:
    async with build_stack(settings) as (app, _classifier, _answer, _store):
        status, events, _error = await stream_chat(
            app, "Не работает эквайринг", "bad id!!"
        )
    assert status == 422
    assert events == []
