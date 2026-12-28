from __future__ import annotations

from collections.abc import AsyncIterator, Mapping
from typing import Any

import httpx

from a2a_core.contracts import Intent


class FakeLLM:
    def __init__(
        self,
        *,
        intent: Intent | None = Intent.ACQUIRING,
        chunks: tuple[object, ...] = ("Готово.",),
        classify_error: Exception | None = None,
        stream_label: str = "fake",
    ) -> None:
        self.intent = intent
        self.chunks = chunks
        self.classify_error = classify_error
        self.stream_label = stream_label
        self.classify_calls: list[tuple[str, list[Any]]] = []
        self.stream_calls: list[dict[str, Any]] = []
        self.closed = False

    async def classify_intent(self, message: str, history: list[Any]) -> Intent:
        self.classify_calls.append((message, list(history)))
        if self.classify_error is not None:
            raise self.classify_error
        if self.intent is None:
            raise AssertionError("FakeLLM.intent не задан")
        return self.intent

    async def stream_answer(
        self,
        *,
        details: str,
        user_query: str,
        conversation_context: list[Any],
    ) -> AsyncIterator[str]:
        self.stream_calls.append(
            {
                "details": details,
                "user_query": user_query,
                "conversation_context": list(conversation_context),
            }
        )
        for chunk in self.chunks:
            if isinstance(chunk, BaseException):
                raise chunk
            yield str(chunk)

    async def close(self) -> None:
        self.closed = True


class AppRouterTransport(httpx.AsyncBaseTransport):
    """Маршрутизирует исходящие HTTP-запросы к ASGI-приложениям по host."""

    def __init__(self, routes: Mapping[str, httpx.AsyncBaseTransport]) -> None:
        self.routes = dict(routes)

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        host = request.url.host
        transport = self.routes.get(host)
        if transport is None:
            raise httpx.ConnectError(
                f"Нет тестового маршрута для хоста {host}",
                request=request,
            )
        return await transport.handle_async_request(request)


def make_handoff_payload(
    *,
    request_number: str = "7777",
    session_id: str = "session-test",
    trace_id: str = "trace-test-1",
    message_id: str = "11111111-1111-4111-8111-111111111111",
    user_query: str = "У меня не работает эквайринг",
) -> dict[str, Any]:
    return {
        "protocol": "a2a-handoff/1.0",
        "type": "handoff",
        "message_id": message_id,
        "sender": "dispatcher",
        "recipient": "acquiring_agent",
        "session_id": session_id,
        "traceId": trace_id,
        "reason": f"Тема запроса — эквайринг, требуется проверка заявки №{request_number}",
        "message": {
            "action": "check_acquiring_request",
            "request_number": request_number,
        },
        "user_query": user_query,
        "conversation_context": [],
    }


async def collect_sse_json(lines: AsyncIterator[str]) -> list[tuple[str, Any]]:
    from a2a_core.sse import aiter_sse, decode_sse_json

    events: list[tuple[str, Any]] = []
    async for event in aiter_sse(lines):
        events.append((event.event, decode_sse_json(event)))
    return events
