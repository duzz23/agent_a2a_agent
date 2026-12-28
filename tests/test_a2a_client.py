from __future__ import annotations

from uuid import UUID

import httpx
import pytest

from a2a_core.a2a_client import A2AClientError, stream_handoff_events
from a2a_core.config import Settings
from a2a_core.contracts import (
    A2AAccepted,
    A2ADelta,
    A2AProgress,
    A2AResult,
    ContextInfo,
    ContextStatus,
    HandoffRequest,
    Outcome,
    ProgressStage,
)
from a2a_core.sse import encode_sse

RESPONSE_MESSAGE_ID = UUID("22222222-2222-4222-8222-222222222222")


def _handoff() -> HandoffRequest:
    return HandoffRequest(
        message_id=UUID("11111111-1111-4111-8111-111111111111"),
        session_id="session-test",
        traceId="trace-test-1",
        reason="Тема запроса — эквайринг, требуется проверка заявки №7777",
        message={"action": "check_acquiring_request", "request_number": "7777"},
    )


def _correlation(handoff: HandoffRequest, *, trace_id: str | None = None) -> dict:
    return {
        "message_id": RESPONSE_MESSAGE_ID,
        "reply_to": handoff.message_id,
        "session_id": handoff.session_id,
        "traceId": trace_id or handoff.trace_id,
    }


def _accepted(handoff: HandoffRequest) -> A2AAccepted:
    return A2AAccepted(**_correlation(handoff))


def _valid_events(handoff: HandoffRequest) -> list:
    correlation = _correlation(handoff)
    return [
        _accepted(handoff),
        A2AProgress(
            **correlation,
            stage=ProgressStage.GENERATING,
        ),
        A2ADelta(**correlation, text="Ответ"),
        A2AResult(
            **correlation,
            outcome=Outcome.COMPLETED,
            answer="Ответ",
            context=ContextInfo(
                status=ContextStatus.SUCCESS,
                attempts=1,
                request_number="7777",
                api_request_id="req-1",
            ),
        ),
    ]


def _sse_body(events: list) -> bytes:
    return "".join(
        encode_sse(event.type, event) for event in events
    ).encode("utf-8")


def _transport(body: bytes, *, status: int = 200, content_type: str = "text/event-stream"):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            status,
            content=body,
            headers={"content-type": content_type},
        )

    return httpx.MockTransport(handler)


async def _consume(settings: Settings, handoff: HandoffRequest, transport) -> list:
    async with httpx.AsyncClient(transport=transport) as client:
        return [
            event
            async for event in stream_handoff_events(client, settings, handoff)
        ]


async def test_valid_a2a_stream_is_parsed(settings: Settings) -> None:
    handoff = _handoff()
    events = await _consume(
        settings,
        handoff,
        _transport(_sse_body(_valid_events(handoff))),
    )
    assert [event.type for event in events] == [
        "accepted",
        "progress",
        "delta",
        "result",
    ]
    assert isinstance(events[-1], A2AResult)
    assert events[-1].answer == "Ответ"


async def test_stream_without_terminal_event_is_invalid(settings: Settings) -> None:
    handoff = _handoff()
    with pytest.raises(A2AClientError) as raised:
        await _consume(
            settings,
            handoff,
            _transport(_sse_body([_accepted(handoff)])),
        )
    assert raised.value.code == "invalid_agent_stream"


async def test_stream_must_start_with_accepted(settings: Settings) -> None:
    handoff = _handoff()
    event = A2ADelta(**_correlation(handoff), text="Ответ")
    with pytest.raises(A2AClientError) as raised:
        await _consume(
            settings,
            handoff,
            _transport(_sse_body([event])),
        )
    assert raised.value.code == "invalid_agent_stream"


async def test_wrong_trace_is_rejected(settings: Settings) -> None:
    handoff = _handoff()
    event = _accepted(handoff)
    event.trace_id = "trace-other"
    with pytest.raises(A2AClientError) as raised:
        await _consume(
            settings,
            handoff,
            _transport(_sse_body([event])),
        )
    assert raised.value.code == "invalid_agent_stream"


async def test_http_503_is_agent_unavailable(settings: Settings) -> None:
    handoff = _handoff()
    with pytest.raises(A2AClientError) as raised:
        await _consume(
            settings,
            handoff,
            _transport(b'{"detail":"unavailable"}', status=503),
        )
    assert raised.value.code == "agent_unavailable"
    assert raised.value.retryable is True


async def test_http_422_is_agent_rejected(settings: Settings) -> None:
    handoff = _handoff()
    with pytest.raises(A2AClientError) as raised:
        await _consume(
            settings,
            handoff,
            _transport(b'{"detail":"invalid"}', status=422),
        )
    assert raised.value.code == "agent_rejected"
    assert raised.value.retryable is False


async def test_non_sse_content_type_is_rejected(settings: Settings) -> None:
    handoff = _handoff()
    with pytest.raises(A2AClientError) as raised:
        await _consume(
            settings,
            handoff,
            _transport(b'{"result": "ok"}', content_type="application/json"),
        )
    assert raised.value.code == "invalid_agent_stream"


async def test_invalid_sse_json_is_rejected(settings: Settings) -> None:
    handoff = _handoff()
    with pytest.raises(A2AClientError) as raised:
        await _consume(
            settings,
            handoff,
            _transport(b"event: accepted\ndata: not-json\n\n"),
        )
    assert raised.value.code == "invalid_agent_stream"
