from __future__ import annotations

import json
from collections.abc import AsyncIterator
from uuid import UUID

import pytest
from pydantic import ValidationError

from a2a_core.contracts import (
    A2ADelta,
    HandoffRequest,
    Intent,
    parse_a2a_event,
)
from a2a_core.routing import (
    build_reason,
    extract_request_numbers,
    fallback_intent,
)
from a2a_core.sse import SSE_HEADERS, aiter_sse, encode_sse


def test_handoff_contract_uses_required_fields() -> None:
    handoff = HandoffRequest(
        message_id=UUID("11111111-1111-4111-8111-111111111111"),
        session_id="session-1",
        traceId="trace-1",
        reason=build_reason("7777"),
        message={
            "action": "check_acquiring_request",
            "request_number": "7777",
        },
    )
    payload = handoff.model_dump(mode="json", by_alias=True)

    assert payload["protocol"] == "a2a-handoff/1.0"
    assert payload["session_id"] == "session-1"
    assert payload["traceId"] == "trace-1"
    assert payload["reason"] == "Тема запроса — эквайринг, требуется проверка заявки №7777"
    assert payload["message"] == {
        "action": "check_acquiring_request",
        "request_number": "7777",
    }
    assert payload["message_id"] == "11111111-1111-4111-8111-111111111111"


def test_handoff_rejects_invalid_number_and_unknown_action() -> None:
    base = {
        "message_id": "11111111-1111-4111-8111-111111111111",
        "session_id": "session-1",
        "traceId": "trace-1",
        "reason": "reason",
    }
    with pytest.raises(ValidationError):
        HandoffRequest(
            **base,
            message={"action": "check_acquiring_request", "request_number": "12ab"},
        )
    with pytest.raises(ValidationError):
        HandoffRequest(
            **base,
            message={"action": "delete_everything", "request_number": "7777"},
        )
    with pytest.raises(ValidationError):
        HandoffRequest(
            **base,
            message={"action": "check_acquiring_request", "request_number": "7777"},
            sender="another-agent",
        )


def test_a2a_event_roundtrip() -> None:
    event = A2ADelta(
        message_id=UUID("22222222-2222-4222-8222-222222222222"),
        reply_to=UUID("11111111-1111-4111-8111-111111111111"),
        session_id="session-1",
        traceId="trace-1",
        text="Заявка находится в обработке.",
    )
    payload = json.loads(json.dumps(event.model_dump(mode="json", by_alias=True)))
    parsed = parse_a2a_event(payload)
    assert isinstance(parsed, A2ADelta)
    assert parsed.text == "Заявка находится в обработке."
    assert parsed.trace_id == "trace-1"


def test_sse_server_format_is_single_line_json() -> None:
    encoded = encode_sse("delta", {"text": "Строка\nс переносом"})
    assert encoded.startswith("event: delta\ndata: {")
    assert encoded.endswith("\n\n")
    assert "\n\n" not in encoded[:-2]
    assert SSE_HEADERS["X-Accel-Buffering"] == "no"


async def _lines() -> AsyncIterator[str]:
    for line in [
        ": keep-alive",
        "event: meta",
        'data: {"session_id": "s-1", "traceId": "t-1"}',
        "",
        "event: delta",
        'data: {"text": "Привет"}',
        "",
        "event: message",
        "data: первая строка",
        "data: вторая строка",
    ]:
        yield line


async def test_sse_parser_handles_events_comments_and_multiline_data() -> None:
    events = [event async for event in aiter_sse(_lines())]
    assert [event.event for event in events] == ["meta", "delta", "message"]
    assert json.loads(events[0].data)["session_id"] == "s-1"
    assert events[2].data == "первая строка\nвторая строка"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("У меня не работает эквайринг", []),
        ("У меня не работает эквайринг, заявка 7777", ["7777"]),
        ("Проверьте заявку № 7777, дата 28.12.2026 в 13:00", ["7777"]),
        ("заявка №0000", ["0000"]),
        ("Проверьте 7777", ["7777"]),
        ("заявка 7777 и 8888", ["7777", "8888"]),
        ("28.12.2026 в 13:00 эквайринг", []),
    ],
)
def test_request_number_extraction(text: str, expected: list[str]) -> None:
    assert extract_request_numbers(text) == expected


def test_fallback_intent_is_conservative() -> None:
    assert fallback_intent("Не работает эквайринг") is Intent.ACQUIRING
    assert fallback_intent("Какая погода?") is Intent.UNCLEAR
