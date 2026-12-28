from __future__ import annotations

import httpx

from a2a_core.config import Settings
from a2a_core.llm import LLMStreamError
from acquiring_agent import create_app as create_acquiring_app
from mock_api import app as mock_app
from tests.helpers import (
    AppRouterTransport,
    FakeLLM,
    collect_sse_json,
    make_handoff_payload,
)


def _acquiring_app(settings: Settings, fake_llm: FakeLLM, client: httpx.AsyncClient):
    return create_acquiring_app(settings, llm=fake_llm, http_client=client)


async def _request_handoff(
    settings: Settings,
    fake_llm: FakeLLM,
    payload: dict,
) -> tuple[int, list[tuple[str, dict]], str]:
    mock_router = AppRouterTransport(
        {"mock.test": httpx.ASGITransport(app=mock_app)}
    )
    outbound = httpx.AsyncClient(transport=mock_router)
    app = _acquiring_app(settings, fake_llm, outbound)
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://acquiring.test",
        ) as client, client.stream("POST", "/a2a/handoffs", json=payload) as response:
            content_type = response.headers.get("content-type", "")
            if response.status_code != 200:
                return response.status_code, [], content_type
            events = await collect_sse_json(response.aiter_lines())
            return response.status_code, events, content_type
    finally:
        await outbound.aclose()


async def test_successful_handoff_streams_tokens_and_uses_api_context(
    settings: Settings,
) -> None:
    fake_llm = FakeLLM(
        chunks=(
            "Заявка №7777 находится в обработке. ",
            "Специалист назначен и будет на месте 28.12.2026 в 13:00.",
        )
    )
    status, events, content_type = await _request_handoff(
        settings, fake_llm, make_handoff_payload()
    )
    assert status == 200
    assert content_type.startswith("text/event-stream")
    assert events[0][0] == "accepted"
    names = [name for name, _ in events]
    assert names[-1] == "result"
    deltas = [data["text"] for name, data in events if name == "delta"]
    assert deltas == [
        "Заявка №7777 находится в обработке. ",
        "Специалист назначен и будет на месте 28.12.2026 в 13:00.",
    ]
    result = events[-1][1]
    assert result["outcome"] == "completed"
    assert result["answer"] == "".join(deltas)
    assert result["context"]["status"] == "success"
    assert result["context"]["attempts"] == 1
    assert result["context"]["request_number"] == "7777"
    assert result["traceId"] == "trace-test-1"
    assert result["session_id"] == "session-test"
    assert len(fake_llm.stream_calls) == 1
    assert "28.12.2026" in fake_llm.stream_calls[0]["details"]
    assert fake_llm.stream_calls[0]["user_query"] == "У меня не работает эквайринг"


async def test_unknown_request_is_not_sent_to_model(settings: Settings) -> None:
    fake_llm = FakeLLM(chunks=("не должен использоваться",))
    status, events, _ = await _request_handoff(
        settings,
        fake_llm,
        make_handoff_payload(request_number="0000"),
    )
    assert status == 200
    assert events[-1][0] == "result"
    result = events[-1][1]
    assert result["outcome"] == "not_found"
    assert "не найдена" in result["answer"]
    assert result["context"]["attempts"] == 1
    assert result["context"]["status"] == "not_found"
    assert fake_llm.stream_calls == []


async def test_500_after_retries_is_reported_without_hallucination(
    settings: Settings,
) -> None:
    fake_llm = FakeLLM(chunks=("не должен использоваться",))
    status, events, _ = await _request_handoff(
        settings,
        fake_llm,
        make_handoff_payload(request_number="5000"),
    )
    assert status == 200
    result = events[-1][1]
    assert events[-1][0] == "result"
    assert result["outcome"] == "context_unavailable"
    assert "временно недоступен" in result["answer"]
    assert result["context"]["attempts"] == settings.mock_api_max_attempts
    assert result["context"]["error_code"] == "upstream_http_500"
    assert fake_llm.stream_calls == []


async def test_llm_failure_after_tokens_emits_error_not_result(
    settings: Settings,
) -> None:
    fake_llm = FakeLLM(chunks=("Первая часть. ", LLMStreamError("обрыв")))
    status, events, _ = await _request_handoff(
        settings, fake_llm, make_handoff_payload()
    )
    assert status == 200
    assert [name for name, _ in events][-1] == "error"
    error = events[-1][1]
    assert error["code"] == "stream_failed"
    assert error["retryable"] is True
    assert not any(name == "result" for name, _ in events)


async def test_invalid_handoff_is_rejected_before_streaming(
    settings: Settings,
) -> None:
    fake_llm = FakeLLM()
    payload = make_handoff_payload()
    payload["message"]["request_number"] = "abc"
    status, events, _ = await _request_handoff(settings, fake_llm, payload)
    assert status == 422
    assert events == []
    assert fake_llm.stream_calls == []


async def test_health(settings: Settings) -> None:
    mock_router = AppRouterTransport(
        {"mock.test": httpx.ASGITransport(app=mock_app)}
    )
    outbound = httpx.AsyncClient(transport=mock_router)
    app = create_acquiring_app(settings, llm=FakeLLM(), http_client=outbound)
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://acquiring.test",
        ) as client:
            response = await client.get("/health")
    finally:
        await outbound.aclose()
    assert response.status_code == 200
    assert response.json()["status"] == "ok"
