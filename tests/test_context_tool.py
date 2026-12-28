from __future__ import annotations

import httpx
import pytest

from a2a_core.config import Settings
from a2a_core.context_tool import lookup_acquiring_request
from a2a_core.contracts import Outcome

SUCCESS_BODY = {
    "request_id": "req-12345",
    "status": "success",
    "data": {
        "client_id": "client-abc",
        "issue": "acquiring",
        "details": "Заявка №7777 находится в обработке.",
    },
}

ERROR_BODY = {
    "request_id": "req-error",
    "status": "error",
    "error": {"code": "request_not_found", "message": "Заявка не найдена."},
}


async def _lookup(settings: Settings, handler) -> tuple[object, list[httpx.Request]]:
    requests: list[httpx.Request] = []

    def wrapped(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return handler(request)

    async with httpx.AsyncClient(transport=httpx.MockTransport(wrapped)) as client:
        result = await lookup_acquiring_request(
            client,
            settings,
            request_number="7777",
            trace_id="trace-1",
        )
    return result, requests


async def test_success_returns_context_and_passes_trace(settings: Settings) -> None:
    result, requests = await _lookup(
        settings, lambda request: httpx.Response(200, json=SUCCESS_BODY)
    )
    assert result.outcome is Outcome.COMPLETED
    assert result.details == "Заявка №7777 находится в обработке."
    assert result.context.status == "success"
    assert result.context.attempts == 1
    assert result.context.api_request_id == "req-12345"
    assert requests[0].headers["X-Trace-Id"] == "trace-1"
    assert requests[0].url.path == "/acquiring/7777"


async def test_404_is_not_retried(settings: Settings) -> None:
    result, requests = await _lookup(
        settings, lambda request: httpx.Response(404, json=ERROR_BODY)
    )
    assert result.outcome is Outcome.NOT_FOUND
    assert result.context.status == "not_found"
    assert result.context.attempts == 1
    assert len(requests) == 1


async def test_500_is_retried_then_succeeds(settings: Settings) -> None:
    responses = iter(
        [
            httpx.Response(500, json=ERROR_BODY),
            httpx.Response(200, json=SUCCESS_BODY),
        ]
    )
    result, requests = await _lookup(settings, lambda request: next(responses))
    assert result.outcome is Outcome.COMPLETED
    assert result.context.attempts == 2
    assert len(requests) == 2


async def test_500_exhausts_attempts_and_returns_unavailable(settings: Settings) -> None:
    result, requests = await _lookup(
        settings, lambda request: httpx.Response(500, json=ERROR_BODY)
    )
    assert result.outcome is Outcome.CONTEXT_UNAVAILABLE
    assert result.context.status == "unavailable"
    assert result.context.attempts == settings.mock_api_max_attempts
    assert result.context.error_code == "upstream_http_500"
    assert len(requests) == settings.mock_api_max_attempts


async def test_422_is_not_retried(settings: Settings) -> None:
    result, requests = await _lookup(
        settings, lambda request: httpx.Response(422, json=ERROR_BODY)
    )
    assert result.outcome is Outcome.CONTEXT_UNAVAILABLE
    assert result.context.attempts == 1
    assert len(requests) == 1


async def test_malformed_success_is_not_retried(settings: Settings) -> None:
    result, requests = await _lookup(
        settings, lambda request: httpx.Response(200, text="not json")
    )
    assert result.outcome is Outcome.CONTEXT_UNAVAILABLE
    assert result.context.error_code == "invalid_upstream_response"
    assert result.context.attempts == 1
    assert len(requests) == 1


@pytest.mark.parametrize(
    "exception",
    [httpx.ConnectError("no route"), httpx.ReadTimeout("too slow")],
)
async def test_network_errors_are_retried(
    settings: Settings, exception: httpx.HTTPError
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise exception

    result, requests = await _lookup(settings, handler)
    assert result.outcome is Outcome.CONTEXT_UNAVAILABLE
    assert result.context.attempts == settings.mock_api_max_attempts
    assert len(requests) == settings.mock_api_max_attempts


async def test_retry_delay_can_be_configured_without_sleep(settings: Settings) -> None:
    settings = settings.model_copy(update={"mock_api_retry_base_delay_seconds": 0.0})
    result, requests = await _lookup(
        settings, lambda request: httpx.Response(500, json=ERROR_BODY)
    )
    assert result.outcome is Outcome.CONTEXT_UNAVAILABLE
    assert len(requests) == settings.mock_api_max_attempts
