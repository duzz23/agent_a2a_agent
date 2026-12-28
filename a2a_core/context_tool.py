"""HTTP-инструмент Acquiring Agent для получения контекста заявки."""

from __future__ import annotations

import asyncio
import logging
import random
from dataclasses import dataclass

import httpx

from a2a_core.config import Settings
from a2a_core.contracts import (
    AcquiringSuccessResponse,
    APIErrorResponse,
    ContextInfo,
    ContextStatus,
    Outcome,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class ContextLookupResult:
    outcome: Outcome
    details: str | None
    context: ContextInfo


async def lookup_acquiring_request(
    client: httpx.AsyncClient,
    settings: Settings,
    *,
    request_number: str,
    trace_id: str,
) -> ContextLookupResult:
    """Запрашивает mock API с ограниченными повторами.

    Повторяются только сетевые ошибки, 429 и 5xx. 4xx, включая 404, не
    повторяются. Нарушение JSON-контракта также не повторяется.
    """

    url = f"{settings.mock_api_url.rstrip('/')}/acquiring/{request_number}"
    timeout = httpx.Timeout(
        settings.mock_api_read_timeout_seconds,
        connect=settings.mock_api_connect_timeout_seconds,
    )
    headers = {"Accept": "application/json", "X-Trace-Id": trace_id}
    max_attempts = max(1, settings.mock_api_max_attempts)

    last_api_request_id: str | None = None
    last_error_code = "upstream_unavailable"

    for attempt in range(1, max_attempts + 1):
        try:
            response = await client.get(url, headers=headers, timeout=timeout)
        except httpx.TimeoutException:
            last_error_code = "upstream_timeout"
            logger.warning(
                "Mock API timeout (attempt %s/%s, number=%s, trace=%s)",
                attempt,
                max_attempts,
                request_number,
                trace_id,
            )
            response = None
        except httpx.HTTPError:
            last_error_code = "upstream_connection_error"
            logger.warning(
                "Mock API connection error (attempt %s/%s, number=%s, trace=%s)",
                attempt,
                max_attempts,
                request_number,
                trace_id,
            )
            response = None
        else:
            if response.status_code == 200:
                result = _parse_success(response, request_number, attempt)
                if result is not None:
                    return result
                logger.error(
                    "Mock API returned an invalid success body (number=%s, trace=%s)",
                    request_number,
                    trace_id,
                )
                return _unavailable(
                    request_number,
                    attempt,
                    "invalid_upstream_response",
                    api_request_id=None,
                )

            if response.status_code == 404:
                api_id, error_code = _parse_error_details(response)
                logger.info(
                    "Mock API reports not found (number=%s, trace=%s)",
                    request_number,
                    trace_id,
                )
                return ContextLookupResult(
                    outcome=Outcome.NOT_FOUND,
                    details=None,
                    context=ContextInfo(
                        status=ContextStatus.NOT_FOUND,
                        attempts=attempt,
                        request_number=request_number,
                        api_request_id=api_id,
                        error_code=error_code or "not_found",
                    ),
                )

            api_id, error_code = _parse_error_details(response)
            last_api_request_id = api_id

            if response.status_code == 429 or response.status_code >= 500:
                last_error_code = f"upstream_http_{response.status_code}"
                logger.warning(
                    "Mock API transient error %s (attempt %s/%s, number=%s, trace=%s)",
                    response.status_code,
                    attempt,
                    max_attempts,
                    request_number,
                    trace_id,
                )
            else:
                # Прочие 4xx не повторяем: запрос нужно исправить, а не повторять.
                logger.warning(
                    "Mock API rejected request with %s (number=%s, trace=%s)",
                    response.status_code,
                    request_number,
                    trace_id,
                )
                return _unavailable(
                    request_number,
                    attempt,
                    error_code or f"upstream_http_{response.status_code}",
                    api_request_id=api_id,
                )

        if attempt < max_attempts:
            await asyncio.sleep(_retry_delay(settings, attempt))

    return _unavailable(
        request_number,
        max_attempts,
        last_error_code,
        api_request_id=last_api_request_id,
    )


def _parse_success(
    response: httpx.Response,
    request_number: str,
    attempt: int,
) -> ContextLookupResult | None:
    try:
        parsed = AcquiringSuccessResponse.model_validate(response.json())
    except (ValueError, TypeError):
        return None
    if not parsed.data.details.strip():
        return None
    return ContextLookupResult(
        outcome=Outcome.COMPLETED,
        details=parsed.data.details,
        context=ContextInfo(
            status=ContextStatus.SUCCESS,
            attempts=attempt,
            request_number=request_number,
            api_request_id=parsed.request_id,
        ),
    )


def _parse_error_details(response: httpx.Response) -> tuple[str | None, str | None]:
    try:
        parsed = APIErrorResponse.model_validate(response.json())
    except (ValueError, TypeError):
        return None, None
    return parsed.request_id, parsed.error.code


def _unavailable(
    request_number: str,
    attempts: int,
    error_code: str,
    *,
    api_request_id: str | None,
) -> ContextLookupResult:
    return ContextLookupResult(
        outcome=Outcome.CONTEXT_UNAVAILABLE,
        details=None,
        context=ContextInfo(
            status=ContextStatus.UNAVAILABLE,
            attempts=attempts,
            request_number=request_number,
            api_request_id=api_request_id,
            error_code=error_code,
        ),
    )


def _retry_delay(settings: Settings, attempt: int) -> float:
    base = settings.mock_api_retry_base_delay_seconds
    if base <= 0:
        return 0.0
    capped = min(base * (2 ** (attempt - 1)), 30.0)
    return random.uniform(0.0, capped)
