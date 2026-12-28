"""A2A-клиент Диспетчера: передача handoff и разбор SSE-потока агента."""

from __future__ import annotations

import json
import logging
from collections.abc import AsyncIterator
from uuid import UUID

import httpx
from pydantic import ValidationError

from a2a_core.config import Settings
from a2a_core.contracts import (
    A2AError,
    A2AEvent,
    A2AResult,
    HandoffRequest,
    parse_a2a_event,
)
from a2a_core.sse import aiter_sse

logger = logging.getLogger(__name__)


class A2AClientError(Exception):
    def __init__(
        self,
        code: str,
        message: str,
        *,
        retryable: bool = False,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.retryable = retryable


async def stream_handoff_events(
    client: httpx.AsyncClient,
    settings: Settings,
    handoff: HandoffRequest,
) -> AsyncIterator[A2AEvent]:
    """Отправляет handoff и отдаёт проверенные A2A-события по мере поступления."""

    timeout = httpx.Timeout(
        settings.acquiring_read_timeout_seconds,
        connect=settings.acquiring_connect_timeout_seconds,
    )
    payload = handoff.model_dump(mode="json", by_alias=True)
    headers = {
        "Accept": "text/event-stream",
        "Content-Type": "application/json",
    }

    response_message_id: UUID | None = None
    accepted_seen = False
    terminal_seen = False

    try:
        async with client.stream(
            "POST",
            settings.acquiring_a2a_url,
            json=payload,
            headers=headers,
            timeout=timeout,
        ) as response:
            if response.status_code != 200:
                code = "agent_rejected" if response.status_code < 500 else "agent_unavailable"
                logger.warning(
                    "Acquiring Agent ответил HTTP %s (trace=%s)",
                    response.status_code,
                    handoff.trace_id,
                )
                raise A2AClientError(
                    code,
                    f"Acquiring Agent вернул HTTP {response.status_code}",
                    retryable=response.status_code >= 500
                    or response.status_code in (408, 429),
                )

            content_type = response.headers.get("content-type", "")
            if not content_type.startswith("text/event-stream"):
                raise A2AClientError(
                    "invalid_agent_stream",
                    "Acquiring Agent вернул не SSE-ответ",
                )

            async for sse_event in aiter_sse(response.aiter_lines()):
                try:
                    raw = json.loads(sse_event.data)
                except json.JSONDecodeError as exc:
                    raise A2AClientError(
                        "invalid_agent_stream",
                        "A2A-событие содержит невалидный JSON",
                    ) from exc

                try:
                    event = parse_a2a_event(raw)
                except ValidationError as exc:
                    raise A2AClientError(
                        "invalid_agent_stream",
                        "A2A-событие не соответствует контракту",
                    ) from exc

                if sse_event.event != event.type:
                    raise A2AClientError(
                        "invalid_agent_stream",
                        "Имя SSE-события не совпадает с его типом",
                    )

                _validate_correlation(
                    event=event,
                    handoff=handoff,
                    response_message_id=response_message_id,
                    accepted_seen=accepted_seen,
                    terminal_seen=terminal_seen,
                )

                if response_message_id is None:
                    response_message_id = event.message_id
                if event.type == "accepted":
                    accepted_seen = True

                yield event

                if isinstance(event, (A2AResult, A2AError)):
                    terminal_seen = True
                    break
    except A2AClientError:
        raise
    except httpx.TimeoutException as exc:
        raise A2AClientError(
            "agent_unavailable",
            "Истекло время ожидания ответа Acquiring Agent",
            retryable=True,
        ) from exc
    except httpx.HTTPError as exc:
        raise A2AClientError(
            "agent_unavailable",
            "Не удалось соединиться с Acquiring Agent",
            retryable=True,
        ) from exc

    if not terminal_seen:
        raise A2AClientError(
            "invalid_agent_stream",
            "Поток Acquiring Agent завершился без терминального события",
        )


def _validate_correlation(
    *,
    event: A2AEvent,
    handoff: HandoffRequest,
    response_message_id: UUID | None,
    accepted_seen: bool,
    terminal_seen: bool,
) -> None:
    if terminal_seen:
        raise A2AClientError(
            "invalid_agent_stream",
            "Получено событие после терминального",
        )
    if event.reply_to != handoff.message_id:
        raise A2AClientError(
            "invalid_agent_stream",
            "A2A-ответ относится к другому сообщению",
        )
    if event.session_id != handoff.session_id:
        raise A2AClientError(
            "invalid_agent_stream",
            "A2A-ответ относится к другой сессии",
        )
    if event.trace_id != handoff.trace_id:
        raise A2AClientError(
            "invalid_agent_stream",
            "A2A-ответ относится к другой трассе",
        )
    if response_message_id is not None and event.message_id != response_message_id:
        raise A2AClientError(
            "invalid_agent_stream",
            "События одного ответа имеют разные идентификаторы",
        )
    if not accepted_seen and event.type != "accepted":
        raise A2AClientError(
            "invalid_agent_stream",
            "Поток не начинается с события accepted",
        )
    if accepted_seen and event.type == "accepted":
        raise A2AClientError(
            "invalid_agent_stream",
            "Повторное событие accepted",
        )
