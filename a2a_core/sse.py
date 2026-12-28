"""Минимальная реализация Server-Sent Events без внешнего фреймворка."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator, Iterator, Mapping
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel

SSE_HEADERS = {
    "Cache-Control": "no-cache, no-transform",
    "Connection": "keep-alive",
    "X-Accel-Buffering": "no",
}


@dataclass(frozen=True, slots=True)
class SseEvent:
    event: str
    data: str
    event_id: str | None = None


def encode_sse(
    event: str,
    data: Mapping[str, Any] | BaseModel,
) -> str:
    """Сериализует одно SSE-событие с однострочным JSON в data."""

    if isinstance(data, BaseModel):
        payload = data.model_dump(mode="json", by_alias=True)
    else:
        payload = dict(data)
    encoded = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    return f"event: {event}\ndata: {encoded}\n\n"


def encode_sse_comment(comment: str = "keep-alive") -> str:
    return f": {comment}\n\n"


def encode_sse_from_model(event: str, model: BaseModel) -> str:
    return encode_sse(event, model)


class _SseBuffer:
    def __init__(self) -> None:
        self.event = "message"
        self.data: list[str] = []
        self.event_id: str | None = None

    def consume(self, raw_line: str) -> SseEvent | None:
        line = raw_line.rstrip("\r\n")
        if line == "":
            return self.flush()
        if line.startswith(":"):
            return None

        field, separator, value = line.partition(":")
        if separator and value.startswith(" "):
            value = value[1:]

        if field == "event":
            self.event = value or "message"
        elif field == "data":
            self.data.append(value)
        elif field == "id" and "\x00" not in value:
            self.event_id = value
        # Прочие поля (retry и неизвестные) для этого проекта не нужны.
        return None

    def flush(self) -> SseEvent | None:
        if not self.data:
            self.event = "message"
            return None
        event = SseEvent(
            event=self.event or "message",
            data="\n".join(self.data),
            event_id=self.event_id,
        )
        self.event = "message"
        self.data = []
        return event


async def aiter_sse(lines: AsyncIterator[str]) -> AsyncIterator[SseEvent]:
    """Разбирает строки SSE; корректно отдаёт последнее событие без пустой строки."""

    buffer = _SseBuffer()
    async for line in lines:
        event = buffer.consume(line)
        if event is not None:
            yield event
    event = buffer.flush()
    if event is not None:
        yield event


def iter_sse(lines: Iterator[str]) -> Iterator[SseEvent]:
    """Синхронный вариант разбора для CLI и тестов."""

    buffer = _SseBuffer()
    for line in lines:
        event = buffer.consume(line)
        if event is not None:
            yield event
    event = buffer.flush()
    if event is not None:
        yield event


def decode_sse_json(event: SseEvent) -> Any:
    """Декодирует data как JSON; ошибка пробрасывается как ValueError."""

    return json.loads(event.data)
