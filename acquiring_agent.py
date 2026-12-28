"""Acquiring Agent: A2A-сервис, вызов mock API и потоковый ответ Ollama."""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from uuid import uuid4

import httpx
from fastapi import FastAPI
from fastapi.responses import StreamingResponse

from a2a_core.config import Settings, get_settings
from a2a_core.context_tool import lookup_acquiring_request
from a2a_core.contracts import (
    A2AAccepted,
    A2ADelta,
    A2AError,
    A2AProgress,
    A2AResult,
    HandoffRequest,
    Outcome,
    ProgressStage,
)
from a2a_core.llm import (
    LLMError,
    LLMStreamError,
    LLMUnavailableError,
    OllamaLLM,
)
from a2a_core.logging_config import configure_logging
from a2a_core.sse import SSE_HEADERS, encode_sse

logger = logging.getLogger(__name__)


def create_app(
    settings: Settings | None = None,
    *,
    llm: OllamaLLM | None = None,
    http_client: httpx.AsyncClient | None = None,
) -> FastAPI:
    settings = settings or get_settings()
    configure_logging(settings.log_level)
    owns_llm = llm is None
    owns_http = http_client is None
    llm = llm or OllamaLLM(settings)
    http_client = http_client or httpx.AsyncClient()

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        yield
        if owns_llm:
            await llm.close()
        if owns_http:
            await http_client.aclose()

    app = FastAPI(
        title="Acquiring Agent",
        description="Профильный агент по заявкам на эквайринг (A2A handoff).",
        version="1.0.0",
        lifespan=lifespan,
    )
    app.state.settings = settings

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok", "service": "acquiring-agent"}

    @app.post("/a2a/handoffs")
    async def handoff(
        request: HandoffRequest,
    ) -> StreamingResponse:
        return StreamingResponse(
            _generate_events(request, settings, llm, http_client),
            media_type="text/event-stream",
            headers=SSE_HEADERS,
        )

    return app


async def _generate_events(
    request: HandoffRequest,
    settings: Settings,
    llm: OllamaLLM,
    http_client: httpx.AsyncClient,
) -> AsyncIterator[str]:
    response_message_id = uuid4()
    correlation = {
        "message_id": response_message_id,
        "reply_to": request.message_id,
        "session_id": request.session_id,
        "traceId": request.trace_id,
    }

    def event(name: str, model: object) -> str:
        return encode_sse(name, model)  # type: ignore[arg-type]

    terminal_sent = False
    try:
        yield event(
            "accepted",
            A2AAccepted(
                **correlation,
            ),
        )

        yield event(
            "progress",
            A2AProgress(
                **correlation,
                stage=ProgressStage.CONTEXT_LOOKUP,
                detail="Получение данных заявки",
            ),
        )

        try:
            lookup = await lookup_acquiring_request(
                http_client,
                settings,
                request_number=request.message.request_number,
                trace_id=request.trace_id,
            )
        except Exception:
            logger.exception(
                "Неожиданная ошибка получения контекста (trace=%s)",
                request.trace_id,
            )
            yield event(
                "error",
                A2AError(
                    **correlation,
                    code="internal_error",
                    message="Внутренняя ошибка Acquiring Agent при получении контекста",
                    retryable=False,
                ),
            )
            terminal_sent = True
            return

        if lookup.outcome is not Outcome.COMPLETED:
            answer = _context_failure_answer(
                outcome=lookup.outcome,
                request_number=request.message.request_number,
                trace_id=request.trace_id,
            )
            yield event("delta", A2ADelta(**correlation, text=answer))
            yield event(
                "result",
                A2AResult(
                    **correlation,
                    outcome=lookup.outcome,
                    answer=answer,
                    context=lookup.context,
                ),
            )
            terminal_sent = True
            return

        if lookup.details is None:  # защитная проверка контракта
            logger.error("Успешный lookup без details (trace=%s)", request.trace_id)
            yield event(
                "error",
                A2AError(
                    **correlation,
                    code="internal_error",
                    message="Пустой контекст заявки",
                    retryable=False,
                ),
            )
            terminal_sent = True
            return

        yield event(
            "progress",
            A2AProgress(
                **correlation,
                stage=ProgressStage.GENERATING,
                detail="Формирование ответа",
            ),
        )

        parts: list[str] = []
        answer_chars = 0
        try:
            async for token in llm.stream_answer(
                details=lookup.details,
                user_query=request.user_query
                or "Уточните, пожалуйста, статус заявки.",
                conversation_context=request.conversation_context,
            ):
                if not token:
                    continue
                if answer_chars + len(token) > settings.max_output_chars:
                    raise _OutputTooLong
                parts.append(token)
                answer_chars += len(token)
                yield event("delta", A2ADelta(**correlation, text=token))
        except LLMUnavailableError:
            logger.warning("Ollama недоступна (trace=%s)", request.trace_id)
            yield event(
                "error",
                A2AError(
                    **correlation,
                    code="model_unavailable",
                    message="Модель временно недоступна",
                    retryable=True,
                ),
            )
            terminal_sent = True
            return
        except LLMStreamError:
            logger.warning("Поток модели прервался (trace=%s)", request.trace_id)
            yield event(
                "error",
                A2AError(
                    **correlation,
                    code="stream_failed" if parts else "model_unavailable",
                    message="Поток генерации ответа прервался",
                    retryable=True,
                ),
            )
            terminal_sent = True
            return
        except _OutputTooLong:
            logger.warning("Ответ превысил лимит символов (trace=%s)", request.trace_id)
            yield event(
                "error",
                A2AError(
                    **correlation,
                    code="output_too_long",
                    message="Ответ превысил допустимый размер",
                    retryable=False,
                ),
            )
            terminal_sent = True
            return
        except LLMError:
            logger.warning("Ошибка модели (trace=%s)", request.trace_id)
            yield event(
                "error",
                A2AError(
                    **correlation,
                    code="stream_failed" if parts else "model_failed",
                    message="Не удалось сформировать ответ",
                    retryable=True,
                ),
            )
            terminal_sent = True
            return

        answer = "".join(parts)
        if not answer.strip():
            logger.warning("Модель вернула пустой ответ (trace=%s)", request.trace_id)
            yield event(
                "error",
                A2AError(
                    **correlation,
                    code="model_empty",
                    message="Модель вернула пустой ответ",
                    retryable=True,
                ),
            )
            terminal_sent = True
            return

        yield event(
            "result",
            A2AResult(
                **correlation,
                outcome=Outcome.COMPLETED,
                answer=answer,
                context=lookup.context,
            ),
        )
        terminal_sent = True
    except Exception:
        if not terminal_sent:
            logger.exception(
                "Необработанная ошибка Acquiring Agent (trace=%s)",
                request.trace_id,
            )
            yield event(
                "error",
                A2AError(
                    **correlation,
                    code="internal_error",
                    message="Внутренняя ошибка Acquiring Agent",
                    retryable=False,
                ),
            )


class _OutputTooLong(Exception):
    pass


def _context_failure_answer(
    *,
    outcome: Outcome,
    request_number: str,
    trace_id: str,
) -> str:
    if outcome is Outcome.NOT_FOUND:
        return (
            f"Заявка №{request_number} не найдена. "
            "Проверьте номер заявки и попробуйте ещё раз."
        )
    return (
        f"Не удалось получить данные по заявке №{request_number}: "
        "сервис проверки временно недоступен. "
        f"Попробуйте позже. Код обращения: {trace_id}."
    )


app = create_app()
