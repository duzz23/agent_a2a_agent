"""Диспетчер: клиентский SSE-интерфейс, A2A-handoff и история диалога."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Annotated
from uuid import uuid4

import httpx
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import StreamingResponse

from a2a_core.a2a_client import A2AClientError, stream_handoff_events
from a2a_core.config import Settings, get_settings
from a2a_core.contracts import (
    A2AAccepted,
    A2ADelta,
    A2AError,
    A2AProgress,
    A2AResult,
    AcquiringMessage,
    ChatOutcome,
    ChatRequest,
    ConversationTurn,
    HandoffRequest,
    HistoryResponse,
    Intent,
    SessionId,
)
from a2a_core.history import HistoryStore, SessionNotFoundError
from a2a_core.llm import (
    LLMError,
    LLMOutputError,
    LLMUnavailableError,
    OllamaLLM,
)
from a2a_core.logging_config import configure_logging
from a2a_core.routing import (
    build_reason,
    extract_request_numbers,
    fallback_intent,
)
from a2a_core.sse import SSE_HEADERS, encode_sse

logger = logging.getLogger(__name__)

_STATIC_REPLIES: dict[Intent, tuple[str, ChatOutcome]] = {
    Intent.OTHER: (
        (
            "Я помогаю только с вопросами по эквайрингу: оплатой, терминалами "
            "и заявками. Опишите, пожалуйста, проблему."
        ),
        ChatOutcome.OUT_OF_SCOPE,
    ),
    Intent.UNCLEAR: (
        (
            "Уточните, пожалуйста: вопрос касается эквайринга, оплаты или "
            "торгового терминала?"
        ),
        ChatOutcome.CLARIFICATION,
    ),
}

_MULTIPLE_NUMBERS_REPLY = (
    "В сообщении указано несколько номеров заявок. "
    "Уточните, пожалуйста, какой номер проверить."
)
_MISSING_NUMBER_REPLY = (
    "Уточните, пожалуйста, номер заявки, чтобы я мог проверить её статус."
)
_CLARIFICATION_OUTCOME = ChatOutcome.CLARIFICATION


def create_app(
    settings: Settings | None = None,
    *,
    llm: OllamaLLM | None = None,
    http_client: httpx.AsyncClient | None = None,
    store: HistoryStore | None = None,
) -> FastAPI:
    settings = settings or get_settings()
    configure_logging(settings.log_level)
    owns_llm = llm is None
    owns_http = http_client is None
    llm = llm or OllamaLLM(settings)
    http_client = http_client or httpx.AsyncClient()
    store = store or HistoryStore(settings.history_db_path)

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        await store.initialize()
        try:
            yield
        finally:
            if owns_llm:
                await llm.close()
            if owns_http:
                await http_client.aclose()

    app = FastAPI(
        title="Dispatcher Agent",
        description="Принимает запросы клиента и передаёт их Acquiring Agent по A2A.",
        version="1.0.0",
        lifespan=lifespan,
    )
    app.state.settings = settings
    app.state.history = store

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok", "service": "dispatcher"}

    @app.post("/chat/stream")
    async def chat_stream(request: ChatRequest) -> StreamingResponse:
        if len(request.message) > settings.max_message_chars:
            raise HTTPException(
                status_code=422,
                detail=(
                    f"Сообщение длиннее {settings.max_message_chars} символов."
                ),
            )

        session_id = request.session_id or f"sess-{uuid4().hex}"
        trace_id = f"trace-{uuid4().hex}"

        try:
            history = await store.get_recent_messages(
                session_id,
                max_turns=settings.history_context_turns,
                max_chars=settings.history_context_max_chars,
            )
        except Exception as exc:
            logger.exception(
                "Не удалось прочитать историю (session=%s, trace=%s)",
                session_id,
                trace_id,
            )
            raise HTTPException(
                status_code=503,
                detail="Не удалось прочитать историю диалога.",
            ) from exc

        try:
            await store.append_event(
                session_id=session_id,
                trace_id=trace_id,
                kind="user_message",
                actor="client",
                payload={"content": request.message, "role": "user"},
            )
        except Exception as exc:
            logger.exception(
                "Не удалось сохранить сообщение клиента (session=%s, trace=%s)",
                session_id,
                trace_id,
            )
            raise HTTPException(
                status_code=503,
                detail="Не удалось сохранить историю диалога.",
            ) from exc

        return StreamingResponse(
            _stream_chat(
                settings=settings,
                llm=llm,
                http_client=http_client,
                store=store,
                session_id=session_id,
                trace_id=trace_id,
                message=request.message,
                history=history,
            ),
            media_type="text/event-stream",
            headers=SSE_HEADERS,
        )

    @app.get(
        "/sessions/{session_id}/history",
        response_model=HistoryResponse,
        response_model_by_alias=True,
    )
    async def session_history(
        session_id: SessionId,
        limit: Annotated[int, Query(ge=1, le=1000)] = 200,
    ) -> HistoryResponse:
        try:
            return await store.get_history(session_id, limit=limit)
        except SessionNotFoundError as exc:
            raise HTTPException(status_code=404, detail="Сессия не найдена.") from exc
        except Exception as exc:
            logger.exception("Не удалось прочитать историю (session=%s)", session_id)
            raise HTTPException(
                status_code=503,
                detail="Не удалось прочитать историю диалога.",
            ) from exc

    return app


async def _stream_chat(
    *,
    settings: Settings,
    llm: OllamaLLM,
    http_client: httpx.AsyncClient,
    store: HistoryStore,
    session_id: str,
    trace_id: str,
    message: str,
    history: list[ConversationTurn],
) -> AsyncIterator[str]:
    answer_parts: list[str] = []
    partial_saved = False
    final_saved = False
    terminal_sent = False

    async def save_event(kind: str, actor: str, payload: dict) -> bool:
        try:
            await store.append_event(
                session_id=session_id,
                trace_id=trace_id,
                kind=kind,
                actor=actor,
                payload=payload,
            )
            return True
        except Exception:
            logger.exception(
                "Не удалось записать событие %s (session=%s, trace=%s)",
                kind,
                session_id,
                trace_id,
            )
            return False

    async def save_partial_best_effort() -> None:
        nonlocal partial_saved
        if partial_saved or final_saved or not answer_parts:
            return
        content = "".join(answer_parts)
        partial_saved = True
        try:
            # При отмене генератора запись всё равно пытаемся довести до конца.
            await asyncio.shield(
                store.append_event(
                    session_id=session_id,
                    trace_id=trace_id,
                    kind="assistant_message_partial",
                    actor="acquiring_agent",
                    payload={"content": content, "status": "interrupted"},
                )
            )
        except BaseException:
            logger.exception(
                "Не удалось сохранить частичный ответ (session=%s, trace=%s)",
                session_id,
                trace_id,
            )

    async def fail(
        code: str,
        internal_message: str,
        *,
        retryable: bool,
        user_message: str | None = None,
    ) -> str:
        nonlocal partial_saved
        if answer_parts and not partial_saved and not final_saved:
            await save_partial_best_effort()
            partial_saved = True
        await save_event(
            "error",
            "dispatcher",
            {
                "code": code,
                "message": internal_message,
                "retryable": retryable,
            },
        )
        return encode_sse(
            "error",
            {
                "code": code,
                "message": user_message or _user_error_message(code),
                "retryable": retryable,
            },
        )

    async def send_static_answer(
        text: str,
        outcome: ChatOutcome,
    ) -> AsyncIterator[str]:
        """Сохраняет и отдаёт короткий детерминированный ответ Диспетчера."""

        nonlocal final_saved
        saved = await save_event(
            "assistant_message",
            "dispatcher",
            {"content": text, "outcome": outcome.value},
        )
        if not saved:
            yield await fail(
                "history_unavailable",
                "Не удалось сохранить ответ в историю",
                retryable=True,
                user_message="Не удалось сохранить историю диалога.",
            )
            return
        final_saved = True
        yield encode_sse("delta", {"text": text})
        yield encode_sse(
            "done",
            {
                "session_id": session_id,
                "traceId": trace_id,
                "outcome": outcome.value,
            },
        )

    try:
        yield encode_sse(
            "meta",
            {"session_id": session_id, "traceId": trace_id},
        )
        yield encode_sse(
            "status",
            {"stage": "classifying", "message": "Анализирую запрос…"},
        )

        # 1. Классификация темы. Промпт получает только предыдущие реплики.
        try:
            intent = await llm.classify_intent(message, history)
            intent_source = "llm"
        except LLMOutputError:
            intent = fallback_intent(message)
            intent_source = "keyword_fallback"
            logger.warning(
                "Классификатор вернул невалидный ответ, использован фолбэк "
                "(session=%s, trace=%s)",
                session_id,
                trace_id,
            )
        except LLMUnavailableError:
            logger.warning(
                "Ollama недоступна при классификации (session=%s, trace=%s)",
                session_id,
                trace_id,
            )
            error_event = await fail(
                "classifier_unavailable",
                "Ollama недоступна при классификации",
                retryable=True,
            )
            terminal_sent = True
            yield error_event
            return
        except LLMError:
            logger.warning(
                "Ошибка классификатора (session=%s, trace=%s)",
                session_id,
                trace_id,
            )
            error_event = await fail(
                "classifier_error",
                "Классификатор завершился ошибкой",
                retryable=True,
            )
            terminal_sent = True
            yield error_event
            return
        except Exception:
            logger.exception(
                "Неожиданная ошибка классификатора (session=%s, trace=%s)",
                session_id,
                trace_id,
            )
            error_event = await fail(
                "internal_error",
                "Неожиданная ошибка классификатора",
                retryable=False,
            )
            terminal_sent = True
            yield error_event
            return

        if not await save_event(
            "intent",
            "dispatcher",
            {"intent": intent.value, "source": intent_source},
        ):
            error_event = await fail(
                "history_unavailable",
                "Не удалось сохранить результат классификации",
                retryable=True,
                user_message="Не удалось сохранить историю диалога.",
            )
            terminal_sent = True
            yield error_event
            return

        # 2. Не наш профиль: отвечаем без handoff.
        if intent is not Intent.ACQUIRING:
            text, outcome = _STATIC_REPLIES[intent]
            async for chunk in send_static_answer(text, outcome):
                yield chunk
            terminal_sent = True
            return

        # 3. Определение номера заявки.
        numbers = extract_request_numbers(message)
        if len(numbers) > 1:
            async for chunk in send_static_answer(
                _MULTIPLE_NUMBERS_REPLY,
                _CLARIFICATION_OUTCOME,
            ):
                yield chunk
            terminal_sent = True
            return

        request_number: str | None = numbers[0] if numbers else None
        if request_number is None:
            try:
                request_number = await store.get_last_request_number(session_id)
            except Exception:
                logger.exception(
                    "Не удалось получить номер из истории (session=%s, trace=%s)",
                    session_id,
                    trace_id,
                )
                error_event = await fail(
                    "history_unavailable",
                    "Не удалось прочитать историю для определения номера",
                    retryable=True,
                    user_message="Не удалось прочитать историю диалога.",
                )
                terminal_sent = True
                yield error_event
                return
            if request_number is None and settings.default_request_number:
                request_number = settings.default_request_number

        if request_number is None:
            async for chunk in send_static_answer(
                _MISSING_NUMBER_REPLY,
                _CLARIFICATION_OUTCOME,
            ):
                yield chunk
            terminal_sent = True
            return

        # 4. Формируем и сохраняем handoff.
        reason = build_reason(request_number)
        handoff = HandoffRequest(
            message_id=uuid4(),
            session_id=session_id,
            traceId=trace_id,
            reason=reason,
            message=AcquiringMessage(
                action="check_acquiring_request",
                request_number=request_number,
            ),
            user_query=message,
            conversation_context=history,
        )

        if not await save_event(
            "handoff_sent",
            "dispatcher",
            handoff.model_dump(mode="json", by_alias=True),
        ):
            error_event = await fail(
                "history_unavailable",
                "Не удалось сохранить handoff",
                retryable=True,
                user_message="Не удалось сохранить историю диалога.",
            )
            terminal_sent = True
            yield error_event
            return

        yield encode_sse(
            "status",
            {
                "stage": "handoff",
                "message": "Передаю запрос профильному агенту…",
            },
        )
        yield encode_sse(
            "handoff",
            {
                "protocol": handoff.protocol,
                "message_id": str(handoff.message_id),
                "sender": handoff.sender,
                "recipient": handoff.recipient,
                "traceId": handoff.trace_id,
                "session_id": handoff.session_id,
                "reason": handoff.reason,
                "message": handoff.message.model_dump(mode="json"),
            },
        )

        # 5. Читаем A2A-поток Acquiring Agent.
        agent_result: A2AResult | None = None
        agent_error: A2AError | None = None
        try:
            async for event in stream_handoff_events(http_client, settings, handoff):
                if isinstance(event, A2AAccepted):
                    continue
                if isinstance(event, A2AProgress):
                    if event.stage.value == "context_lookup":
                        yield encode_sse(
                            "status",
                            {
                                "stage": "context_lookup",
                                "message": "Получаю данные заявки…",
                            },
                        )
                    elif event.stage.value == "generating":
                        yield encode_sse(
                            "status",
                            {
                                "stage": "generating",
                                "message": "Формирую ответ…",
                            },
                        )
                    continue
                if isinstance(event, A2ADelta):
                    answer_parts.append(event.text)
                    yield encode_sse("delta", {"text": event.text})
                    continue
                if isinstance(event, A2AResult):
                    agent_result = event
                    continue
                if isinstance(event, A2AError):
                    agent_error = event
                    continue
        except A2AClientError as exc:
            logger.warning(
                "Ошибка A2A (%s, session=%s, trace=%s): %s",
                exc.code,
                session_id,
                trace_id,
                exc.message,
            )
            error_event = await fail(
                exc.code,
                exc.message,
                retryable=exc.retryable,
            )
            terminal_sent = True
            yield error_event
            return
        except Exception:
            logger.exception(
                "Неожиданная ошибка A2A-клиента (session=%s, trace=%s)",
                session_id,
                trace_id,
            )
            error_event = await fail(
                "internal_error",
                "Неожиданная ошибка при обмене с Acquiring Agent",
                retryable=False,
            )
            terminal_sent = True
            yield error_event
            return

        if agent_error is not None:
            error_event = await fail(
                agent_error.code,
                agent_error.message,
                retryable=agent_error.retryable,
            )
            terminal_sent = True
            yield error_event
            return

        if agent_result is None:
            error_event = await fail(
                "invalid_agent_stream",
                "Поток Acquiring Agent завершился без результата",
                retryable=False,
            )
            terminal_sent = True
            yield error_event
            return

        aggregated_answer = "".join(answer_parts)
        if agent_result.answer != aggregated_answer:
            logger.error(
                "Итоговый текст A2A не совпал с потоком (session=%s, trace=%s)",
                session_id,
                trace_id,
            )
            error_event = await fail(
                "invalid_agent_stream",
                "Итоговый текст не совпал с потоковыми фрагментами",
                retryable=False,
            )
            terminal_sent = True
            yield error_event
            return

        if agent_result.context.request_number != request_number:
            logger.error(
                "A2A вернул контекст другой заявки (session=%s, trace=%s)",
                session_id,
                trace_id,
            )
            error_event = await fail(
                "invalid_agent_stream",
                "A2A-результат относится к другой заявке",
                retryable=False,
            )
            terminal_sent = True
            yield error_event
            return

        try:
            chat_outcome = ChatOutcome(agent_result.outcome.value)
        except ValueError:
            error_event = await fail(
                "invalid_agent_stream",
                "A2A-результат содержит неизвестный исход",
                retryable=False,
            )
            terminal_sent = True
            yield error_event
            return

        if not await save_event(
            "assistant_message",
            "acquiring_agent",
            {
                "content": agent_result.answer,
                "outcome": chat_outcome.value,
                "request_number": request_number,
                "context": agent_result.context.model_dump(mode="json"),
                "intent": intent.value,
            },
        ):
            error_event = await fail(
                "history_unavailable",
                "Не удалось сохранить итоговый ответ",
                retryable=True,
                user_message="Не удалось сохранить историю диалога.",
            )
            terminal_sent = True
            yield error_event
            return

        final_saved = True
        terminal_sent = True
        yield encode_sse(
            "done",
            {
                "session_id": session_id,
                "traceId": trace_id,
                "outcome": chat_outcome.value,
                "request_number": request_number,
            },
        )
        return

    except Exception:
        logger.exception(
            "Необработанная ошибка Диспетчера (session=%s, trace=%s)",
            session_id,
            trace_id,
        )
        if not terminal_sent:
            error_event = await fail(
                "internal_error",
                "Необработанная ошибка Диспетчера",
                retryable=False,
            )
            terminal_sent = True
            yield error_event
    finally:
        if answer_parts and not final_saved and not partial_saved:
            await save_partial_best_effort()


def _user_error_message(code: str) -> str:
    messages = {
        "classifier_unavailable": (
            "Сервис анализа запроса временно недоступен. Попробуйте позже."
        ),
        "classifier_error": (
            "Не удалось определить тему запроса. Попробуйте позже."
        ),
        "history_unavailable": "Не удалось сохранить историю диалога.",
        "agent_unavailable": "Профильный агент временно недоступен. Попробуйте позже.",
        "agent_rejected": "Не удалось передать запрос профильному агенту.",
        "invalid_agent_stream": (
            "Профильный агент вернул некорректный ответ. Попробуйте позже."
        ),
        "model_unavailable": (
            "Не удалось сформировать ответ: модель временно недоступна."
        ),
        "model_empty": "Модель не сформировала ответ. Попробуйте позже.",
        "model_failed": "Не удалось сформировать ответ. Попробуйте позже.",
        "stream_failed": (
            "Ответ был прерван. Попробуйте повторить запрос позже."
        ),
        "output_too_long": "Ответ получился слишком длинным.",
        "internal_error": "Внутренняя ошибка сервиса. Попробуйте позже.",
    }
    return messages.get(code, "Не удалось обработать запрос. Попробуйте позже.")


app = create_app()
