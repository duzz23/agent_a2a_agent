"""Pydantic-контракты HTTP API, A2A handoff, SSE-событий и истории."""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from typing import Annotated, Any, Literal
from uuid import UUID

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    TypeAdapter,
    field_validator,
)

SESSION_ID_PATTERN = r"^[A-Za-z0-9_-]{1,64}$"
REQUEST_NUMBER_PATTERN = r"^\d{1,20}$"
PROTOCOL_VERSION = "a2a-handoff/1.0"

SessionId = Annotated[
    str,
    StringConstraints(pattern=SESSION_ID_PATTERN, min_length=1, max_length=64),
]
RequestNumber = Annotated[
    str,
    StringConstraints(pattern=REQUEST_NUMBER_PATTERN, min_length=1, max_length=20),
]
TraceId = Annotated[str, StringConstraints(min_length=4, max_length=128)]


def utc_now() -> datetime:
    return datetime.now(UTC)


class APIModel(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="forbid")


class Intent(StrEnum):
    ACQUIRING = "acquiring"
    OTHER = "other"
    UNCLEAR = "unclear"


class Outcome(StrEnum):
    COMPLETED = "completed"
    NOT_FOUND = "not_found"
    CONTEXT_UNAVAILABLE = "context_unavailable"


class ChatOutcome(StrEnum):
    COMPLETED = "completed"
    NOT_FOUND = "not_found"
    CONTEXT_UNAVAILABLE = "context_unavailable"
    CLARIFICATION = "clarification"
    OUT_OF_SCOPE = "out_of_scope"


class ContextStatus(StrEnum):
    SUCCESS = "success"
    NOT_FOUND = "not_found"
    UNAVAILABLE = "unavailable"


class ProgressStage(StrEnum):
    CONTEXT_LOOKUP = "context_lookup"
    GENERATING = "generating"


# --- Клиентский запрос -------------------------------------------------------


class ChatRequest(APIModel):
    message: str = Field(min_length=1, max_length=100_000)
    session_id: SessionId | None = None

    @field_validator("message")
    @classmethod
    def message_must_not_be_blank(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("Сообщение не должно быть пустым")
        return stripped


# --- Mock API ----------------------------------------------------------------


class AcquiringData(APIModel):
    client_id: str
    issue: str
    details: str


class AcquiringSuccessResponse(APIModel):
    request_id: str
    status: Literal["success"]
    data: AcquiringData


class APIErrorDetail(APIModel):
    code: str
    message: str


class APIErrorResponse(APIModel):
    request_id: str
    status: Literal["error"]
    error: APIErrorDetail


# --- A2A: handoff от Диспетчера к Acquiring Agent -----------------------------


class AcquiringMessage(APIModel):
    action: Literal["check_acquiring_request"]
    request_number: RequestNumber


class ConversationTurn(APIModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=100_000)


class HandoffRequest(APIModel):
    protocol: Literal["a2a-handoff/1.0"] = PROTOCOL_VERSION
    type: Literal["handoff"] = "handoff"
    message_id: UUID
    sender: Literal["dispatcher"] = "dispatcher"
    recipient: Literal["acquiring_agent"] = "acquiring_agent"
    session_id: SessionId
    trace_id: TraceId = Field(alias="traceId")
    reason: str = Field(min_length=1, max_length=1_000)
    message: AcquiringMessage
    user_query: str | None = Field(default=None, max_length=100_000)
    conversation_context: list[ConversationTurn] = Field(
        default_factory=list,
        max_length=50,
    )
    created_at: datetime = Field(default_factory=utc_now)


# --- A2A: потоковые события от Acquiring Agent ---------------------------------


class ContextInfo(APIModel):
    status: ContextStatus
    attempts: int = Field(ge=1)
    request_number: RequestNumber
    api_request_id: str | None = None
    error_code: str | None = None


class A2AEventBase(APIModel):
    protocol: Literal["a2a-handoff/1.0"] = PROTOCOL_VERSION
    message_id: UUID
    reply_to: UUID
    sender: Literal["acquiring_agent"] = "acquiring_agent"
    recipient: Literal["dispatcher"] = "dispatcher"
    session_id: SessionId
    trace_id: TraceId = Field(alias="traceId")
    created_at: datetime = Field(default_factory=utc_now)


class A2AAccepted(A2AEventBase):
    type: Literal["accepted"] = "accepted"


class A2AProgress(A2AEventBase):
    type: Literal["progress"] = "progress"
    stage: ProgressStage
    detail: str | None = None


class A2ADelta(A2AEventBase):
    type: Literal["delta"] = "delta"
    text: str = Field(min_length=1)


class A2AResult(A2AEventBase):
    type: Literal["result"] = "result"
    outcome: Outcome
    answer: str = Field(min_length=1)
    context: ContextInfo


class A2AError(A2AEventBase):
    type: Literal["error"] = "error"
    code: str = Field(min_length=1, max_length=100)
    message: str = Field(min_length=1, max_length=2_000)
    retryable: bool = False


A2AEvent = Annotated[
    A2AAccepted | A2AProgress | A2ADelta | A2AResult | A2AError,
    Field(discriminator="type"),
]
_a2a_event_adapter = TypeAdapter(A2AEvent)


def parse_a2a_event(data: Any) -> A2AEvent:
    """Проверяет JSON-объект A2A-события и возвращает типизированную модель."""

    return _a2a_event_adapter.validate_python(data)


# --- История -----------------------------------------------------------------


class HistoryEventRecord(APIModel):
    id: int
    event_id: str
    session_id: SessionId
    trace_id: TraceId = Field(alias="traceId")
    kind: str
    actor: str
    payload: dict[str, Any]
    created_at: datetime


class HistoryMessageRecord(APIModel):
    role: Literal["user", "assistant"]
    content: str
    outcome: ChatOutcome | None = None
    trace_id: TraceId = Field(alias="traceId")
    created_at: datetime


class HistoryResponse(APIModel):
    session_id: SessionId
    messages: list[HistoryMessageRecord]
    events: list[HistoryEventRecord]


class IntentDecision(APIModel):
    """Ответ классификатора. Лишние поля от небольших моделей игнорируются."""

    model_config = ConfigDict(extra="ignore")

    intent: Intent
