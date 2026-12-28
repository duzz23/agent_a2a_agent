"""Mock REST API с информацией по заявкам на эквайринг.

Отдельный сервис. Заявка 7777 обслуживается успешно, неизвестные номера
получают 404, номер 5000 предназначен для воспроизводимой демонстрации 500.
"""

from __future__ import annotations

import logging
import re
from typing import Annotated
from uuid import uuid4

from fastapi import FastAPI, Header, Request
from fastapi.responses import JSONResponse

from a2a_core.config import Settings
from a2a_core.contracts import (
    AcquiringData,
    AcquiringSuccessResponse,
    APIErrorDetail,
    APIErrorResponse,
)
from a2a_core.logging_config import configure_logging

configure_logging(Settings().log_level)

logger = logging.getLogger(__name__)
app = FastAPI(
    title="Mock Acquiring API",
    description="Локальный источник контекста по заявкам на эквайринг.",
    version="1.0.0",
)

_NUMBER_RE = re.compile(r"^\d{1,20}$")

_ACQUIRING_DATA = {
    "client_id": "client-abc",
    "issue": "acquiring",
    "details": (
        "Заявка №7777 находится в обработке. "
        "Специалист назначен и будет на месте 28.12.2026 в 13:00."
    ),
}


def _request_id() -> str:
    return f"req-{uuid4().hex[:8]}"


def _error_response(
    *,
    status_code: int,
    request_id: str,
    code: str,
    message: str,
) -> JSONResponse:
    payload = APIErrorResponse(
        request_id=request_id,
        status="error",
        error=APIErrorDetail(code=code, message=message),
    )
    return JSONResponse(status_code=status_code, content=payload.model_dump())


@app.exception_handler(Exception)
async def unexpected_error(request: Request, exc: Exception) -> JSONResponse:
    request_id = _request_id()
    logger.exception(
        "Необработанная ошибка mock API (request_id=%s, path=%s)",
        request_id,
        request.url.path,
    )
    return _error_response(
        status_code=500,
        request_id=request_id,
        code="internal_error",
        message="Внутренняя ошибка сервиса заявок. Попробуйте позже.",
    )


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok", "service": "mock-api"}


@app.get(
    "/acquiring/{request_number}",
    response_model=AcquiringSuccessResponse,
)
async def acquiring_info(
    request_number: str,
    x_trace_id: Annotated[str | None, Header(alias="X-Trace-Id")] = None,
) -> AcquiringSuccessResponse | JSONResponse:
    request_id = _request_id()
    if not _NUMBER_RE.fullmatch(request_number):
        logger.info(
            "Некорректный номер заявки (request_id=%s, trace=%s)",
            request_id,
            x_trace_id,
        )
        return _error_response(
            status_code=422,
            request_id=request_id,
            code="invalid_request_number",
            message="Номер заявки должен состоять из 1–20 цифр.",
        )

    if request_number == "5000":
        logger.warning(
            "Смоделирован внутренний сбой (request_id=%s, trace=%s)",
            request_id,
            x_trace_id,
        )
        return _error_response(
            status_code=500,
            request_id=request_id,
            code="internal_error",
            message="Внутренняя ошибка сервиса заявок. Попробуйте позже.",
        )

    if request_number != "7777":
        logger.info(
            "Заявка не найдена (request_id=%s, number=%s, trace=%s)",
            request_id,
            request_number,
            x_trace_id,
        )
        return _error_response(
            status_code=404,
            request_id=request_id,
            code="request_not_found",
            message=f"Заявка №{request_number} не найдена.",
        )

    logger.info(
        "Заявка 7777 выдана (request_id=%s, trace=%s)",
        request_id,
        x_trace_id,
    )
    return AcquiringSuccessResponse(
        request_id=request_id,
        status="success",
        data=AcquiringData(**_ACQUIRING_DATA),
    )
