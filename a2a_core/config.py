"""Настройки сервисов. Значения читаются из окружения и файла .env."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Адреса локальной инфраструктуры.
    mock_api_url: str = "http://127.0.0.1:8001"
    acquiring_a2a_url: str = "http://127.0.0.1:8002/a2a/handoffs"
    dispatcher_url: str = "http://127.0.0.1:8000"
    ollama_host: str = "http://127.0.0.1:11434"
    ollama_model: str = "qwen3.5:4b"

    # Параметры модели.
    ollama_temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    ollama_classifier_temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    ollama_think: bool = False
    ollama_connect_timeout_seconds: float = Field(default=5.0, gt=0)
    ollama_timeout_seconds: float = Field(default=180.0, gt=0)

    # Вызов mock API.
    mock_api_connect_timeout_seconds: float = Field(default=2.0, gt=0)
    mock_api_read_timeout_seconds: float = Field(default=5.0, gt=0)
    mock_api_max_attempts: int = Field(default=3, ge=1, le=10)
    mock_api_retry_base_delay_seconds: float = Field(default=0.25, ge=0, le=30)

    # Вызов Acquiring Agent по A2A.
    acquiring_connect_timeout_seconds: float = Field(default=5.0, gt=0)
    acquiring_read_timeout_seconds: float = Field(default=180.0, gt=0)

    # Локальная история и контекст.
    history_db_path: Path = Path("data/history.sqlite3")
    history_context_turns: int = Field(default=6, ge=0, le=25)
    history_context_max_chars: int = Field(default=6000, ge=0, le=100000)
    max_message_chars: int = Field(default=4000, ge=1, le=100000)
    max_output_chars: int = Field(default=12000, ge=100, le=100000)

    # Сценарий без номера заявки. Пустое значение отключает значение по умолчанию.
    default_request_number: str | None = "7777"

    log_level: str = "INFO"

    @field_validator(
        "mock_api_url",
        "dispatcher_url",
        "ollama_host",
        "acquiring_a2a_url",
        mode="after",
    )
    @classmethod
    def strip_trailing_slash(cls, value: str) -> str:
        return value.rstrip("/")

    @field_validator("default_request_number", mode="before")
    @classmethod
    def empty_default_number_is_none(cls, value: object) -> object:
        if value is None:
            return None
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @field_validator("default_request_number", mode="after")
    @classmethod
    def validate_default_number(cls, value: str | None) -> str | None:
        if value is not None and (
            not value.isdigit() or len(value) > 20
        ):
            raise ValueError(
                "DEFAULT_REQUEST_NUMBER должен содержать от 1 до 20 цифр"
            )
        return value

    @field_validator("log_level", mode="after")
    @classmethod
    def normalize_log_level(cls, value: str) -> str:
        return value.upper()


@lru_cache
def get_settings() -> Settings:
    return Settings()
