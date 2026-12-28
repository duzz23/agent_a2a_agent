"""Настройка консольного логирования сервисов."""

from __future__ import annotations

import logging

_FORMAT = "%(asctime)s %(levelname)s %(name)s: %(message)s"


def configure_logging(level: str) -> None:
    """Добавляет консольный обработчик, если его ещё нет."""

    numeric = getattr(logging, level.upper(), logging.INFO)
    root = logging.getLogger()
    root.setLevel(numeric)
    if not any(getattr(handler, "_a2a_console", False) for handler in root.handlers):
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter(_FORMAT))
        handler._a2a_console = True  # type: ignore[attr-defined]
        root.addHandler(handler)
