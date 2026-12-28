"""Детерминированное извлечение номера заявки и тема-фолбэк."""

from __future__ import annotations

import re

from a2a_core.contracts import Intent

# Границы не дают принять дату/время (28.12.2026, 13:00) за номер заявки.
_BOUNDARY_BEFORE = r"(?<![\d./:+-])"
_BOUNDARY_AFTER = r"(?![\d./:+-])"
_NUMBER = r"(\d{1,20})"

_KEYWORD_RE = re.compile(
    rf"(?:заявк[а-яё]*|обращени[а-яё]*|request)\D{{0,30}}?"
    rf"{_BOUNDARY_BEFORE}{_NUMBER}{_BOUNDARY_AFTER}",
    re.IGNORECASE,
)
_HASH_RE = re.compile(
    rf"(?:№|#)\s*{_BOUNDARY_BEFORE}{_NUMBER}{_BOUNDARY_AFTER}",
)
_STANDALONE_RE = re.compile(
    rf"{_BOUNDARY_BEFORE}(\d{{4,20}}){_BOUNDARY_AFTER}",
)

_ACQUIRING_RE = re.compile(
    r"эквайринг|acquiring|торговый\s+терминал|pos[-\s]?терминал",
    re.IGNORECASE,
)

REASON_TEMPLATE = (
    "Тема запроса — эквайринг, требуется проверка заявки №{request_number}"
)


def extract_request_numbers(text: str) -> list[str]:
    """Возвращает уникальные номера в порядке появления.

    Явные конструкции («заявка 7777», «№7777») и отдельные 4–20-значные
    последовательности считаются кандидатами. Если кандидатов несколько,
    Диспетчер задаёт уточняющий вопрос, а не выбирает номер наугад.
    """

    matches: list[tuple[int, str]] = []
    for pattern in (_KEYWORD_RE, _HASH_RE, _STANDALONE_RE):
        for match in pattern.finditer(text):
            # Во всех трёх выражениях интересующий нас номер — последняя группа.
            matches.append((match.start(), match.group(match.lastindex or 1)))

    numbers: list[str] = []
    seen: set[str] = set()
    for _, number in sorted(matches, key=lambda item: item[0]):
        if number not in seen:
            seen.add(number)
            numbers.append(number)
    return numbers


def fallback_intent(text: str) -> Intent:
    """Запасная классификация только для однозначных формулировок.

    Используется исключительно после невалидного ответа модели; при
    недоступности Ollama этот фолбэк не применяется.
    """

    if _ACQUIRING_RE.search(text):
        return Intent.ACQUIRING
    return Intent.UNCLEAR


def build_reason(request_number: str) -> str:
    return REASON_TEMPLATE.format(request_number=request_number)
