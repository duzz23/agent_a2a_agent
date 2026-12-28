from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import httpx
import pytest

from a2a_core.config import Settings
from a2a_core.contracts import ConversationTurn, Intent
from a2a_core.llm import (
    LLMOutputError,
    LLMUnavailableError,
    OllamaLLM,
)


class FakeOllamaClient:
    def __init__(
        self,
        *,
        classification_outputs: list[str] | None = None,
        classification_error: Exception | None = None,
        stream_parts: list[str] | None = None,
    ) -> None:
        self.classification_outputs = list(classification_outputs or [])
        self.classification_error = classification_error
        self.stream_parts = stream_parts or ["Первая ", "часть."]
        self.calls: list[dict[str, Any]] = []

    async def chat(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        if not kwargs.get("stream"):
            if self.classification_error is not None:
                raise self.classification_error
            if not self.classification_outputs:
                raise AssertionError("Нет заготовленного ответа классификатора")
            content = self.classification_outputs.pop(0)
            return SimpleNamespace(message=SimpleNamespace(content=content))

        async def generator():
            for part in self.stream_parts:
                yield SimpleNamespace(message=SimpleNamespace(content=part))

        return generator()

    async def close(self) -> None:
        return None


async def test_classifier_accepts_valid_json(settings: Settings) -> None:
    client = FakeOllamaClient(classification_outputs=['{"intent": "acquiring"}'])
    llm = OllamaLLM(settings, client=client)  # type: ignore[arg-type]
    intent = await llm.classify_intent(
        "Не работает эквайринг",
        [ConversationTurn(role="user", content="Здравствуйте")],
    )
    assert intent is Intent.ACQUIRING
    assert len(client.calls) == 1
    messages = client.calls[0]["messages"]
    assert "Здравствуйте" in messages[1]["content"]
    assert client.calls[0]["format"]["required"] == ["intent"]


async def test_classifier_repairs_invalid_json_once(settings: Settings) -> None:
    client = FakeOllamaClient(
        classification_outputs=[
            "не JSON",
            '```json\n{"intent": "unclear"}\n```',
        ]
    )
    llm = OllamaLLM(settings, client=client)  # type: ignore[arg-type]
    intent = await llm.classify_intent("???", [])
    assert intent is Intent.UNCLEAR
    assert len(client.calls) == 2


async def test_classifier_raises_after_two_invalid_answers(settings: Settings) -> None:
    client = FakeOllamaClient(classification_outputs=["не JSON", "снова не JSON"])
    llm = OllamaLLM(settings, client=client)  # type: ignore[arg-type]
    with pytest.raises(LLMOutputError):
        await llm.classify_intent("???", [])


async def test_classifier_maps_connection_error_to_unavailable(settings: Settings) -> None:
    client = FakeOllamaClient(
        classification_error=httpx.ConnectError("Ollama недоступна")
    )
    llm = OllamaLLM(settings, client=client)  # type: ignore[arg-type]
    with pytest.raises(LLMUnavailableError):
        await llm.classify_intent("эквайринг", [])


async def test_stream_answer_yields_tokens_and_grounds_prompt(settings: Settings) -> None:
    client = FakeOllamaClient(stream_parts=["Заявка ", "в обработке."])
    llm = OllamaLLM(settings, client=client)  # type: ignore[arg-type]
    chunks = [
        chunk
        async for chunk in llm.stream_answer(
            details="Заявка №7777 в обработке. Специалист назначен.",
            user_query="Что с заявкой?",
            conversation_context=[],
        )
    ]
    assert chunks == ["Заявка ", "в обработке."]
    assert client.calls[0]["stream"] is True
    prompt = client.calls[0]["messages"][1]["content"]
    assert "Заявка №7777 в обработке" in prompt
    assert "Не пиши, что специалист выехал" in client.calls[0]["messages"][0]["content"]
