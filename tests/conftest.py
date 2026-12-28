from __future__ import annotations

from pathlib import Path

import pytest

from a2a_core.config import Settings


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(
        _env_file=None,
        mock_api_url="http://mock.test",
        acquiring_a2a_url="http://acquiring.test/a2a/handoffs",
        dispatcher_url="http://dispatcher.test",
        ollama_host="http://ollama.test",
        ollama_model="test-model",
        history_db_path=tmp_path / "history.sqlite3",
        mock_api_max_attempts=3,
        mock_api_retry_base_delay_seconds=0.0,
        history_context_turns=3,
        history_context_max_chars=10_000,
        default_request_number="7777",
    )
