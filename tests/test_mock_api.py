from __future__ import annotations

import httpx

from mock_api import app as mock_app


async def _client() -> httpx.AsyncClient:
    return httpx.AsyncClient(
        transport=httpx.ASGITransport(app=mock_app),
        base_url="http://test",
    )


async def test_7777_returns_assignment_context() -> None:
    async with await _client() as client:
        response = await client.get(
            "/acquiring/7777",
            headers={"X-Trace-Id": "trace-1"},
        )
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "success"
    assert body["request_id"].startswith("req-")
    assert body["data"]["client_id"] == "client-abc"
    assert body["data"]["issue"] == "acquiring"
    assert "28.12.2026" in body["data"]["details"]
    assert "13:00" in body["data"]["details"]


async def test_unknown_request_gets_structured_404() -> None:
    async with await _client() as client:
        response = await client.get("/acquiring/1234")
    assert response.status_code == 404
    body = response.json()
    assert body["status"] == "error"
    assert body["error"]["code"] == "request_not_found"
    assert body["request_id"].startswith("req-")


async def test_invalid_number_gets_structured_422() -> None:
    async with await _client() as client:
        response = await client.get("/acquiring/not-a-number")
    assert response.status_code == 422
    body = response.json()
    assert body["status"] == "error"
    assert body["error"]["code"] == "invalid_request_number"


async def test_5000_is_reproducible_internal_error() -> None:
    async with await _client() as client:
        response = await client.get("/acquiring/5000")
    assert response.status_code == 500
    body = response.json()
    assert body["status"] == "error"
    assert body["error"]["code"] == "internal_error"


async def test_health() -> None:
    async with await _client() as client:
        response = await client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"
