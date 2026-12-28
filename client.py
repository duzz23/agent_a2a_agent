"""Консольный клиент для потокового диалога с Диспетчером."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from typing import Any

import httpx

from a2a_core.config import Settings
from a2a_core.sse import aiter_sse, decode_sse_json


async def run(args: argparse.Namespace) -> int:
    settings = Settings()
    base_url = (args.url or settings.dispatcher_url).rstrip("/")
    endpoint = f"{base_url}/chat/stream"
    payload: dict[str, Any] = {"message": args.message}
    if args.session_id:
        payload["session_id"] = args.session_id

    session_id: str | None = None
    trace_id: str | None = None
    first_delta = True
    terminal_seen = False
    result_code = 0

    timeout = httpx.Timeout(300.0, connect=5.0)
    try:
        async with httpx.AsyncClient(timeout=timeout) as client, client.stream(
            "POST",
            endpoint,
            json=payload,
            headers={"Accept": "text/event-stream"},
        ) as response:
            if response.status_code != 200:
                body = await response.aread()
                print(
                    f"HTTP {response.status_code}: {body.decode(errors='replace')}",
                    file=sys.stderr,
                )
                return 1

            async for sse_event in aiter_sse(response.aiter_lines()):
                try:
                    data = decode_sse_json(sse_event)
                except ValueError:
                    print("Некорректное SSE-событие от сервера.", file=sys.stderr)
                    return 1
                if not isinstance(data, dict):
                    print("Сервер прислал не объект JSON.", file=sys.stderr)
                    return 1

                if sse_event.event == "meta":
                    session_id = str(data.get("session_id", ""))
                    trace_id = str(data.get("traceId", ""))
                    print(
                        f"[сессия {session_id}; трасса {trace_id}]",
                        file=sys.stderr,
                    )
                elif sse_event.event == "status":
                    print(
                        f"[{data.get('message', data.get('stage', 'статус'))}]",
                        file=sys.stderr,
                    )
                elif sse_event.event == "handoff":
                    print(
                        "[A2A] причина: "
                        f"{data.get('reason', '')}",
                        file=sys.stderr,
                    )
                    if args.show_protocol:
                        print(
                            json.dumps(data, ensure_ascii=False, indent=2),
                            file=sys.stderr,
                        )
                elif sse_event.event == "delta":
                    text = data.get("text")
                    if isinstance(text, str) and text:
                        first_delta = False
                        sys.stdout.write(text)
                        sys.stdout.flush()
                elif sse_event.event == "done":
                    if not first_delta:
                        sys.stdout.write("\n")
                        sys.stdout.flush()
                    terminal_seen = True
                    result_code = 0
                    print(
                        "[готово] исход: "
                        f"{data.get('outcome', 'unknown')}; "
                        f"сессия: {data.get('session_id', session_id)}; "
                        f"трасса: {data.get('traceId', trace_id)}",
                        file=sys.stderr,
                    )
                    break
                elif sse_event.event == "error":
                    if not first_delta:
                        sys.stdout.write("\n")
                        sys.stdout.flush()
                    terminal_seen = True
                    result_code = 1
                    print(
                        "[ошибка] "
                        f"{data.get('message', 'неизвестная ошибка')} "
                        f"(код: {data.get('code', 'unknown')})",
                        file=sys.stderr,
                    )
                    break
    except httpx.HTTPError as exc:
        print(f"Не удалось подключиться к Диспетчеру: {exc}", file=sys.stderr)
        return 1

    if not terminal_seen:
        print("Поток завершился без итогового события.", file=sys.stderr)
        return 1
    return result_code


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Потоковый клиент A2A-системы проверки заявок на эквайринг.",
    )
    parser.add_argument(
        "-m",
        "--message",
        default="У меня не работает эквайринг",
        help="Текст сообщения",
    )
    parser.add_argument(
        "--session-id",
        default=None,
        help="Идентификатор существующей сессии для продолжения диалога",
    )
    parser.add_argument(
        "--url",
        default=None,
        help="Базовый URL Диспетчера (по умолчанию DISPATCHER_URL или localhost:8000)",
    )
    parser.add_argument(
        "--show-protocol",
        action="store_true",
        help="Печатать полный JSON handoff",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    return asyncio.run(run(args))


if __name__ == "__main__":
    raise SystemExit(main())
