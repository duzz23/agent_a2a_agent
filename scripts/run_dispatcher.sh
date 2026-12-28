#!/usr/bin/env bash
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"
PYTHON="${PYTHON:-$ROOT_DIR/.venv/bin/python}"
if [[ ! -x "$PYTHON" ]]; then
  echo "Не найден Python из виртуального окружения: $PYTHON" >&2
  echo "Создайте .venv и установите requirements.txt (см. README)." >&2
  exit 1
fi
exec "$PYTHON" -m uvicorn dispatcher_agent:app \
  --host "${HOST:-127.0.0.1}" --port "${DISPATCHER_PORT:-8000}" --log-level info
