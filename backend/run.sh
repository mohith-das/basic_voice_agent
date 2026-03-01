#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

PYTHON_BIN="${PYTHON_BIN:-python3}"
if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
  echo "Python interpreter not found: $PYTHON_BIN"
  echo "Set PYTHON_BIN to a valid executable, e.g. PYTHON_BIN=python3.11 ./run.sh"
  exit 1
fi

PY_MAJOR="$("$PYTHON_BIN" -c 'import sys; print(sys.version_info.major)')"
PY_MINOR="$("$PYTHON_BIN" -c 'import sys; print(sys.version_info.minor)')"
if [[ "$PY_MAJOR" -ne 3 || "$PY_MINOR" -lt 10 || "$PY_MINOR" -gt 11 ]]; then
  echo "Unsupported Python version: $("$PYTHON_BIN" --version 2>&1)"
  echo "This project currently requires Python 3.10 or 3.11 (TTS dependency is not available on 3.12+)."
  echo "Try: PYTHON_BIN=python3.11 ./run.sh"
  exit 1
fi

if [[ ! -d ".venv" ]]; then
  "$PYTHON_BIN" -m venv .venv
fi

source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt

exec uvicorn main:app --host 0.0.0.0 --port 8000
