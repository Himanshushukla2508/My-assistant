#!/usr/bin/env bash
# One-time setup for MyAssistent on Linux and macOS.
# Usage:  bash setup.sh          (add --dev to also install pytest)
# It does NOT install Ollama or download any AI model (see README.md).
set -euo pipefail
cd "$(dirname "$0")"

DEV=0
if [ "${1:-}" = "--dev" ]; then DEV=1; fi

echo "== MyAssistent setup =="

PY=""
for candidate in python3.12 python3.11 python3.13 python3.10 python3; do
  if command -v "$candidate" >/dev/null 2>&1; then
    version=$("$candidate" -c 'import sys; print("%d.%d" % sys.version_info[:2])')
    case "$version" in
      3.10|3.11|3.12|3.13) PY="$candidate"; break ;;
    esac
  fi
done
if [ -z "$PY" ]; then
  echo "ERROR: Python 3.10-3.13 was not found. Install Python 3.12 and run this script again."
  exit 1
fi
echo "Using $PY ($("$PY" --version))"

if [ ! -x .venv/bin/python ]; then
  echo "Creating the virtual environment in .venv ..."
  "$PY" -m venv .venv
fi

.venv/bin/python -m pip install --upgrade pip

echo "Installing PyTorch (CPU-only build where available) ..."
if [ "$(uname)" = "Darwin" ]; then
  .venv/bin/python -m pip install torch
else
  .venv/bin/python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
fi

REQUIREMENTS=requirements.txt
if [ "$DEV" -eq 1 ]; then REQUIREMENTS=requirements-dev.txt; fi
echo "Installing packages from $REQUIREMENTS ..."
.venv/bin/python -m pip install -r "$REQUIREMENTS"

if [ ! -f .env ]; then
  cp .env.example .env
  echo "Created .env from .env.example (edit it to change settings)."
fi
mkdir -p data logs

echo
echo "Setup finished."
echo "Next steps:"
echo "  1. Install Ollama from https://ollama.com/download (if you have not yet)"
echo "  2. Download the chat model:   ollama pull qwen3:4b"
echo "  3. Check everything:          .venv/bin/python scripts/check_setup.py"
echo "  4. Start the app:             bash run.sh"
