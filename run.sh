#!/usr/bin/env bash
# Starts MyAssistent. Your browser opens at http://localhost:8501
set -euo pipefail
cd "$(dirname "$0")"
if [ ! -x .venv/bin/python ]; then
  echo "The virtual environment is missing. Run: bash setup.sh"
  exit 1
fi
exec .venv/bin/python -m streamlit run app.py
