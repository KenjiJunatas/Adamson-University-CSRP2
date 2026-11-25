#!/usr/bin/env bash
# One-click start for Mac/Linux. Needs Python 3.11 or newer.
set -e
cd "$(dirname "$0")"
if [ ! -x .venv/bin/python ]; then
  echo "First run: setting up, this takes a few minutes..."
  python3 -m venv .venv
  .venv/bin/python -m pip install --upgrade pip
  .venv/bin/python -m pip install -r requirements.txt
fi
.venv/bin/python -m pytest -q
.venv/bin/python -m streamlit run app/streamlit_app.py
