#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$PROJECT_ROOT"

APP_BUNDLE="$PROJECT_ROOT/build/FishTankRL.app"

if [[ $# -eq 0 && -d "$APP_BUNDLE" ]]; then
  echo "Launching Fish Tank RL desktop app..."
  if command -v open >/dev/null 2>&1 && open "$APP_BUNDLE"; then
    exit 0
  fi
  echo "Could not open Finder app bundle; falling back to terminal launch."
fi

if [[ -x ".venv/bin/python" ]]; then
  PYTHON=".venv/bin/python"
elif [[ -x ".venv/bin/python3" ]]; then
  PYTHON=".venv/bin/python3"
else
  PYTHON="${PYTHON:-$(command -v python3 || command -v python)}"
fi

if [[ -z "${PYTHON:-}" ]]; then
  echo "Could not find Python. Activate your environment or install Python 3.11+ first."
  echo "Press Enter to close..."
  read -r
  exit 1
fi

if [[ $# -eq 0 ]]; then
  echo "No .app bundle found; launching in terminal using Python directly."
else
  echo "Launching Fish Tank RL desktop preview..."
fi
if [[ ! -f "pyproject.toml" ]]; then
  echo "Could not find project root. Make sure you are running this file from the Fish Tank RL folder."
  echo "Press Enter to close..."
  read -r
  exit 1
fi

"$PYTHON" -m fish_tank.desktop "$@"

echo "Press Enter to close this window..."
read -r
