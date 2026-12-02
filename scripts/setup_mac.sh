#!/usr/bin/env bash
# One-time setup on an Apple Silicon Mac. No Homebrew, no paid services.
set -euo pipefail
cd "$(dirname "$0")/.."

# MLX wheels can lag behind the newest Python. Prefer 3.12/3.13 if installed, else 3.14.
PY=""
for v in python3.12 python3.13 python3.14; do
  if command -v "$v" >/dev/null 2>&1; then PY="$v"; break; fi
done
[ -z "$PY" ] && { echo "Install Python 3.12+ from python.org first."; exit 1; }
echo "Using $PY"

$PY -m venv venv
source venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt

echo "--- Installing llama.cpp (prebuilt Metal binary) ---"
python scripts/install_llamacpp.py

echo
echo "Setup complete. Next:"
echo "  source venv/bin/activate"
echo "  make selftest        # check the harness with a fake server (30 seconds)"
echo "  make models          # download Qwen2.5-1.5B in all precisions (~6 GB)"
echo "  make bench           # run the real benchmark"
