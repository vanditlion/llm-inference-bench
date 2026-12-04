#!/usr/bin/env bash
# Set up vLLM + this harness in a Kaggle GPU notebook (Accelerator: GPU T4, Internet: on).
# Kaggle wipes installed packages when the session stops, so re-run this at the start of each session.
# vLLM gets its own venv so it never fights Kaggle's preinstalled PyTorch.
#   bash scripts/kaggle_setup.sh                    # latest vLLM
#   VLLM_VERSION=0.x.y bash scripts/kaggle_setup.sh # pin the version you benchmarked
set -euo pipefail
cd "$(dirname "$0")/.."
VENV=${VENV:-/tmp/venv}
PY="$VENV/bin/python"

command -v nvidia-smi >/dev/null || { echo "No NVIDIA GPU: set Accelerator to GPU T4 in Session options"; exit 1; }
pip install -q uv
[ -x "$PY" ] || uv venv "$VENV" --python 3.12 -q
uv pip install --python "$PY" -q "vllm${VLLM_VERSION:+==$VLLM_VERSION}" --torch-backend=auto
uv pip install --python "$PY" -q -r requirements.txt
"$PY" - <<'PY'
import torch, vllm
print(f"vllm {vllm.__version__} | torch {torch.__version__} | cuda {torch.version.cuda} | "
      f"gpu {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NONE'}")
PY
echo "Ready. Run: CUDA_VISIBLE_DEVICES=0 $PY -m bench.run --config configs/vllm_kaggle.yaml"
