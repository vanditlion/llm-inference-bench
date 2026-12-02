"""Download the benchmark models from Hugging Face (free, no account needed for these).

  GGUF files (for llama.cpp) -> models/gguf/
  MLX models are cached by Hugging Face automatically (~/.cache/huggingface).

Usage:
  python scripts/download_models.py            # Qwen2.5-1.5B (≈ 6 GB total, all precisions)
  python scripts/download_models.py --size 0.5b   # smaller, for 8 GB Macs
"""
from __future__ import annotations

import argparse
from pathlib import Path

from huggingface_hub import hf_hub_download, snapshot_download

ROOT = Path(__file__).resolve().parent.parent

SIZES = {
    "0.5b": ("Qwen/Qwen2.5-0.5B-Instruct-GGUF", "qwen2.5-0.5b-instruct", "Qwen2.5-0.5B-Instruct"),
    "1.5b": ("Qwen/Qwen2.5-1.5B-Instruct-GGUF", "qwen2.5-1.5b-instruct", "Qwen2.5-1.5B-Instruct"),
    "3b": ("Qwen/Qwen2.5-3B-Instruct-GGUF", "qwen2.5-3b-instruct", "Qwen2.5-3B-Instruct"),
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", default="1.5b", choices=SIZES)
    ap.add_argument("--skip-mlx", action="store_true")
    ap.add_argument("--skip-gguf", action="store_true")
    a = ap.parse_args()
    gguf_repo, gguf_stem, mlx_stem = SIZES[a.size]

    if not a.skip_gguf:
        out = ROOT / "models" / "gguf"
        out.mkdir(parents=True, exist_ok=True)
        for quant in ["fp16", "q8_0", "q4_k_m"]:
            fname = f"{gguf_stem}-{quant}.gguf"
            print(f"GGUF  {gguf_repo}/{fname}")
            try:
                hf_hub_download(gguf_repo, fname, local_dir=out)
            except Exception as e:
                from huggingface_hub import list_repo_files
                avail = [f for f in list_repo_files(gguf_repo) if f.endswith(".gguf")]
                raise SystemExit(f"Could not download {fname} ({e}).\nFiles in the repo:\n  "
                                 + "\n  ".join(avail))

    if not a.skip_mlx:
        for q in ["bf16", "8bit", "4bit"]:
            repo = f"mlx-community/{mlx_stem}-{q}"
            print(f"MLX   {repo}")
            snapshot_download(repo)

    print("\nDone. If you picked a size other than 1.5b, update the model names in "
          "configs/experiments.yaml to match.")


if __name__ == "__main__":
    main()
