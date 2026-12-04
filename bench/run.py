"""Run the benchmark sweep defined in a YAML config.

Usage:
    python -m bench.run --config configs/experiments.yaml
    python -m bench.run --config configs/experiments.yaml --only llamacpp-q4
"""
from __future__ import annotations

import argparse
import asyncio
import csv
import json
import os
import platform
import time
from dataclasses import asdict
from pathlib import Path

import yaml

from bench.loadgen import run_load, warmup
from bench.servers import EngineServer, cool_down, first_visible_gpu, gpu_info, gpu_temp_c

ROOT = Path(__file__).resolve().parent.parent


def load_prompts(path: Path) -> list[str]:
    with open(path) as f:
        return [json.loads(line)["prompt"] for line in f if line.strip()]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/experiments.yaml")
    ap.add_argument("--only", nargs="*", help="run only these experiment names")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(ROOT / args.config))
    defaults = cfg.get("defaults", {})
    prompts = load_prompts(ROOT / defaults.get("prompts", "prompts/prompts.jsonl"))
    run_id = time.strftime("%Y%m%d-%H%M%S")
    out_dir = ROOT / "results" / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "summary.csv"
    raw_path = out_dir / "requests.jsonl"
    meta = {"run_id": run_id, "machine": platform.platform(), "gpus": gpu_info(),
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"), "processor": platform.processor(),
            "config": cfg}
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"Results -> {out_dir}")

    writer = None
    with open(summary_path, "w", newline="") as sf, open(raw_path, "w") as rf:
        for exp in cfg["experiments"]:
            if args.only and exp["name"] not in args.only:
                continue
            if exp.get("skip"):
                continue
            print(f"\n=== {exp['name']} ({exp['engine']} / {exp['precision']}) ===")
            port = exp.get("port", defaults.get("port", 8080))
            if defaults.get("cooldown_gpu_temp_c") is not None:
                cool_down(defaults["cooldown_gpu_temp_c"], defaults.get("cooldown_max_wait_s", 600))
            try:
                with EngineServer(exp["engine"], exp["model"], port, exp.get("extra", {})) as srv:
                    served_name = exp.get("served_model_name", exp["model"])
                    asyncio.run(warmup(srv.base_url, served_name))
                    for conc in exp.get("concurrency", defaults.get("concurrency", [1, 4, 8])):
                        temp = gpu_temp_c(first_visible_gpu())
                        n_req = max(conc * defaults.get("requests_per_user", 4),
                                    defaults.get("min_requests", 8))
                        s = asyncio.run(run_load(
                            srv.base_url, served_name, prompts, conc, n_req,
                            max_tokens=defaults.get("max_tokens", 256),
                            temperature=defaults.get("temperature", 0.0)))
                        row = {"experiment": exp["name"], "engine": exp["engine"],
                               "model_family": exp.get("model_family", ""),
                               "precision": exp["precision"], **s.to_row(),
                               "gpu_temp_c_start": temp}
                        if writer is None:
                            writer = csv.DictWriter(sf, fieldnames=list(row.keys()))
                            writer.writeheader()
                        writer.writerow(row)
                        sf.flush()
                        for r in s.results:
                            rf.write(json.dumps({"experiment": exp["name"], **asdict(r)}) + "\n")
                        fmt = lambda v: f"{v:.3f}" if isinstance(v, float) else "-"
                        print(f"  users={conc:>3}  ok={s.n_ok}/{s.n_requests}  "
                              f"TTFT p50={fmt(s.ttft_p50_s)}s p95={fmt(s.ttft_p95_s)}s  "
                              f"latency p95={fmt(s.latency_p95_s)}s  "
                              f"throughput={s.throughput_tok_s:.1f} tok/s")
            except Exception as e:
                print(f"  FAILED: {e}")

    print(f"\nDone. Summary: {summary_path}\nMake charts: python -m bench.report {out_dir}")


if __name__ == "__main__":
    main()
