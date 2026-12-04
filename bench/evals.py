"""Accuracy evals (GSM8K + an MMLU slice) through the same OpenAI-compatible
endpoint the speed benchmark uses, so quality and speed come from one serving path.

Usage:
    python -m bench.evals --config configs/experiments.yaml --only mlx-4bit
    python -m bench.evals --only mlx-4bit --n-gsm8k 20 --n-mmlu 2   # quick smoke test

Fixed slices (same questions for every model): the first N GSM8K test problems and
the first M test questions of each MMLU subject below. Greedy decoding (temperature 0).
"""
from __future__ import annotations

import argparse
import asyncio
import csv
import json
import os
import math
import platform
import re
import time
from pathlib import Path

import httpx
import pandas as pd
import yaml
from huggingface_hub import hf_hub_download

from bench.servers import EngineServer, gpu_info

ROOT = Path(__file__).resolve().parent.parent

# 10 subjects spread across STEM, humanities, social science and professional topics.
MMLU_SUBJECTS = [
    "high_school_mathematics", "college_computer_science", "high_school_physics",
    "high_school_biology", "philosophy", "world_religions", "high_school_us_history",
    "us_foreign_policy", "marketing", "nutrition",
]
LETTERS = "ABCD"


# ---------------------------------------------------------------- data
def load_gsm8k(n: int) -> list[dict]:
    path = hf_hub_download("openai/gsm8k", "main/test-00000-of-00001.parquet", repo_type="dataset")
    df = pd.read_parquet(path).head(n)
    items = []
    for i, row in enumerate(df.itertuples()):
        gold = row.answer.split("####")[-1].strip().replace(",", "")
        prompt = (f"{row.question}\n\nSolve this step by step. "
                  "End your response with the line: The answer is <number>.")
        items.append({"task": "gsm8k", "id": i, "prompt": prompt, "gold": gold})
    return items


def load_mmlu(per_subject: int) -> list[dict]:
    items = []
    for subject in MMLU_SUBJECTS:
        path = hf_hub_download("cais/mmlu", f"{subject}/test-00000-of-00001.parquet",
                               repo_type="dataset")
        df = pd.read_parquet(path).head(per_subject)
        for i, row in enumerate(df.itertuples()):
            choices = "\n".join(f"{L}. {c}" for L, c in zip(LETTERS, row.choices))
            prompt = (f"The following is a multiple choice question about "
                      f"{subject.replace('_', ' ')}.\n\n{row.question}\n{choices}\n\n"
                      "Answer with only the letter (A, B, C, or D) of the correct option.")
            items.append({"task": "mmlu", "id": f"{subject}/{i}", "subject": subject,
                          "prompt": prompt, "gold": LETTERS[int(row.answer)]})
    return items


# ---------------------------------------------------------------- scoring
_NUM = r"-?\d[\d,]*(?:\.\d+)?"


def extract_number(text: str) -> str | None:
    m = re.findall(rf"answer(?: is)?[:\s*]*\$?\s*({_NUM})", text, flags=re.IGNORECASE)
    nums = m or re.findall(_NUM, text)  # fall back to the last number in the response
    if not nums:
        return None
    s = nums[-1].replace(",", "").rstrip(".")
    try:  # "18.00" == "18"
        f = float(s)
        return str(int(f)) if f.is_integer() else str(f)
    except ValueError:
        return s


def extract_letter(text: str) -> str | None:
    t = text.strip()
    m = re.match(r"^\(?([ABCD])\b", t) or re.search(r"answer is[:\s]*\(?([ABCD])\b", t, re.I) \
        or re.search(r"\b([ABCD])\b", t)
    return m.group(1).upper() if m else None


def score(item: dict, text: str) -> tuple[str | None, bool]:
    pred = extract_number(text) if item["task"] == "gsm8k" else extract_letter(text)
    return pred, pred is not None and pred == item["gold"]


# ---------------------------------------------------------------- requests
async def ask(client: httpx.AsyncClient, base_url: str, model: str, item: dict,
              max_tokens: int, sem: asyncio.Semaphore) -> dict:
    payload = {"model": model, "messages": [{"role": "user", "content": item["prompt"]}],
               "max_tokens": max_tokens, "temperature": 0.0}
    async with sem:
        t0 = time.perf_counter()
        try:
            r = await client.post(f"{base_url}/v1/chat/completions", json=payload)
            r.raise_for_status()
            text = r.json()["choices"][0]["message"]["content"] or ""
            err = None
        except Exception as e:
            text, err = "", f"{type(e).__name__}: {e}"
        dt = time.perf_counter() - t0
    pred, correct = score(item, text)
    return {"task": item["task"], "id": item["id"], "subject": item.get("subject"),
            "gold": item["gold"], "pred": pred, "correct": correct, "error": err,
            "latency_s": round(dt, 3), "response": text}


async def run_items(base_url: str, model: str, items: list[dict], max_tokens: int,
                    concurrency: int) -> list[dict]:
    sem = asyncio.Semaphore(concurrency)
    limits = httpx.Limits(max_connections=concurrency + 4)
    async with httpx.AsyncClient(timeout=600, limits=limits) as client:
        return await asyncio.gather(*[ask(client, base_url, model, it, max_tokens, sem)
                                      for it in items])


def summarize(rows: list[dict]) -> dict:
    n = len(rows)
    k = sum(r["correct"] for r in rows)
    acc = k / n if n else 0.0
    # 95% Wilson interval: honest error bars for a few hundred questions
    z = 1.96
    den = 1 + z * z / n
    mid = (acc + z * z / (2 * n)) / den
    half = z * math.sqrt(acc * (1 - acc) / n + z * z / (4 * n * n)) / den
    return {"n": n, "correct": k, "accuracy": round(acc, 4),
            "ci95_low": round(mid - half, 4), "ci95_high": round(mid + half, 4),
            "n_unparsed": sum(r["pred"] is None for r in rows),
            "n_errors": sum(r["error"] is not None for r in rows)}


# ---------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/experiments.yaml")
    ap.add_argument("--only", nargs="*", help="run only these experiment names")
    ap.add_argument("--tasks", nargs="*", default=["gsm8k", "mmlu"])
    ap.add_argument("--n-gsm8k", type=int, default=250)
    ap.add_argument("--n-mmlu", type=int, default=25, help="questions per MMLU subject")
    ap.add_argument("--concurrency", type=int, default=8)
    args = ap.parse_args()

    cfg = yaml.safe_load(open(ROOT / args.config))
    defaults = cfg.get("defaults", {})
    tasks = {}
    if "gsm8k" in args.tasks:
        tasks["gsm8k"] = (load_gsm8k(args.n_gsm8k), 512)
    if "mmlu" in args.tasks:
        tasks["mmlu"] = (load_mmlu(args.n_mmlu), 16)

    run_id = time.strftime("%Y%m%d-%H%M%S") + "-evals"
    out_dir = ROOT / "results" / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = {"run_id": run_id, "machine": platform.platform(), "gpus": gpu_info(),
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"), "args": vars(args),
            "mmlu_subjects": MMLU_SUBJECTS, "temperature": 0.0}
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"Results -> {out_dir}")

    summary_rows = []
    with open(out_dir / "answers.jsonl", "w") as af:
        for exp in cfg["experiments"]:
            if args.only and exp["name"] not in args.only:
                continue
            if exp.get("skip"):
                continue
            print(f"\n=== {exp['name']} ({exp['engine']} / {exp['precision']}) ===")
            port = exp.get("port", defaults.get("port", 8080))
            with EngineServer(exp["engine"], exp["model"], port, exp.get("extra", {})) as srv:
                served = exp.get("served_model_name", exp["model"])
                for task, (items, max_tokens) in tasks.items():
                    t0 = time.perf_counter()
                    rows = asyncio.run(run_items(srv.base_url, served, items, max_tokens,
                                                 args.concurrency))
                    s = summarize(rows)
                    wall = time.perf_counter() - t0
                    print(f"  {task:6s} acc={s['accuracy']:.3f} "
                          f"[{s['ci95_low']:.3f}, {s['ci95_high']:.3f}]  "
                          f"{s['correct']}/{s['n']}  unparsed={s['n_unparsed']}  "
                          f"errors={s['n_errors']}  {wall:.0f}s")
                    summary_rows.append({"experiment": exp["name"], "engine": exp["engine"],
                                         "precision": exp["precision"], "task": task,
                                         **s, "wall_s": round(wall, 1)})
                    for r in rows:
                        af.write(json.dumps({"experiment": exp["name"], **r}) + "\n")
                    af.flush()

    with open(out_dir / "accuracy.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)
    print(f"\nDone. {out_dir / 'accuracy.csv'}")


if __name__ == "__main__":
    main()
