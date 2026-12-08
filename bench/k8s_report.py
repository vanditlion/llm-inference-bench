"""Week 5 chart: replicas and TTFT over time for the step-load runs (bench/k8s_load.py).

Usage:
    python -m bench.k8s_report results/<ts>-k8s-hpa-inflight results/<ts>-k8s-hpa-cpu \
        results/<ts>-k8s-fixed-1pod results/<ts>-k8s-fixed-4pods --out docs/k8s-hpa-timeline.png
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

COLORS = {"hpa-inflight": "#2a6fdb", "hpa-cpu": "#e8833a", "fixed-1pod": "#8a8a8a", "fixed-4pods": "#3aa76d"}
NAMES = {"hpa-inflight": "HPA on in-flight requests", "hpa-cpu": "HPA on CPU (70%)",
         "fixed-1pod": "fixed 1 pod", "fixed-4pods": "fixed 4 pods"}


def label_of(d: Path) -> str:
    return d.name.split("-k8s-", 1)[1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--out", default="docs/k8s-hpa-timeline.png")
    args = ap.parse_args()
    runs = [Path(r) for r in args.runs]

    fig, (ax_u, ax_r, ax_t) = plt.subplots(3, 1, figsize=(10, 9), sharex=True,
                                           gridspec_kw={"height_ratios": [1, 2, 3]})
    first = list(csv.DictReader(open(runs[0] / "timeline.csv")))
    ax_u.step([float(r["t_s"]) for r in first], [int(r["users"]) for r in first], where="post", color="black")
    ax_u.set_ylabel("users")
    ax_u.set_title("Step load on llama.cpp (k3s, CPU, Qwen2.5-1.5B Q4_K_M): replicas and TTFT over time")

    for d in runs:
        lab = label_of(d)
        tl = list(csv.DictReader(open(d / "timeline.csv")))
        if lab.startswith("hpa"):
            ax_r.step([float(r["t_s"]) for r in tl], [int(r["ready_replicas"] or 0) for r in tl], where="post",
                      color=COLORS.get(lab), label=NAMES.get(lab, lab), lw=2)
        reqs = [json.loads(line) for line in open(d / "requests.jsonl")]
        ok = [r for r in reqs if r["ok"]]
        ax_t.scatter([r["t_start_s"] for r in ok], [r["ttft_s"] for r in ok], s=10, alpha=0.6,
                     color=COLORS.get(lab), label=NAMES.get(lab, lab))

    ax_r.set_ylabel("ready pods")
    ax_r.set_ylim(0, 4.6)
    ax_r.set_yticks([1, 2, 3, 4])
    ax_r.legend(loc="upper left")
    ax_t.set_yscale("log")
    ax_t.set_ylabel("TTFT per request (s, log)")
    ax_t.set_xlabel("time since start of run (s)")
    ax_t.legend(loc="upper left", markerscale=2)
    for ax in (ax_u, ax_r, ax_t):
        ax.grid(alpha=0.3)
    fig.tight_layout()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=150)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
