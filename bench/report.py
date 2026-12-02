"""Turn a results folder into charts + a markdown table.

Usage:  python -m bench.report results/<run_id>
        python -m bench.report latest
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


def resolve(arg: str) -> Path:
    if arg == "latest":
        runs = sorted(p for p in (ROOT / "results").iterdir() if (p / "summary.csv").exists())
        if not runs:
            sys.exit("no runs found in results/")
        return runs[-1]
    return Path(arg)


def line_chart(df: pd.DataFrame, y: str, ylabel: str, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for name, g in df.groupby("experiment"):
        g = g.sort_values("concurrency")
        ax.plot(g["concurrency"], g[y], marker="o", linewidth=2, label=name)
    ax.set_xlabel("Concurrent users")
    ax.set_ylabel(ylabel)
    ax.set_xscale("log", base=2)
    ax.set_xticks(sorted(df["concurrency"].unique()))
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.grid(alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def main() -> None:
    run_dir = resolve(sys.argv[1] if len(sys.argv) > 1 else "latest")
    df = pd.read_csv(run_dir / "summary.csv")
    charts = run_dir / "charts"
    charts.mkdir(exist_ok=True)
    line_chart(df, "throughput_tok_s", "Total throughput (tokens/sec)", charts / "throughput.png")
    line_chart(df, "ttft_p95_s", "TTFT p95 (seconds)", charts / "ttft_p95.png")
    line_chart(df, "latency_p95_s", "End-to-end latency p95 (seconds)", charts / "latency_p95.png")
    line_chart(df, "decode_tps_mean", "Per-user decode speed (tokens/sec)", charts / "decode_tps.png")

    cols = ["experiment", "precision", "concurrency", "ttft_p50_s", "ttft_p95_s",
            "latency_p95_s", "decode_tps_mean", "throughput_tok_s", "n_ok", "n_requests"]
    table = df[cols].round(3).to_markdown(index=False)
    (run_dir / "report.md").write_text(f"# Benchmark report: {run_dir.name}\n\n{table}\n\n"
                                       "![throughput](charts/throughput.png)\n"
                                       "![ttft](charts/ttft_p95.png)\n"
                                       "![latency](charts/latency_p95.png)\n"
                                       "![decode](charts/decode_tps.png)\n")
    print(table)
    print(f"\nCharts + report.md written to {run_dir}")


if __name__ == "__main__":
    main()
