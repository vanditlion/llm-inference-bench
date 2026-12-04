"""Pair accuracy (bench.evals) with speed (bench.run): one table, one chart, paired tests.

Usage:
    python -m bench.quality_report results/<ts>-evals results/<speed_run> [results/<speed_run> ...]
    python -m bench.quality_report latest          # latest evals run + every speed run
    python -m bench.quality_report results/<mac>-evals results/<gpu>-evals results/<speed> ...
        # several evals runs (e.g. Mac + Kaggle T4): merged, report written to the last one

Speed numbers are averaged across all speed runs given. Model-vs-model accuracy
differences use an exact McNemar test, because every model answers the same questions.
"""
from __future__ import annotations

import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent

# (baseline, compared) pairs worth testing: precision loss within an engine, and engine vs engine.
PAIRS = [
    ("llamacpp-f16", "llamacpp-q8"), ("llamacpp-f16", "llamacpp-q4"),
    ("mlx-bf16", "mlx-8bit"), ("mlx-bf16", "mlx-4bit"),
    ("llamacpp-f16", "mlx-bf16"), ("llamacpp-q4", "mlx-4bit"),
    ("vllm-fp16", "vllm-int8"), ("vllm-fp16", "vllm-4bit"),
    ("llamacpp-f16", "vllm-fp16"), ("mlx-bf16", "vllm-fp16"),
    ("llamacpp-q4", "vllm-4bit"), ("mlx-4bit", "vllm-4bit"),
]


# Legend labels name the hardware too, since the vLLM rows ran on a different machine.
LABELS = {"llamacpp": "llama.cpp (M5 Pro)", "mlx": "MLX (M5 Pro)", "vllm": "vLLM (T4, Kaggle)"}


def is_speed_run(p: Path) -> bool:
    if not (p / "summary.csv").exists():
        return False
    return (pd.read_csv(p / "summary.csv")["engine"] != "mock").any()


def resolve(args: list[str]) -> tuple[list[Path], list[Path]]:
    runs = sorted(p for p in (ROOT / "results").iterdir() if p.is_dir())
    if args == ["latest"] or not args:
        evals = [p for p in runs if (p / "accuracy.csv").exists()]
        if not evals:
            sys.exit("no evals run found in results/")
        return [evals[-1]], [p for p in runs if is_speed_run(p)]
    paths = [Path(a) for a in args]
    evals = [p for p in paths if (p / "accuracy.csv").exists()]
    if not evals:
        sys.exit("first argument must be an evals run (contains accuracy.csv)")
    return evals, [p for p in paths if p not in evals]


def mcnemar_exact(only_a: int, only_b: int) -> float:
    n, k = only_a + only_b, min(only_a, only_b)
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def paired_tests(answer_files: list[Path]) -> pd.DataFrame:
    res: dict = defaultdict(dict)
    for answers in answer_files:
        for line in open(answers):
            r = json.loads(line)
            res[(r["experiment"], r["task"])][str(r["id"])] = r["correct"]
    rows = []
    for task in sorted({t for _, t in res}):
        for a, b in PAIRS:
            A, B = res.get((a, task)), res.get((b, task))
            if not A or not B:
                continue
            if set(A) != set(B):  # paired test needs the exact same questions
                sys.exit(f"{a} and {b} answered different {task} questions; rerun evals with the same --n-*")
            only_a = sum(A[i] and not B[i] for i in A)
            only_b = sum(B[i] and not A[i] for i in A)
            delta = (sum(B.values()) - sum(A.values())) / len(A) * 100
            rows.append({"task": task, "baseline": a, "compared": b,
                         "delta_pts": round(delta, 1), "only_baseline_right": only_a,
                         "only_compared_right": only_b,
                         "p_value": round(mcnemar_exact(only_a, only_b), 4)})
    return pd.DataFrame(rows)


def main() -> None:
    evals_dirs, speed_dirs = resolve(sys.argv[1:])
    evals_dir = evals_dirs[-1]  # where the merged report is written
    acc = pd.concat([pd.read_csv(d / "accuracy.csv") for d in evals_dirs])
    speed = pd.concat([pd.read_csv(d / "summary.csv") for d in speed_dirs])
    speed = speed[speed["n_ok"] > 0]

    s1 = speed[speed.concurrency == 1].groupby("experiment")["decode_tps_mean"].mean()
    s8 = speed[speed.concurrency == 8].groupby("experiment")["throughput_tok_s"].mean()
    wide = acc.pivot_table(index=["experiment", "engine", "precision"], columns="task",
                           values=["accuracy", "ci95_low", "ci95_high"]).reset_index()
    wide.columns = ["_".join(c).strip("_") for c in wide.columns]
    wide["tok_s_1user"] = wide["experiment"].map(s1).round(0)
    wide["tok_s_8users"] = wide["experiment"].map(s8).round(0)

    tests = paired_tests([d / "answers.jsonl" for d in evals_dirs])

    # chart: GSM8K accuracy vs single-user decode speed, with 95% CI error bars
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for engine, g in wide.groupby("engine"):
        acc_ = g["accuracy_gsm8k"] * 100
        err = [acc_ - g["ci95_low_gsm8k"] * 100, g["ci95_high_gsm8k"] * 100 - acc_]
        ax.errorbar(g["tok_s_1user"], acc_, yerr=err, fmt="o", capsize=4, markersize=7,
                    label=LABELS.get(engine, engine))
        for _, r in g.iterrows():
            ax.annotate(r["precision"], (r["tok_s_1user"], r["accuracy_gsm8k"] * 100),
                        textcoords="offset points", xytext=(8, -4), fontsize=9)
    ax.set_xlabel("Single-user decode speed (tok/s)")
    ax.set_ylabel("GSM8K accuracy (%), 95% CI")
    ax.set_title("Qwen2.5-1.5B-Instruct: speed vs math accuracy")
    ax.grid(alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    fig.tight_layout()
    chart = evals_dir / "quality_vs_speed.png"
    fig.savefig(chart, dpi=150)

    pct = lambda v: f"{v * 100:.1f}"
    table = pd.DataFrame({
        "experiment": wide["experiment"], "precision": wide["precision"],
        "GSM8K %": wide["accuracy_gsm8k"].map(pct)
            + " [" + wide["ci95_low_gsm8k"].map(pct) + "-" + wide["ci95_high_gsm8k"].map(pct) + "]",
        "MMLU %": wide["accuracy_mmlu"].map(pct)
            + " [" + wide["ci95_low_mmlu"].map(pct) + "-" + wide["ci95_high_mmlu"].map(pct) + "]",
        "1-user tok/s": wide["tok_s_1user"].astype("Int64"),
        "8-user tok/s": wide["tok_s_8users"].astype("Int64"),
    })
    md = ["# Quality vs speed", "",
          "Accuracy run(s): " + ", ".join(f"`{d.name}`" for d in evals_dirs) + f". Speed: mean of {len(speed_dirs)} run(s): "
          + ", ".join(f"`{d.name}`" for d in speed_dirs) + ".", "",
          table.to_markdown(index=False), "",
          "## Paired tests (exact McNemar, same questions for every model)", "",
          tests.to_markdown(index=False), "",
          f"![quality vs speed]({chart.name})", ""]
    (evals_dir / "quality.md").write_text("\n".join(md))
    wide.to_csv(evals_dir / "quality_vs_speed.csv", index=False)
    print("\n".join(md))
    print(f"\nWrote {evals_dir / 'quality.md'} and {chart}")


if __name__ == "__main__":
    main()
