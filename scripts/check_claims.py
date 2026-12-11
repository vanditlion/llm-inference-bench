"""Week 6: re-derive every headline number in README / docs/blog.md from the raw files in results/.

Independent of the report scripts on purpose: it re-reads summary.csv / requests.jsonl / answers.jsonl /
crosscheck.csv / phases.csv / timeline.csv and recomputes each value, then compares it with the
number we published (rounded the way the text rounds it).

Usage:  python scripts/check_claims.py        (exit code 1 if any claim fails)
"""
from __future__ import annotations

import csv
import json
import math
import statistics as st
import sys
from pathlib import Path

R = Path(__file__).resolve().parent.parent / "results"
MAC_SPEED = ["20261201-162050", "20261201-162818", "20261201-163206", "20261202-143413"]
WEEK1 = MAC_SPEED[:3]
T4_SPEED = ["20261204-023759", "20261204-024909", "20261204-025942"]
EVALS_MAC = "20261202-145101-evals"
EVALS_T4 = "20261204-031004-evals"
OBSERVE = ["20261202-164305-observe", "20261202-165651-observe"]
K8S = {"inflight": "20261207-180140-k8s-hpa-inflight", "cpu": "20261207-182747-k8s-hpa-cpu",
       "fixed1": "20261207-180939-k8s-fixed-1pod", "fixed4": "20261207-181746-k8s-fixed-4pods"}
K8S_BASE = {"1pod": "20261207-174755", "4pods": "20261207-175107"}

results: list[tuple[str, str, str, bool]] = []


def check(claim: str, published, measured, ok: bool | None = None) -> None:
    if ok is None:
        ok = published == measured
    results.append((claim, str(published), str(measured), ok))


def rows(path: Path) -> list[dict]:
    return list(csv.DictReader(open(path)))


def jl(path: Path) -> list[dict]:
    return [json.loads(line) for line in open(path) if line.strip()]


def speed(dirs, exp, conc, col):
    vals = [float(r[col]) for d in dirs for r in rows(R / d / "summary.csv")
            if r["experiment"] == exp and int(r["concurrency"]) == conc]
    return st.fmean(vals), vals


def mcnemar_exact(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def paired(answers, task, a, b):
    A = {r["id"]: r["correct"] for r in answers if r["experiment"] == a and r["task"] == task}
    B = {r["id"]: r["correct"] for r in answers if r["experiment"] == b and r["task"] == task}
    ids = A.keys() & B.keys()
    only_a = sum(A[i] and not B[i] for i in ids)
    only_b = sum(B[i] and not A[i] for i in ids)
    delta = 100 * (sum(B[i] for i in ids) - sum(A[i] for i in ids)) / len(ids)
    return round(delta, 1), mcnemar_exact(only_a, only_b)


# ---------------- Weeks 1-2: speed (Mac) ----------------
for exp, pub in [("llamacpp-f16", 83), ("llamacpp-q4", 199), ("mlx-bf16", 78), ("mlx-4bit", 201)]:
    m, v = speed(MAC_SPEED, exp, 1, "decode_tps_mean")
    check(f"1-user decode tok/s {exp} (mean of {len(v)} sweeps)", pub, round(m))
for exp, pub in [("llamacpp-q4", 754), ("mlx-4bit", 780)]:
    m, v = speed(MAC_SPEED, exp, 8, "throughput_tok_s")
    check(f"8-user tok/s {exp} (mean of {len(v)} sweeps)", pub, round(m))
s = (speed(MAC_SPEED, "llamacpp-q4", 1, "decode_tps_mean")[0] / speed(MAC_SPEED, "llamacpp-f16", 1, "decode_tps_mean")[0],
     speed(MAC_SPEED, "mlx-4bit", 1, "decode_tps_mean")[0] / speed(MAC_SPEED, "mlx-bf16", 1, "decode_tps_mean")[0])
check("4-bit vs 16-bit 1-user speedup ~2.4x (llama, mlx)", "~2.4x", f"{s[0]:.2f}x, {s[1]:.2f}x",
      all(2.35 <= x <= 2.65 for x in s))

# ---------------- Week 2: accuracy ----------------
acc = {(r["experiment"], r["task"]): float(r["accuracy"]) for r in rows(R / EVALS_MAC / "accuracy.csv")}
for exp, pub in [("llamacpp-f16", 74.8), ("llamacpp-q4", 72.4), ("mlx-bf16", 78.0), ("mlx-4bit", 65.2)]:
    check(f"GSM8K % {exp}", pub, round(acc[(exp, "gsm8k")] * 100, 1))
ans = jl(R / EVALS_MAC / "answers.jsonl")
d, p = paired(ans, "gsm8k", "mlx-bf16", "mlx-4bit")
check("MLX bf16 -> 4bit GSM8K delta pts, p", "-12.8, p=0.0001", f"{d}, p={p:.4f}", d == -12.8 and round(p, 4) <= 0.0001)
d, p = paired(ans, "gsm8k", "llamacpp-f16", "llamacpp-q4")
check("llama f16 -> Q4_K_M GSM8K delta pts, p", "-2.4, p=0.42", f"{d}, p={p:.2f}", d == -2.4 and round(p, 2) == 0.42)
d, p = paired(ans, "gsm8k", "mlx-4bit", "llamacpp-q4")
check("Q4_K_M vs MLX 4-bit GSM8K delta pts, p", "+7.2, p=0.02", f"{d}, p={p:.2f}", d == 7.2 and round(p, 2) == 0.02)
ps = [paired(ans, "mmlu", a, b)[1] for a, b in [("llamacpp-f16", "llamacpp-q8"), ("llamacpp-f16", "llamacpp-q4"),
                                              ("mlx-bf16", "mlx-8bit"), ("mlx-bf16", "mlx-4bit")]]
check("No quantization changed MMLU significantly (min p)", "> 0.05", f"{min(ps):.2f}", min(ps) > 0.05)
ps8 = [paired(ans, "gsm8k", "llamacpp-f16", "llamacpp-q8")[1], paired(ans, "gsm8k", "mlx-bf16", "mlx-8bit")[1]]
check("8-bit GSM8K changes not significant (min p)", ">= 0.45", f"{min(ps8):.2f}", min(ps8) >= 0.45)

# ---------------- Week 1-2: MLX listen backlog ----------------
w1 = [r for d in WEEK1 for r in jl(R / d / "requests.jsonl")]
fails = [r for r in w1 if not r["ok"]]
check("Week 1 failures / requests", "12/1152", f"{len(fails)}/{len(w1)}")
check("Week 1 failures all MLX at 8 users", "yes",
      "yes" if all(r["experiment"].startswith("mlx") and r["concurrency"] == 8 for r in fails) else "no")
fx = jl(R / MAC_SPEED[3] / "requests.jsonl")
check("After backlog fix: failures / requests", "0/192", f"{sum(not r['ok'] for r in fx)}/{len(fx)}")

# ---------------- Week 3: observability cross-check ----------------
ob = [r for d in OBSERVE for r in rows(R / d / "crosscheck.csv")]
n_req = sum(int(r["requests"]) for r in ob)
n_ok = sum(int(r["gateway_ok"]) for r in ob)
check("Observe, 2 runs: gateway requests OK", "256/256", f"{n_ok}/{n_req}")
exact = all(float(r["prom_ok"]) == int(r["gateway_ok"]) and float(r["prom_tokens"]) == int(r["loadgen_tokens"]) for r in ob)
check("Prometheus request + token counts == load generator (all rows, both runs)", "exact", "exact" if exact else "MISMATCH")
diffs = []
for key in {(r["experiment"], r["users"]) for r in ob}:
    rr = [r for r in ob if (r["experiment"], r["users"]) == key]
    diffs.append(st.fmean(float(r["gateway_ttft_p50"]) - float(r["direct_ttft_p50"]) for r in rr) * 1000)
check("Gateway TTFT p50 slower than direct (2-run mean, worst config)", "<= 2 ms", f"{max(diffs):.1f} ms",
      max(diffs) <= 2.05)
r1 = [r for r in rows(R / OBSERVE[0] / "crosscheck.csv") if r["experiment"] == "llamacpp-q4" and r["users"] == "1"][0]
check("p95 TTFT, first buckets: Prometheus vs true (llama 1 user)", "0.048 vs 0.027",
      f"{float(r1['prom_ttft_p95']):.3f} vs {float(r1['gateway_ttft_p95']):.3f}")

# ---------------- Week 4: vLLM on a T4 ----------------
v8 = speed(T4_SPEED, "vllm-4bit", 8, "throughput_tok_s")
v1 = speed(T4_SPEED, "vllm-4bit", 1, "decode_tps_mean")
check("vLLM AWQ 8-user tok/s (3 sweeps)", 826, round(v8[0]))
check("vLLM AWQ 1-user tok/s", 137, round(v1[0]))
mac_q4 = speed(MAC_SPEED, "llamacpp-q4", 1, "decode_tps_mean")[0]
check("Mac 1-user vs T4 1-user", "1.45x", f"{round(mac_q4) / round(v1[0]):.2f}x")
cvs = []
for exp in ["vllm-fp16", "vllm-int8", "vllm-4bit"]:
    for c in (1, 2, 4, 8):
        _, v = speed(T4_SPEED, exp, c, "throughput_tok_s")
        cvs.append(100 * st.stdev(v) / st.fmean(v))
check("T4 throughput CV, worst row (after cool-down fix)", "under 2% (1.84%)", f"{max(cvs):.2f}%", max(cvs) < 2)
t4 = [r for d in T4_SPEED for r in jl(R / d / "requests.jsonl")]
check("T4 requests OK (3 sweeps)", "576/576", f"{sum(r['ok'] for r in t4)}/{len(t4)}")
scale = [speed(T4_SPEED, e, 8, "throughput_tok_s")[0] / speed(T4_SPEED, e, 1, "throughput_tok_s")[0]
         for e in ["vllm-fp16", "vllm-int8", "vllm-4bit"]]
check("vLLM 1 -> 8 users throughput multiple", "6.2-6.3x", f"{min(scale):.2f}-{max(scale):.2f}x",
      6.15 <= min(scale) and max(scale) < 6.35)
keep = [speed(T4_SPEED, e, 8, "decode_tps_mean")[0] / speed(T4_SPEED, e, 1, "decode_tps_mean")[0]
        for e in ["vllm-fp16", "vllm-int8", "vllm-4bit"]]
check("vLLM per-user speed kept at 8 users", "86-89%", f"{100 * min(keep):.0f}-{100 * max(keep):.0f}%",
      85.5 <= 100 * min(keep) and 100 * max(keep) < 89.5)

# ---------------- Week 5: Kubernetes ----------------
def phase(run, users, col):
    r = [x for x in rows(R / K8S[run] / "phases.csv") if x["users"] == str(users)][0]
    return float(r[col])

for run, users, pub in [("inflight", 4, 0.21), ("fixed4", 4, 0.21), ("fixed1", 4, 8.31), ("fixed1", 8, 18.47),
                        ("inflight", 8, 1.10), ("cpu", 8, 1.33), ("fixed4", 8, 0.79)]:
    check(f"k8s TTFT p50 {run} {users} users (s)", pub, round(phase(run, users, "ttft_p50_s"), 2))
pods = {k: sum(float(x["ready_replica_seconds"]) for x in rows(R / K8S[k] / "phases.csv")) for k in K8S}
check("k8s pod-seconds inflight / cpu / fixed1 / fixed4", "1350/1272/442/1760",
      "/".join(str(round(pods[k])) for k in ["inflight", "cpu", "fixed1", "fixed4"]))
check("in-flight HPA uses fewer pod-seconds than fixed 4", "23%", f"{100 * (1 - pods['inflight'] / pods['fixed4']):.0f}%")
fails = sum(not r["ok"] for k in K8S for r in jl(R / K8S[k] / "requests.jsonl"))
check("k8s step-load failed requests (4 runs)", 0, fails)


def first_ready(run, t_from, n):
    tl = rows(R / K8S[run] / "timeline.csv")
    return next(float(r["t_s"]) for r in tl if float(r["t_s"]) >= t_from and int(r["ready_replicas"] or 0) >= n)


def phase_start(run, users):
    tl = rows(R / K8S[run] / "timeline.csv")
    return next(float(r["t_s"]) for r in tl if r["users"] == str(users))

up = [first_ready("inflight", phase_start("inflight", 2), 2) - phase_start("inflight", 2),
      first_ready("inflight", phase_start("inflight", 4), 4) - phase_start("inflight", 4)]
check("in-flight HPA: load change -> new pod Ready (s)", "~18.6", " / ".join(f"{u:.1f}" for u in up),
      all(17.5 <= u <= 19.5 for u in up))
cpu3 = first_ready("cpu", phase_start("cpu", 4), 3) - phase_start("cpu", 4)
check("CPU HPA: 4 users -> 3rd pod Ready (s)", "44", f"{cpu3:.0f}")
tl = rows(R / K8S["cpu"] / "timeline.csv")
one_user_scale = any(r["users"] == "1" and int(r["ready_replicas"] or 0) >= 2 for r in tl)
max_cpu_1u = max(int(r["hpa_metric"]) for r in tl if r["users"] == "1" and r["hpa_metric"])
check("CPU HPA added a pod for a single user (max CPU% at 1 user)", "yes, 93%+",
      f"{'yes' if one_user_scale else 'no'}, {max_cpu_1u}%", one_user_scale and max_cpu_1u >= 93)
b1 = rows(R / K8S_BASE["4pods"] / "summary.csv")
b1x = float([r for r in b1 if r["concurrency"] == "8"][0]["throughput_tok_s"]) / \
      float([r for r in rows(R / K8S_BASE["1pod"] / "summary.csv") if r["concurrency"] == "8"][0]["throughput_tok_s"])
check("4 fixed pods vs 1 pod throughput at 8 users", "2.1x", f"{b1x:.1f}x")

# ---------------- report ----------------
w = max(len(c) for c, *_ in results)
for claim, pub, meas, ok in results:
    print(f"{'PASS' if ok else 'FAIL'}  {claim:<{w}}  published: {pub:<18} measured: {meas}")
n_fail = sum(not ok for *_, ok in results)
print(f"\n{len(results) - n_fail}/{len(results)} claims re-derived from results/")
print("Measured interactively, NOT stored in results/ (cannot be re-derived here): "
      "per-pod tokens 1762-3594 and the 3/2/1/0 split (Week 5 Steps 4-5), per-pod decode 63/58/46 tok/s, "
      "T4 warm-run CV 18% and 737 vs 805 tok/s, scale-up pod start ~2 s, MLX burst repro 13/80.")
sys.exit(1 if n_fail else 0)
