"""Step-load test against the llama.cpp Deployment on k3s, with a timeline of replicas and in-flight requests.

Unlike bench.run (fixed request count per concurrency level), this holds N users for T seconds per phase,
so the HPA has time to react, and samples the cluster every 2 s:
  - Deployment desired / ready replicas (kubectl)
  - HPA current metric value (kubectl), if --hpa is given
  - in-flight requests per pod (raw llama.cpp gauges from the in-cluster Prometheus)

Every user opens a new connection per request (no keep-alive), like many independent clients.
With keep-alive, a Service balances per connection, so pods added by the HPA would only get users
who connect after they exist (Step 4/5: per-connection routing is uneven).

Usage:
    python -m bench.k8s_load --label hpa-inflight --hpa llamacpp
    python -m bench.k8s_load --label fixed-1pod
    python -m bench.k8s_load --profile 1:60,2:60,4:90,8:120,0:120

Output: results/<ts>-k8s-<label>/{requests.jsonl, timeline.csv, phases.csv, meta.json}
"""
from __future__ import annotations

import argparse
import asyncio
import csv
import json
import random
import subprocess
import time
from pathlib import Path

import httpx

from bench.loadgen import one_request, percentile
from bench.run import load_prompts

ROOT = Path(__file__).resolve().parent.parent


def parse_profile(s: str) -> list[tuple[int, float]]:
    return [(int(u), float(d)) for u, d in (p.split(":") for p in s.split(","))]


def kubectl_json(*args: str) -> dict | None:
    try:
        out = subprocess.run(["kubectl", *args, "-o", "json"], capture_output=True, text=True, timeout=10)
        return json.loads(out.stdout) if out.returncode == 0 else None
    except (OSError, subprocess.SubprocessError, json.JSONDecodeError):
        return None


def prom_vector(client: httpx.Client, prom: str, query: str) -> dict[str, float]:
    try:
        r = client.get(f"{prom}/api/v1/query", params={"query": query}, timeout=5).json()
        return {s["metric"].get("pod", ""): float(s["value"][1]) for s in r["data"]["result"]}
    except Exception:
        return {}


def sample(ns: str, deploy: str, hpa: str | None, prom: str, client: httpx.Client) -> dict:
    d = kubectl_json("-n", ns, "get", "deploy", deploy) or {}
    row = {"spec_replicas": d.get("spec", {}).get("replicas"),
           "ready_replicas": d.get("status", {}).get("readyReplicas", 0)}
    if hpa:
        h = kubectl_json("-n", ns, "get", "hpa", hpa) or {}
        st = h.get("status", {})
        row["hpa_desired"] = st.get("desiredReplicas")
        m = (st.get("currentMetrics") or [{}])[0]
        if "resource" in m:  # CPU HPA: utilization in % of the CPU request
            cur = m["resource"].get("current", {}).get("averageUtilization")
        else:                # custom metric HPA: average in-flight per pod
            cur = m.get("pods", {}).get("current", {}).get("averageValue")
        row["hpa_metric"] = cur
    per_pod = prom_vector(client, prom, f'llamacpp:requests_processing{{namespace="{ns}"}}'
                                        f' + llamacpp:requests_deferred{{namespace="{ns}"}}')
    row["inflight_total"] = sum(per_pod.values()) if per_pod else None
    row["inflight_max_pod"] = max(per_pod.values()) if per_pod else None
    row["inflight_per_pod"] = json.dumps(dict(sorted(per_pod.items())))
    return row


async def main_async(args) -> None:
    profile = parse_profile(args.profile)
    prompts = load_prompts(ROOT / "prompts/prompts.jsonl")
    out = ROOT / "results" / f"{time.strftime('%Y%m%d-%H%M%S')}-k8s-{args.label}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "meta.json").write_text(json.dumps({**vars(args), "profile": profile}, indent=2))
    print(f"Results -> {out}")

    rng = random.Random(0)
    records: list[dict] = []
    timeline: list[dict] = []
    t0 = time.perf_counter()
    done = asyncio.Event()
    phase_users = {"n": 0}

    async def sampler() -> None:
        with httpx.Client() as pc:
            while not done.is_set():
                row = await asyncio.to_thread(sample, args.namespace, args.deploy, args.hpa, args.prom, pc)
                timeline.append({"t_s": round(time.perf_counter() - t0, 1), "users": phase_users["n"], **row})
                await asyncio.sleep(2)

    limits = httpx.Limits(max_connections=64, max_keepalive_connections=0)  # new connection per request
    async with httpx.AsyncClient(timeout=600, limits=limits) as client:

        async def user(end_t: float, users: int, phase: int) -> None:
            while time.perf_counter() < end_t:
                pid = rng.randrange(len(prompts))
                start = time.perf_counter() - t0
                r = await one_request(client, args.base_url, "qwen", prompts[pid], pid, users,
                                      args.max_tokens, 0.0)
                records.append({"t_start_s": round(start, 2), "phase": phase, "phase_users": users, "ok": r.ok,
                                "ttft_s": r.ttft_s, "latency_s": r.latency_s,
                                "output_tokens": r.output_tokens, "decode_tps": r.decode_tps,
                                "error": r.error})

        samp = asyncio.create_task(sampler())
        phase_bounds, all_tasks = [], []
        for phase, (users, dur) in enumerate(profile):
            phase_users["n"] = users
            p_start = time.perf_counter()
            end_t = p_start + dur
            print(f"  t={p_start - t0:6.0f}s  phase: {users} users for {dur:.0f}s")
            all_tasks += [asyncio.create_task(user(end_t, users, phase)) for _ in range(users)]
            await asyncio.sleep(max(0.0, end_t - time.perf_counter()))
            phase_bounds.append([users, p_start - t0, end_t - t0])
            # no waiting here: a request still running at a phase boundary finishes during the next phase
        await asyncio.gather(*all_tasks)
        done.set()
        await samp

    with open(out / "requests.jsonl", "w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    with open(out / "timeline.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(timeline[0].keys()))
        w.writeheader()
        w.writerows(timeline)
    (out / "phase_bounds.json").write_text(json.dumps(phase_bounds))
    summarize(out)


def tokens_in_window(records: list[dict], a: float, b: float) -> float:
    """Output tokens generated between t=a and t=b, from ALL requests (incl. ones that started earlier).
    Each request's tokens are spread evenly over its decode interval [start + TTFT, start + latency]."""
    total = 0.0
    for r in records:
        if not r["ok"]:
            continue
        s, e = r["t_start_s"] + r["ttft_s"], r["t_start_s"] + r["latency_s"]
        overlap = max(0.0, min(e, b) - max(s, a))
        total += r["output_tokens"] * (overlap / (e - s) if e > s else float(a <= s < b))
    return total


def summarize(out: Path) -> None:
    """Per-phase table from the files a run wrote (also usable on an old run: --summarize DIR)."""
    records = [json.loads(l) for l in open(out / "requests.jsonl")]
    timeline = [{k: (float(v) if v not in ("", None) and k in ("t_s", "ready_replicas") else v)
                 for k, v in row.items()} for row in csv.DictReader(open(out / "timeline.csv"))]
    profile = json.loads((out / "meta.json").read_text())["profile"]
    if (out / "phase_bounds.json").exists():
        phase_bounds = json.loads((out / "phase_bounds.json").read_text())
    else:  # runs before phase_bounds.json: rebuild bounds from the planned durations
        phase_bounds, t = [], 0.0
        for users, dur in profile:
            phase_bounds.append([users, t, t + dur])
            t += dur
    for r in records:  # runs before the "phase" field: users per phase are unique in the default profile
        if "phase" not in r:
            r["phase"] = [u for u, _ in profile].index(r["phase_users"])

    # Per phase: latency stats over requests that STARTED in the phase;
    # throughput = tokens generated inside the phase window / phase duration.
    rows = []
    for i, (users, a, b) in enumerate(phase_bounds):
        rs = [r for r in records if r["phase"] == i]
        ok = [r for r in rs if r["ok"]]
        tl = [t for t in timeline if a <= t["t_s"] < b]
        ready = [int(t["ready_replicas"] or 0) for t in tl]
        rows.append({
            "phase": i, "users": users, "duration_s": round(b - a, 1), "n_requests": len(rs), "n_ok": len(ok),
            "ttft_p50_s": percentile([r["ttft_s"] for r in ok], 50),
            "ttft_p95_s": percentile([r["ttft_s"] for r in ok], 95),
            "latency_p95_s": percentile([r["latency_s"] for r in ok], 95),
            "throughput_tok_s": tokens_in_window(records, a, b) / (b - a),
            "ready_replicas_start": ready[0] if ready else None,
            "ready_replicas_end": ready[-1] if ready else None,
            "ready_replica_seconds": sum(ready) * 2,  # 2 s samples -> cost proxy (pod-seconds)
        })
    with open(out / "phases.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    fmt = lambda v: f"{v:.2f}" if isinstance(v, float) else "-"
    print("\n  users  ok/n     TTFT p50  TTFT p95  tok/s   ready pods start->end")
    for r in rows:
        print(f"  {r['users']:>5}  {r['n_ok']:>3}/{r['n_requests']:<3}  {fmt(r['ttft_p50_s']):>8}  "
              f"{fmt(r['ttft_p95_s']):>8}  {r['throughput_tok_s']:6.1f}  "
              f"{r['ready_replicas_start']} -> {r['ready_replicas_end']}")
    errors = [r["error"] for r in records if not r["ok"]]
    print(f"\n  failed requests: {len(errors)}" + (f"  e.g. {errors[0]}" if errors else ""))
    print(f"  pod-seconds (ready replicas x time): {sum(r['ready_replica_seconds'] for r in rows)}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--label")
    ap.add_argument("--summarize", help="only rebuild phases.csv for an existing results dir")
    ap.add_argument("--profile", default="1:60,2:60,4:90,8:120,0:120", help="users:seconds,...")
    ap.add_argument("--base-url", default="http://127.0.0.1:8080")
    ap.add_argument("--prom", default="http://127.0.0.1:9091")
    ap.add_argument("--namespace", default="llm")
    ap.add_argument("--deploy", default="llamacpp")
    ap.add_argument("--hpa", default=None, help="HPA name to record (omit for fixed-replica runs)")
    ap.add_argument("--max-tokens", type=int, default=256)
    args = ap.parse_args()
    if args.summarize:
        summarize(Path(args.summarize))
    elif not args.label:
        ap.error("--label is required for a run")
    else:
        asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
