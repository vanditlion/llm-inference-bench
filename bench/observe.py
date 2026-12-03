"""Week 3 load run: drive each engine through the metrics gateway and cross-check
what Prometheus recorded against what the load generator measured.

For each experiment and concurrency level it runs the same load twice:
  direct   client -> engine            (baseline, like Weeks 1-2)
  gateway  client -> gateway -> engine (what the dashboard sees)
Then it asks Prometheus for exactly that gateway window (PromQL `@` timestamps)
and writes one comparison row: request counts, output tokens, TTFT p50/p95, latency p95,
plus llama.cpp's own token counter where available.

Needs Prometheus running with configs/prometheus.yml (bash scripts/run_prometheus.sh).
    python -m bench.observe --only llamacpp-q4 mlx-4bit
Output: results/<ts>-observe/crosscheck.csv
"""
from __future__ import annotations

import argparse
import asyncio
import csv
import subprocess
import sys
import time
from pathlib import Path

import httpx
import yaml

from bench.loadgen import run_load, warmup
from bench.run import load_prompts
from bench.servers import EngineServer

ROOT = Path(__file__).resolve().parent.parent
GATEWAY_PORT = {"llamacpp": 9000, "mlx": 9001, "mock": 9002}  # must match configs/prometheus.yml
SCRAPE_WAIT_S = 12  # > 2 scrape intervals, so the final counter values are in Prometheus


def prom(url: str, query: str) -> float | None:
    r = httpx.get(f"{url}/api/v1/query", params={"query": query}, timeout=10).json()
    res = r.get("data", {}).get("result", [])
    if r.get("status") != "success" or not res:
        return None
    v = float(res[0]["value"][1])
    return None if v != v else v  # NaN -> None


def window(metric: str, sel: str, t0: float, t1: float) -> str:
    return f"({metric}{{{sel}}} @ {t1:.3f} - {metric}{{{sel}}} @ {t0:.3f})"


def wait_target_up(prom_url: str, port: int, timeout_s: float = 30) -> None:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if prom(prom_url, f'up{{instance="127.0.0.1:{port}"}}') == 1:
            return
        time.sleep(1)
    raise TimeoutError(f"Prometheus never saw gateway :{port} as up; is configs/prometheus.yml loaded?")


class Gateway:
    def __init__(self, upstream: str, engine: str, model: str, port: int, log: Path):
        self.args = [sys.executable, "-m", "bench.gateway", "--upstream", upstream,
                     "--engine", engine, "--model", model, "--port", str(port)]
        self.port, self.log = port, log

    def __enter__(self):
        self._f = open(self.log, "w")
        self.proc = subprocess.Popen(self.args, cwd=ROOT, stdout=self._f, stderr=subprocess.STDOUT)
        for _ in range(50):
            if self.proc.poll() is not None:
                raise RuntimeError(f"gateway exited early; see {self.log}")
            try:
                if httpx.get(f"http://127.0.0.1:{self.port}/metrics", timeout=1).status_code == 200:
                    return self
            except httpx.HTTPError:
                pass
            time.sleep(0.2)
        raise TimeoutError("gateway did not start")

    def __exit__(self, *exc):
        self.proc.terminate()
        self.proc.wait(timeout=10)
        self._f.close()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/experiments.yaml")
    ap.add_argument("--only", nargs="+", required=True)
    ap.add_argument("--concurrency", nargs="+", type=int, default=[1, 2, 4, 8])
    ap.add_argument("--prom", default="http://127.0.0.1:9090")
    args = ap.parse_args()

    try:
        httpx.get(f"{args.prom}/-/ready", timeout=3).raise_for_status()
    except httpx.HTTPError as e:
        sys.exit(f"Prometheus not reachable at {args.prom} ({e}). Start: bash scripts/run_prometheus.sh")

    cfg = yaml.safe_load(open(ROOT / args.config))
    d = cfg.get("defaults", {})
    prompts = load_prompts(ROOT / d.get("prompts", "prompts/prompts.jsonl"))
    out = ROOT / "results" / (time.strftime("%Y%m%d-%H%M%S") + "-observe")
    out.mkdir(parents=True, exist_ok=True)
    rows = []

    for exp in cfg["experiments"]:
        if exp["name"] not in args.only:
            continue
        name, engine = exp["name"], exp["engine"]
        gport = GATEWAY_PORT.get(engine, 9000)
        served = exp.get("served_model_name", exp["model"])
        print(f"\n=== {name}: engine :{exp.get('port', d.get('port', 8080))}, gateway :{gport} ===")
        with EngineServer(engine, exp["model"], exp.get("port", d.get("port", 8080)),
                          exp.get("extra", {})) as srv, \
             Gateway(srv.base_url, engine, name, gport, out / f"gateway_{name}.log") as gw:
            gw_url = f"http://127.0.0.1:{gport}"
            asyncio.run(warmup(srv.base_url, served))
            wait_target_up(args.prom, gport)
            sel = f'model="{name}"'
            for conc in args.concurrency:
                n = max(conc * d.get("requests_per_user", 4), d.get("min_requests", 8))
                kw = dict(max_tokens=d.get("max_tokens", 256), temperature=d.get("temperature", 0.0))
                direct = asyncio.run(run_load(srv.base_url, served, prompts, conc, n, **kw))
                time.sleep(SCRAPE_WAIT_S)  # gateway idle -> its counters are settled at t0
                t0 = time.time()
                via = asyncio.run(run_load(gw_url, served, prompts, conc, n, **kw))
                time.sleep(SCRAPE_WAIT_S)
                t1 = time.time()

                def q(expr):
                    return prom(args.prom, expr)

                def quant(p, metric):
                    return q(f"histogram_quantile({p}, sum by (le) "
                             f"{window(metric + '_bucket', sel, t0, t1)})")

                row = {
                    "experiment": name, "engine": engine, "users": conc, "requests": n,
                    "direct_ok": direct.n_ok, "gateway_ok": via.n_ok,
                    "prom_ok": q(f'sum{window("llm_requests_total", sel + ",status=\"ok\"", t0, t1)}'),
                    "prom_errors": q(f'sum{window("llm_requests_total", sel + ",status=\"error\"", t0, t1)}'),
                    "loadgen_tokens": sum(r.output_tokens for r in via.results if r.ok),
                    "prom_tokens": q(f"sum{window('llm_output_tokens_total', sel, t0, t1)}"),
                    "llamacpp_tokens": (q(window("llamacpp:tokens_predicted_total", "", t0, t1))
                                        if engine == "llamacpp" else None),
                    "direct_tok_s": direct.throughput_tok_s, "gateway_tok_s": via.throughput_tok_s,
                    "direct_ttft_p50": direct.ttft_p50_s, "gateway_ttft_p50": via.ttft_p50_s,
                    "prom_ttft_p50": quant(0.5, "llm_time_to_first_token_seconds"),
                    "direct_ttft_p95": direct.ttft_p95_s, "gateway_ttft_p95": via.ttft_p95_s,
                    "prom_ttft_p95": quant(0.95, "llm_time_to_first_token_seconds"),
                    "gateway_latency_p95": via.latency_p95_s,
                    "prom_latency_p95": quant(0.95, "llm_request_duration_seconds"),
                    "t0": round(t0, 3), "t1": round(t1, 3),
                }
                rows.append(row)
                f = lambda v, k=3: "-" if v is None else f"{v:.{k}f}"
                print(f"  users={conc}  ok direct/gw/prom={direct.n_ok}/{via.n_ok}/{f(row['prom_ok'],0)}  "
                      f"tokens loadgen/prom={row['loadgen_tokens']}/{f(row['prom_tokens'],0)}  "
                      f"tok/s direct/gw={direct.throughput_tok_s:.0f}/{via.throughput_tok_s:.0f}  "
                      f"TTFT p50 direct/gw/prom={f(direct.ttft_p50_s)}/{f(via.ttft_p50_s)}/{f(row['prom_ttft_p50'])}  "
                      f"p95 gw/prom={f(via.ttft_p95_s)}/{f(row['prom_ttft_p95'])}")

    with open(out / "crosscheck.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\nWrote {out / 'crosscheck.csv'}")


if __name__ == "__main__":
    main()
