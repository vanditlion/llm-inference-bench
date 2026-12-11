# llm-inference-bench

Benchmark how **serving engine** and **quantization level** affect LLM latency, throughput and accuracy, all on a laptop with **$0 spent**.

| Question | How this repo answers it |
|---|---|
| How long until the first word appears? | **TTFT** p50 / p95 |
| How slow are the worst requests? | End-to-end **latency p95** |
| How much total work can one machine do? | **Throughput** (tokens/sec across all users) |
| How fast does text stream for one user? | **Decode speed** (tokens/sec per request) |
| Does compressing the model hurt quality? | **Accuracy** on GSM8K + an MMLU slice, with paired significance tests |

## Headline results

Qwen2.5-1.5B-Instruct, temperature 0, 256 output tokens, 1-8 concurrent users. Each row links to the files it comes from; the sections below have the full tables and caveats. `python scripts/check_claims.py` recomputes all of them from the raw results. Longer story: [the blog post](docs/blog.md).

| Finding | Measured | Evidence |
|---|---|---|
| 4-bit is ~2.4x faster per user than 16-bit on an M5 Pro | llama.cpp 83 → 199 tok/s, MLX 78 → 201 tok/s (mean of 4 sweeps) | [Results](#results-qwen25-15b-instruct-on-an-m5-pro-24-gb) |
| Not all 4-bit is equal: same speed, different accuracy loss | GSM8K vs 16-bit: MLX 4-bit **−12.8 pts (p = 0.0001)**, llama.cpp Q4_K_M −2.4 pts (p = 0.42, n.s.) | [`quality.md`](results/20261202-145101-evals/quality.md) |
| A server's listen backlog dropped requests under burst load | MLX: 12/1152 requests failed → **0/192** after raising the backlog from 5 to 64 | [run](results/20261202-143413/summary.csv) |
| Live metrics validated against the client, not trusted blindly | Prometheus request + token counts **exactly equal** to the load generator (256/256 requests, 2 runs); the proxy never added more than 2 ms to mean TTFT p50 | [Observability](#observability-prometheus--grafana) |
| A free 2018 GPU out-serves the laptop under load | vLLM AWQ on a Kaggle T4: **826 tok/s** at 8 users vs 754-780 on the M5 Pro; GPU heat bias found and removed (run-to-run CV 18% → under 2%) | [vLLM section](#vllm-on-a-free-gpu-kaggle-t4) |
| Autoscale LLM serving on queue depth, not CPU | k3s HPA on in-flight requests: same TTFT p50 as 4 always-on pods at 4 users (0.21 s) with **23% fewer pod-seconds**; a CPU HPA scaled up for a single user and took 44 s to add a pod under queueing (single runs) | [Kubernetes section](#kubernetes--autoscaling-local-k3s) |

```
                 prompts.jsonl
                      |
   bench.run / bench.k8s_load (async load generator: N users, streaming, TTFT + tok/s per request)
                      |  OpenAI-compatible /v1/chat/completions
     +----------------+------------------+---------------------------+
     |                |                  |                           |
 llama.cpp (Metal)  MLX (Metal)    vLLM (CUDA, Kaggle T4)    k3s Service -> llama.cpp pods (CPU, 1-4, HPA)
     |                |                                              |
  bench.gateway (metrics proxy) -> Prometheus -> Grafana       Prometheus -> prometheus-adapter -> HPA
                      |
   bench.evals (GSM8K, MMLU) -> bench.quality_report (accuracy x speed, McNemar tests)
```

## Engines and precisions (Apple Silicon)

| Engine | What it is | Precisions tested |
|---|---|---|
| **llama.cpp** (`llama-server`) | C++ engine, runs on the Mac's Metal GPU, GGUF model files | FP16, Q8_0 (8-bit), Q4_K_M (4-bit) |
| **MLX** (`mlx_lm.server`, via `bench/mlx_server.py`) | Apple's own ML framework, built for M-series chips | BF16, 8-bit, 4-bit |

Both expose an OpenAI-compatible `/v1/chat/completions` API, so the same load generator tests them both. Any other OpenAI-compatible server can be added with one YAML entry: **vLLM on a free Kaggle T4** is the third engine ([results below](#vllm-on-a-free-gpu-kaggle-t4)).

## Quick start

```bash
bash scripts/setup_mac.sh      # venv + Python deps + prebuilt llama.cpp (no Homebrew)
source venv/bin/activate
make selftest                  # whole pipeline against a fake server, ~1 minute
make models                    # Qwen2.5-1.5B in 3 precisions x 2 formats (~6 GB disk)
make bench                     # real sweep; close Chrome/Slack etc. first
```

Results land in `results/<timestamp>/`:
- `summary.csv`: one row per experiment × concurrency level
- `requests.jsonl`: every single request (for deeper analysis)
- `report.md` + `charts/*.png`: tables and graphs

Run one experiment only: `python -m bench.run --only llamacpp-q4 mlx-4bit`

Accuracy, then accuracy paired with speed:

```bash
python -m bench.evals                     # GSM8K (250) + MMLU (10 subjects x 25), ~15 min for all 6 models
python -m bench.quality_report latest     # table + chart + McNemar tests -> results/<ts>-evals/quality.md
```

## How the load test works

`bench/loadgen.py` keeps exactly *N* requests in flight (N = 1, 2, 4, 8 "users"). Each one streams the response and timestamps the first token and the last token. More users means each user waits longer, but total throughput usually rises until the hardware saturates. Finding that knee is the point of the experiment.

## Layout

```
bench/          loadgen.py · servers.py (start/stop engines) · run.py · report.py · mock_server.py
                mlx_server.py · evals.py (GSM8K/MMLU) · quality_report.py (accuracy x speed)
                gateway.py (Prometheus metrics proxy) · observe.py (load + metrics cross-check)
                k8s_load.py (step load + cluster timeline) · k8s_report.py (replicas/TTFT chart)
configs/        experiments.yaml (real sweep) · mock.yaml (self-test) · vllm_kaggle.yaml (vLLM on a T4)
                prometheus.yml · grafana/ (provisioned datasource + dashboard JSON)
                k8s_experiments.yaml · k8s/ (Lima VM, llama.cpp Deployment, Prometheus + adapter, HPAs)
scripts/        setup_mac.sh · install_llamacpp.py · download_models.py · kaggle_setup.sh
                install_observability.sh · run_prometheus.sh · run_grafana.sh · make_dashboard.py
                install_k8s.sh (Lima + kubectl)
docs/           charts used in this README
prompts/        prompts.jsonl (20 mixed prompts: code, reasoning, summarizing, translation)
engines/        llama.cpp binaries (downloaded, git-ignored)
models/         GGUF files (downloaded, git-ignored)
results/        benchmark outputs
```

## Fair-comparison rules

- Same prompts, `max_tokens`, and `temperature: 0` for every engine.
- Warm-up requests run before measuring.
- Plug the laptop in and close heavy apps; note the chip and RAM in your write-up.
- Run each sweep twice; if numbers differ by more than about 10%, something else was using the machine.

## Results: Qwen2.5-1.5B-Instruct on an M5 Pro (24 GB)

Speed is the mean of 4 sweeps; accuracy is 250 GSM8K + 250 MMLU questions per model at temperature 0, with 95% Wilson intervals.
Full tables: [`quality.md`](results/20261202-145101-evals/quality.md).

| Engine / precision | GSM8K % | MMLU % | 1-user tok/s | 8-user tok/s |
|---|---|---|---|---|
| llama.cpp FP16 | 74.8 [69.1-79.8] | 61.2 | 83 | 402 |
| llama.cpp Q8_0 | 76.4 [70.8-81.2] | 61.2 | 140 | 580 |
| llama.cpp Q4_K_M | 72.4 [66.5-77.6] | 60.8 | 199 | 754 |
| MLX BF16 | 78.0 [72.5-82.7] | 62.4 | 78 | 407 |
| MLX 8-bit | 78.4 [72.9-83.0] | 62.8 | 130 | 601 |
| MLX 4-bit | 65.2 [59.1-70.8] | 60.8 | 201 | 780 |

![speed vs accuracy](results/20261202-145101-evals/quality_vs_speed.png)

What the numbers say (paired exact McNemar tests, same questions for every model):
- **4-bit roughly 2.4x single-user decode speed** over 16-bit on both engines (83 -> 199 and 78 -> 201 tok/s).
- **MLX 4-bit loses 12.8 GSM8K points vs BF16 (p = 0.0001); llama.cpp Q4_K_M loses 2.4 (p = 0.42, not significant).** At equal speed, Q4_K_M beats MLX 4-bit on GSM8K by 7.2 points (p = 0.02). Likely cause (untested): Q4_K_M keeps some tensors at 6-bit, while MLX 4-bit is uniform with groups of 64.
- **8-bit costs nothing measurable** on either engine (p >= 0.45).
- **MMLU hides the damage:** no quantization changed MMLU significantly. Single-answer recall is far less sensitive than multi-step arithmetic, so a knowledge benchmark alone would have cleared MLX 4-bit.
- **Serving:** at 8 users llama.cpp reaches first token in 0.06-0.11 s p50 vs MLX 0.19-0.30 s; aggregate throughput is within run-to-run variance.

Caveats: one 1.5B model; one accuracy run; llama.cpp Q4_K_M had 8/250 MMLU answers cut off at the 16-token limit (scored wrong).

**Fix along the way:** `mlx_lm.server` uses Python's `ThreadingHTTPServer` with a listen backlog of 5, so bursts of 8 connects were refused (12/1152 MLX requests failed in Week 1). `bench/mlx_server.py` raises it to 64: 0/192 failures after.

## Observability: Prometheus + Grafana

Live metrics for both engines, with no Docker and no Homebrew (official Apple Silicon binaries in `tools/`, git-ignored).

```
loadgen / any client --> bench/gateway.py :9000 (llama.cpp) / :9001 (MLX) --> engine
                               |  /metrics                                   | llama-server --metrics
                               v                                             v
                         Prometheus :9090 (5 s scrape)  ---------------->  Grafana :3000
```

MLX serves no metrics at all, so `bench/gateway.py` (an OpenAI-compatible streaming proxy) measures every engine the same way: TTFT and end-to-end latency histograms, per-request decode tok/s, output/prompt token counters, requests in flight, and errors by reason. llama-server's own `/metrics` adds engine internals: slots processing vs deferred (the real queue) and batch size per decode call.

```bash
bash scripts/install_observability.sh   # once: Prometheus 3.16.0 + Grafana 13.3.2, checksums verified
bash scripts/run_prometheus.sh          # terminal 1
bash scripts/run_grafana.sh             # terminal 2 -> http://localhost:3000 (dashboard is the home page)
python -m bench.observe --only llamacpp-q4 mlx-4bit   # terminal 3: load + cross-check
```

![Grafana dashboard](docs/grafana-dashboard.png)

**Are the dashboard's numbers right?** `bench.observe` runs each load twice (direct to the engine, then through the gateway) and queries Prometheus for exactly the gateway window (PromQL `@` timestamps). Two runs, Q4 models, 1-8 users ([run 1](results/20261202-164305-observe/crosscheck.csv), [run 2](results/20261202-165651-observe/crosscheck.csv)):
- **Counts are exact:** 256/256 gateway requests OK across both runs, 0 errors. Prometheus request and token totals equal the load generator's on every row, and on llama.cpp also equal the engine's own `tokens_predicted` counter.
- **Gateway overhead is within noise:** 2-run mean throughput within ±1.1% of direct in 7 of 8 configs (MLX at 8 users -6.7%, driven by one run at 667 vs 765 tok/s); 2-run mean TTFT p50 through the gateway is never more than 2 ms slower than direct (llama.cpp: -0.3 to +1.9 ms; MLX swings ±26 ms from run to run, and the gateway was never slower on average).
- **Percentiles depend on bucket edges.** With the first buckets, p95 TTFT read 0.048 s when the true value was 0.027 s (llama.cpp, 1 user), and 0.65 s vs 0.48 s (MLX, 2 users). Denser buckets where the measured values actually fall cut that to 0.029 vs 0.027 s and 0.56 vs 0.48 s. Counters are exact; histogram quantiles are estimates.
- **Same engine story as Week 1:** at 8 users throughput is a tie (llama.cpp 720-746, MLX 667-768 tok/s) but TTFT p50 is 0.05-0.07 s vs 0.25-0.28 s. At 1 user MLX is just as fast (0.02 s), so the gap is how MLX admits new requests under load, not raw speed. llama.cpp never deferred a request: 8 slots for 8 users.

Caveat: `rate()` uses a 20 s window, so a load phase shorter than that reads low on the live tok/s panel (about 380 tok/s peak on the panel vs 745 measured by the client over a ~8 s phase). Totals and `increase()` are unaffected.

## vLLM on a free GPU (Kaggle T4)

The same harness, prompts, `max_tokens=256`, temperature 0 and 1/2/4/8 users, run inside a free Kaggle notebook with client and server both on `localhost` (as on the Mac). Hardware: **1 Tesla T4** (16 GB, Turing sm75, 70 W, passively cooled) of the two Kaggle provides; vLLM 0.34.0, PyTorch 2.14, CUDA 13.2. The T4 has no bf16, so the 16-bit row is **FP16**. Quantized rows use Qwen's official **GPTQ-Int8** and **AWQ** (4-bit) checkpoints. GPU name, driver and temperature per load level are recorded in each run's `meta.json` / `summary.csv`.

```bash
# Kaggle: new notebook, Accelerator = GPU T4, Internet = on; then Save Version -> "Save & Run All (Commit)"
git clone https://github.com/vanditlion/llm-inference-bench && cd llm-inference-bench
VLLM_VERSION=0.34.0 bash scripts/kaggle_setup.sh          # isolated venv in /tmp/venv
export CUDA_VISIBLE_DEVICES=0
/tmp/venv/bin/python -m bench.run   --config configs/vllm_kaggle.yaml   # x3 for 3-run means
/tmp/venv/bin/python -m bench.evals --config configs/vllm_kaggle.yaml
```

Speed is the mean of 3 sweeps (throughput CV under 2% on every row, worst 1.84%, 576/576 requests OK); accuracy is the same 250 GSM8K + 250 MMLU questions as the Mac rows. Full tables and paired tests: [`quality.md`](results/20261204-031004-evals/quality.md).

| Engine / hardware / precision | GSM8K % | MMLU % | 1-user tok/s | 8-user tok/s | TTFT p50 / p95, 8 users |
|---|---|---|---|---|---|
| vLLM, T4, FP16 | 69.6 [63.6-75.0] | 60.8 | 68 | 417 | 59 / 92 ms |
| vLLM, T4, int8 (GPTQ) | 71.2 [65.3-76.5] | 61.2 | 107 | 657 | 55 / 96 ms |
| vLLM, T4, 4-bit (AWQ) | 68.0 [62.0-73.5] | 61.2 | 137 | **826** | 47 / 86 ms |
| *llama.cpp, M5 Pro, Q4_K_M* | *72.4* | *60.8* | *199* | *754* | |
| *MLX, M5 Pro, 4-bit* | *65.2* | *60.8* | *201* | *780* | |

![speed vs accuracy, all engines](results/20261204-031004-evals/quality_vs_speed.png)

What the numbers say:
- **A free 2018 datacenter GPU out-serves the laptop under load, not per user.** At 8 users the T4 at 4-bit does 826 tok/s vs 754-780 on the M5 Pro; for one user the Mac is 1.45x faster (199 vs 137). Single-user decode is memory-bandwidth bound: FP16 reads 3.1 GB of weights per token, so 68 tok/s is about 210 GB/s, 66% of the T4's 320 GB/s.
- **Continuous batching scales almost linearly to 8 users:** 1 -> 8 users multiplies throughput 6.2-6.3x, each user keeps 86-89% of their solo decode speed, and TTFT p95 stays under 100 ms. vLLM's PagedAttention gave the KV cache 10.9 GiB = 348,160 tokens (85 full 4096-token requests), versus llama.cpp's 8 fixed slots, so 8 users is nowhere near this GPU's limit.
- **AWQ 4-bit is a free speedup here:** 2.0x FP16 at 1 user and at 8 users, -1.6 GSM8K points (p = 0.70, not significant), MMLU unchanged. It behaves like Q4_K_M, not like MLX 4-bit. The 4-bit gain over FP16 is smaller than on the Mac (2.0x vs 2.4x); likely cause (untested): Turing can't use vLLM's fastest 4-bit (Marlin) kernels.
- **vLLM FP16 scores lower on GSM8K than the Mac's 16-bit rows:** -5.2 points vs llama.cpp F16 (p = 0.10, not significant) and -8.4 vs MLX BF16 (p = 0.005). This pair was added after seeing the data, so treat it as exploratory. Plausible cause (untested): vLLM runs activations in FP16 (narrower range than the bf16 Qwen was trained in), while llama.cpp computes in fp32. The clean test is the same engine with `--dtype float32`.
- **Temperature 0 is not bit-reproducible in vLLM:** AWQ scored 69.2 in an earlier run and 68.0 here on the same questions (FP16 and int8 were identical), because batch composition changes floating-point order. Gaps of 1-2 points within a precision are noise.

**Fix along the way: heat was biasing the results.** The first 3 sweeps ran back-to-back and FP16 at 1 user varied by 18% across runs; within a run its per-request speed slid from 63 to 50 tok/s. Logging `nvidia-smi` every 2 s showed the card at its **70 W power cap** (throttle reason `0x4`) while heating from 53 to 81 C, with the SM clock falling from 1110 to ~800 MHz; there was no leftover GPU process between experiments. A hotter chip leaks more power, so under a fixed cap it clocks lower, and whatever ran after the hottest phase looked slow (4-bit at 8 users measured 737 tok/s warm vs 805 cool). `bench.run` now waits until the GPU is at or below `cooldown_gpu_temp_c` (55 C) before each experiment and logs the temperature per load level: CV went from 18% to under 2%.

Caveats: engine, hardware and quantization method all differ between the T4 and Mac rows, so this is a datapoint, not an engine verdict. Kaggle runs on shared cloud hosts. One 1.5B model, one accuracy run per engine.

## Kubernetes + autoscaling (local k3s)

llama.cpp served from a single-node **k3s v1.37.3** cluster in a **Lima 2.3.1** VM (Apple Virtualization.framework, 10 vCPU / 12 GiB), with a HorizontalPodAutoscaler that scales on **in-flight requests per pod**. No Docker, no Homebrew, no sudo: Lima and kubectl are checksum-verified binaries in `tools/`. Lima's k3s template replaced the planned kind, which would have needed Docker or Podman on top of a VM.

```
loadgen (Mac) --> localhost:8080 --Lima port forward--> Service (LoadBalancer) --> llama.cpp pods (1-4)
                                                                                     | /metrics
HPA <-- custom.metrics.k8s.io <-- prometheus-adapter <-- Prometheus (5 s scrape) <---+
```

**Honest about the hardware:** Metal is not reachable from a Linux VM, so pods run **CPU** llama.cpp (2 cores and 2 slots each) on the same Qwen2.5-1.5B Q4_K_M, mounted read-only from the Mac. A single pod does ~60 tok/s versus ~199 on Metal. Every number below compares cluster runs only with other cluster runs. There is no official llama.cpp image for the pinned b12909, so the pods use `ghcr.io/ggml-org/llama.cpp:server-b12921` (closest arm64 build).

```bash
bash scripts/install_k8s.sh                                     # once: Lima 2.3.1 + kubectl 1.37.3 into tools/
export PATH="$PWD/tools/lima/bin:$PWD/tools/bin:$PATH"
limactl start --name k3s --tty=false configs/k8s/lima-k3s.yaml  # ~1.5 min; k3s pinned, models/gguf mounted at /models
export KUBECONFIG="$HOME/.lima/k3s/copied-from-guest/kubeconfig.yaml"
kubectl apply -f configs/k8s/llamacpp.yaml      # Deployment + Service (readiness probe on /health)
kubectl apply -f configs/k8s/monitoring.yaml    # Prometheus (localhost:9091) + prometheus-adapter
kubectl apply -f configs/k8s/hpa-inflight.yaml  # HPA: 1-4 pods, target 1 in-flight request per pod
python -m bench.k8s_load --label hpa-inflight --hpa llamacpp    # step load 1 -> 2 -> 4 -> 8 users -> idle
```

**Fixed replicas first** (`bench.run`, [1 pod](results/20261207-174755/summary.csv), [4 pods](results/20261207-175107/summary.csv)): one pod is CPU-bound at ~60 tok/s whatever the load, so a 3rd user queues and TTFT p50 goes from 0.15 s to 5.8 s (4 users) and 15.7 s (8 users). 4 pods reach only **2.1x** (124 tok/s at 8 users), for two measured reasons:
- **Hardware, ~2.9x ceiling:** one request sent straight to each pod decodes at 63 tok/s with 1 pod busy, 58 with 2 and 46 with 4. The M5 Pro has 6 top-tier cores, so 4 pods x 2 threads plus system work spill onto slower cores and share memory bandwidth.
- **Load balancing, the rest:** a Service balances per TCP connection, and the harness reuses keep-alive connections, so some pods got 2 users while others idled (tokens per pod 3594 / 3363 / 2376 / 1762). Even fresh connections land unevenly: 6 requests split 3 / 2 / 1 / 0 over 4 pods.

**Autoscaling under a step load** (`bench.k8s_load`: 1, 2, 4, 8 users for 60/60/90/120 s, then 120 s idle; a new connection per request; cluster sampled every 2 s). Same load for all four configurations, single run each, **0 failed requests in every run**:

| users | HPA on in-flight | HPA on CPU (70%) | fixed 1 pod | fixed 4 pods |
|---|---|---|---|---|
| 1 | 0.10 s · 1 pod | 0.14 s · 1→2 pods | 0.13 s | 0.16 s |
| 2 | 0.19 s · 1→3 | 0.18 s · 2 | 0.18 s | 0.20 s |
| 4 | 0.21 s · 3→4 | 0.23 s · 2→3 | 8.31 s | 0.21 s |
| 8 | 1.10 s · 4 | 1.33 s · 3→4 | 18.47 s | 0.79 s |
| TTFT p95, 4 users | 5.39 s | 7.88 s | 8.88 s | 3.07 s |
| pod-seconds (cost) | 1350 | 1272 | 442 | 1760 |

TTFT p50 per phase, with ready pods at the start and end of the phase. Per-phase files: [in-flight](results/20261207-180140-k8s-hpa-inflight/phases.csv), [CPU](results/20261207-182747-k8s-hpa-cpu/phases.csv), [1 pod](results/20261207-180939-k8s-fixed-1pod/phases.csv), [4 pods](results/20261207-181746-k8s-fixed-4pods/phases.csv).

![replicas and TTFT over time](docs/k8s-hpa-timeline.png)

What the numbers say:
- **The in-flight HPA gets always-on latency for less:** TTFT p50 equal to fixed 4 pods up to 4 users (0.21 s vs 0.21 s) with **23% fewer pod-seconds**, and 1.10 s vs 18.47 s for one pod at 8 users. The saving grows with real idle time.
- **Scale-up takes ~18.6 s, and the pod is only ~2 s of it.** The image is cached and the model is mmap'd from the host mount, so a new pod is Ready in about 2 s. The rest is the metric path: 5 s scrape, 20 s averaging window in the adapter, adapter relist, and the 15 s HPA sync. Faster reaction means a shorter metric path, not a faster pod.
- **Scale-down works as configured:** load stopped at t=330 s, first pod removed at 405 s (the 60 s stabilization window plus sync), back to 1 pod at 437 s.
- **CPU is the wrong signal for this server.** One request already drives a pod to 93% CPU, so the CPU HPA added a pod for a single user. And it cannot see a queue: 1 running request and 1 running plus 3 waiting both read ~100%. At 4 users the average across pods sat at 47-70%, so it took 44 s to get a 3rd pod Ready (42 s for the HPA to decide) and never reached 4 in that phase. Some pod was queueing (> 2 in flight) in 22 of 44 samples, against 14 of 44 for in-flight and 7 of 44 for fixed 4, hence the worse p95 (7.9 vs 5.4 s). Its lower pod-seconds come from being under-provisioned, not from efficiency.
- **The in-flight HPA overscaled once:** 3 pods for 2 users. The 20 s average lagged the load (1.21 per pod on 2 pods) and the HPA rounds up (2 x 1.21 = 2.4 → 3). A shorter window or a target of ~1.3 would fix it; left as measured.
- **At 8 users everything queues,** even fixed 4 pods (some pod > 2 in flight in 57 of 59 samples): 8 slots in total, but per-connection routing does not fill them evenly. A request-level balancer (least-outstanding-requests) is the fix, and the next thing to try.

Caveats: single runs; a 1.5B model on CPU in a laptop VM; one node, so "scaling" shares the same 10 vCPUs (that is the 2.9x ceiling above). The per-phase throughput counts only tokens generated inside each phase window; TTFT/latency use the requests that started in the phase.

## Roadmap

- [x] Week 1: load generator, engine launcher, sweep runner, charts
- [x] Week 2: accuracy harness (GSM8K / MMLU slice) per precision, paired with speed
- [x] Week 3: Prometheus + Grafana dashboard (native binaries, no Docker), metrics validated against the load generator
- [x] Week 4: vLLM on a free Kaggle T4: speed + accuracy with the same harness, thermal bias found and fixed
- [x] Week 5: local Kubernetes (k3s in a Lima VM) with an HPA on in-flight requests, vs CPU HPA and fixed replicas
- [x] Week 6: write-up ([blog post](docs/blog.md)), headline results, and `scripts/check_claims.py`, which re-derives every headline number from `results/`
