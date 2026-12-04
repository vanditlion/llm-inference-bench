# llm-inference-bench

Benchmark how **serving engine** and **quantization level** affect LLM latency, throughput and accuracy, all on a laptop with **$0 spent**.

| Question | How this repo answers it |
|---|---|
| How long until the first word appears? | **TTFT** p50 / p95 |
| How slow are the worst requests? | End-to-end **latency p95** |
| How much total work can one machine do? | **Throughput** (tokens/sec across all users) |
| How fast does text stream for one user? | **Decode speed** (tokens/sec per request) |
| Does compressing the model hurt quality? | **Accuracy** on GSM8K + an MMLU slice, with paired significance tests |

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
configs/        experiments.yaml (real sweep) · mock.yaml (self-test) · vllm_kaggle.yaml (vLLM on a T4)
                prometheus.yml · grafana/ (provisioned datasource + dashboard JSON)
scripts/        setup_mac.sh · install_llamacpp.py · download_models.py · kaggle_setup.sh
                install_observability.sh · run_prometheus.sh · run_grafana.sh · make_dashboard.py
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
- **Counts are exact:** 192/192 requests OK, 0 errors. Prometheus request and token totals equal the load generator's on every row, and on llama.cpp also equal the engine's own `tokens_predicted` counter.
- **Gateway overhead is within noise:** 2-run mean throughput within ±1.1% of direct in 7 of 8 configs (MLX at 8 users -6.7%, driven by one run at 667 vs 765 tok/s); mean TTFT p50 changes by ≤ 2 ms.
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

Speed is the mean of 3 sweeps (throughput CV ≤ 1.8% on every row, 576/576 requests OK); accuracy is the same 250 GSM8K + 250 MMLU questions as the Mac rows. Full tables and paired tests: [`quality.md`](results/20261204-031004-evals/quality.md).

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

**Fix along the way: heat was biasing the results.** The first 3 sweeps ran back-to-back and FP16 at 1 user varied by 18% across runs; within a run its per-request speed slid from 63 to 50 tok/s. Logging `nvidia-smi` every 2 s showed the card at its **70 W power cap** (throttle reason `0x4`) while heating from 53 to 81 C, with the SM clock falling from 1110 to ~800 MHz; there was no leftover GPU process between experiments. A hotter chip leaks more power, so under a fixed cap it clocks lower, and whatever ran after the hottest phase looked slow (4-bit at 8 users measured 737 tok/s warm vs 805 cool). `bench.run` now waits until the GPU is at or below `cooldown_gpu_temp_c` (55 C) before each experiment and logs the temperature per load level: CV went from 18% to ≤ 1.8%.

Caveats: engine, hardware and quantization method all differ between the T4 and Mac rows, so this is a datapoint, not an engine verdict. Kaggle runs on shared cloud hosts. One 1.5B model, one accuracy run per engine.

## Roadmap

- [x] Week 1: load generator, engine launcher, sweep runner, charts
- [x] Week 2: accuracy harness (GSM8K / MMLU slice) per precision, paired with speed
- [x] Week 3: Prometheus + Grafana dashboard (native binaries, no Docker), metrics validated against the load generator
- [x] Week 4: vLLM on a free Kaggle T4: speed + accuracy with the same harness, thermal bias found and fixed
- [ ] Week 5: local Kubernetes (kind) deployment with autoscaling
- [ ] Week 6: write-up + blog post
