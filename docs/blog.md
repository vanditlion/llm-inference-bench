# What I learned benchmarking LLM serving on a $0 laptop

*Six weeks, one 1.5B model, four serving setups, and five results I didn't expect.*

I wanted to understand LLM inference the way an infrastructure team has to: not "which model is smartest", but how fast the first token arrives, how many users one machine can carry, what quantization really costs, and what happens when you put it behind an autoscaler. I gave myself one rule: spend nothing. Everything ran on my MacBook Pro (M5 Pro, 24 GB), a free Kaggle GPU, and open-source tools.

The code and every raw result file are in [vanditlion/llm-inference-bench](https://github.com/vanditlion/llm-inference-bench). Every number below links back to a file in that repo.

## The setup

One model, **Qwen2.5-1.5B-Instruct**, served by:

- **llama.cpp** (Metal GPU), in FP16, Q8_0 and Q4_K_M
- **MLX**, Apple's framework, in BF16, 8-bit and 4-bit
- **vLLM** on a free Kaggle Tesla T4, in FP16, GPTQ-Int8 and AWQ 4-bit
- **llama.cpp on CPU inside a local Kubernetes cluster** (k3s in a Lima VM), autoscaled from 1 to 4 pods

All of them speak the OpenAI `/v1/chat/completions` API, so one async load generator tests them all. It keeps exactly N requests in flight (N = 1, 2, 4, 8 "users"), streams every response, and records time to first token (TTFT), end-to-end latency and decode speed per request. Temperature 0, 256 output tokens, the same 20 prompts, warm-up first, laptop on AC power. Accuracy uses 250 GSM8K and 250 MMLU questions per model, with paired McNemar tests, because every model answers the same questions.

## Result 1: 4-bit is 2.4x faster, but "4-bit" isn't one thing

The speed part was expected. Single-user decode on the Mac went from **83 to 199 tok/s** on llama.cpp and **78 to 201 tok/s** on MLX, going from 16-bit to 4-bit. At one user, decode is memory-bandwidth bound: fewer bytes per weight means more tokens per second.

The accuracy part was not:

| | GSM8K vs its 16-bit version | p-value |
|---|---|---|
| MLX 4-bit | **−12.8 points** (78.0 → 65.2) | 0.0001 |
| llama.cpp Q4_K_M | −2.4 points (74.8 → 72.4) | 0.42 (not significant) |

Same model, same bit width, same speed (199 vs 201 tok/s), and one loses five times as much math accuracy. My hypothesis, which I have not tested, is the format: Q4_K_M is mixed precision and keeps some tensors at 6-bit, while MLX 4-bit is uniform affine quantization with groups of 64. 8-bit cost nothing measurable on either engine (p ≥ 0.45).

The part I'd tell anyone choosing a quantized model: **MMLU didn't notice.** No quantization changed MMLU significantly. Recalling one fact survives quantization far better than multi-step arithmetic does. If I had only run a knowledge benchmark, I would have shipped MLX 4-bit as "free speed".

![accuracy vs speed for every engine and precision](../results/20261204-031004-evals/quality_vs_speed.png)

([full tables and tests](../results/20261202-145101-evals/quality.md))

## Result 2: the failures were a listen backlog, not the model

In the first week, MLX dropped **12 of 1,152** requests, all at 8 concurrent users, with `ConnectError`. llama.cpp dropped none. It looked like MLX "can't handle load".

The root cause was much smaller. `mlx_lm.server` is built on Python's `ThreadingHTTPServer`, whose listen backlog (`request_queue_size`) is **5**. Eight clients connecting at once overflow it, and the kernel refuses the extras. I reproduced it with a burst test (13 of 80 failed at 8 concurrent), then wrapped the server to set the backlog to 64. After that: **0 of 192** failed, with the same model and the same load.

The lesson I took from this: before blaming the engine, check the socket. A default of 5 is fine for a dev server and wrong for anything you benchmark under concurrency.

## Result 3: check your dashboard against your client

In Week 3 I added Prometheus and Grafana, with no Docker, as native binaries. MLX serves no metrics, so I wrote a small streaming proxy (`bench/gateway.py`) that measures every engine the same way: TTFT and latency histograms, token counters, in-flight requests, and errors by reason.

A dashboard is only useful if its numbers are right, so I ran every load twice, direct and through the proxy, and queried Prometheus for exactly the proxy's time window:

- **Counts were exact.** 256 of 256 requests OK across two runs. Prometheus request and token totals matched the load generator on every row, and matched llama.cpp's own `tokens_predicted` counter.
- **The proxy was within noise.** on average it never made TTFT p50 more than 2 ms slower, and throughput was within ±1.1% in 7 of 8 configurations.
- **Percentiles were not exact.** With the first histogram buckets, p95 TTFT read **0.048 s when the true value was 0.027 s**. Prometheus interpolates inside a bucket, so a quantile can only be as good as your bucket edges. Adding buckets where the values actually fall brought it to 0.029 s.

Counters you can trust. Histogram quantiles are estimates, and how good they are depends on choices you made before collecting any data.

![Grafana dashboard](grafana-dashboard.png)

## Result 4: a free GPU wins on throughput, and heat was skewing my numbers

On a free Kaggle **Tesla T4** (2018, 16 GB, 70 W, passively cooled), vLLM with AWQ 4-bit did **826 tok/s at 8 users**, against 754–780 on the M5 Pro. For a single user the Mac was still 1.45x faster (199 vs 137 tok/s). That's the difference between a bandwidth-bound single stream and continuous batching: going from 1 to 8 users multiplied vLLM's throughput 6.2–6.3x, and each user kept 86–89% of their solo speed.

The more useful result came from a bug in my method. My first three back-to-back sweeps disagreed by **18%** on the same configuration. Logging `nvidia-smi` every 2 seconds showed the card pinned at its **70 W power cap** (throttle reason `0x4`) while heating from 53 to 81 °C, with the SM clock falling from 1110 to ~800 MHz. A hotter chip leaks more power, so under a fixed cap it clocks lower, and whatever ran after the hottest experiment looked slow: 4-bit at 8 users measured **737 tok/s warm vs 805 cool**.

The fix was to wait until the GPU is at or below 55 °C before each experiment and log the temperature with every result. Run-to-run variation dropped from 18% to **under 2%**. If your benchmark runs experiments back to back on a passively cooled GPU, the order of your experiments is a hidden variable.

## Result 5: autoscale on queue depth, not CPU

The last week put llama.cpp in Kubernetes: a single-node k3s cluster in a Lima VM, still with no Docker. Metal isn't reachable from a Linux VM, so the pods run **on CPU**, about 60 tok/s per pod against ~199 on Metal. I only compare these runs with each other.

One pod is CPU-bound. Its throughput stays at ~60 tok/s however many users arrive, so once its 2 slots are full, requests queue and TTFT p50 climbs to **8.3 s at 4 users** and **18.5 s at 8**. That's the case for autoscaling. I exposed llama.cpp's own queue gauges (requests running + requests waiting) through Prometheus and prometheus-adapter as a custom metric, and pointed a HorizontalPodAutoscaler at it with a target of one in-flight request per pod.

Under the same step load (1 → 2 → 4 → 8 users, then idle), with 0 failed requests in every run:

| users | HPA on in-flight requests | HPA on CPU (70%) | fixed 1 pod | fixed 4 pods |
|---|---|---|---|---|
| 1 | 0.10 s | 0.14 s | 0.13 s | 0.16 s |
| 4 | 0.21 s | 0.23 s | 8.31 s | 0.21 s |
| 8 | 1.10 s | 1.33 s | 18.47 s | 0.79 s |
| pod-seconds | 1350 | 1272 | 442 | 1760 |

*(TTFT p50, single runs)*

![replicas and TTFT over time](k8s-hpa-timeline.png)

Three things stood out:

1. **The in-flight HPA matched 4 always-on pods** at 4 users (0.21 s vs 0.21 s) while using **23% fewer pod-seconds**.
2. **Scale-up took ~18.6 s, and the pod was only ~2 s of it.** The image was cached and the model is memory-mapped from a host mount. The rest was the metric path: a 5 s scrape, a 20 s averaging window, adapter refresh and the 15 s HPA sync. To react faster, shorten the metric path. A faster pod wouldn't help.
3. **CPU is the wrong signal for this server.** A single request already pushes a pod to 93% CPU, so the CPU-based HPA added a pod for *one user*. And CPU can't see a queue: 1 running request and 1 running plus 3 waiting both read ~100%. At 4 users it took **44 s** to get a third pod Ready. Its slightly lower pod-seconds came from being under-provisioned, not from being efficient.

Two things didn't go well, and I left them in the results. The in-flight HPA **overscaled to 3 pods for 2 users**: the 20-second average lagged behind the load, and the HPA rounds up. And **4 pods only gave 2.1x the throughput of one.** About 2.9x of the possible 4x is a hardware ceiling (the M5 Pro has 6 top-tier cores, so 8 busy vCPUs spill onto slower ones and share memory bandwidth). The rest is load balancing: a Kubernetes Service balances per TCP connection, not per request, so some pods got two users while others sat idle (tokens served per pod ranged from 1,762 to 3,594). A request-level, least-outstanding-requests balancer is the real fix, and it's what I'd try next.

## What I'd tell someone starting the same project

- **Measure accuracy next to speed, on a task that can break.** Quantization damage shows up in multi-step reasoning before it shows up in recall.
- **Treat every failure as a bug report about your setup first.** Both the dropped MLX requests and the "noisy" T4 results turned out to be the environment (a listen backlog, a power cap), not the engine.
- **Validate your observability against ground truth.** Counters can be exact; percentiles depend on bucket edges you picked in advance.
- **For LLM serving, the scaling signal is the queue.** CPU and GPU utilization saturate at one request; in-flight or queued requests per replica don't.
- **Report what didn't work.** Overscaling and uneven routing are in the README next to the wins, because that's where the next improvement comes from.

## Caveats

One 1.5B model. One accuracy run per configuration. The Week 5 Kubernetes numbers are single runs on CPU in a laptop VM. The vLLM rows differ from the Mac rows in engine, hardware and quantization method all at once, so they're a data point, not an engine verdict. The vLLM FP16 GSM8K gap against the Mac's 16-bit rows is exploratory: I added that comparison after seeing the data. Every headline number here is re-derived from the CSV and JSONL files in the repo by `scripts/check_claims.py` (44 of 44 pass). A few diagnostic numbers were measured interactively while debugging and aren't stored in `results/`: the MLX burst reproduction (13/80), the T4 warm-run numbers (18% variation, 737 vs 805 tok/s), the per-pod decode speeds and token split in Kubernetes, and the ~2 s pod start.

---

*Code, configs and raw results: [github.com/vanditlion/llm-inference-bench](https://github.com/vanditlion/llm-inference-bench). Total cost: $0.*
