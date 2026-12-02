# llm-inference-bench

Benchmark how **serving engine** and **quantization level** affect LLM latency, throughput and accuracy, all on a laptop with **$0 spent**.

| Question | How this repo answers it |
|---|---|
| How long until the first word appears? | **TTFT** p50 / p95 |
| How slow are the worst requests? | End-to-end **latency p95** |
| How much total work can one machine do? | **Throughput** (tokens/sec across all users) |
| How fast does text stream for one user? | **Decode speed** (tokens/sec per request) |
| Does compressing the model hurt quality? | Accuracy eval *(Week 2)* |

## Engines and precisions (Apple Silicon)

| Engine | What it is | Precisions tested |
|---|---|---|
| **llama.cpp** (`llama-server`) | C++ engine, runs on the Mac's Metal GPU, GGUF model files | FP16, Q8_0 (8-bit), Q4_K_M (4-bit) |
| **MLX** (`mlx_lm.server`) | Apple's own ML framework, built for M-series chips | BF16, 8-bit, 4-bit |

Both expose an OpenAI-compatible `/v1/chat/completions` API, so the same load generator tests them both. Any other OpenAI-compatible server (Ollama, vLLM on a free Colab/Kaggle GPU) can be added with one YAML entry.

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

## How the load test works

`bench/loadgen.py` keeps exactly *N* requests in flight (N = 1, 2, 4, 8 "users"). Each one streams the response and timestamps the first token and the last token. More users means each user waits longer, but total throughput usually rises until the hardware saturates. Finding that knee is the point of the experiment.

## Layout

```
bench/          loadgen.py · servers.py (start/stop engines) · run.py · report.py · mock_server.py
configs/        experiments.yaml (real sweep) · mock.yaml (self-test)
scripts/        setup_mac.sh · install_llamacpp.py · download_models.py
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

## Roadmap

- [x] Week 1: load generator, engine launcher, sweep runner, charts
- [ ] Week 2: accuracy harness (GSM8K / MMLU slice) per precision
- [ ] Week 3: Prometheus + Grafana dashboard (Docker, free)
- [ ] Week 4: optional vLLM datapoint on a free Kaggle/Colab GPU
- [ ] Week 5: local Kubernetes (kind) deployment with autoscaling
- [ ] Week 6: write-up + blog post
