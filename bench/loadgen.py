"""Async load generator for any OpenAI-compatible streaming chat endpoint.

Measures per request:
  - TTFT (time to first token)
  - end-to-end latency
  - output tokens and decode speed (tokens/sec after the first token)

Works with llama.cpp's `llama-server`, `mlx_lm.server`, Ollama, vLLM, etc.
"""
from __future__ import annotations

import asyncio
import json
import random
import statistics
import time
from dataclasses import asdict, dataclass, field

import httpx


@dataclass
class RequestResult:
    prompt_id: int
    concurrency: int
    ok: bool
    ttft_s: float | None = None
    latency_s: float | None = None
    output_tokens: int = 0
    prompt_tokens: int | None = None
    decode_tps: float | None = None
    error: str | None = None


@dataclass
class LoadSummary:
    concurrency: int
    n_requests: int
    n_ok: int
    wall_time_s: float
    ttft_p50_s: float | None
    ttft_p95_s: float | None
    latency_p50_s: float | None
    latency_p95_s: float | None
    decode_tps_mean: float | None
    throughput_tok_s: float  # total output tokens / wall time, across all users
    requests_per_s: float
    results: list[RequestResult] = field(default_factory=list, repr=False)

    def to_row(self) -> dict:
        d = asdict(self)
        d.pop("results")
        return d


def percentile(values: list[float], p: float) -> float | None:
    if not values:
        return None
    s = sorted(values)
    k = (len(s) - 1) * p / 100
    lo, hi = int(k), min(int(k) + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


async def one_request(
    client: httpx.AsyncClient,
    base_url: str,
    model: str,
    prompt: str,
    prompt_id: int,
    concurrency: int,
    max_tokens: int,
    temperature: float,
) -> RequestResult:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    start = time.perf_counter()
    first: float | None = None
    chunks = 0
    usage_out: int | None = None
    usage_in: int | None = None
    try:
        async with client.stream("POST", f"{base_url}/v1/chat/completions", json=payload) as resp:
            if resp.status_code != 200:
                body = (await resp.aread()).decode(errors="replace")[:200]
                return RequestResult(prompt_id, concurrency, False, error=f"HTTP {resp.status_code}: {body}")
            async for line in resp.aiter_lines():
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    evt = json.loads(data)
                except json.JSONDecodeError:
                    continue
                if evt.get("usage"):
                    usage_out = evt["usage"].get("completion_tokens", usage_out)
                    usage_in = evt["usage"].get("prompt_tokens", usage_in)
                for ch in evt.get("choices") or []:
                    delta = ch.get("delta") or {}
                    if delta.get("content"):
                        if first is None:
                            first = time.perf_counter()
                        chunks += 1
    except Exception as e:  # network errors, timeouts
        return RequestResult(prompt_id, concurrency, False, error=f"{type(e).__name__}: {e}")

    end = time.perf_counter()
    # Prefer server-reported token counts; otherwise each streamed chunk ~= 1 token.
    out_tokens = usage_out if usage_out else chunks
    if first is None:
        return RequestResult(prompt_id, concurrency, False, error="no tokens received")
    decode_time = end - first
    decode_tps = (out_tokens - 1) / decode_time if out_tokens > 1 and decode_time > 0 else None
    return RequestResult(
        prompt_id=prompt_id,
        concurrency=concurrency,
        ok=True,
        ttft_s=first - start,
        latency_s=end - start,
        output_tokens=out_tokens,
        prompt_tokens=usage_in,
        decode_tps=decode_tps,
    )


async def run_load(
    base_url: str,
    model: str,
    prompts: list[str],
    concurrency: int,
    n_requests: int,
    max_tokens: int = 256,
    temperature: float = 0.0,
    timeout_s: float = 600.0,
    seed: int = 0,
) -> LoadSummary:
    """Keep `concurrency` requests in flight until `n_requests` have completed."""
    rng = random.Random(seed)
    queue: asyncio.Queue[int] = asyncio.Queue()
    for i in range(n_requests):
        queue.put_nowait(i)
    results: list[RequestResult] = []
    limits = httpx.Limits(max_connections=concurrency + 4, max_keepalive_connections=concurrency + 4)

    async with httpx.AsyncClient(timeout=timeout_s, limits=limits) as client:

        async def worker() -> None:
            while True:
                try:
                    i = queue.get_nowait()
                except asyncio.QueueEmpty:
                    return
                pid = rng.randrange(len(prompts))
                r = await one_request(client, base_url, model, prompts[pid], pid,
                                      concurrency, max_tokens, temperature)
                results.append(r)

        t0 = time.perf_counter()
        await asyncio.gather(*(worker() for _ in range(concurrency)))
        wall = time.perf_counter() - t0

    ok = [r for r in results if r.ok]
    ttfts = [r.ttft_s for r in ok if r.ttft_s is not None]
    lats = [r.latency_s for r in ok if r.latency_s is not None]
    tps = [r.decode_tps for r in ok if r.decode_tps]
    total_tokens = sum(r.output_tokens for r in ok)
    return LoadSummary(
        concurrency=concurrency,
        n_requests=n_requests,
        n_ok=len(ok),
        wall_time_s=wall,
        ttft_p50_s=percentile(ttfts, 50),
        ttft_p95_s=percentile(ttfts, 95),
        latency_p50_s=percentile(lats, 50),
        latency_p95_s=percentile(lats, 95),
        decode_tps_mean=statistics.fmean(tps) if tps else None,
        throughput_tok_s=total_tokens / wall if wall > 0 else 0.0,
        requests_per_s=len(ok) / wall if wall > 0 else 0.0,
        results=results,
    )


async def warmup(base_url: str, model: str, n: int = 2) -> None:
    async with httpx.AsyncClient(timeout=600) as client:
        for _ in range(n):
            await one_request(client, base_url, model, "Say hello.", -1, 1, 16, 0.0)
