"""Metrics gateway: an OpenAI-compatible proxy that exports Prometheus metrics.

Sits between clients and any engine (llama.cpp, MLX, mock). MLX exports no metrics
of its own, so measuring at the gateway gives both engines the same metrics, defined
the same way.

    client --> gateway :9000 (/metrics) --> engine :8080

Usage:
    python -m bench.gateway --upstream http://127.0.0.1:8080 --engine llamacpp --model qwen2.5-1.5b-q4
    curl -s localhost:9000/metrics | grep llm_

Metrics (labels: engine, model):
    llm_requests_total{status}              finished requests, status=ok|error
    llm_request_errors_total{reason}        http_<code>, connect, timeout, no_tokens, client_disconnect, other
    llm_requests_in_flight                  requests currently inside the gateway (load / queue pressure)
    llm_time_to_first_token_seconds         histogram, request start -> first content token
    llm_request_duration_seconds            histogram, request start -> last byte
    llm_decode_tokens_per_second            histogram, per-request decode speed after the first token
    llm_output_tokens_total                 counter; rate() = aggregate output tok/s
    llm_prompt_tokens_total                 counter; rate() = prefill tok/s
"""
from __future__ import annotations

import argparse
import asyncio
import json
import time

import aiohttp
from aiohttp import web
from prometheus_client import (CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, disable_created_metrics,
                               generate_latest)

disable_created_metrics()  # drop the noisy *_created series

LABELS = ["engine", "model"]
REQUESTS = Counter("llm_requests", "Finished chat requests", LABELS + ["status"])
ERRORS = Counter("llm_request_errors", "Failed chat requests by reason", LABELS + ["reason"])
IN_FLIGHT = Gauge("llm_requests_in_flight", "Requests currently in flight", LABELS)
TTFT = Histogram("llm_time_to_first_token_seconds", "Time to first content token", LABELS,
                 buckets=(0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.08, 0.1, 0.125, 0.15, 0.2, 0.25, 0.3,
                          0.4, 0.5, 0.6, 0.75, 1, 1.5, 2, 3, 5, 10))  # dense where measured TTFT lives
DURATION = Histogram("llm_request_duration_seconds", "End-to-end request latency", LABELS,
                     buckets=(0.25, 0.5, 0.75, 1, 1.25, 1.5, 1.75, 2, 2.25, 2.5, 2.75, 3, 3.5, 4, 5,
                              7.5, 10, 15, 20, 30, 60, 120))
DECODE_TPS = Histogram("llm_decode_tokens_per_second", "Per-request decode speed", LABELS,
                       buckets=(5, 10, 20, 30, 40, 60, 80, 100, 125, 150, 175, 200, 250, 300))
OUT_TOKENS = Counter("llm_output_tokens", "Generated tokens", LABELS)
PROMPT_TOKENS = Counter("llm_prompt_tokens", "Prompt tokens", LABELS)

HOP_HEADERS = {"host", "content-length", "transfer-encoding", "connection"}


class SSETokenCounter:
    """Watches the streamed bytes and records first-token time and token counts."""

    def __init__(self) -> None:
        self.buf = b""
        self.first_token_t: float | None = None
        self.chunks = 0
        self.usage_out: int | None = None
        self.usage_in: int | None = None

    def feed(self, data: bytes) -> None:
        self.buf += data
        *lines, self.buf = self.buf.split(b"\n")
        for raw in lines:
            line = raw.strip()
            if not line.startswith(b"data:"):
                continue
            payload = line[5:].strip()
            if payload == b"[DONE]":
                continue
            try:
                evt = json.loads(payload)
            except json.JSONDecodeError:
                continue
            if evt.get("usage"):
                self.usage_out = evt["usage"].get("completion_tokens", self.usage_out)
                self.usage_in = evt["usage"].get("prompt_tokens", self.usage_in)
            for ch in evt.get("choices") or []:
                if (ch.get("delta") or {}).get("content"):
                    if self.first_token_t is None:
                        self.first_token_t = time.perf_counter()
                    self.chunks += 1


def _fwd_headers(headers) -> dict:
    return {k: v for k, v in headers.items() if k.lower() not in HOP_HEADERS}


async def proxy_get(req: web.Request) -> web.Response:
    async with req.app["session"].get(req.app["upstream"] + req.path_qs) as r:
        return web.Response(body=await r.read(), status=r.status,
                            content_type=r.content_type)


async def metrics(_req: web.Request) -> web.Response:
    return web.Response(body=generate_latest(), headers={"Content-Type": CONTENT_TYPE_LATEST})


async def chat(req: web.Request) -> web.StreamResponse:
    lv = req.app["labels"]
    body = await req.read()
    start = time.perf_counter()
    IN_FLIGHT.labels(**lv).inc()
    counter = SSETokenCounter()
    resp: web.StreamResponse | None = None
    reason: str | None = None
    try:
        async with req.app["session"].post(req.app["upstream"] + "/v1/chat/completions",
                                           data=body, headers=_fwd_headers(req.headers)) as up:
            if up.status != 200:
                reason = f"http_{up.status}"
                return web.Response(body=await up.read(), status=up.status,
                                    content_type=up.content_type)
            resp = web.StreamResponse(status=200, headers={
                "Content-Type": up.headers.get("Content-Type", "text/event-stream"),
                "Cache-Control": "no-cache"})
            await resp.prepare(req)
            if "text/event-stream" in up.headers.get("Content-Type", ""):
                async for data in up.content.iter_any():
                    counter.feed(data)
                    await resp.write(data)
            else:  # non-streaming JSON response
                data = await up.read()
                counter.first_token_t = time.perf_counter()
                try:
                    usage = json.loads(data).get("usage") or {}
                    counter.usage_out = usage.get("completion_tokens")
                    counter.usage_in = usage.get("prompt_tokens")
                except json.JSONDecodeError:
                    pass
                await resp.write(data)
            counter.feed(b"\n")  # flush a final line with no trailing newline
            await resp.write_eof()
            if counter.first_token_t is None:
                reason = "no_tokens"
            return resp
    except (ConnectionResetError, asyncio.CancelledError):
        reason = "client_disconnect"
        raise
    except aiohttp.ClientConnectorError:
        reason = "connect"
        return web.Response(status=502, text="upstream connect error")
    except asyncio.TimeoutError:
        reason = "timeout"
        return web.Response(status=504, text="upstream timeout")
    except aiohttp.ClientError as e:
        reason = "other"
        if resp is None:
            return web.Response(status=502, text=f"upstream error: {type(e).__name__}")
        return resp
    finally:
        end = time.perf_counter()
        IN_FLIGHT.labels(**lv).dec()
        if reason:
            ERRORS.labels(**lv, reason=reason).inc()
            REQUESTS.labels(**lv, status="error").inc()
        else:
            REQUESTS.labels(**lv, status="ok").inc()
            DURATION.labels(**lv).observe(end - start)
            out = counter.usage_out or counter.chunks
            OUT_TOKENS.labels(**lv).inc(out)
            if counter.usage_in:
                PROMPT_TOKENS.labels(**lv).inc(counter.usage_in)
            if counter.first_token_t is not None:
                TTFT.labels(**lv).observe(counter.first_token_t - start)
                decode_t = end - counter.first_token_t
                if out > 1 and decode_t > 0:
                    DECODE_TPS.labels(**lv).observe((out - 1) / decode_t)


async def _session(app: web.Application):
    timeout = aiohttp.ClientTimeout(total=app["timeout_s"])
    app["session"] = aiohttp.ClientSession(
        timeout=timeout, connector=aiohttp.TCPConnector(limit=256))
    yield
    await app["session"].close()


def make_app(upstream: str, engine: str, model: str, timeout_s: float = 600) -> web.Application:
    app = web.Application(client_max_size=16 * 1024 * 1024)
    app["upstream"] = upstream.rstrip("/")
    app["labels"] = {"engine": engine, "model": model}
    app["timeout_s"] = timeout_s
    # Create the label sets up front so dashboards show 0 instead of "no data".
    for m in (IN_FLIGHT, TTFT, DURATION, DECODE_TPS, OUT_TOKENS, PROMPT_TOKENS):
        m.labels(**app["labels"])
    for s in ("ok", "error"):
        REQUESTS.labels(**app["labels"], status=s)
    app.cleanup_ctx.append(_session)
    app.router.add_get("/metrics", metrics)
    app.router.add_get("/v1/models", proxy_get)
    app.router.add_get("/health", proxy_get)
    app.router.add_post("/v1/chat/completions", chat)
    return app


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--upstream", default="http://127.0.0.1:8080")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=9000)
    ap.add_argument("--engine", required=True, help="label, e.g. llamacpp or mlx")
    ap.add_argument("--model", required=True, help="label, e.g. qwen2.5-1.5b-q4")
    a = ap.parse_args()
    print(f"gateway :{a.port} -> {a.upstream}  (metrics at http://{a.host}:{a.port}/metrics)")
    web.run_app(make_app(a.upstream, a.engine, a.model), host=a.host, port=a.port, print=None)


if __name__ == "__main__":
    main()
