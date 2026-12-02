"""A fake OpenAI-compatible streaming server for testing the harness without a real model.

Simulates a single shared "GPU": tokens/sec is split across concurrent requests,
so you can see latency rise with load, just like a real engine.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import time

from aiohttp import web

STATE = {"active": 0}


async def models(_req: web.Request) -> web.Response:
    return web.json_response({"object": "list", "data": [{"id": "mock", "object": "model"}]})


async def chat(req: web.Request) -> web.StreamResponse:
    body = await req.json()
    max_tokens = int(body.get("max_tokens", 128))
    n_out = max(8, min(max_tokens, 64 + hash(json.dumps(body["messages"])) % max_tokens))
    resp = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
    await resp.prepare(req)
    STATE["active"] += 1
    try:
        await asyncio.sleep(req.app["ttft"] * STATE["active"])  # prefill slows under load
        for i in range(n_out):
            evt = {"choices": [{"index": 0, "delta": {"content": f"tok{i} "}}]}
            await resp.write(f"data: {json.dumps(evt)}\n\n".encode())
            await asyncio.sleep(STATE["active"] / req.app["tps"])  # shared bandwidth
        usage = {"choices": [], "usage": {"prompt_tokens": 20, "completion_tokens": n_out}}
        await resp.write(f"data: {json.dumps(usage)}\n\n".encode())
        await resp.write(b"data: [DONE]\n\n")
    finally:
        STATE["active"] -= 1
    return resp


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8099)
    ap.add_argument("--tps", type=float, default=40.0, help="tokens/sec with one user")
    ap.add_argument("--ttft", type=float, default=0.15)
    a = ap.parse_args()
    app = web.Application()
    app["tps"], app["ttft"] = a.tps, a.ttft
    app.router.add_get("/v1/models", models)
    app.router.add_post("/v1/chat/completions", chat)
    web.run_app(app, host="127.0.0.1", port=a.port, print=None)


if __name__ == "__main__":
    main()
