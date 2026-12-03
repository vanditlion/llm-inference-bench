"""Generate configs/grafana/dashboards/llm-inference.json (the Grafana dashboard).

Kept as code so panels are reviewable in a diff instead of 1000 lines of JSON.
    python scripts/make_dashboard.py
"""
import json
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "configs/grafana/dashboards/llm-inference.json"
DS = {"type": "prometheus", "uid": "prometheus"}
R = "$__rate_interval"
SEL = 'engine=~"$engine"'
panels, y = [], 0


def target(expr, legend, ref):
    return {"datasource": DS, "expr": expr, "legendFormat": legend, "refId": ref}


def add(kind, title, exprs, w, h, unit="short", desc="", x=None, **extra):
    """exprs: list of (expr, legend)."""
    global y
    p = {"type": kind, "title": title, "description": desc, "datasource": DS,
         "gridPos": {"x": x if x is not None else 0, "y": y, "w": w, "h": h},
         "targets": [target(e, l, chr(65 + i)) for i, (e, l) in enumerate(exprs)],
         "fieldConfig": {"defaults": {"unit": unit, **extra.pop("defaults", {})}, "overrides": []},
         "options": extra.pop("options", {})}
    if kind == "stat":  # Grafana's default thresholds paint anything >= 80 red; use one neutral color
        p["fieldConfig"]["defaults"].setdefault(
            "thresholds", {"mode": "absolute", "steps": [{"color": "blue", "value": None}]})
    if kind == "timeseries":
        p["fieldConfig"]["defaults"].setdefault("custom", {"lineWidth": 2, "fillOpacity": 10})
        p["options"] = {"legend": {"displayMode": "table", "placement": "bottom",
                                   "calcs": ["mean", "max"]}, "tooltip": {"mode": "multi"}}
    p.update(extra)
    panels.append(p)
    return p


def row(title):
    global y
    panels.append({"type": "row", "title": title, "collapsed": False,
                   "gridPos": {"x": 0, "y": y, "w": 24, "h": 1}})
    y += 1


def q(p, metric, by="engine, model"):
    return (f"histogram_quantile({p}, sum by (le, {by}) "
            f"(rate({metric}_bucket{{{SEL}}}[{R}])))")


# ---- headline stats ----
row("Overview (gateway metrics, same definitions for every engine)")
stat = {"options": {"reduceOptions": {"calcs": ["lastNotNull"]}, "colorMode": "value",
                    "graphMode": "area"}}
add("stat", "Output tokens/s (all users)", [(f"sum(rate(llm_output_tokens_total{{{SEL}}}[{R}]))", "")],
    6, 4, "none", "Aggregate generation throughput across all requests.", x=0, **json.loads(json.dumps(stat)))
add("stat", "Requests in flight", [(f"sum(llm_requests_in_flight{{{SEL}}})", "")],
    6, 4, "none", "Concurrent requests inside the gateway right now (load / queue pressure).", x=6,
    **json.loads(json.dumps(stat)))
add("stat", "TTFT p95", [(q(0.95, "llm_time_to_first_token_seconds", "engine") .replace(
    "sum by (le, engine)", "sum by (le)"), "")], 6, 4, "s", "95th percentile time to first token.", x=12,
    defaults={"thresholds": {"mode": "absolute", "steps": [
        {"color": "green", "value": None}, {"color": "orange", "value": 0.5}, {"color": "red", "value": 1}]}},
    **json.loads(json.dumps(stat)))
add("stat", "Error rate", [(f'sum(rate(llm_requests_total{{{SEL},status="error"}}[{R}])) / '
                            f'clamp_min(sum(rate(llm_requests_total{{{SEL}}}[{R}])), 1e-9)', "")],
    6, 4, "percentunit", "Failed / all finished requests.", x=18,
    defaults={"thresholds": {"mode": "absolute", "steps": [
        {"color": "green", "value": None}, {"color": "red", "value": 0.01}]}},
    **json.loads(json.dumps(stat)))
y += 4

# ---- throughput + latency ----
row("Throughput and latency")
add("timeseries", "Output tokens/s by engine",
    [(f"sum by (engine, model) (rate(llm_output_tokens_total{{{SEL}}}[{R}]))", "{{engine}} {{model}}")],
    12, 8, "none", "rate() of the output token counter over $__rate_interval (20s). Bursts shorter than that read low.", x=0)
add("timeseries", "Time to first token (p50 / p95)",
    [(q(0.5, "llm_time_to_first_token_seconds"), "p50 {{engine}} {{model}}"),
     (q(0.95, "llm_time_to_first_token_seconds"), "p95 {{engine}} {{model}}")],
    12, 8, "s", "Estimated from histogram buckets, so values snap to bucket edges.", x=12)
y += 8
add("timeseries", "End-to-end latency (p50 / p95)",
    [(q(0.5, "llm_request_duration_seconds"), "p50 {{engine}} {{model}}"),
     (q(0.95, "llm_request_duration_seconds"), "p95 {{engine}} {{model}}")], 12, 8, "s", x=0)
add("timeseries", "Per-request decode speed (p50)",
    [(q(0.5, "llm_decode_tokens_per_second"), "{{engine}} {{model}}")], 12, 8, "none",
    "Tokens/s one user sees after the first token. Drops as concurrency rises.", x=12)
y += 8

# ---- traffic + errors ----
row("Traffic and errors")
add("timeseries", "Requests/s by status",
    [(f"sum by (engine, status) (rate(llm_requests_total{{{SEL}}}[{R}]))", "{{engine}} {{status}}")],
    8, 7, "reqps", x=0)
add("timeseries", "Errors/s by reason",
    [(f"sum by (engine, reason) (rate(llm_request_errors_total{{{SEL}}}[{R}]))", "{{engine}} {{reason}}")],
    8, 7, "reqps", "connect = engine unreachable / backlog full; http_5xx = engine error. 'No data' = no errors yet.", x=8)
add("timeseries", "Requests in flight",
    [(f"sum by (engine, model) (llm_requests_in_flight{{{SEL}}})", "{{engine}} {{model}}")],
    8, 7, "none", x=16)
y += 7

# ---- llama.cpp internals ----
row("llama.cpp engine internals (llama-server --metrics)")
add("timeseries", "Slots: processing vs deferred (queue)",
    [("llamacpp:requests_processing", "processing"), ("llamacpp:requests_deferred", "deferred (queued)")],
    8, 7, "none", "deferred > 0 means requests wait for a free slot (-np).", x=0)
add("timeseries", "Batch size: tokens per decode call",
    [(f"rate(llamacpp:tokens_predicted_total[{R}]) / rate(llamacpp:n_decode_total[{R}])", "live (tokens / decode call)"),
     ("llamacpp:n_busy_slots_per_decode", "busy slots, average since server start")], 8, 7, "none",
    "How many sequences each GPU decode step batches together (continuous batching). "
    "The live line approaches the user count; n_busy_slots_per_decode is a lifetime average, so it lags.", x=8)
add("timeseries", "Engine-reported tokens/s",
    [(f"rate(llamacpp:tokens_predicted_total[{R}])", "generated"),
     (f"rate(llamacpp:prompt_tokens_total[{R}])", "prompt (prefill)")], 8, 7, "none",
    "Cross-check for the gateway's output tokens/s.", x=16)
y += 7

dash = {
    "uid": "llm-inference", "title": "LLM Inference (llama.cpp vs MLX)",
    "tags": ["llm", "inference"], "timezone": "browser", "schemaVersion": 39,
    "refresh": "5s", "time": {"from": "now-15m", "to": "now"},
    "templating": {"list": [{
        "name": "engine", "label": "Engine", "type": "query", "datasource": DS,
        "query": {"query": "label_values(llm_requests_total, engine)", "refId": "engine"},
        "definition": "label_values(llm_requests_total, engine)",
        "includeAll": True, "multi": True, "allValue": ".*",
        "current": {"text": "All", "value": "$__all"}, "refresh": 2}]},
    "panels": panels,
}
for i, p in enumerate(panels, 1):
    p["id"] = i
OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps(dash, indent=2) + "\n")
print(f"wrote {OUT} ({len(panels)} panels)")
