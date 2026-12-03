#!/usr/bin/env bash
# Start Prometheus with the repo config. Data lives in tools/data/prometheus (gitignored).
# Stop with Ctrl-C.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
mkdir -p "$ROOT/tools/data/prometheus"
exec "$ROOT/tools/prometheus/prometheus" \
  --config.file="$ROOT/configs/prometheus.yml" \
  --storage.tsdb.path="$ROOT/tools/data/prometheus" \
  --storage.tsdb.retention.time=30d \
  --web.listen-address=127.0.0.1:9090
