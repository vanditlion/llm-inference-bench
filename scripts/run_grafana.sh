#!/usr/bin/env bash
# Start Grafana with the repo's provisioned Prometheus datasource + dashboard.
# UI: http://localhost:3000  (first login admin / admin, then it asks you to change it)
# Data (users, sessions) lives in tools/data/grafana (gitignored). Stop with Ctrl-C.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
G="$ROOT/tools/grafana"
mkdir -p "$ROOT/tools/data/grafana/logs" "$ROOT/tools/data/grafana/plugins"
export GF_PATHS_DATA="$ROOT/tools/data/grafana"
export GF_PATHS_LOGS="$ROOT/tools/data/grafana/logs"
export GF_PATHS_PLUGINS="$ROOT/tools/data/grafana/plugins"
export GF_PATHS_PROVISIONING="$ROOT/configs/grafana/provisioning"
export LLMBENCH_DASHBOARDS="$ROOT/configs/grafana/dashboards"
export GF_SERVER_HTTP_ADDR=127.0.0.1
export GF_SERVER_HTTP_PORT=3000
export GF_AUTH_ANONYMOUS_ENABLED=true        # read-only view without login (bound to 127.0.0.1 only)
export GF_AUTH_ANONYMOUS_ORG_ROLE=Viewer
export GF_ANALYTICS_REPORTING_ENABLED=false
export GF_ANALYTICS_CHECK_FOR_UPDATES=false
export GF_DASHBOARDS_DEFAULT_HOME_DASHBOARD_PATH="$LLMBENCH_DASHBOARDS/llm-inference.json"
exec "$G/bin/grafana" server --homepath "$G"
