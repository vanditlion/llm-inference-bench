#!/usr/bin/env bash
# Week 3 · Step 1: install Prometheus + Grafana as official prebuilt Apple Silicon binaries.
# No Docker, no Homebrew. Everything goes into ./tools (gitignored).
#
# Usage (from the repo root):
#   bash scripts/install_observability.sh
#
# Downloads: Prometheus 3.16.0 (~112 MB, GitHub) and Grafana OSS 13.3.2 (~475 MB, dl.grafana.com).
set -euo pipefail

PROM_VER=3.16.0
GRAFANA_VER=13.3.2
PROM_TGZ="prometheus-${PROM_VER}.darwin-arm64.tar.gz"
GRAFANA_TGZ="grafana-${GRAFANA_VER}.darwin-arm64.tar.gz"
# Official published checksums (prometheus sha256sums.txt, dl.grafana.com .sha256 file)
PROM_SHA=f7c71b553316f822bdd860a3ea527ebefb2f8e944e5b7dfd419ae2653cf3ba01
GRAFANA_SHA=2b049cca6ab20cb810026da011ed27427870401b12d217fda94230817a223deb

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
mkdir -p "$ROOT/tools"
cd "$ROOT/tools"

[ -f "$PROM_TGZ" ] || curl -fL -o "$PROM_TGZ" \
  "https://github.com/prometheus/prometheus/releases/download/v${PROM_VER}/${PROM_TGZ}"
[ -f "$GRAFANA_TGZ" ] || curl -fL -o "$GRAFANA_TGZ" \
  "https://dl.grafana.com/oss/release/${GRAFANA_TGZ}"

echo "Checking checksums..."
echo "${PROM_SHA}  ${PROM_TGZ}"       | shasum -a 256 -c -
echo "${GRAFANA_SHA}  ${GRAFANA_TGZ}" | shasum -a 256 -c -

rm -rf prometheus grafana
mkdir -p prometheus grafana
tar -xzf "$PROM_TGZ"    -C prometheus --strip-components=1
tar -xzf "$GRAFANA_TGZ" -C grafana    --strip-components=1

./prometheus/prometheus --version | head -1
./grafana/bin/grafana --version

grep -qx "tools/" "$ROOT/.gitignore" || echo "tools/" >> "$ROOT/.gitignore"
echo "Done. Binaries in $ROOT/tools/{prometheus,grafana}"
