#!/usr/bin/env bash
# Week 5 · Step 1: install Lima (Linux VM via Apple Virtualization.framework) and kubectl
# as official prebuilt Apple Silicon binaries. No Docker, no Homebrew, no sudo.
# Everything goes into ./tools (gitignored). The k3s cluster itself runs inside the Lima VM.
#
# Usage (from the repo root):
#   bash scripts/install_k8s.sh
#   export PATH="$PWD/tools/lima/bin:$PWD/tools/bin:$PATH"
#
# Downloads: Lima 2.3.1 (~53 MB, GitHub) and kubectl 1.37.3 (~60 MB, dl.k8s.io).
set -euo pipefail

LIMA_VER=2.3.1
KUBECTL_VER=1.37.3
LIMA_TGZ="lima-${LIMA_VER}-Darwin-arm64.tar.gz"
# Official published checksums (Lima SHA256SUMS, dl.k8s.io kubectl.sha256)
LIMA_SHA=79d2b6c357cfd1c4a93ead440d7f545c5b5e159d1c2090c4a2b418cfa4198bc1
KUBECTL_SHA=7ac1234e7731e902e5ab2153e2ed29bbe7abddd7b0be5ffd94afb7df47da8f27

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
mkdir -p "$ROOT/tools/bin"
cd "$ROOT/tools"

[ -f "$LIMA_TGZ" ] || curl -fL -o "$LIMA_TGZ" \
  "https://github.com/lima-vm/lima/releases/download/v${LIMA_VER}/${LIMA_TGZ}"
[ -f "bin/kubectl" ] || curl -fL -o bin/kubectl \
  "https://dl.k8s.io/release/v${KUBECTL_VER}/bin/darwin/arm64/kubectl"

echo "Checking checksums..."
echo "${LIMA_SHA}  ${LIMA_TGZ}"     | shasum -a 256 -c -
echo "${KUBECTL_SHA}  bin/kubectl"  | shasum -a 256 -c -

rm -rf lima
mkdir -p lima
tar -xzf "$LIMA_TGZ" -C lima
chmod +x bin/kubectl

./lima/bin/limactl --version
./bin/kubectl version --client

grep -qx "tools/" "$ROOT/.gitignore" || echo "tools/" >> "$ROOT/.gitignore"
echo "Done. Binaries in $ROOT/tools/lima/bin and $ROOT/tools/bin"
