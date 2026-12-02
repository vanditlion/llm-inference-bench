"""Download the latest prebuilt llama.cpp for Apple Silicon (no Homebrew / compiling needed).

Puts the binaries in engines/llama.cpp/ and links engines/llama.cpp/llama-server.
"""
from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
import tarfile
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEST = ROOT / "engines" / "llama.cpp"
# Pin an exact llama.cpp build so benchmark numbers are reproducible.
# Override with: LLAMACPP_TAG=b12345 python scripts/install_llamacpp.py
LLAMACPP_TAG = os.environ.get("LLAMACPP_TAG", "b12909")
API = f"https://api.github.com/repos/ggml-org/llama.cpp/releases/tags/{LLAMACPP_TAG}"


def main() -> None:
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        print("Note: this script fetches the macOS arm64 build. On other machines, "
              "download the matching build from https://github.com/ggml-org/llama.cpp/releases")
    rel = json.load(urllib.request.urlopen(API))
    assets = [a for a in rel["assets"] if "macos-arm64" in a["name"]
              and a["name"].endswith((".zip", ".tar.gz"))]
    if not assets:
        raise SystemExit(f"No macos-arm64 asset in release {rel['tag_name']}; "
                         "download one manually from the releases page.")
    asset = assets[0]
    DEST.mkdir(parents=True, exist_ok=True)
    archive = DEST / asset["name"]
    print(f"Downloading {asset['name']} ({asset['size'] / 1e6:.0f} MB) from release {rel['tag_name']}...")
    urllib.request.urlretrieve(asset["browser_download_url"], archive)

    extract_dir = DEST / "dist"
    shutil.rmtree(extract_dir, ignore_errors=True)
    if archive.name.endswith(".zip"):
        zipfile.ZipFile(archive).extractall(extract_dir)
    else:
        with tarfile.open(archive) as t:
            t.extractall(extract_dir)
    archive.unlink()

    server = next((p for p in extract_dir.rglob("llama-server") if p.is_file()), None)
    if server is None:
        raise SystemExit("llama-server not found in the archive.")
    for p in server.parent.iterdir():
        if p.is_file():
            p.chmod(p.stat().st_mode | 0o755)
    # macOS marks downloaded binaries as quarantined; clear it so they can run.
    subprocess.run(["xattr", "-dr", "com.apple.quarantine", str(extract_dir)], check=False)

    link = DEST / "llama-server"
    if link.exists() or link.is_symlink():
        link.unlink()
    os.symlink(server, link)
    (DEST / "VERSION").write_text(rel["tag_name"] + "\n")
    print(f"Installed llama-server {rel['tag_name']} -> {link}")
    subprocess.run([str(link), "--version"], check=False)


if __name__ == "__main__":
    main()
