"""Start / stop inference engine servers and wait until they're ready."""
from __future__ import annotations

import os
import shlex
import signal
import subprocess
import sys
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent


def build_command(engine: str, model: str, port: int, extra: dict) -> list[str]:
    """Return the shell command that launches `engine` serving `model` on `port`."""
    if engine == "llamacpp":
        binary = extra.get("binary") or os.environ.get("LLAMA_SERVER", str(ROOT / "engines/llama.cpp/llama-server"))
        model_path = model if os.path.isabs(model) else str(ROOT / model)
        parallel = str(extra.get("parallel", 8))
        ctx = str(extra.get("ctx_size", 4096 * int(parallel)))
        return [binary, "-m", model_path, "--port", str(port), "--host", "127.0.0.1",
                "-ngl", str(extra.get("gpu_layers", 99)),  # 99 = put every layer on the Metal GPU
                "-c", ctx, "-np", parallel,
                "--metrics"]  # expose /metrics for Prometheus (queue depth, KV cache); no speed cost
    if engine == "mlx":
        return [sys.executable, str(ROOT / "bench/mlx_server.py"), "--model", model,
                "--host", "127.0.0.1", "--port", str(port)]
    if engine == "ollama":
        # Ollama runs as its own daemon; we just talk to it. Nothing to launch.
        return []
    if engine == "mock":
        return [sys.executable, str(ROOT / "bench/mock_server.py"), "--port", str(port),
                "--tps", str(extra.get("tps", 40)), "--ttft", str(extra.get("ttft", 0.15))]
    raise ValueError(f"unknown engine: {engine}")


class EngineServer:
    def __init__(self, engine: str, model: str, port: int, extra: dict | None = None,
                 log_dir: Path | None = None, startup_timeout_s: float = 300):
        self.engine, self.model, self.port = engine, model, port
        self.extra = extra or {}
        self.cmd = build_command(engine, model, port, self.extra)
        self.base_url = self.extra.get("base_url", f"http://127.0.0.1:{port}")
        self.log_dir = log_dir or (ROOT / "results/logs")
        self.startup_timeout_s = startup_timeout_s
        self.proc: subprocess.Popen | None = None

    def __enter__(self) -> "EngineServer":
        if self.cmd:
            self.log_dir.mkdir(parents=True, exist_ok=True)
            safe = Path(self.model).name.replace("/", "_")
            self.log_path = self.log_dir / f"{self.engine}_{safe}.log"
            print(f"  launching: {shlex.join(self.cmd)}")
            self._log = open(self.log_path, "w")
            self.proc = subprocess.Popen(self.cmd, stdout=self._log, stderr=subprocess.STDOUT,
                                         start_new_session=True)
        self._wait_ready()
        return self

    def _wait_ready(self) -> None:
        deadline = time.time() + self.startup_timeout_s
        while time.time() < deadline:
            if self.proc and self.proc.poll() is not None:
                raise RuntimeError(f"{self.engine} exited early (code {self.proc.returncode}); "
                                   f"see {self.log_path}")
            try:
                r = httpx.get(f"{self.base_url}/v1/models", timeout=2)
                if r.status_code == 200:
                    return
            except httpx.HTTPError:
                pass
            time.sleep(1)
        raise TimeoutError(f"{self.engine} not ready after {self.startup_timeout_s}s")

    def __exit__(self, *exc) -> None:
        if self.proc and self.proc.poll() is None:
            os.killpg(self.proc.pid, signal.SIGTERM)
            try:
                self.proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                os.killpg(self.proc.pid, signal.SIGKILL)
        if self.cmd:
            self._log.close()
