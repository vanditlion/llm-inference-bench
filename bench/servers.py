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
    if engine == "vllm":
        # vLLM (CUDA). Runs on a free Kaggle T4; pick the GPU with CUDA_VISIBLE_DEVICES.
        # Default binary = the `vllm` next to this Python, i.e. the same venv.
        binary = extra.get("binary") or os.environ.get("VLLM_BIN", str(Path(sys.executable).parent / "vllm"))
        cmd = [binary, "serve", model, "--host", "127.0.0.1", "--port", str(port),
               "--served-model-name", extra.get("served_model_name", "qwen"),
               "--dtype", extra.get("dtype", "half"),  # T4 (sm75) has no bf16
               "--max-model-len", str(extra.get("max_model_len", 4096)),  # = llama.cpp ctx per slot
               "--gpu-memory-utilization", str(extra.get("gpu_memory_utilization", 0.90))]
        if extra.get("quantization"):
            cmd += ["--quantization", extra["quantization"]]
        return cmd + [str(a) for a in extra.get("args", [])]
    if engine in ("ollama", "external"):  # already running (Ollama daemon, k8s Service): launch nothing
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
        # vLLM's first start downloads weights + compiles + captures CUDA graphs: allow longer
        self.startup_timeout_s = float(self.extra.get("startup_timeout_s", startup_timeout_s))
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


def gpu_info() -> list[str]:
    """NVIDIA GPU name / memory / driver / compute capability, or [] on a Mac."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version,compute_cap",
                              "--format=csv,noheader"], capture_output=True, text=True, timeout=10)
        return [l.strip() for l in out.stdout.splitlines() if l.strip()]
    except (OSError, subprocess.SubprocessError):
        return []


def gpu_temp_c(index: int = 0) -> int | None:
    """Current temperature of one NVIDIA GPU, or None when there is no nvidia-smi (Mac)."""
    try:
        out = subprocess.run(["nvidia-smi", "-i", str(index), "--query-gpu=temperature.gpu",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10)
        return int(out.stdout.strip())
    except (OSError, subprocess.SubprocessError, ValueError):
        return None


def first_visible_gpu() -> int:
    return int((os.environ.get("CUDA_VISIBLE_DEVICES") or "0").split(",")[0])


def cool_down(target_c: float, max_wait_s: float = 600) -> int | None:
    """Wait until the GPU is at or below target_c, so every experiment starts equally cool.

    A passively cooled T4 runs into its 70 W power cap; when it is hot, leakage power rises
    and the cap forces lower clocks, so back-to-back experiments got slower (Week 4).
    """
    gpu = first_visible_gpu()
    t0 = time.time()
    temp = gpu_temp_c(gpu)
    while temp is not None and temp > target_c and time.time() - t0 < max_wait_s:
        time.sleep(5)
        temp = gpu_temp_c(gpu)
    if temp is not None:
        print(f"  GPU {gpu} at {temp} C after {time.time() - t0:.0f}s cool-down (target {target_c} C)")
    return temp
