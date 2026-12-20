"""Manages the local ``llama-server.exe`` VLM endpoint on loopback (127.0.0.1).

Never binds to 0.0.0.0, never downloads models silently at startup, and reports
honest GPU/VRAM/file/health status.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import httpx

DEFAULT_MODEL_FILE = "Qwen3VL-4B-Instruct-Q4_K_M.gguf"
DEFAULT_MMPROJ_FILE = "mmproj-Qwen3VL-4B-Instruct-Q8_0.gguf"
DEFAULT_PORT = 8080


def default_model_dir() -> Path:
    local_app = os.environ.get("LOCALAPPDATA")
    base = Path(local_app) / "ProjectVisionHarness" if local_app else Path.home() / ".local" / "share" / "ProjectVisionHarness"
    return base / "models" / "qwen3-vl-4b"


def find_llama_server() -> Path | None:
    on_path = shutil.which("llama-server")
    if on_path:
        return Path(on_path)
    winget_root = Path(os.environ.get("LOCALAPPDATA", "")) / "Microsoft" / "WinGet" / "Packages"
    if winget_root.is_dir():
        hits = list(winget_root.glob("ggml.llamacpp_*/llama-server.exe"))
        if hits:
            return hits[0]
    return None


def probe_gpu_vram() -> dict[str, Any]:
    """Query GPU name and free/total VRAM via nvidia-smi (best-effort)."""
    smi = shutil.which("nvidia-smi")
    if not smi:
        return {"gpu_name": "", "vram_total_mb": 0, "vram_free_mb": 0}
    try:
        out = subprocess.check_output(
            [smi, "--query-gpu=name,memory.total,memory.free", "--format=csv,noheader,nounits"],
            stderr=subprocess.DEVNULL,
            timeout=4,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        line = out.decode("utf-8", errors="ignore").strip().splitlines()[0]
        parts = [p.strip() for p in line.split(",")]
        return {
            "gpu_name": parts[0],
            "vram_total_mb": int(float(parts[1])),
            "vram_free_mb": int(float(parts[2])),
        }
    except Exception:
        return {"gpu_name": "", "vram_total_mb": 0, "vram_free_mb": 0}


@dataclass(frozen=True)
class LocalRuntimeStatus:
    llama_server_path: str
    model_path: str
    mmproj_path: str
    model_present: bool
    mmproj_present: bool
    server_healthy: bool
    endpoint_url: str
    gpu_name: str
    vram_total_mb: int
    vram_free_mb: int
    loaded_model: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class LlamaServerManager:
    """Starts, health-checks, and cleanly stops a loopback llama-server VLM process."""

    def __init__(
        self,
        *,
        model_dir: Path | None = None,
        model_file: str = DEFAULT_MODEL_FILE,
        mmproj_file: str = DEFAULT_MMPROJ_FILE,
        port: int = DEFAULT_PORT,
        ctx_size: int = 6144,
        n_gpu_layers: int = 99,
        llama_server_path: Path | None = None,
    ) -> None:
        self.model_dir = Path(model_dir) if model_dir else default_model_dir()
        self.model_path = self.model_dir / model_file
        self.mmproj_path = self.model_dir / mmproj_file
        self.port = int(port)
        self.ctx_size = int(ctx_size)
        self.n_gpu_layers = int(n_gpu_layers)
        self._explicit_exe = llama_server_path
        self._proc: subprocess.Popen[bytes] | None = None

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    @property
    def openai_url(self) -> str:
        return f"{self.base_url}/v1"

    def exe_path(self) -> Path | None:
        if self._explicit_exe and self._explicit_exe.is_file():
            return self._explicit_exe
        return find_llama_server()

    def is_healthy(self, *, timeout: float = 1.5) -> tuple[bool, str]:
        try:
            r = httpx.get(f"{self.base_url}/health", timeout=timeout)
            if r.status_code != 200:
                return False, ""
            loaded = ""
            try:
                mr = httpx.get(f"{self.openai_url}/models", timeout=timeout)
                if mr.status_code == 200:
                    data = mr.json().get("data", [])
                    if data:
                        loaded = str(data[0].get("id", ""))
            except Exception:
                pass
            return True, loaded
        except Exception:
            return False, ""

    def status(self) -> LocalRuntimeStatus:
        exe = self.exe_path()
        gpu = probe_gpu_vram()
        healthy, loaded = self.is_healthy(timeout=1.0)
        return LocalRuntimeStatus(
            llama_server_path=str(exe) if exe else "",
            model_path=str(self.model_path),
            mmproj_path=str(self.mmproj_path),
            model_present=self.model_path.is_file() and self.model_path.stat().st_size > 100_000_000,
            mmproj_present=self.mmproj_path.is_file() and self.mmproj_path.stat().st_size > 50_000_000,
            server_healthy=healthy,
            endpoint_url=self.openai_url,
            gpu_name=gpu["gpu_name"],
            vram_total_mb=gpu["vram_total_mb"],
            vram_free_mb=gpu["vram_free_mb"],
            loaded_model=loaded,
        )

    def start(self, *, wait_seconds: float = 60.0) -> LocalRuntimeStatus:
        """Start llama-server on 127.0.0.1 if not already healthy and poll /health."""
        healthy, _ = self.is_healthy(timeout=1.0)
        if healthy:
            return self.status()
        exe = self.exe_path()
        if exe is None:
            raise FileNotFoundError("llama-server.exe not found on PATH or WinGet packages.")
        if not self.model_path.is_file():
            raise FileNotFoundError(f"Model file missing: {self.model_path}")
        if not self.mmproj_path.is_file():
            raise FileNotFoundError(f"Vision projector (mmproj) missing: {self.mmproj_path}")

        args = [
            str(exe),
            "--model", str(self.model_path),
            "--mmproj", str(self.mmproj_path),
            "--host", "127.0.0.1",
            "--port", str(self.port),
            "-ngl", str(self.n_gpu_layers),
            "-c", str(self.ctx_size),
            "--jinja",
        ]
        self._proc = subprocess.Popen(
            args,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        deadline = time.monotonic() + float(wait_seconds)
        while time.monotonic() < deadline:
            if self._proc.poll() is not None:
                err_tail = ""
                try:
                    err_tail = (self._proc.stderr.read() or b"").decode("utf-8", errors="ignore")[-800:]
                except Exception:
                    pass
                raise RuntimeError(f"llama-server exited early (code {self._proc.returncode}): {err_tail}")
            ok, _ = self.is_healthy(timeout=1.0)
            if ok:
                return self.status()
            time.sleep(0.5)
        self.stop()
        raise TimeoutError(f"llama-server did not become healthy within {wait_seconds:.0f}s")

    def stop(self) -> None:
        proc = self._proc
        self._proc = None
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except Exception:
                proc.kill()
