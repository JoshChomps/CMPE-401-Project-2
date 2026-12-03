"""Shared paths, deterministic seeding, timing, and metric I/O utilities."""

from __future__ import annotations

import json
import os
from pathlib import Path
import platform
import random
import time
from typing import Any

import keras
import numpy as np
import torch


ROOT_DIR = Path(__file__).resolve().parent.parent.parent
DATA_DIR = ROOT_DIR / "data"
RESULTS_DIR = ROOT_DIR / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
METRICS_DIR = RESULTS_DIR / "metrics"


def set_seed(seed: int = 42) -> None:
    """Seed Python, NumPy, Keras, and PyTorch RNGs for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    keras.utils.set_random_seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_environment_info() -> dict[str, Any]:
    """Return runtime library, backend, and GPU metadata."""
    cuda_ok = torch.cuda.is_available()
    return {
        "python_version": platform.python_version(),
        "keras_version": keras.__version__,
        "keras_backend": keras.backend.backend(),
        "keras_backend_env": os.environ.get("KERAS_BACKEND", ""),
        "torch_version": torch.__version__,
        "cuda_available": cuda_ok,
        "gpu_name": torch.cuda.get_device_name(0) if cuda_ok else None,
    }


def measure_inference_latency_ms(
    model: keras.Model,
    sample_batch: np.ndarray,
    warmup: int = 5,
    runs: int = 20,
) -> float:
    """Measure average inference latency in milliseconds per sample."""
    batch_size = int(sample_batch.shape[0])
    if batch_size <= 0:
        raise ValueError("sample_batch must contain at least one sample.")

    cuda_active = torch.cuda.is_available() and keras.backend.backend() == "torch"

    for _ in range(warmup):
        _ = model(sample_batch, training=False)
    if cuda_active:
        torch.cuda.synchronize()

    t0 = time.perf_counter()
    for _ in range(runs):
        _ = model(sample_batch, training=False)
    if cuda_active:
        torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return elapsed_ms / (runs * batch_size)


def memory_status() -> dict[str, float] | None:
    """Physical RAM and commit charge (Windows, via GlobalMemoryStatusEx); None elsewhere."""
    if os.name != "nt":
        return None
    import ctypes

    class MEMORYSTATUSEX(ctypes.Structure):
        _fields_ = [
            ("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
            ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
            ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
            ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
            ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
        ]

    st = MEMORYSTATUSEX()
    st.dwLength = ctypes.sizeof(st)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
        return None
    gb = 1024**3
    return {
        "avail_ram_gb": st.ullAvailPhys / gb,
        "commit_frac": 1 - st.ullAvailPageFile / st.ullTotalPageFile,
    }


_PRIORITY_LOWERED = False


def wait_for_resources(min_avail_ram_gb: float = 2.0, max_commit_frac: float = 0.90,
                       poll_s: int = 60) -> None:
    """Shared-machine guard, called before every training run.

    Lowers this process to below-normal priority (once) so other users' jobs win
    CPU contention, then blocks while free RAM or the commit charge is too tight.
    """
    global _PRIORITY_LOWERED
    if os.name == "nt" and not _PRIORITY_LOWERED:
        import ctypes

        ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)
        _PRIORITY_LOWERED = True
    waited = 0
    while True:
        st = memory_status()
        if st is None or (st["avail_ram_gb"] >= min_avail_ram_gb and st["commit_frac"] <= max_commit_frac):
            if waited:
                print(f"[guard] resources OK after {waited}s: {st}", flush=True)
            return
        if waited % 600 == 0:
            print(f"[guard] waiting: avail RAM {st['avail_ram_gb']:.1f} GB, commit {st['commit_frac']:.0%}", flush=True)
        time.sleep(poll_s)
        waited += poll_s


def save_json(payload: dict[str, Any], path: Path) -> None:
    """Write ``payload`` as formatted JSON, creating parent directories if needed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
