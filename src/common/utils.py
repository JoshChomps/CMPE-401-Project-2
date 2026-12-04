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
        "free_commit_gb": st.ullAvailPageFile / gb,
    }


# Shared-machine policy: our jobs must never be the reason another job runs out of memory.
# Start thresholds = measured job footprint + ~3 GB headroom left for other users' jobs.
# The pipeline sets them per step (FordA run peaks at ~2.8 GB commit / 1.5 GB RAM; Jena ~4.3 GB).
MIN_AVAIL_RAM_GB = float(os.environ.get("GUARD_MIN_RAM_GB", 3.0))  # to START a run
MIN_FREE_COMMIT_GB = float(os.environ.get("GUARD_MIN_COMMIT_GB", 8.0))  # to START a run
CRITICAL_FREE_COMMIT_GB = 2.0  # DURING a run: abort and yield below this
YIELD_EXIT_CODE = 75  # pipeline relaunches the step later; finished runs are cached
_PRIORITY_LOWERED = False


def _lower_priority() -> None:
    global _PRIORITY_LOWERED
    if os.name == "nt" and not _PRIORITY_LOWERED:
        import ctypes

        ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)
        _PRIORITY_LOWERED = True


def resources_ok(st: dict | None) -> bool:
    return st is None or (st["avail_ram_gb"] >= MIN_AVAIL_RAM_GB and st["free_commit_gb"] >= MIN_FREE_COMMIT_GB)


def wait_for_resources(poll_s: int = 60) -> None:
    """Gate called before every training run.

    Lowers this process to below-normal priority. If memory is tight and the pipeline
    set GUARD_EXIT=1, exit with YIELD_EXIT_CODE so this process releases ALL its memory
    (a waiting process still holds its framework/CUDA footprint) and let the pipeline
    retry; otherwise wait in place.
    """
    import sys

    _lower_priority()
    waited = 0
    while not resources_ok(st := memory_status()):
        if os.environ.get("GUARD_EXIT") == "1":
            print(f"[guard] yielding (exit {YIELD_EXIT_CODE}): avail RAM {st['avail_ram_gb']:.1f} GB, "
                  f"free commit {st['free_commit_gb']:.1f} GB", flush=True)
            sys.exit(YIELD_EXIT_CODE)
        if waited % 600 == 0:
            print(f"[guard] waiting: avail RAM {st['avail_ram_gb']:.1f} GB, free commit {st['free_commit_gb']:.1f} GB", flush=True)
        time.sleep(poll_s)
        waited += poll_s


class ResourceGuard(keras.callbacks.Callback):
    """Abort the current run (exit YIELD_EXIT_CODE) if free commit gets critically low."""

    def on_epoch_end(self, epoch, logs=None):
        import sys

        st = memory_status()
        if st and st["free_commit_gb"] < CRITICAL_FREE_COMMIT_GB:
            print(f"[guard] critical memory mid-run (free commit {st['free_commit_gb']:.1f} GB): "
                  f"aborting run and yielding", flush=True)
            sys.exit(YIELD_EXIT_CODE)


def save_json(payload: dict[str, Any], path: Path) -> None:
    """Write ``payload`` as formatted JSON, creating parent directories if needed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
