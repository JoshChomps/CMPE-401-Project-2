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


def save_json(payload: dict[str, Any], path: Path) -> None:
    """Write ``payload`` as formatted JSON, creating parent directories if needed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
