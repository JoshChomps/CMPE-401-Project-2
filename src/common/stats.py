"""Small, dependency-light statistical tests used in the reports."""

from __future__ import annotations

import math

import numpy as np
from scipy import stats


def paired_t(diffs) -> dict:
    """Paired t-test on per-seed differences (same seed = same split and init stream)."""
    d = np.asarray(diffs, dtype=float)
    n = len(d)
    mean = float(d.mean())
    if n < 2:
        return {"n": n, "mean": mean, "se": None, "t": None, "p": None}
    se = float(d.std(ddof=1) / math.sqrt(n))
    if se == 0:
        return {"n": n, "mean": mean, "se": 0.0, "t": None, "p": 0.0 if mean else 1.0}
    t = mean / se
    return {"n": n, "mean": mean, "se": se, "t": t, "p": float(2 * stats.t.sf(abs(t), n - 1))}


def diebold_mariano(loss_a, loss_b, lag: int | None = None) -> dict:
    """Diebold-Mariano test for equal forecast accuracy with Newey-West (HAC) variance.

    loss_a/loss_b: per-forecast losses (e.g. |error|) on the same targets, in time order.
    Positive mean difference = model a has larger loss. HAC variance accounts for the
    autocorrelation of consecutive forecast errors, which a plain paired t-test ignores.
    """
    d = np.asarray(loss_a, float) - np.asarray(loss_b, float)
    n = len(d)
    if lag is None:
        lag = int(np.floor(4 * (n / 100) ** (2 / 9)))  # Newey-West rule of thumb
    dc = d - d.mean()
    gamma = [float(np.dot(dc[k:], dc[: n - k]) / n) for k in range(lag + 1)]
    var = gamma[0] + 2 * sum((1 - k / (lag + 1)) * gamma[k] for k in range(1, lag + 1))
    if var <= 0:
        return {"n": n, "mean_diff": float(d.mean()), "dm": None, "p": None, "lag": lag}
    dm = float(d.mean() / math.sqrt(var / n))
    return {"n": n, "mean_diff": float(d.mean()), "dm": dm, "p": float(2 * stats.norm.sf(abs(dm))), "lag": lag}
