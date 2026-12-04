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

