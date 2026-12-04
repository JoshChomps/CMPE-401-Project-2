"""Write the protocol-v2 official-LSTM result into the docs once its 3 seeds exist.

Reads the cached v2 runs (seeds 42-44, official config), compares with the v2 ridge
reference, and replaces the 'pending' wording in docs/jena_audit.md and README.md.
Wording adapts to the result (it does not assume the LSTM beats ridge). Exits non-zero
without touching anything if a run is missing or an expected text block is not found.

    .venv/Scripts/python.exe scripts/finalize_jena_v2.py
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("KERAS_BACKEND", "torch")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8")

import numpy as np  # noqa: E402

from src.forecasting.engine import BASE_CONFIG, run_path  # noqa: E402

SEEDS = (42, 43, 44)
paths = [run_path(dict(BASE_CONFIG), s) for s in SEEDS]
runs = [json.loads(q.read_text()) if q.exists() else None for q in paths]
if any(r is None for r in runs):
    sys.exit("v2 runs incomplete; nothing changed")
assert all(r.get("protocol") == 2 for r in runs), "runs are not protocol v2"

val_mae = np.mean([r["val"]["mae_degC"] for r in runs])
val_rmse = np.mean([r["val"]["rmse_degC"] for r in runs])
test = [r["test"]["mae_degC"] for r in runs]
test_mae, test_rmse = float(np.mean(test)), float(np.mean([r["test"]["rmse_degC"] for r in runs]))
ridge = json.loads((ROOT / "results/forecast_search/baselines.json").read_text())["test"]["ridge_linear"]["mae_degC"]
gap = ridge - test_mae
print(f"v2 official LSTM: val {val_mae:.3f}, test {test_mae:.3f} ({' / '.join(f'{t:.3f}' for t in test)}); ridge {ridge:.3f}; gap {gap:+.3f}")

if gap > 0:
    claim_doc = f"Under protocol v2 the official LSTM beats ridge regression by only **{gap:.2f} °C** test MAE."
    claim_readme = (f"- Under the leak-free protocol the official LSTM scores **{test_mae:.2f} °C** test MAE (3 seeds) against "
                    f"**{ridge:.2f} °C**\n  for ridge regression on the same windows: it barely beats a linear model, "
                    "which the example never checks.")
else:
    claim_doc = (f"Under protocol v2 the official LSTM does **not** beat ridge regression "
                 f"({test_mae:.3f} vs {ridge:.3f} °C test MAE).")
    claim_readme = (f"- Under the leak-free protocol the official LSTM scores **{test_mae:.2f} °C** test MAE (3 seeds) against "
                    f"**{ridge:.2f} °C**\n  for ridge regression on the same windows: it does not beat a linear model, "
                    "which the example never checks.")

edits = {
    ROOT / "docs/jena_audit.md": [
        ("| Official `LSTM(32)`, 10 epochs | **v1** | 2.174 | 2.789 | **2.072** | 2.620 | seeds 42–44 (2.070 / 2.067 / 2.078); **v2 re-run pending** |",
         f"| Official `LSTM(32)`, 10 epochs | v2 | {val_mae:.3f} | {val_rmse:.3f} | **{test_mae:.3f}** | {test_rmse:.3f} | "
         f"seeds 42–44 ({' / '.join(f'{t:.3f}' for t in test)}); v1: 2.174 / 2.072 |"),
        ("Moving the references from v1 to v2 changed them by ≤ 0.013 °C, as predicted. Under v1, the official LSTM\n"
         "beats ridge regression by only **0.05 °C** test MAE.",
         f"Moving from v1 to v2 changed the references by ≤ 0.013 °C and the official LSTM by "
         f"{abs(test_mae - 2.072):.3f} °C{', as predicted' if abs(test_mae - 2.072) <= 0.02 else (', more than the references because v2 also changes the LSTM training set (3,960 corrupted windows removed, 390 of them with a label before their last input); the shift is ' + ('within' if min(test) <= 2.072 <= max(test) or abs(test_mae - 2.072) <= (max(test) - min(test)) else 'larger than') + f' the v2 seed spread ({min(test):.3f}–{max(test):.3f})')}. {claim_doc}"),
    ],
    ROOT / "README.md": [
        ("- Under the leak-free protocol the official LSTM scores **2.07 °C** test MAE (3 seeds) against **2.12 °C** for\n"
         "  ridge regression on the same windows: it barely beats a linear model, which the example never checks.",
         claim_readme),
        ("had the wrong horizon. Protocol v2 drops them; the references moved by ≤ 0.013 °C (the LSTM v2 re-run is pending).",
         f"had the wrong horizon. Protocol v2 drops them; the references moved by ≤ 0.013 °C and the LSTM by {abs(test_mae - 2.072):.3f} °C."),
    ],
}
texts = {p: p.read_text(encoding="utf-8") for p in edits}
for p, pairs in edits.items():
    for old, _ in pairs:
        if old not in texts[p]:
            sys.exit(f"expected text not found in {p.name}; nothing changed:\n{old[:120]}")
for p, pairs in edits.items():
    for old, new in pairs:
        texts[p] = texts[p].replace(old, new)
    p.write_text(texts[p], encoding="utf-8")
print("docs updated")
