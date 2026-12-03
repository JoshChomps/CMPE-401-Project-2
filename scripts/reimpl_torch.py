"""Independent pure-PyTorch reimplementation of the final FordA model (M8).

No Keras, no code from src/ except the shared-machine resource guard: own data loading,
torch.stft tokens, nn.MultiheadAttention, PyTorch default initialisation, own training
loop with early stopping. If the Keras result (test 0.968 +/- 0.003) is genuine, an
independent implementation of the same architecture and protocol should land nearby.

    .venv/Scripts/python.exe scripts/reimpl_torch.py --seeds 42 43
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.common.utils import (  # noqa: E402  (scheduling only, not evaluation)
    CRITICAL_FREE_COMMIT_GB, YIELD_EXIT_CODE, memory_status, wait_for_resources)

DEV = "cuda" if torch.cuda.is_available() else "cpu"


def load(split: str):
    df = pd.read_csv(ROOT / "data" / "ford_a" / f"FordA_{split}.tsv", sep="\t", header=None)
    x = torch.tensor(df.iloc[:, 1:].to_numpy(np.float32))
    y = torch.tensor((df.iloc[:, 0].to_numpy() == 1).astype(np.int64))
    return x, y


class Model(nn.Module):
    def __init__(self, d=128, frame=32, hop=16, heads=4, ff=4, drop=0.25, mlp=128, mlp_drop=0.4):
        super().__init__()
        self.frame, self.hop = frame, hop
        self.register_buffer("win", torch.hann_window(frame, periodic=True))
        self.wave = nn.Conv1d(1, d, frame, stride=hop)  # linear waveform patch embedding
        self.spec_norm = nn.LayerNorm(frame // 2 + 1, eps=1e-6)
        self.proj = nn.Linear(d + frame // 2 + 1, d)
        self.attn = nn.MultiheadAttention(d, heads, dropout=drop, batch_first=True)  # head dim 32
        self.drop = nn.Dropout(drop)
        self.ln1, self.ln2 = nn.LayerNorm(d, eps=1e-6), nn.LayerNorm(d, eps=1e-6)
        self.ffn = nn.Sequential(nn.Linear(d, ff), nn.ReLU(), nn.Dropout(drop), nn.Linear(ff, d))
        self.head = nn.Sequential(nn.Linear(d, mlp), nn.ReLU(), nn.Dropout(mlp_drop), nn.Linear(mlp, 2))

    def forward(self, x):  # x: (B, 500)
        if self.training:  # random circular time shift
            s = torch.randint(0, x.shape[1], (x.shape[0], 1), device=x.device)
            idx = (torch.arange(x.shape[1], device=x.device)[None] + s) % x.shape[1]
            x = torch.gather(x, 1, idx)
        wave = self.wave(x[:, None, :]).transpose(1, 2)  # (B, 30, d)
        spec = torch.stft(x, self.frame, self.hop, window=self.win, center=False, return_complex=True)
        spec = self.spec_norm(torch.log(spec.abs() + 1e-3).transpose(1, 2))  # (B, 30, 17)
        h = self.proj(torch.cat([wave, spec], -1))
        h = self.ln1(h + self.drop(self.attn(h, h, h, need_weights=False)[0]))  # post-norm
        h = self.ln2(h + self.ffn(h))
        return self.head(h.mean(1))


def train_eval(seed: int, max_epochs=300, patience=30, bs=64, lr=1e-4) -> dict:
    wait_for_resources()
    torch.manual_seed(seed)
    x_all, y_all = load("TRAIN")
    x_te, y_te = load("TEST")
    perm = torch.tensor(np.random.default_rng(seed).permutation(len(x_all)))  # same split as Keras runs
    tr, va = perm[:2880], perm[2880:]
    xtr, ytr, xva, yva = x_all[tr].to(DEV), y_all[tr].to(DEV), x_all[va].to(DEV), y_all[va].to(DEV)
    model = Model().to(DEV)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    lossf = nn.CrossEntropyLoss()
    best, best_state, bad, ep = float("inf"), None, 0, 0
    t0 = time.perf_counter()
    for ep in range(1, max_epochs + 1):
        model.train()
        order = torch.randperm(len(xtr), device=DEV)
        for i in range(0, len(xtr), bs):
            b = order[i:i + bs]
            opt.zero_grad()
            lossf(model(xtr[b]), ytr[b]).backward()
            opt.step()
        st = memory_status()
        if st and st["free_commit_gb"] < CRITICAL_FREE_COMMIT_GB:
            print("[guard] critical memory mid-run: yielding", flush=True)
            sys.exit(YIELD_EXIT_CODE)
        model.eval()
        with torch.no_grad():
            vl = lossf(model(xva), yva).item()
        if vl < best:
            best, bad = vl, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        val_acc = (model(xva).argmax(1) == yva).float().mean().item()
        test_acc = (model(x_te.to(DEV)).argmax(1) == y_te.to(DEV)).float().mean().item()
    out = {"seed": seed, "params": sum(p.numel() for p in model.parameters()), "epochs": ep,
           "val_acc": val_acc, "test_acc": test_acc, "train_sec": time.perf_counter() - t0}
    print(json.dumps(out), flush=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43])
    args = ap.parse_args()
    path = ROOT / "results" / "verification" / "torch_reimpl.json"
    done = json.loads(path.read_text()) if path.exists() else {"runs": []}
    have = {r["seed"] for r in done["runs"]}
    for s in args.seeds:
        if s not in have:
            done["runs"].append(train_eval(s))
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(done, indent=2))
    accs = [r["test_acc"] for r in done["runs"]]
    print(f"torch reimplementation: test acc {np.mean(accs):.4f} +/- {np.std(accs, ddof=1) if len(accs) > 1 else 0:.4f} "
          f"over seeds {[r['seed'] for r in done['runs']]}")


if __name__ == "__main__":
    main()
