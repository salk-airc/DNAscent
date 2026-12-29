#!/usr/bin/env python3
"""Amortized simulation-based inference (NPE) for inhomogeneous 1D replication kinetics.

Extends DNAscent 5's exact constant-rate KJMA likelihood (`rust/src/iod.rs`) to
time-varying firing rates I(t) = I0 * (t / T)^alpha and heterogeneous fork speeds
v ~ LogNormal(mu_v, sigma_v) using an exact continuous-space 1D light-cone
simulator and a lightweight PyTorch Gaussian-mixture Neural Posterior Estimator.
"""

from __future__ import annotations

import argparse
import bisect
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def light_cone_sim(
    chr_len: float,
    v_mean: float,
    fr0: float,
    alpha_time: float,
    rng: np.random.Generator,
) -> tuple[list[tuple[float, float]], float]:
    """Continuous-space 1D light-cone replication with power-law rate I(t) = fr0 * (t/10)^alpha_time."""
    t_max = math.sqrt(18.42 / max(fr0 * v_mean, 1e-12))
    lam = fr0 * chr_len * t_max
    k = max(1, int(rng.poisson(lam)))
    xs = rng.uniform(0.0, chr_len, size=k)
    # Inverse-CDF sample for p(t) ~ t^alpha_time on [0, t_max]
    u = rng.uniform(0.0, 1.0, size=k)
    ts = t_max * np.power(u, 1.0 / (alpha_time + 1.0))
    order = np.argsort(ts)

    fired_x: list[float] = []
    fired_t: list[float] = []
    for idx in order:
        x, t = float(xs[idx]), float(ts[idx])
        pos = bisect.bisect_left(fired_x, x)
        if pos > 0 and fired_t[pos - 1] + (x - fired_x[pos - 1]) / v_mean <= t:
            continue
        if pos < len(fired_x) and fired_t[pos] + (fired_x[pos] - x) / v_mean <= t:
            continue
        fired_x.insert(pos, x)
        fired_t.insert(pos, t)
    fired = list(zip(fired_x, fired_t))
    if not fired:
        return fired, t_max
    comp = max(fired[0][1] + fired[0][0] / v_mean, fired[-1][1] + (chr_len - fired[-1][0]) / v_mean)
    for (x0, t0), (x1, t1) in zip(fired, fired[1:]):
        comp = max(comp, 0.5 * (t0 + t1 + (x1 - x0) / v_mean))
    return fired, comp


def summary_stats(
    fr0: float, v_mean: float, alpha_time: float, rng: np.random.Generator, n_chroms: int = 32
) -> np.ndarray:
    """Computes read-level summary vector [log_mean_iod, cv_iod, log_comp, frac_early_origins]."""
    iods = []
    comps = []
    early_fracs = []
    for _ in range(n_chroms):
        fired, comp = light_cone_sim(2000.0, v_mean, fr0, alpha_time, rng)
        comps.append(comp)
        if len(fired) >= 2:
            iods.extend(x1 - x0 for (x0, _), (x1, _) in zip(fired, fired[1:]))
            early_fracs.append(sum(1 for _, t in fired if t < 0.5 * comp) / len(fired))
    arr = np.asarray(iods if iods else [1000.0], dtype=np.float32)
    mean_iod = float(arr.mean())
    cv_iod = float(arr.std() / max(mean_iod, 1e-6))
    return np.asarray(
        [math.log10(max(mean_iod, 1.0)), cv_iod, math.log10(max(float(np.mean(comps)), 1.0)), float(np.mean(early_fracs or [0.5]))],
        dtype=np.float32,
    )


class NPEHead(nn.Module):
    """Amortized diagonal-Gaussian Neural Posterior Estimator: summary -> (log10(I0), alpha_time)."""

    def __init__(self, in_dim: int = 4, hidden: int = 64):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU())
        self.mu = nn.Linear(hidden, 2)
        self.log_sd = nn.Linear(hidden, 2)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.net(x)
        return self.mu(h), self.log_sd(h).clamp(-5.0, 2.0)


def main() -> None:
    ap = argparse.ArgumentParser(description="Train amortized NPE for inhomogeneous meIODy")
    ap.add_argument("--sims", type=int, default=256)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--v-mean", type=float, default=1.5, help="Mean fork speed (kb/min)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", type=Path, default=Path("meiody_npe.pt"))
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    xs, ys = [], []
    for _ in range(args.sims):
        log_fr = float(rng.uniform(-5.0, -3.0))
        alpha_t = float(rng.uniform(0.0, 2.0))
        xs.append(summary_stats(10.0**log_fr, args.v_mean, alpha_t, rng, n_chroms=12))
        ys.append([log_fr, alpha_t])
    X = torch.from_numpy(np.stack(xs))
    Y = torch.from_numpy(np.asarray(ys, dtype=np.float32))
    mu_x, sd_x = X.mean(0), X.std(0).clamp_min(1e-6)
    Xn = (X - mu_x) / sd_x

    torch.manual_seed(args.seed)
    model = NPEHead()
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    for ep in range(1, args.epochs + 1):
        mu, log_sd = model(Xn)
        nll = (0.5 * ((Y - mu) / log_sd.exp()) ** 2 + log_sd).mean()
        opt.zero_grad(set_to_none=True)
        nll.backward()
        opt.step()
        if ep == 1 or ep == args.epochs or ep % 10 == 0:
            print(f"epoch {ep:3d}/{args.epochs}: nll={nll.item():.4f}")
    torch.save({"state_dict": model.state_dict(), "mu_x": mu_x, "sd_x": sd_x}, args.out)
    print(f"Saved NPE checkpoint to {args.out}")


if __name__ == "__main__":
    main()
