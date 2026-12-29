#!/usr/bin/env python3
"""Train a T-centered 3-class (canonical T / BrdU / EdU) student directly from
labeled ground-truth reads (Remora-style supervised training) and export to
DNAscent 5 `v5_t_convnext` safetensors format.

Usage:
  python remora_export.py --can-align can.align --brdu-align brdu.align \
      --edu-align edu.align --out v5_remora.safetensors --epochs 20
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from distill import StudentV5, kmer_indices


def load_labeled_align(path: Path, label: int, window: int = 512) -> list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Loads a DNAscent align file whose reads carry a known analogue label (0=T, 1=BrdU, 2=EdU)."""
    windows = []
    pos_map: dict[int, tuple[str, list[float]]] = {}

    def flush() -> None:
        if not pos_map:
            return
        coords = sorted(c for c, (km, _) in pos_map.items() if len(km) == 9 and km[4] == "T")
        if len(coords) < 16:
            return
        cores = np.zeros(len(coords), dtype=np.int64)
        ress = np.zeros(len(coords), dtype=np.int64)
        stats = np.zeros((len(coords), 6), dtype=np.float32)
        labels = np.full(len(coords), label, dtype=np.int64)
        prev_c: int | None = None
        for idx, c in enumerate(coords):
            km, raw = pos_map[c]
            vals = np.asarray(raw[:20], dtype=np.float32)
            vals.sort()
            n = len(vals)
            dx = abs(c - prev_c) if prev_c is not None else 4
            prev_c = c
            cores[idx], ress[idx] = kmer_indices(km)
            stats[idx] = [float(vals.mean()), float(vals.std()), float(vals[n // 4]), float(vals[n // 2]), float(vals[(3 * n) // 4]), math.log(dx + 1.0)]
        for s0 in range(0, len(coords), window):
            e0 = min(len(coords), s0 + window)
            if e0 - s0 >= 16:
                windows.append((cores[s0:e0], ress[s0:e0], stats[s0:e0], labels[s0:e0]))

    with path.open() as fh:
        for line in fh:
            if not line or line.startswith("#"):
                continue
            if line.startswith(">"):
                flush()
                pos_map = {}
            else:
                parts = line.rstrip("\n").split("\t")
                # DNAscent align format: coord \t ref_kmer \t norm_signal \t pore_kmer \t model_mean
                if len(parts) >= 4:
                    c, sig, km = int(parts[0]), float(parts[2]), parts[3]
                    if c not in pos_map:
                        pos_map[c] = (km, [sig])
                    else:
                        pos_map[c][1].append(sig)
    flush()
    return windows


def main() -> None:
    ap = argparse.ArgumentParser(description="Supervised T-centered analogue classifier -> v5 safetensors")
    ap.add_argument("--can-align", type=Path, required=True)
    ap.add_argument("--brdu-align", type=Path, required=True)
    ap.add_argument("--edu-align", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--dim", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    windows = (
        load_labeled_align(args.can_align, 0)
        + load_labeled_align(args.brdu_align, 1)
        + load_labeled_align(args.edu_align, 2)
    )
    if not windows:
        raise SystemExit("No training windows loaded.")
    torch.manual_seed(args.seed)
    dev = torch.device(args.device)
    model = StudentV5(dim=args.dim).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    rng = np.random.default_rng(args.seed)
    for ep in range(1, args.epochs + 1):
        tot = 0.0
        for idx in rng.permutation(len(windows)):
            c, r, s, y = windows[int(idx)]
            logits = model(
                torch.from_numpy(c).unsqueeze(0).to(dev),
                torch.from_numpy(r).unsqueeze(0).to(dev),
                torch.from_numpy(s).unsqueeze(0).to(dev),
            )
            loss = F.cross_entropy(logits.squeeze(0), torch.from_numpy(y).to(dev))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tot += float(loss.item())
        print(f"epoch {ep:3d}/{args.epochs}: ce_loss={tot / len(windows):.5f}")
    model.export_safetensors(args.out)
    print(f"Exported {args.out}")


if __name__ == "__main__":
    main()
