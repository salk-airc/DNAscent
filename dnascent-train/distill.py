#!/usr/bin/env python3
"""Cross-pipeline knowledge distillation for DNAscent 5 (`StudentV5`).

Distills frozen DNAscent 4.2.1 teacher probabilities (`.detect`) + per-base
aligned signals (from `DNAscent align`, or synthetic `--smoke` mode) into the
T-only dilated ConvNeXt student (`arch = "v5_t_convnext"`) executed natively by
Rust `DNAscent detect --model <student.safetensors> [--use-moves]`.

Usage:
  python distill.py --detect teacher.detect --align events.align \
      --out v5_student.safetensors --epochs 15 --dim 64 --device cuda

Smoke export & verification:
  python distill.py --smoke --out /tmp/v5_smoke.safetensors --dim 64
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import save_file

BASE_IDX = {"A": 0, "T": 1, "G": 2, "C": 3}


def bases_index(bases: str) -> int:
    r = 0
    for ch in bases:
        r = r * 4 + BASE_IDX.get(ch, 0)
    return r + 1


def kmer_indices(kmer: str) -> tuple[int, int]:
    """Matches rust/src/reads.rs::AlignedPosition::{core_index, residual_index}."""
    core = bases_index(kmer[2:7])
    res = bases_index(kmer[0] + kmer[1] + kmer[7] + kmer[8])
    return core, res


class V5Block(nn.Module):
    def __init__(self, dim: int, k: int = 7, dilation: int = 1):
        super().__init__()
        pad = ((k - 1) // 2) * dilation
        self.dw = nn.Conv1d(dim, dim, kernel_size=k, padding=pad, dilation=dilation, groups=dim)
        self.ln = nn.LayerNorm(dim, eps=1e-5)
        self.pw1 = nn.Linear(dim, dim * 2)
        self.pw2 = nn.Linear(dim * 2, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, D]
        h = self.dw(x.transpose(1, 2)).transpose(1, 2)
        h = self.ln(h)
        h = F.silu(self.pw1(h))
        return x + self.pw2(h)


class StudentV5(nn.Module):
    """Exact PyTorch mirror of rust/src/cnn.rs::StudentV5 (`v5_t_convnext`)."""

    def __init__(self, dim: int = 64, k: int = 7):
        super().__init__()
        self.dim = dim
        self.emb_core = nn.Embedding(1025, 16)
        self.emb_res = nn.Embedding(257, 8)
        self.stem = nn.Linear(30, dim)
        self.blocks = nn.ModuleList([V5Block(dim, k=k, dilation=d) for d in (1, 2, 4, 8)])
        self.head = nn.Linear(dim, 3)

    def forward(self, core: torch.Tensor, res: torch.Tensor, stats: torch.Tensor) -> torch.Tensor:
        # core, res: [B, T] int64; stats: [B, T, 6] float32 -> logits [B, T, 3]
        x = torch.cat([self.emb_core(core), self.emb_res(res), stats], dim=-1)
        x = self.stem(x)
        for blk in self.blocks:
            x = blk(x)
        return self.head(x)

    def export_safetensors(self, out_path: Path) -> None:
        tensors: dict[str, torch.Tensor] = {
            "emb_core": self.emb_core.weight.detach().cpu().to(torch.float32).contiguous(),
            "emb_res": self.emb_res.weight.detach().cpu().to(torch.float32).contiguous(),
            "stem.w": self.stem.weight.detach().cpu().to(torch.float32).T.contiguous(),
            "stem.b": self.stem.bias.detach().cpu().to(torch.float32).contiguous(),
            "head.w": self.head.weight.detach().cpu().to(torch.float32).T.contiguous(),
            "head.b": self.head.bias.detach().cpu().to(torch.float32).contiguous(),
        }
        for i, blk in enumerate(self.blocks):
            tensors[f"block{i}.dw.w"] = blk.dw.weight.detach().cpu().to(torch.float32).squeeze(1).contiguous()
            tensors[f"block{i}.dw.b"] = blk.dw.bias.detach().cpu().to(torch.float32).contiguous()
            tensors[f"block{i}.ln.w"] = blk.ln.weight.detach().cpu().to(torch.float32).contiguous()
            tensors[f"block{i}.ln.b"] = blk.ln.bias.detach().cpu().to(torch.float32).contiguous()
            tensors[f"block{i}.pw1.w"] = blk.pw1.weight.detach().cpu().to(torch.float32).T.contiguous()
            tensors[f"block{i}.pw1.b"] = blk.pw1.bias.detach().cpu().to(torch.float32).contiguous()
            tensors[f"block{i}.pw2.w"] = blk.pw2.weight.detach().cpu().to(torch.float32).T.contiguous()
            tensors[f"block{i}.pw2.b"] = blk.pw2.bias.detach().cpu().to(torch.float32).contiguous()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        save_file(tensors, str(out_path), metadata={"arch": "v5_t_convnext", "version": "5.0.0"})


def parse_teacher_detect(detect_path: Path) -> dict[str, dict[int, tuple[float, float, str]]]:
    """Reads DNAscent .detect output: read_id -> {coord: (p_brdu, p_edu, kmer)}."""
    reads: dict[str, dict[int, tuple[float, float, str]]] = {}
    cur: dict[int, tuple[float, float, str]] | None = None
    with detect_path.open() as fh:
        for line in fh:
            if not line or line.startswith("#"):
                continue
            if line.startswith(">"):
                rid = line[1:].split()[0]
                cur = {}
                reads[rid] = cur
            elif cur is not None:
                parts = line.rstrip("\n").split("\t")
                if len(parts) >= 4:
                    coord = int(parts[0])
                    p_edu = float(parts[1])
                    p_brdu = float(parts[2])
                    cur[coord] = (p_brdu, p_edu, parts[3])
    return reads


def load_distill_windows(
    detect_path: Path, align_path: Path, window: int = 512
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Joins DNAscent align events with frozen teacher .detect probabilities on T positions."""
    teacher = parse_teacher_detect(detect_path)
    windows: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    cur_rid: str | None = None

    def flush_read(rid: str | None, pos_map: dict[int, tuple[str, list[float]]]) -> None:
        if rid is None or rid not in teacher or not pos_map:
            return
        tmap = teacher[rid]
        coords = sorted(c for c in pos_map if c in tmap)
        if len(coords) < 16:
            return
        cores = np.zeros(len(coords), dtype=np.int64)
        ress = np.zeros(len(coords), dtype=np.int64)
        stats = np.zeros((len(coords), 6), dtype=np.float32)
        probs = np.zeros((len(coords), 3), dtype=np.float32)
        prev_c: int | None = None
        for idx, c in enumerate(coords):
            p_b, p_e, _ = tmap[c]
            kmer, raw = pos_map[c]
            vals = np.asarray(raw[:20], dtype=np.float32)
            vals.sort()
            n = len(vals)
            mean = float(vals.mean())
            std = float(vals.std())
            q25, q50, q75 = float(vals[n // 4]), float(vals[n // 2]), float(vals[(3 * n) // 4])
            dx = abs(c - prev_c) if prev_c is not None else 4
            prev_c = c
            cores[idx], ress[idx] = kmer_indices(kmer)
            stats[idx] = [mean, std, q25, q50, q75, math.log(dx + 1.0)]
            p_t = max(1e-6, 1.0 - p_b - p_e)
            s = p_t + p_b + p_e
            probs[idx] = [p_t / s, p_b / s, p_e / s]
        for s0 in range(0, len(coords), window):
            e0 = min(len(coords), s0 + window)
            if e0 - s0 >= 16:
                windows.append((cores[s0:e0], ress[s0:e0], stats[s0:e0], probs[s0:e0]))

    pos_map: dict[int, tuple[str, list[float]]] = {}
    with align_path.open() as fh:
        for line in fh:
            if not line or line.startswith("#"):
                continue
            if line.startswith(">"):
                flush_read(cur_rid, pos_map)
                cur_rid = line[1:].split()[0]
                pos_map = {}
            else:
                parts = line.rstrip("\n").split("\t")
                # DNAscent align format: coord \t ref_kmer \t norm_signal \t pore_kmer \t model_mean
                if len(parts) >= 4:
                    c = int(parts[0])
                    sig = float(parts[2])
                    km = parts[3]
                    if c not in pos_map:
                        pos_map[c] = (km, [sig])
                    else:
                        pos_map[c][1].append(sig)
    flush_read(cur_rid, pos_map)
    return windows


def make_synthetic_windows(n_windows: int = 64, seq_len: int = 256, seed: int = 42):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n_windows):
        cores = rng.integers(1, 1025, size=seq_len, dtype=np.int64)
        ress = rng.integers(1, 257, size=seq_len, dtype=np.int64)
        stats = rng.normal(0.0, 1.0, size=(seq_len, 6)).astype(np.float32)
        stats[:, 5] = np.log(rng.integers(1, 12, size=seq_len).astype(np.float32) + 1.0)
        # Synthetic teacher: positive mean -> BrdU, negative mean -> EdU, near zero -> T
        logits = np.stack([-0.2 * np.abs(stats[:, 0]), 1.4 * stats[:, 0] - 0.8, -1.4 * stats[:, 0] - 0.8], axis=-1)
        logits -= logits.max(axis=-1, keepdims=True)
        probs = np.exp(logits)
        probs /= probs.sum(axis=-1, keepdims=True)
        out.append((cores, ress, stats, probs.astype(np.float32)))
    return out


def train_student(
    windows: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    dim: int,
    epochs: int,
    lr: float,
    device: str,
    seed: int,
) -> StudentV5:
    torch.manual_seed(seed)
    dev = torch.device(device)
    model = StudentV5(dim=dim).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    use_amp = dev.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    rng = np.random.default_rng(seed)

    for ep in range(1, epochs + 1):
        order = rng.permutation(len(windows))
        total_loss = 0.0
        n_steps = 0
        for idx in order:
            c, r, s, p = windows[int(idx)]
            ct = torch.from_numpy(c).unsqueeze(0).to(dev)
            rt = torch.from_numpy(r).unsqueeze(0).to(dev)
            st = torch.from_numpy(s).unsqueeze(0).to(dev)
            pt = torch.from_numpy(p).unsqueeze(0).to(dev)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp, dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16):
                logits = model(ct, rt, st)
                log_q = F.log_softmax(logits, dim=-1)
                loss = F.kl_div(log_q, pt, reduction="batchmean")
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            total_loss += float(loss.item())
            n_steps += 1
        if ep == 1 or ep == epochs or ep % max(1, epochs // 5) == 0:
            print(f"epoch {ep:3d}/{epochs}: kl_loss={total_loss / max(1, n_steps):.5f}")
    return model


def main() -> None:
    ap = argparse.ArgumentParser(description="Distill DNAscent 4.2.1 teacher into v5 StudentV5 safetensors")
    ap.add_argument("--detect", type=Path, help="Frozen teacher .detect file")
    ap.add_argument("--align", type=Path, help="DNAscent align output for the same reads")
    ap.add_argument("--smoke", action="store_true", help="Train briefly on synthetic data to verify export pipeline")
    ap.add_argument("--out", type=Path, required=True, help="Output .safetensors path")
    ap.add_argument("--dim", type=int, default=64, help="Hidden channel width (default: 64)")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    if args.smoke:
        windows = make_synthetic_windows(n_windows=32, seq_len=128, seed=args.seed)
    else:
        if not args.detect or not args.align:
            ap.error("Provide --detect and --align, or pass --smoke.")
        windows = load_distill_windows(args.detect, args.align)
        if not windows:
            raise SystemExit("No overlapping reads/coordinates found between --detect and --align.")
    print(f"Distilling on {len(windows)} windows (dim={args.dim}, device={args.device})...")
    model = train_student(windows, dim=args.dim, epochs=args.epochs, lr=args.lr, device=args.device, seed=args.seed)
    model.export_safetensors(args.out)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Exported {args.out} ({n_params:,} params, {args.out.stat().st_size / 1024:.1f} KiB)")


if __name__ == "__main__":
    main()
