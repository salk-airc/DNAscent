#!/usr/bin/env python3
"""Cross-pipeline knowledge distillation for DNAscent 5 (`StudentV5`).

Distills frozen DNAscent 4.2.1/5.0 teacher probabilities (`.detect`) + per-base
aligned signals (from `DNAscent align`) into the T-only dilated ConvNeXt student
(`arch = "v5_t_convnext"`) executed natively by Rust:
  DNAscent detect --model <student.safetensors> [--use-moves]

Multi-dataset usage (read-level 80/10/10 split with NPZ caching and held-out eval):
  python distill.py \
      --pair out/edu/teacher.detect:out/edu/events.align \
      --pair out/brdu/teacher.detect:out/brdu/events.align \
      --pair out/unlabelled/teacher.detect:out/unlabelled/events.align \
      --cache cache/dataset.npz \
      --out v5_student.safetensors \
      --test-ids test_reads.txt \
      --eval-json eval.json \
      --dim 64 --epochs 30 --batch-size 64 --device cuda

Single-dataset legacy usage:
  python distill.py --detect teacher.detect --align events.align --out v5_student.safetensors
"""

from __future__ import annotations

import argparse
import json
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


def parse_teacher_detect(detect_path: Path) -> dict[str, dict[int, tuple[float, float]]]:
    """Reads DNAscent .detect output: read_id -> {coord: (p_brdu, p_edu)}."""
    reads: dict[str, dict[int, tuple[float, float]]] = {}
    cur: dict[int, tuple[float, float]] | None = None
    with detect_path.open() as fh:
        for line in fh:
            if not line or line[0] == "#":
                continue
            if line[0] == ">":
                rid = line[1:].split()[0]
                cur = {}
                reads[rid] = cur
            elif cur is not None:
                parts = line.split("\t")
                if len(parts) >= 3:
                    cur[int(parts[0])] = (float(parts[2]), float(parts[1]))
    return reads


def extract_pair_windows(
    detect_path: Path, align_path: Path, window: int = 512, max_reads: int | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Streams DNAscent align + teacher .detect into padded fixed-length [N, window] arrays.

    Returns (cores, ress, stats, probs, mask, read_ids_per_window).
    """
    teacher = parse_teacher_detect(detect_path)
    cores_list, ress_list, stats_list, probs_list, mask_list, rids_list = [], [], [], [], [], []
    cur_rid: str | None = None
    pos_map: dict[int, tuple[str, list[float]]] = {}
    seen_reads = 0

    def flush_read(rid: str | None, pmap: dict[int, tuple[str, list[float]]]) -> None:
        nonlocal seen_reads
        if rid is None or rid not in teacher or not pmap:
            return
        tmap = teacher[rid]
        coords = sorted(c for c in pmap if c in tmap)
        if len(coords) < 16:
            return
        seen_reads += 1
        n_c = len(coords)
        cores = np.zeros(n_c, dtype=np.int16)
        ress = np.zeros(n_c, dtype=np.int16)
        stats = np.zeros((n_c, 6), dtype=np.float32)
        probs = np.zeros((n_c, 3), dtype=np.float32)
        prev_c: int | None = None
        for idx, c in enumerate(coords):
            p_b, p_e = tmap[c]
            kmer, raw = pmap[c]
            vals = raw[:20]
            vals.sort()
            n = len(vals)
            mean = sum(vals) / n
            var = sum((v - mean) * (v - mean) for v in vals) / n
            dx = abs(c - prev_c) if prev_c is not None else 4
            prev_c = c
            cores[idx], ress[idx] = kmer_indices(kmer)
            stats[idx] = (mean, math.sqrt(var), vals[n // 4], vals[n // 2], vals[(3 * n) // 4], math.log(dx + 1.0))
            p_t = max(1e-6, 1.0 - p_b - p_e)
            s = p_t + p_b + p_e
            probs[idx] = (p_t / s, p_b / s, p_e / s)
        for s0 in range(0, n_c, window):
            e0 = min(n_c, s0 + window)
            L = e0 - s0
            if L < 16:
                continue
            cw = np.zeros(window, dtype=np.int16)
            rw = np.zeros(window, dtype=np.int16)
            sw = np.zeros((window, 6), dtype=np.float32)
            pw = np.zeros((window, 3), dtype=np.float32)
            pw[:, 0] = 1.0
            mw = np.zeros(window, dtype=np.uint8)
            cw[:L] = cores[s0:e0]
            rw[:L] = ress[s0:e0]
            sw[:L] = stats[s0:e0]
            pw[:L] = probs[s0:e0]
            mw[:L] = 1
            cores_list.append(cw)
            ress_list.append(rw)
            stats_list.append(sw)
            probs_list.append(pw)
            mask_list.append(mw)
            rids_list.append(rid)

    with align_path.open() as fh:
        for line in fh:
            if not line or line[0] == "#":
                continue
            if line[0] == ">":
                flush_read(cur_rid, pos_map)
                if max_reads is not None and seen_reads >= max_reads:
                    cur_rid = None
                    pos_map = {}
                    break
                cur_rid = line[1:].split()[0]
                pos_map = {}
            elif cur_rid is not None and cur_rid in teacher:
                parts = line.split("\t")
                # DNAscent align format: coord \t ref_kmer \t norm_signal \t pore_kmer \t model_mean
                if len(parts) >= 4:
                    km = parts[3]
                    if len(km) == 9 and km[4] == "T":
                        c = int(parts[0])
                        sig = float(parts[2])
                        entry = pos_map.get(c)
                        if entry is None:
                            pos_map[c] = (km, [sig])
                        elif len(entry[1]) < 20:
                            entry[1].append(sig)
    flush_read(cur_rid, pos_map)
    if not cores_list:
        return (
            np.zeros((0, window), np.int16),
            np.zeros((0, window), np.int16),
            np.zeros((0, window, 6), np.float32),
            np.zeros((0, window, 3), np.float32),
            np.zeros((0, window), np.uint8),
            [],
        )
    return (
        np.stack(cores_list),
        np.stack(ress_list),
        np.stack(stats_list),
        np.stack(probs_list),
        np.stack(mask_list),
        rids_list,
    )


def make_synthetic_dataset(n_windows: int = 64, window: int = 256, seed: int = 42):
    rng = np.random.default_rng(seed)
    cores = rng.integers(1, 1025, size=(n_windows, window), dtype=np.int16)
    ress = rng.integers(1, 257, size=(n_windows, window), dtype=np.int16)
    stats = rng.normal(0.0, 1.0, size=(n_windows, window, 6)).astype(np.float32)
    stats[:, :, 5] = np.log(rng.integers(1, 12, size=(n_windows, window)).astype(np.float32) + 1.0)
    logits = np.stack([-0.2 * np.abs(stats[:, :, 0]), 1.4 * stats[:, :, 0] - 0.8, -1.4 * stats[:, :, 0] - 0.8], axis=-1)
    logits -= logits.max(axis=-1, keepdims=True)
    probs = np.exp(logits)
    probs /= probs.sum(axis=-1, keepdims=True)
    mask = np.ones((n_windows, window), dtype=np.uint8)
    rids = np.array([f"syn_{i // 2}" for i in range(n_windows)])
    return cores, ress, stats, probs.astype(np.float32), mask, rids


def evaluate_model(
    model: StudentV5,
    cores: np.ndarray,
    ress: np.ndarray,
    stats: np.ndarray,
    probs: np.ndarray,
    mask: np.ndarray,
    batch_size: int,
    dev: torch.device,
) -> dict[str, float]:
    model.eval()
    preds_all, targets_all = [], []
    total_kl = 0.0
    total_tok = 0.0
    with torch.no_grad():
        for i in range(0, len(cores), batch_size):
            ct = torch.from_numpy(cores[i : i + batch_size]).long().to(dev)
            rt = torch.from_numpy(ress[i : i + batch_size]).long().to(dev)
            st = torch.from_numpy(stats[i : i + batch_size]).to(dev)
            pt = torch.from_numpy(probs[i : i + batch_size]).to(dev)
            mt = torch.from_numpy(mask[i : i + batch_size]).bool().to(dev)
            logits = model(ct, rt, st)
            log_q = F.log_softmax(logits, dim=-1)
            q = log_q.exp()
            kl = F.kl_div(log_q, pt, reduction="none").sum(dim=-1)
            total_kl += float(kl[mt].sum().item())
            total_tok += float(mt.sum().item())
            preds_all.append(q[mt].cpu().numpy())
            targets_all.append(pt[mt].cpu().numpy())
    P = np.concatenate(preds_all, axis=0)
    T = np.concatenate(targets_all, axis=0)
    out: dict[str, float] = {
        "n_thymidines": float(len(T)),
        "kl_per_t": total_kl / max(1.0, total_tok),
        "mae_brdu": float(np.mean(np.abs(P[:, 1] - T[:, 1]))),
        "mae_edu": float(np.mean(np.abs(P[:, 2] - T[:, 2]))),
        "pearson_brdu": float(np.corrcoef(P[:, 1], T[:, 1])[0, 1]) if T[:, 1].std() > 1e-6 else float("nan"),
        "pearson_edu": float(np.corrcoef(P[:, 2], T[:, 2])[0, 1]) if T[:, 2].std() > 1e-6 else float("nan"),
    }
    try:
        from sklearn.metrics import average_precision_score, roc_auc_score
        for name, col in (("brdu", 1), ("edu", 2)):
            y = (T[:, col] > 0.5).astype(np.int32)
            if y.min() != y.max():
                out[f"auroc_{name}"] = float(roc_auc_score(y, P[:, col]))
                out[f"auprc_{name}"] = float(average_precision_score(y, P[:, col]))
    except ImportError:
        pass
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Distill DNAscent teacher into v5 StudentV5 safetensors")
    ap.add_argument("--pair", action="append", default=[], help="detect_path:align_path (repeatable)")
    ap.add_argument("--detect", type=Path, help="Single teacher .detect file")
    ap.add_argument("--align", type=Path, help="Single DNAscent align file")
    ap.add_argument("--cache", type=Path, help="Optional NPZ cache path for extracted windows")
    ap.add_argument("--smoke", action="store_true", help="Train briefly on synthetic data")
    ap.add_argument("--out", type=Path, required=True, help="Output .safetensors path")
    ap.add_argument("--test-ids", type=Path, help="Write held-out test read IDs here")
    ap.add_argument("--eval-json", type=Path, help="Write held-out test metrics JSON here")
    ap.add_argument("--window", type=int, default=512)
    ap.add_argument("--max-reads-per-pair", type=int, default=None)
    ap.add_argument("--dim", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    if args.smoke:
        cores, ress, stats, probs, mask, rids = make_synthetic_dataset(seed=args.seed)
    elif args.cache and args.cache.is_file():
        print(f"Loading cached dataset {args.cache}...", flush=True)
        z = np.load(args.cache, allow_pickle=False)
        cores, ress, stats, probs, mask, rids = z["cores"], z["ress"], z["stats"], z["probs"], z["mask"], z["rids"]
    else:
        pairs: list[tuple[Path, Path]] = []
        for spec in args.pair:
            d, a = spec.split(":", 1)
            pairs.append((Path(d), Path(a)))
        if args.detect and args.align:
            pairs.append((args.detect, args.align))
        if not pairs:
            ap.error("Provide --pair detect:align (or --detect and --align), or --smoke.")
        all_c, all_r, all_s, all_p, all_m, all_ids = [], [], [], [], [], []
        for d, a in pairs:
            print(f"Extracting {d} + {a}...", flush=True)
            c, r, s, p, m, ids = extract_pair_windows(d, a, window=args.window, max_reads=args.max_reads_per_pair)
            print(f"  -> {len(c)} windows ({int(m.sum()):,} thymidines)", flush=True)
            all_c.append(c); all_r.append(r); all_s.append(s); all_p.append(p); all_m.append(m); all_ids.extend(ids)
        cores = np.concatenate(all_c, axis=0)
        ress = np.concatenate(all_r, axis=0)
        stats = np.concatenate(all_s, axis=0)
        probs = np.concatenate(all_p, axis=0)
        mask = np.concatenate(all_m, axis=0)
        rids = np.array(all_ids)
        if args.cache:
            args.cache.parent.mkdir(parents=True, exist_ok=True)
            np.savez(args.cache, cores=cores, ress=ress, stats=stats, probs=probs, mask=mask, rids=rids)
            print(f"Saved cache {args.cache} ({args.cache.stat().st_size / 1e6:.1f} MB)", flush=True)

    # Strict read-level 80/10/10 split (no read leaks across splits)
    rng = np.random.default_rng(args.seed)
    uniq_rids = np.unique(rids)
    rng.shuffle(uniq_rids)
    n_u = len(uniq_rids)
    n_tr = max(1, int(0.8 * n_u))
    n_va = max(1, int(0.1 * n_u)) if n_u >= 10 else 0
    tr_set = set(uniq_rids[:n_tr])
    va_set = set(uniq_rids[n_tr : n_tr + n_va])
    te_set = set(uniq_rids[n_tr + n_va :]) if n_u >= 10 else tr_set

    tr_idx = np.array([i for i, r in enumerate(rids) if r in tr_set], dtype=np.int64)
    va_idx = np.array([i for i, r in enumerate(rids) if r in va_set], dtype=np.int64) if va_set else tr_idx
    te_idx = np.array([i for i, r in enumerate(rids) if r in te_set], dtype=np.int64)
    if args.test_ids:
        args.test_ids.parent.mkdir(parents=True, exist_ok=True)
        args.test_ids.write_text("\n".join(sorted(te_set)) + "\n")

    print(
        f"Split ({n_u} reads): train={len(tr_idx)} win ({int(mask[tr_idx].sum()):,} T), "
        f"val={len(va_idx)} win ({int(mask[va_idx].sum()):,} T), "
        f"test={len(te_idx)} win ({int(mask[te_idx].sum()):,} T)",
        flush=True,
    )

    torch.manual_seed(args.seed)
    dev = torch.device(args.device)
    model = StudentV5(dim=args.dim).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=args.lr * 0.05)
    use_amp = dev.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))

    best_val = float("inf")
    best_state = None
    bs = args.batch_size
    for ep in range(1, args.epochs + 1):
        model.train()
        perm = tr_idx[rng.permutation(len(tr_idx))]
        tr_kl, tr_tok = 0.0, 0.0
        for i in range(0, len(perm), bs):
            b = perm[i : i + bs]
            ct = torch.from_numpy(cores[b]).long().to(dev, non_blocking=True)
            rt = torch.from_numpy(ress[b]).long().to(dev, non_blocking=True)
            st = torch.from_numpy(stats[b]).to(dev, non_blocking=True)
            pt = torch.from_numpy(probs[b]).to(dev, non_blocking=True)
            mt = torch.from_numpy(mask[b]).bool().to(dev, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
                logits = model(ct, rt, st)
                log_q = F.log_softmax(logits, dim=-1)
                kl = F.kl_div(log_q, pt, reduction="none").sum(dim=-1)
                loss = kl[mt].mean()
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            scaler.step(opt)
            scaler.update()
            n_m = float(mt.sum().item())
            tr_kl += float(loss.item()) * n_m
            tr_tok += n_m
        sched.step()
        val_m = evaluate_model(model, cores[va_idx], ress[va_idx], stats[va_idx], probs[va_idx], mask[va_idx], bs * 2, dev)
        if val_m["kl_per_t"] < best_val:
            best_val = val_m["kl_per_t"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if ep == 1 or ep == args.epochs or ep % max(1, args.epochs // 6) == 0:
            print(
                f"epoch {ep:3d}/{args.epochs}: train_kl={tr_kl/max(1.0,tr_tok):.5f} "
                f"val_kl={val_m['kl_per_t']:.5f} mae_b={val_m['mae_brdu']:.4f} mae_e={val_m['mae_edu']:.4f} "
                f"auroc_b={val_m.get('auroc_brdu', float('nan')):.4f} auroc_e={val_m.get('auroc_edu', float('nan')):.4f}",
                flush=True,
            )

    if best_state is not None:
        model.load_state_dict(best_state)
    test_m = evaluate_model(model, cores[te_idx], ress[te_idx], stats[te_idx], probs[te_idx], mask[te_idx], bs * 2, dev)
    model.export_safetensors(args.out)
    n_params = sum(p.numel() for p in model.parameters())
    test_m["n_params"] = float(n_params)
    test_m["file_bytes"] = float(args.out.stat().st_size)
    print("HELD-OUT TEST METRICS:", json.dumps(test_m, indent=2), flush=True)
    if args.eval_json:
        args.eval_json.parent.mkdir(parents=True, exist_ok=True)
        args.eval_json.write_text(json.dumps(test_m, indent=2) + "\n")


if __name__ == "__main__":
    main()
