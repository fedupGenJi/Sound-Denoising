"""Train the v2 DPCRN enhancer.

Defaults are deliberately light (2 s clips, batch 8, 2 workers, 40 ms pause per step): heavier
settings crashed this laptop (CLOCK_WATCHDOG_TIMEOUT). Raise them only on a machine with headroom.

What is different from src/train.py (v1):
- validation uses the held-out speakers in val_ids.txt (p226, p227); the test set is never touched
- every item is remixed on the fly; about half the noise is made non-stationary (bursts, clicks, switches)
- signal-domain losses (see src/losses.py) instead of L1 on clamped mask targets
- each epoch is scored on full-length clips with SI-SDR and STOI, under constant AND burst noise;
  best.pt is the epoch with the highest mean SI-SDR over both conditions
- warmup + cosine learning rate, bf16 mixed precision, resumable checkpoints, CSV log

Run from the repository root:
    python -m src.train_v2 --epochs 60
    python -m src.train_v2 --resume checkpoints_v2/last.pt        # continue after an interruption
    python -m src.train_v2 --epochs 1 --max-train-samples 256 --val-n 16   # smoke test
"""
from __future__ import annotations

import argparse
import csv
import math
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from src.dataset import DynamicMixDataset, build_eval_set, load_ids
from src.losses import LossWeights, v2_loss
from src.metrics import pause_speech_stats, si_sdr, stoi
from src.model_v2 import DPCRN, count_params


def parse_args():
    p = argparse.ArgumentParser(description="Train v2 DPCRN speech enhancer")
    p.add_argument("--train-manifest", type=Path, default=Path("data/manifests/train_ids.txt"))
    p.add_argument("--val-manifest", type=Path, default=Path("data/manifests/val_ids.txt"))
    p.add_argument("--clean-dir", type=Path, default=Path("data_16k/train/clean"))
    p.add_argument("--noisy-dir", type=Path, default=Path("data_16k/train/noisy"))
    p.add_argument("--checkpoint-dir", type=Path, default=Path("checkpoints_v2"))
    p.add_argument("--resume", type=Path, default=None)

    p.add_argument("--segment-samples", type=int, default=32000)  # 2 s
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--min-lr", type=float, default=1e-5)
    p.add_argument("--warmup-steps", type=int, default=1000)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--no-amp", action="store_true")
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--cpu-threads", type=int, default=4, help="torch CPU threads (keeps the laptop responsive)")
    p.add_argument("--throttle-ms", type=float, default=40.0,
                   help="pause after every step to lower sustained GPU/CPU load (0 = full speed)")
    p.add_argument("--max-train-samples", type=int, default=None)
    p.add_argument("--seed", type=int, default=42)

    p.add_argument("--p-original", type=float, default=0.3)
    p.add_argument("--p-nonstationary", type=float, default=0.5)
    p.add_argument("--snr-min", type=float, default=-5.0)
    p.add_argument("--snr-max", type=float, default=15.0)

    p.add_argument("--w-spec", type=float, default=1.0)
    p.add_argument("--w-asym", type=float, default=1.0)
    p.add_argument("--w-mr", type=float, default=0.1)
    p.add_argument("--w-sisdr", type=float, default=0.002)

    p.add_argument("--channels", type=int, nargs=4, default=[32, 32, 48, 64])
    p.add_argument("--rnn-hidden", type=int, default=96)
    p.add_argument("--dp-blocks", type=int, default=2)

    p.add_argument("--val-n", type=int, default=150, help="validation utterances per condition")
    p.add_argument("--val-snr", type=float, default=5.0)
    return p.parse_args()


@torch.no_grad()
def validate(model, sets: dict, device, amp: bool) -> dict:
    model.eval()
    out = {}
    for cond, items in sets.items():
        rows = []
        for it in items:
            x = torch.from_numpy(it["noisy"]).to(device).unsqueeze(0)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
                y, _ = model(x)
            y = y.float().squeeze(0).cpu().numpy()
            ps = pause_speech_stats(it["clean"], it["noisy"], y)
            rows.append((si_sdr(y, it["clean"]), stoi(it["clean"], y), ps["nr_pause_db"], ps["peak_pause_dbfs"]))
        r = np.array(rows, dtype=np.float64)
        out[f"{cond}_sisdr"], out[f"{cond}_stoi"], out[f"{cond}_nr_pause"], out[f"{cond}_peak_pause"] = np.nanmean(r, axis=0)
    model.train()
    return out


def lr_at(step, total, args):
    if step < args.warmup_steps:
        return args.lr * (step + 1) / args.warmup_steps
    prog = min(1.0, (step - args.warmup_steps) / max(1, total - args.warmup_steps))
    return args.min_lr + 0.5 * (args.lr - args.min_lr) * (1 + math.cos(math.pi * prog))


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.set_num_threads(args.cpu_threads)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = device.type == "cuda" and not args.no_amp

    train_ds = DynamicMixDataset(
        args.train_manifest, args.clean_dir, args.noisy_dir,
        segment_samples=args.segment_samples, p_original=args.p_original,
        p_nonstationary=args.p_nonstationary, snr_range=(args.snr_min, args.snr_max),
    )
    if args.max_train_samples:
        train_ds = Subset(train_ds, range(min(args.max_train_samples, len(train_ds))))
    loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True, drop_last=True,
        num_workers=args.num_workers, pin_memory=device.type == "cuda",
        persistent_workers=args.num_workers > 0,
    )

    val_ids = load_ids(args.val_manifest)[: args.val_n]
    val_sets = {
        "orig": build_eval_set(val_ids, args.clean_dir, args.noisy_dir, "original"),
        "const": build_eval_set(val_ids, args.clean_dir, args.noisy_dir, "constant", args.val_snr, seed=7),
        "burst": build_eval_set(val_ids, args.clean_dir, args.noisy_dir, "burst", args.val_snr, seed=7),
    }

    model_kwargs = dict(channels=tuple(args.channels), rnn_hidden=args.rnn_hidden, num_dp_blocks=args.dp_blocks)
    model = DPCRN(**model_kwargs).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    weights = LossWeights(args.w_spec, args.w_asym, args.w_mr, args.w_sisdr)

    start_epoch, step, best = 1, 0, -float("inf")
    if args.resume:
        ck = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        start_epoch, step, best = ck["epoch"] + 1, ck["step"], ck.get("best_score", best)
        print(f"Resumed from {args.resume} at epoch {ck['epoch']}")

    total_steps = args.epochs * len(loader)
    args.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    log_path = args.checkpoint_dir / "log.csv"
    print(f"Training v2 on {device} (amp={amp}) | params {count_params(model):,} | "
          f"train {len(train_ds)} | val {len(val_ids)} x {len(val_sets)} conditions | {len(loader)} steps/epoch")

    for epoch in range(start_epoch, args.epochs + 1):
        t0 = time.time()
        sums, n = {}, 0
        for batch in loader:
            noisy = batch["noisy_wav"].to(device, non_blocking=True)
            clean = batch["clean_wav"].to(device, non_blocking=True)
            for g in opt.param_groups:
                g["lr"] = lr_at(step, total_steps, args)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
                est_wav, est_spec = model(noisy)
            loss, parts = v2_loss(est_wav.float(), est_spec, clean, model.stft(clean), weights)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            step += 1
            n += 1
            if args.throttle_ms > 0:
                time.sleep(args.throttle_ms / 1000)
            for k, v in {"loss": float(loss.detach()), **parts}.items():
                sums[k] = sums.get(k, 0.0) + v
        train = {k: v / max(n, 1) for k, v in sums.items()}

        val = validate(model, val_sets, device, amp)
        score = (val["const_sisdr"] + val["burst_sisdr"] + val["orig_sisdr"]) / 3
        is_best = score > best
        best = max(best, score)

        ck = {
            "model_type": "dpcrn", "model_kwargs": model_kwargs, "model": model.state_dict(),
            "optimizer": opt.state_dict(), "epoch": epoch, "step": step, "best_score": best,
            "val": val, "train": train, "args": {k: str(v) for k, v in vars(args).items()},
            "loss_weights": asdict(weights),
        }
        torch.save(ck, args.checkpoint_dir / "last.pt")
        if is_best:
            torch.save(ck, args.checkpoint_dir / "best.pt")

        row = {"epoch": epoch, "lr": opt.param_groups[0]["lr"], "minutes": (time.time() - t0) / 60, **train, **val, "score": score, "best": is_best}
        new = not log_path.exists()
        with log_path.open("a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(row))
            if new:
                w.writeheader()
            w.writerow(row)
        print(f"Epoch {epoch:03d} | loss {train['loss']:.4f} | SI-SDR orig {val['orig_sisdr']:.2f} "
              f"const {val['const_sisdr']:.2f} burst {val['burst_sisdr']:.2f} | STOI burst {val['burst_stoi']:.3f} | "
              f"pause NR burst {val['burst_nr_pause']:.1f} dB | {row['minutes']:.1f} min{'  *best*' if is_best else ''}",
              flush=True)


if __name__ == "__main__":
    main()
