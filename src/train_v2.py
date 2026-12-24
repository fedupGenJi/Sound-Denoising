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

Experiments (2x2 and ablations, see scripts/run_experiments.py) use the switches below; all of them share
this loop, loss, schedule and validation, so only the named factor differs between runs:
    --arch v1|dpcrn          model family (v1 = CompactNonCausalCRNUNet wrapped by src/models.py)
    --data dynamic|static    on-the-fly remix with bursts (v2) vs fixed VoiceBank pairs only (v1's data)
    --p-nonstationary 0      remix without bursts/clicks/switches
    --compress-power 1.0     no input compression;  --mask unbounded;  --no-freq-rnn  (dpcrn ablations)
    --w-asym 0               no asymmetric (leftover-noise) loss term

Fine-tuning: --init-from loads weights only (new optimizer, schedule and epoch count). Use --select last with it
when the goal is not SI-SDR (e.g. quieter pauses): the default best.pt rule would favour the least changed epoch.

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
from src.models import build_model, count_params


def parse_args():
    p = argparse.ArgumentParser(description="Train v2 DPCRN speech enhancer")
    p.add_argument("--train-manifest", type=Path, default=Path("data/manifests/train_ids.txt"))
    p.add_argument("--val-manifest", type=Path, default=Path("data/manifests/val_ids.txt"))
    p.add_argument("--clean-dir", type=Path, default=Path("data_16k/train/clean"))
    p.add_argument("--noisy-dir", type=Path, default=Path("data_16k/train/noisy"))
    p.add_argument("--checkpoint-dir", type=Path, default=Path("checkpoints_v2"))
    p.add_argument("--resume", type=Path, default=None)
    p.add_argument("--init-from", type=Path, default=None,
                   help="fine-tune: start from this checkpoint's weights with a fresh optimizer and schedule")
    p.add_argument("--select", choices=["sisdr", "last"], default="sisdr",
                   help="which epoch best.pt keeps: highest validation SI-SDR, or simply the last one")
    p.add_argument("--stop-after-minutes", type=float, default=None,
                   help="save and exit (code 3) before an epoch that would end past this budget; for time-limited GPUs")

    p.add_argument("--arch", choices=["dpcrn", "v1"], default="dpcrn")
    p.add_argument("--data", choices=["dynamic", "static"], default="dynamic",
                   help="static = the fixed VoiceBank pairs only, no remix and no gain change (how v1 was trained)")
    p.add_argument("--amp", choices=["auto", "bf16", "fp16", "none"], default="auto",
                   help="auto = bf16 where the GPU supports it, else fp16 with loss scaling")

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
    p.add_argument("--gain-min", type=float, default=-10.0)
    p.add_argument("--gain-max", type=float, default=6.0)
    p.add_argument("--p-reverb", type=float, default=0.0, help="probability of putting the speech in a random simulated room")
    p.add_argument("--p-steady", type=float, default=0.0,
                   help="probability that an unchanged noise track is replaced by synthetic hiss, fan or hum")

    p.add_argument("--w-spec", type=float, default=1.0)
    p.add_argument("--w-asym", type=float, default=1.0)
    p.add_argument("--w-mr", type=float, default=0.1)
    p.add_argument("--w-sisdr", type=float, default=0.002)

    p.add_argument("--channels", type=int, nargs=4, default=[32, 32, 48, 64])
    p.add_argument("--rnn-hidden", type=int, default=96)
    p.add_argument("--dp-blocks", type=int, default=2)
    p.add_argument("--compress-power", type=float, default=0.3)
    p.add_argument("--mask", choices=["bounded", "unbounded"], default="bounded")
    p.add_argument("--no-freq-rnn", action="store_true")
    p.add_argument("--v1-base-channels", type=int, default=16)
    p.add_argument("--v1-rnn-hidden", type=int, default=64)

    p.add_argument("--val-n", type=int, default=150, help="validation utterances per condition")
    p.add_argument("--val-snr", type=float, default=5.0)
    p.add_argument("--val-room", action="store_true", help="also log validation in simulated rooms (not part of the best.pt score)")
    return p.parse_args()


@torch.no_grad()
def validate(model, sets: dict, device, amp_dtype) -> dict:
    model.eval()
    out = {}
    for cond, items in sets.items():
        rows = []
        for it in items:
            x = torch.from_numpy(it["noisy"]).to(device).unsqueeze(0)
            with torch.autocast(device_type=device.type, dtype=amp_dtype or torch.bfloat16, enabled=amp_dtype is not None):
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
    amp_dtype = None
    if device.type == "cuda" and not args.no_amp and args.amp != "none":
        bf16_ok = torch.cuda.get_device_capability(device)[0] >= 8  # native bf16 (Ampere+); T4/P100 use fp16
        amp_dtype = torch.bfloat16 if (args.amp == "bf16" or (args.amp == "auto" and bf16_ok)) else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=amp_dtype == torch.float16)
    t_start = time.time()

    if args.data == "static":
        args.p_original, args.gain_min, args.gain_max = 1.0, 0.0, 0.0
    train_ds = DynamicMixDataset(
        args.train_manifest, args.clean_dir, args.noisy_dir,
        segment_samples=args.segment_samples, p_original=args.p_original,
        p_nonstationary=args.p_nonstationary, snr_range=(args.snr_min, args.snr_max),
        gain_range_db=(args.gain_min, args.gain_max), p_reverb=args.p_reverb, p_steady=args.p_steady,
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
    if args.val_room:
        for key, cond in (("room_const", "room_constant"), ("room_burst", "room_burst"), ("room_quiet", "room_quiet")):
            val_sets[key] = build_eval_set(val_ids, args.clean_dir, args.noisy_dir, cond, args.val_snr, seed=7)

    if args.arch == "dpcrn":
        model_kwargs = dict(channels=list(args.channels), rnn_hidden=args.rnn_hidden, num_dp_blocks=args.dp_blocks,
                            compress_power=args.compress_power, mask=args.mask, freq_rnn=not args.no_freq_rnn)
    else:
        model_kwargs = dict(base_channels=args.v1_base_channels, rnn_hidden=args.v1_rnn_hidden)
    model = build_model(args.arch, **model_kwargs).to(device)
    if args.init_from and not args.resume:
        ck = torch.load(args.init_from, map_location=device, weights_only=False)
        if ck["model_type"] != args.arch:
            raise SystemExit(f"--init-from is a {ck['model_type']} checkpoint, but --arch is {args.arch}")
        for k, v in ck["model_kwargs"].items():
            v = list(v) if isinstance(v, tuple) else v
            if model_kwargs[k] != v:
                raise SystemExit(f"--init-from has {k}={v}, but this run uses {k}={model_kwargs[k]}")
        model.load_state_dict(ck["model"])
        print(f"Fine-tuning from {args.init_from} (epoch {ck['epoch']})")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    weights = LossWeights(args.w_spec, args.w_asym, args.w_mr, args.w_sisdr)

    start_epoch, step, best = 1, 0, -float("inf")
    if args.resume:
        ck = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        if "scaler" in ck and scaler.is_enabled():
            scaler.load_state_dict(ck["scaler"])
        start_epoch, step, best = ck["epoch"] + 1, ck["step"], ck.get("best_score", best)
        print(f"Resumed from {args.resume} at epoch {ck['epoch']}")

    total_steps = args.epochs * len(loader)
    args.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    log_path = args.checkpoint_dir / "log.csv"
    if start_epoch > args.epochs:
        print(f"Already trained {args.epochs} epochs; nothing to do.")
        (args.checkpoint_dir / "DONE").write_text("ok")
        return
    print(f"Training {args.arch} ({args.data} data) on {device} (amp={amp_dtype}) | params {count_params(model):,} | "
          f"train {len(train_ds)} | val {len(val_ids)} x {len(val_sets)} conditions | {len(loader)} steps/epoch")

    last_epoch_min = None
    for epoch in range(start_epoch, args.epochs + 1):
        if args.stop_after_minutes and last_epoch_min is not None:
            used = (time.time() - t_start) / 60
            if used + 1.15 * last_epoch_min > args.stop_after_minutes:
                print(f"Time budget reached after epoch {epoch - 1} ({used:.0f} min); resume with --resume last.pt", flush=True)
                raise SystemExit(3)
        t0 = time.time()
        sums, n = {}, 0
        for batch in loader:
            noisy = batch["noisy_wav"].to(device, non_blocking=True)
            clean = batch["clean_wav"].to(device, non_blocking=True)
            for g in opt.param_groups:
                g["lr"] = lr_at(step, total_steps, args)
            with torch.autocast(device_type=device.type, dtype=amp_dtype or torch.bfloat16, enabled=amp_dtype is not None):
                est_wav, est_spec = model(noisy)
            loss, parts = v2_loss(est_wav.float(), est_spec, clean, model.stft(clean), weights)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(opt)
            scaler.update()
            step += 1
            n += 1
            if args.throttle_ms > 0:
                time.sleep(args.throttle_ms / 1000)
            for k, v in {"loss": float(loss.detach()), **parts}.items():
                sums[k] = sums.get(k, 0.0) + v
        train = {k: v / max(n, 1) for k, v in sums.items()}

        val = validate(model, val_sets, device, amp_dtype)
        score = (val["const_sisdr"] + val["burst_sisdr"] + val["orig_sisdr"]) / 3
        is_best = args.select == "last" or score > best
        best = max(best, score)

        ck = {
            "model_type": args.arch, "model_kwargs": model_kwargs, "scaler": scaler.state_dict(), "model": model.state_dict(),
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
              f"pause NR burst {val['burst_nr_pause']:.1f} dB | "
              + (f"room const {val['room_const_sisdr']:.2f} burst {val['room_burst_sisdr']:.2f} quiet {val['room_quiet_sisdr']:.2f} | " if args.val_room else "")
              + f"{row['minutes']:.1f} min{'  *best*' if is_best else ''}",
              flush=True)
        last_epoch_min = row["minutes"]
    (args.checkpoint_dir / "DONE").write_text("ok")


if __name__ == "__main__":
    main()
