"""Run the 2x2 and ablation experiments for the paper, resumably, on one or more GPUs.

Every run uses src/train_v2.py with the same loss, schedule, epochs, batch, validation speakers and
best.pt rule; only the factor named in the table below changes. Results go to <runs-dir>/<name>/
(best.pt, last.pt, log.csv, train.log, DONE).

    python -m scripts.run_experiments --list
    python -m scripts.run_experiments --profile kaggle --gpus 0 1 --deadline-hours 11.3
    python -m scripts.run_experiments --profile laptop --only A_v1_static_s1     # one run, light settings

Runs are claimed with a lock folder, so several GPUs share one queue. A run that hits the time budget
saves last.pt and is resumed on the next call (copy the previous session's runs folder in with
--import-from). Finished runs (DONE) are skipped.
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

EPOCHS = 20

# name -> (group, description, extra args)
EXPERIMENTS: dict[str, tuple[str, str, list[str]]] = {}


def add(name, group, desc, extra):
    EXPERIMENTS[name] = (group, desc, extra)


# 2x2: architecture x training data, 3 seeds each. Seed 1 first so the main table fills early.
CELLS = [
    ("A_v1_static", "v1 architecture, fixed VoiceBank pairs", ["--arch", "v1", "--data", "static"]),
    ("B_v1_dynamic", "v1 architecture, remix + bursts", ["--arch", "v1", "--data", "dynamic"]),
    ("C_dpcrn_static", "v2 architecture, fixed VoiceBank pairs", ["--arch", "dpcrn", "--data", "static"]),
    ("D_dpcrn_dynamic", "v2 architecture, remix + bursts (= v2 recipe)", ["--arch", "dpcrn", "--data", "dynamic"]),
]
for name, desc, extra in CELLS:
    add(f"{name}_s1", "2x2", desc, extra + ["--seed", "1"])
# capacity control: v1 widened to about v2's size (700,674 vs 711,618 parameters)
add("E_v1wide_dynamic_s1", "capacity", "v1 architecture widened to v2's size, remix + bursts",
    ["--arch", "v1", "--data", "dynamic", "--v1-base-channels", "32", "--v1-rnn-hidden", "96", "--seed", "1"])
# single-change ablations of D (v2 recipe)
ABL = [
    ("F_no_bursts", "remix without bursts, clicks or noise switches", ["--p-nonstationary", "0"]),
    ("G_no_compress", "raw spectrum input (no power-law compression)", ["--compress-power", "1.0"]),
    ("H_unbounded_mask", "unbounded complex mask", ["--mask", "unbounded"]),
    ("I_time_only_rnn", "no across-frequency GRU (time-only, like v1)", ["--no-freq-rnn"]),
    ("J_no_asym_loss", "no asymmetric leftover-noise loss term", ["--w-asym", "0"]),
]
for name, desc, extra in ABL:
    add(f"{name}_s1", "ablation", desc, ["--arch", "dpcrn", "--data", "dynamic", *extra, "--seed", "1"])
for seed in (2, 3):
    for name, desc, extra in CELLS:
        add(f"{name}_s{seed}", "2x2", desc, extra + ["--seed", str(seed)])
# Phase B: fine-tune the finished v2 for quieter pauses. Weight 1 is the control (same extra training, same loss as
# before), so the difference to it is the effect of the weight. best.pt = last epoch, see --select in train_v2.py.
# Not part of the paper queue: only runs with --groups finetune (or --only P_).
for w in (1, 3, 10, 30):
    add(f"P_ft_asym{w}_s1", "finetune", f"v2 fine-tuned 8 epochs, asymmetric loss weight {w}" + (" (control)" if w == 1 else ""),
        ["--arch", "dpcrn", "--data", "dynamic", "--init-from", "checkpoints_v2/best.pt", "--select", "last",
         "--epochs", "8", "--lr", "2e-4", "--warmup-steps", "200", "--w-asym", str(w), "--seed", "1"])
# Phase B: speech in rooms and faint steady noise. A 2x2 (echo x steady noise) of fine-tunes from the weight-10 model
# above, which must be at checkpoints_v2q/best.pt. Neither = the control for the extra training.
for name, desc, extra in [
    ("control", "no new data (control)", []),
    ("both", "room echo + steady noise", ["--p-reverb", "0.5", "--p-steady", "0.5"]),
    ("echo", "room echo", ["--p-reverb", "0.5"]),
    ("steady", "synthetic steady noise", ["--p-steady", "0.5"]),
]:
    add(f"Q_room_{name}_s1", "rooms", f"weight-10 model fine-tuned 10 epochs, {desc}",
        ["--arch", "dpcrn", "--data", "dynamic", "--init-from", "checkpoints_v2q/best.pt", "--select", "last", "--val-room",
         "--epochs", "10", "--lr", "2e-4", "--warmup-steps", "200", "--w-asym", "10", *extra, "--seed", "1"])
PAPER_GROUPS = ["2x2", "capacity", "ablation"]

PROFILES = {
    # Kaggle T4/P100: full speed, a few data workers
    "kaggle": ["--throttle-ms", "0", "--num-workers", "3", "--cpu-threads", "2"],
    # this laptop: the same light settings v2 was trained with
    "laptop": ["--throttle-ms", "40", "--num-workers", "2", "--cpu-threads", "4"],
}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--runs-dir", type=Path, default=Path("runs"))
    p.add_argument("--import-from", type=Path, default=None, help="earlier runs folder to copy unfinished/finished runs from")
    p.add_argument("--profile", choices=list(PROFILES), default="laptop")
    p.add_argument("--gpus", nargs="+", default=["0"], help="one worker per listed GPU id")
    p.add_argument("--deadline-hours", type=float, default=None, help="stop starting/continuing runs after this many hours")
    p.add_argument("--only", nargs="+", default=None, help="run just these names (or prefixes)")
    p.add_argument("--groups", nargs="+", default=None, choices=[*PAPER_GROUPS, "finetune", "rooms"],
                   help="default: the paper's groups (2x2, capacity, ablation)")
    p.add_argument("--epochs", type=int, default=EPOCHS)
    p.add_argument("--list", action="store_true")
    p.add_argument("extra", nargs=argparse.REMAINDER, help="after --: passed to every training run (data paths etc.)")
    return p.parse_args()


def selected(args) -> list[str]:
    names = list(EXPERIMENTS)
    if args.groups or not args.only:
        names = [n for n in names if EXPERIMENTS[n][0] in (args.groups or PAPER_GROUPS)]
    if args.only:
        names = [n for n in names if any(n == o or n.startswith(o) for o in args.only)]
    return names


def import_runs(src: Path, dst: Path):
    for d in sorted(src.glob("*/")):
        target = dst / d.name
        if (target / "DONE").exists():
            continue
        src_epochs = epochs_done(d)
        if target.exists() and epochs_done(target) >= src_epochs:
            continue
        if target.exists():
            shutil.rmtree(target)
        shutil.copytree(d, target, ignore=shutil.ignore_patterns(".lock"))
        print(f"imported {d.name} ({src_epochs} epochs)")


def epochs_for(name: str, args) -> int:
    """Epochs this run trains for: its own --epochs if the table sets one, else the shared value."""
    extra = EXPERIMENTS[name][2]
    return int(extra[extra.index("--epochs") + 1]) if "--epochs" in extra else args.epochs


def epochs_done(run: Path) -> int:
    log = run / "log.csv"
    if not log.exists():
        return 0
    lines = [l for l in log.read_text().splitlines()[1:] if l.strip()]
    return len(lines)


def worker(gpu: str, queue: list[str], lock: threading.Lock, args, t0: float, results: dict):
    while True:
        with lock:
            if not queue:
                return
            name = queue.pop(0)
        run = args.runs_dir / name
        run.mkdir(parents=True, exist_ok=True)
        if (run / "DONE").exists():
            results[name] = "done earlier"
            continue
        try:
            (run / ".lock").mkdir()
        except FileExistsError:
            results[name] = "locked by another worker"
            continue
        try:
            cmd = [sys.executable, "-m", "src.train_v2", "--epochs", str(args.epochs),
                   "--checkpoint-dir", str(run), *PROFILES[args.profile], *EXPERIMENTS[name][2]]
            if (run / "last.pt").exists():
                cmd += ["--resume", str(run / "last.pt")]
            if args.deadline_hours:
                left = args.deadline_hours * 60 - (time.time() - t0) / 60
                if left < 20:
                    results[name] = "skipped: out of time"
                    with lock:
                        queue.clear()
                    return
                cmd += ["--stop-after-minutes", f"{left - 5:.0f}"]
            cmd += args.extra
            env = {**os.environ, "CUDA_VISIBLE_DEVICES": gpu, "PYTHONUNBUFFERED": "1"}
            print(f"[gpu {gpu}] start {name} (epochs done: {epochs_done(run)})", flush=True)
            with (run / "train.log").open("a", encoding="utf-8") as log:
                log.write(f"\n$ {' '.join(cmd)}\n")
                log.flush()
                rc = subprocess.call(cmd, stdout=log, stderr=subprocess.STDOUT, env=env)
            status = {0: "finished", 3: "paused (time budget)"}.get(rc, f"failed (exit {rc}, see train.log)")
            results[name] = status
            print(f"[gpu {gpu}] {name}: {status} ({epochs_done(run)}/{epochs_for(name, args)} epochs)", flush=True)
            if rc == 3:
                with lock:
                    queue.clear()
                return
        finally:
            shutil.rmtree(run / ".lock", ignore_errors=True)


def main():
    args = parse_args()
    if args.extra and args.extra[0] == "--":
        args.extra = args.extra[1:]
    names = selected(args)
    if args.list:
        for n in names:
            g, d, e = EXPERIMENTS[n]
            run = args.runs_dir / n
            state = "DONE" if (run / "DONE").exists() else f"{epochs_done(run)}/{epochs_for(n, args)}"
            print(f"{n:24s} {g:9s} {state:6s} {d}")
        return
    args.runs_dir.mkdir(parents=True, exist_ok=True)
    if args.import_from:
        import_runs(args.import_from, args.runs_dir)
    for n in names:  # clear stale locks from a killed session
        shutil.rmtree(args.runs_dir / n / ".lock", ignore_errors=True)
    queue = [n for n in names if not (args.runs_dir / n / "DONE").exists()]
    print(f"{len(queue)} runs to do on GPU(s) {', '.join(args.gpus)}: {', '.join(queue)}", flush=True)
    lock, results, t0 = threading.Lock(), {}, time.time()
    threads = [threading.Thread(target=worker, args=(g, queue, lock, args, t0, results)) for g in args.gpus]
    for i, t in enumerate(threads):
        t.start()
        if i == 0 and len(threads) > 1:
            time.sleep(20)  # stagger start-up so both runs don't read the dataset at once
    for t in threads:
        t.join()
    print("\nSummary:")
    for n in names:
        run = args.runs_dir / n
        print(f"  {n:24s} {results.get(n, 'not started'):28s} {epochs_done(run)}/{epochs_for(n, args)} epochs")
    left = [n for n in names if not (args.runs_dir / n / "DONE").exists()]
    print(f"\n{len(left)} runs left" + (": " + ", ".join(left) if left else ". All done."))


if __name__ == "__main__":
    main()
