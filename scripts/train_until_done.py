"""Keep v2 training going on an unstable machine: rerun src.train_v2 with --resume after every crash.

Each crash loses at most the epoch in progress (~3-5 min). Stops when the target epoch is saved,
or after --max-restarts crashes in a row without finishing a new epoch.

    python -m scripts.train_until_done --epochs 60
    python -m scripts.train_until_done --epochs 60 -- --num-workers 0      # extra args go to train_v2
"""
from __future__ import annotations

import argparse
import csv
import subprocess
import sys
import time
from pathlib import Path


def last_saved_epoch(ckpt_dir: Path) -> int:
    log = ckpt_dir / "log.csv"
    if not (ckpt_dir / "last.pt").exists() or not log.exists():
        return 0
    with log.open(newline="") as f:
        rows = list(csv.DictReader(f))
    return int(rows[-1]["epoch"]) if rows else 0


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--checkpoint-dir", type=Path, default=Path("checkpoints_v2"))
    p.add_argument("--max-restarts", type=int, default=5, help="give up after this many crashes with no progress")
    p.add_argument("--wait", type=float, default=15.0, help="seconds to wait before restarting")
    args, extra = p.parse_known_args()
    extra = [a for a in extra if a != "--"]

    stalled = 0
    while True:
        done = last_saved_epoch(args.checkpoint_dir)
        if done >= args.epochs:
            print(f"[train_until_done] all {args.epochs} epochs finished.")
            return
        cmd = [sys.executable, "-u", "-m", "src.train_v2", "--epochs", str(args.epochs),
               "--checkpoint-dir", str(args.checkpoint_dir), *extra]
        if done > 0:
            cmd += ["--resume", str(args.checkpoint_dir / "last.pt")]
        print(f"[train_until_done] starting at epoch {done + 1}: {' '.join(cmd[2:])}", flush=True)
        code = subprocess.call(cmd)

        after = last_saved_epoch(args.checkpoint_dir)
        if after >= args.epochs:
            continue
        stalled = 0 if after > done else stalled + 1
        print(f"[train_until_done] training exited with code {code} after epoch {after}; "
              f"restart {stalled}/{args.max_restarts} without progress", flush=True)
        if stalled >= args.max_restarts:
            print("[train_until_done] too many crashes without progress, stopping.")
            sys.exit(1)
        time.sleep(args.wait)


if __name__ == "__main__":
    main()
