"""One-command Kaggle session: set up, train the experiment queue, then evaluate when every run is finished.

In a Kaggle notebook (GPU T4 x2 or P100, Internet on), one cell:

    !git clone -q https://github.com/fedupGenJi/Sound-Denoising.git /kaggle/working/Sound-Denoising
    !cd /kaggle/working/Sound-Denoising && python kaggle/run_on_kaggle.py --data /kaggle/input/<your-dataset>

Use "Save Version -> Save & Run All (Commit)" so it runs in the background for up to 12 hours. For the next
session, add the previous version's output as an input and pass it with --prev:

    !cd /kaggle/working/Sound-Denoising && python kaggle/run_on_kaggle.py --data /kaggle/input/<your-dataset> \
        --prev /kaggle/input/<previous-notebook-output>

Phase B fine-tunes of v2 (quieter pauses; needs no --prev; about 1.5 h of training on T4 x2, then evaluation):

    !cd /kaggle/working/Sound-Denoising && python kaggle/run_on_kaggle.py --data /kaggle/input/<your-dataset> --groups finetune

Phase B rooms and steady noise: as above with --groups rooms, and with the output of the finetune notebook added as a
second input, because these runs start from its P_ft_asym10_s1 model. --data /kaggle/input searches both.

Everything that matters is written to /kaggle/working/{runs,eval}: unfinished runs resume, finished ones are
skipped, and evaluation results already computed are reused.
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))  # so `scripts.*` imports work when run as kaggle/run_on_kaggle.py
WORK = Path("/kaggle/working")


def sh(cmd: list[str], **kw):
    print("$ " + " ".join(map(str, cmd)), flush=True)
    return subprocess.call([str(c) for c in cmd], cwd=REPO, **kw)


def find(root: Path, name: str) -> Path | None:
    for depth in range(6):
        for p in root.glob("/".join(["*"] * depth + [name])):
            return p
    return None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, required=True, help="Kaggle dataset folder containing data_16k/ and checkpoints")
    p.add_argument("--prev", type=Path, default=None, help="previous session's output (contains runs/ and eval/)")
    p.add_argument("--hours", type=float, default=11.3, help="session budget; Kaggle stops at 12 h")
    p.add_argument("--stage", choices=["all", "train", "eval"], default="all")
    p.add_argument("--eval-workers", type=int, default=4)
    p.add_argument("--groups", nargs="+", default=["2x2", "capacity", "ablation"], help="experiment groups; Phase B: finetune or rooms")
    a = p.parse_args()
    t0 = time.time()

    sh([sys.executable, "-m", "pip", "install", "-q", "pesq", "pystoi"])
    data16 = find(a.data, "data_16k")
    if data16 is None:
        raise SystemExit(f"data_16k not found under {a.data}")
    link = REPO / "data_16k"
    if not link.exists():
        link.symlink_to(data16, target_is_directory=True)
    for rel in ("checkpoints/best.pt", "checkpoints_v2/best.pt"):
        src = find(a.data, rel.split("/")[0])
        dst = REPO / rel
        if src is not None and (src / "best.pt").exists() and not dst.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(src / "best.pt", dst)
    rooms = a.groups == ["rooms"]
    quiet = REPO / "checkpoints_v2q" / "best.pt"  # the weight-10 model
    if rooms and not quiet.exists():
        src = next((d / "best.pt" for n in ("checkpoints_v2q", "P_ft_asym10_s1") if (d := find(a.data, n)) and (d / "best.pt").exists()), None)
        if src is None:
            raise SystemExit(f"P_ft_asym10_s1/best.pt not found under {a.data}: add the finetune notebook's output as an input")
        quiet.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(src, quiet)
        print(f"starting model: {src}", flush=True)
    runs, ev = WORK / "runs", WORK / "eval"
    if a.prev:
        prev_runs = find(a.prev, "runs")
        prev_eval = find(a.prev, "eval")
        if prev_eval is not None and not ev.exists():
            shutil.copytree(prev_eval, ev)
            print(f"reused evaluation results from {prev_eval}")
    else:
        prev_runs = None

    import torch

    gpus = [str(i) for i in range(torch.cuda.device_count())] or ["0"]
    print(f"GPUs: {[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]}", flush=True)

    if a.stage in ("all", "train"):
        left_h = a.hours - (time.time() - t0) / 3600
        cmd = [sys.executable, "-m", "scripts.run_experiments", "--profile", "kaggle", "--runs-dir", runs,
               "--groups", *a.groups, "--gpus", *gpus, "--deadline-hours", f"{left_h:.2f}"]
        if prev_runs is not None:
            cmd += ["--import-from", prev_runs]
        sh(cmd)
        sh([sys.executable, "-m", "scripts.run_experiments", "--groups", *a.groups, "--runs-dir", runs, "--list"])

    if a.stage == "train":
        return
    from scripts.run_experiments import EXPERIMENTS

    unfinished = [n for n, e in EXPERIMENTS.items() if e[0] in a.groups and not (runs / n / "DONE").exists()]
    if unfinished and a.stage == "all":
        print(f"\n{len(unfinished)} runs unfinished; evaluation waits for the next session. Output saved in {WORK}.")
        return
    finetune = a.groups == ["finetune"]
    suites = ["standard", "conditions", "esc50"] + (["room"] if rooms else [] if finetune else ["sweep"])
    sweep = ["v1", "v2", "A_v1_static_s1", "D_dpcrn_dynamic_s1"]
    # Evaluation has its own budget: Kaggle kills the session at 12 h, and a killed session can lose its output.
    left_h = a.hours - (time.time() - t0) / 3600 - 0.25
    if left_h < 0.5:
        print(f"\nNot enough time left for evaluation; it starts in the next session. Output saved in {WORK}.")
        return
    code = sh([sys.executable, "-m", "scripts.evaluate", "--model", "v1=checkpoints/best.pt", "--model", "v2=checkpoints_v2/best.pt",
               *(["--model", f"v2_quiet={quiet}"] if rooms else []), "--runs-dir", runs, "--suites", *suites, "--sweep-models", *sweep, "--out", ev, "--workers", str(a.eval_workers),
               "--deadline-hours", f"{left_h:.2f}"])
    if code != 0:
        print(f"\nEvaluation stopped (exit {code}); the next session (with --prev) continues it. Output saved in {WORK}.")
        return
    if finetune or rooms:
        kind = "room" if rooms else "finetune"
        sh([sys.executable, "-m", f"scripts.{kind}_summary", "--runs-dir", runs, "--eval", ev, "--out", ev / f"{kind}.md"])
        print(f"\nDone. Summary: {ev / f'{kind}.md'}")
        return
    sh([sys.executable, "-m", "scripts.evaluate", "--check-noisy", "--out", ev])
    sh([sys.executable, "-m", "scripts.paper_tables", "--eval", ev])
    sh([sys.executable, "-m", "scripts.efficiency", "--model", "v1=checkpoints/best.pt", "--model", "v2=checkpoints_v2/best.pt",
        "--runs-dir", runs, "--out", ev / "tables" / "efficiency.md"])
    print(f"\nDone. Tables and figures: {ev / 'tables'}")


if __name__ == "__main__":
    os.environ.setdefault("PYTHONUNBUFFERED", "1")
    main()
