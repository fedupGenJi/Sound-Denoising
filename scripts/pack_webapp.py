"""Collect everything the hosted web app needs in one folder (deploy/): code, page, Dockerfile and the two models.

    python -m scripts.pack_webapp                  take the models from the training checkpoints
    python -m scripts.pack_webapp --keep-models    use webapp/models/ as it is

The models are saved without optimizer state, about 3 MB each. The folder can be built with Docker as it is.
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

CODE = ["src/__init__.py", "src/auto.py", "src/enhance.py", "src/media.py", "src/model.py", "src/model_v2.py", "src/models.py",
        "src/steady_cleanup.py", "webapp/__init__.py", "webapp/server.py"]


def slim(src: Path, dst: Path) -> None:
    import torch  # not needed with --keep-models

    ckpt = torch.load(src, map_location="cpu", weights_only=False)
    dst.parent.mkdir(parents=True, exist_ok=True)
    torch.save({k: ckpt[k] for k in ("model_type", "model_kwargs", "model")}, dst)
    print(f"{dst}: {dst.stat().st_size / 1e6:.1f} MB (from {src})")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--standard", type=Path, default=Path("checkpoints_v2q/best.pt"))
    ap.add_argument("--room", type=Path, default=Path("kaggle_results_3.0/runs/Q_room_echo_s1/best.pt"))
    ap.add_argument("--out", type=Path, default=Path("deploy"))
    ap.add_argument("--keep-models", action="store_true", help="do not read the training checkpoints")
    args = ap.parse_args()
    for name in () if args.keep_models else ("standard", "room"):
        slim(getattr(args, name), Path("webapp/models") / f"{name}.pt")
    for part in ("src", "webapp"):  # only what this script writes; anything else in the folder stays
        shutil.rmtree(args.out / part, ignore_errors=True)
    for f in CODE:
        if Path(f).exists():
            (args.out / f).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(f, args.out / f)
    for d in ("static", "models"):
        shutil.copytree(Path("webapp") / d, args.out / "webapp" / d)
    for f in ("Dockerfile", "requirements.txt"):
        shutil.copy2(Path("webapp") / f, args.out / f)
    size = sum(f.stat().st_size for f in args.out.rglob("*") if f.is_file() and ".git" not in f.parts)
    print(f"{args.out}/ is ready: {size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
