"""Paper evaluation: every model on the same material, per-utterance results cached on disk.

Suites (all from the VoiceBank-DEMAND test set: speakers and noise types unseen in training):
  standard    the original noisy test files, all 824: PESQ (wide-band), CSIG, CBAK, COVL, SSNR, STOI, SI-SDR
  conditions  steady and burst noise at 0 and 5 dB SNR, all 824: SI-SDR, STOI, PESQ, leftover noise in pauses
  esc50       real sudden sounds (ESC-50 events, scripts/build_esc50_set.py) at 0 and 5 dB SNR, all 824
  room        the same speech in simulated rooms (reference = speech in the room): no noise, steady noise at 5 and 15 dB,
              burst noise at 5 dB, all 824. Phase B; not in the default suites
  sweep       steady and burst noise at -5, 0, 5, 10, 15, 20 dB on the first --n-sweep utterances (--sweep-models only)

    python -m scripts.evaluate --model v1=checkpoints/best.pt --model v2=checkpoints_v2/best.pt --runs-dir runs \
        --sweep-models v1 v2 A_v1_static_s1 D_dpcrn_dynamic_s1 --out eval --workers 4
    python -m scripts.evaluate --check-noisy        # noisy input only, compared with the published "Noisy" row

Results: <out>/per_utt/<suite>/<condition>/<system>.csv (one row per utterance). Finished files are skipped, so a
crashed or time-limited run continues where it stopped. scripts/paper_tables.py turns them into tables and figures.
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from src.dataset import build_eval_set, load_ids
from src.metrics import _pystoi, composite, have_pesq, pause_speech_stats, pesq_wb, si_sdr, stoi

PUBLISHED_NOISY = {"pesq": 1.97, "csig": 3.35, "cbak": 2.44, "covl": 2.63, "ssnr": 1.68, "stoi": 0.92}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", action="append", default=[], help="name=checkpoint, repeatable")
    p.add_argument("--runs-dir", type=Path, default=None, help="add <runs-dir>/<name>/best.pt for every finished run")
    p.add_argument("--suites", nargs="+", default=["standard", "conditions", "esc50", "sweep"])
    p.add_argument("--sweep-models", nargs="*", default=["v1", "v2"])
    p.add_argument("--sweep-snrs", type=float, nargs="+", default=[-5, 0, 5, 10, 15, 20])
    p.add_argument("--n-sweep", type=int, default=200)
    p.add_argument("--n", type=int, default=None, help="limit utterances per condition (smoke tests)")
    p.add_argument("--manifest", type=Path, default=Path("data/manifests/test_ids.txt"))
    p.add_argument("--clean-dir", type=Path, default=Path("data_16k/test/clean"))
    p.add_argument("--noisy-dir", type=Path, default=Path("data_16k/test/noisy"))
    p.add_argument("--esc50-dir", type=Path, default=Path("data_16k/esc50_test"))
    p.add_argument("--out", type=Path, default=Path("eval"))
    p.add_argument("--workers", type=int, default=2, help="processes computing metrics")
    p.add_argument("--check-noisy", action="store_true")
    p.add_argument("--deadline-hours", type=float, default=None,
                   help="stop cleanly (exit code 3) before starting a file once this much time has passed; rerun to resume")
    return p.parse_args()


# ---------------------------------------------------------------- metrics (run in worker processes)
def score(kind: str, clean: np.ndarray, noisy: np.ndarray, est: np.ndarray) -> dict:
    n = min(len(clean), len(est))
    clean, noisy, est = clean[:n], noisy[:n], est[:n]
    m = {"si_sdr": si_sdr(est, clean), "stoi": stoi(clean, est)}
    if kind == "full":
        m.update(composite(clean, est))
    else:
        m["pesq"] = pesq_wb(clean, est)
    ps = pause_speech_stats(clean, noisy, est)
    m.update({k: ps[k] for k in ("nr_pause_db", "peak_pause_dbfs", "speech_level_db")})
    return m


# ---------------------------------------------------------------- material
def esc50_items(root: Path, snr: float, n: int | None) -> list[dict]:
    rows = list(csv.DictReader((root / "manifest.csv").open()))
    rows = [r for r in rows if float(r["snr"]) == snr][:n]
    items = []
    for r in rows:
        clean, _ = sf.read(root / r["clean"], dtype="float32")
        noisy, _ = sf.read(root / r["noisy"], dtype="float32")
        items.append({"utt_id": r["utt_id"], "clean": clean, "noisy": noisy})
    return items


def plan(args) -> list[tuple[str, str, callable, str, list[str] | None]]:
    """(suite, condition label, item builder, metric kind, systems restriction)."""
    ids = load_ids(args.manifest)
    sweep_ids = ids[: args.n_sweep]
    if args.n:
        ids, sweep_ids = ids[: args.n], sweep_ids[: args.n]
    mk = lambda cond, snr, use_ids: (lambda: build_eval_set(use_ids, args.clean_dir, args.noisy_dir, cond, snr, seed=2026))
    jobs = []
    if "standard" in args.suites:
        jobs.append(("standard", "original", mk("original", None, ids), "full", None))
    if "conditions" in args.suites:
        for snr in (0.0, 5.0):
            for cond in ("constant", "burst"):
                jobs.append(("conditions", f"{cond}@{snr:g}dB", mk(cond, snr, ids), "basic", None))
    if "room" in args.suites:
        jobs.append(("room", "room_quiet", mk("room_quiet", None, ids), "basic", None))
        for cond, snr in (("room_constant", 5.0), ("room_constant", 15.0), ("room_burst", 5.0)):
            jobs.append(("room", f"{cond}@{snr:g}dB", mk(cond, snr, ids), "basic", None))
    if "esc50" in args.suites:
        if (args.esc50_dir / "manifest.csv").exists():
            for snr in (0.0, 5.0):
                jobs.append(("esc50", f"esc50@{snr:g}dB", (lambda s=snr: esc50_items(args.esc50_dir, s, args.n)), "basic", None))
        else:
            print(f"esc50 suite skipped: {args.esc50_dir / 'manifest.csv'} not found (run scripts/build_esc50_set.py)")
    if "sweep" in args.suites:
        for snr in args.sweep_snrs:
            for cond in ("constant", "burst"):
                jobs.append(("sweep", f"{cond}@{snr:g}dB", mk(cond, snr, sweep_ids), "basic", ["noisy", *args.sweep_models]))
    return jobs


def write_rows(path: Path, rows: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


def main():
    import sys
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")  # Windows consoles cannot print some symbols
    args = parse_args()
    from src.enhance import load_enhancer

    systems: dict[str, Path | None] = {"noisy": None}
    if not args.check_noisy:
        for s in args.model:
            k, v = s.split("=", 1)
            systems[k] = Path(v)
        if args.runs_dir:
            for run in sorted(args.runs_dir.glob("*/")):
                if (run / "DONE").exists() and (run / "best.pt").exists():
                    systems[run.name] = run / "best.pt"
                elif (run / "best.pt").exists():
                    print(f"note: {run.name} is not finished; evaluating its current best.pt is skipped")
    else:
        args.suites = ["standard"]

    args.out.mkdir(parents=True, exist_ok=True)
    meta = {"stoi": "pystoi" if _pystoi else "own re-implementation (src/metrics.py)", "pesq": have_pesq(),
            "systems": {k: str(v) for k, v in systems.items()}, "torch": torch.__version__,
            "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"}
    if not args.check_noisy:
        (args.out / "meta.json").write_text(json.dumps(meta, indent=2))
    if not have_pesq():
        print("WARNING: `pesq` is not installed: PESQ, CSIG, CBAK and COVL will be empty. pip install pesq (Linux/Kaggle).")
    print(f"systems: {', '.join(systems)} | STOI: {meta['stoi']} | PESQ: {meta['pesq']}")

    loaded: dict[str, object] = {}
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for suite, label, build, kind, only in plan(args):
            todo = [s for s in systems if (only is None or s in only)
                    and not (args.out / "per_utt" / suite / label / f"{s}.csv").exists()]
            if not todo:
                continue
            items = build()
            for s in todo:
                if args.deadline_hours is not None and time.time() - t0 > args.deadline_hours * 3600:
                    print(f"time budget of {args.deadline_hours:.2f} h used; stopping. Rerun to continue.", flush=True)
                    raise SystemExit(3)
                if s != "noisy" and s not in loaded:
                    loaded[s] = load_enhancer(systems[s], name=s)
                futures = []
                for it in items:
                    est = it["noisy"] if s == "noisy" else loaded[s](it["noisy"])
                    futures.append((it["utt_id"], pool.submit(score, kind, it["clean"], it["noisy"], est)))
                rows = [{"utt_id": u, **f.result()} for u, f in futures]
                write_rows(args.out / "per_utt" / suite / label / f"{s}.csv", rows)
                print(f"{suite:10s} {label:14s} {s:22s} n={len(rows):4d}  SI-SDR {np.nanmean([r['si_sdr'] for r in rows]):6.2f}"
                      f"  STOI {np.nanmean([r['stoi'] for r in rows]):.3f}"
                      + (f"  PESQ {np.nanmean([r['pesq'] for r in rows if r['pesq'] is not None]):.3f}" if have_pesq() else "")
                      + f"  ({(time.time() - t0) / 60:.1f} min)", flush=True)
            del items

    if args.check_noisy:
        rows = list(csv.DictReader((args.out / "per_utt" / "standard" / "original" / "noisy.csv").open()))
        print("\nNoisy input vs published VoiceBank-DEMAND 'Noisy' row:")
        for k, ref in PUBLISHED_NOISY.items():
            vals = [float(r[k]) for r in rows if r.get(k) not in (None, "", "None")]
            print(f"  {k:5s} ours {np.mean(vals):.3f}   published {ref}" if vals else f"  {k:5s} (not computed)")


if __name__ == "__main__":
    main()
