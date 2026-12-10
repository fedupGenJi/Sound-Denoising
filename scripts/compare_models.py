"""Side-by-side benchmark: unprocessed vs v1 vs v2 on constant and burst (non-constant) noise.

Test material is built from the VoiceBank-DEMAND test set (unseen speakers, unseen noise types):
  original      the dataset's own noisy files
  constant@S    clean speech + a recorded noise track, unchanged, at S dB SNR
  burst@S       the SAME speech + the SAME noise track turned into bursts and clicks, at the SAME S dB SNR
So any gap between constant@S and burst@S comes only from the noise changing over time.

Outputs (default outputs/benchmark/):
  per_utterance.csv, summary.csv, summary.md   numbers for every model and condition
  metrics_by_condition.png                      SI-SDR / STOI / noise left in pauses, grouped bars
  example_burst.png + examples/*.wav            one burst clip: noisy, v1, v2, clean
  real_recordings.png + real/*.wav              your own testaudio files through each model

Usage (from repository root):
  python -m scripts.compare_models                                   # v1 vs v2 (if checkpoints_v2/best.pt exists)
  python -m scripts.compare_models --model v1=checkpoints/best.pt --n 100
"""
from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import csv
import soundfile as sf
import torch
from scipy.signal import resample_poly

from src.dataset import build_eval_set, load_ids
from src.enhance import load_enhancer
from src.metrics import all_metrics, have_pesq

COLORS = {"noisy": "#9AA5B1", "v1": "#D08C3A", "v2": "#2F6FA8"}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", action="append", default=None, help="name=path, repeatable")
    p.add_argument("--manifest", type=Path, default=Path("data/manifests/test_ids.txt"))
    p.add_argument("--clean-dir", type=Path, default=Path("data_16k/test/clean"))
    p.add_argument("--noisy-dir", type=Path, default=Path("data_16k/test/noisy"))
    p.add_argument("--n", type=int, default=200, help="utterances per condition")
    p.add_argument("--snrs", type=float, nargs="+", default=[0.0, 5.0])
    p.add_argument("--real-dir", type=Path, default=Path("testaudio"))
    p.add_argument("--out", type=Path, default=Path("outputs/benchmark"))
    p.add_argument("--cpu-threads", type=int, default=4)
    p.add_argument("--throttle-ms", type=float, default=10.0, help="pause between clips to keep load low")
    return p.parse_args()


def default_models():
    m = {"v1": Path("checkpoints/best.pt")}
    if Path("checkpoints_v2/best.pt").exists():
        m["v2"] = Path("checkpoints_v2/best.pt")
    return m


def load_mono_16k(path: Path) -> np.ndarray:
    x, sr = sf.read(path, dtype="float32", always_2d=False)
    if x.ndim > 1:
        x = x.mean(axis=1)
    if sr != 16000:
        g = math.gcd(sr, 16000)
        x = resample_poly(x, 16000 // g, sr // g).astype(np.float32)
    return x


def write_csv(path: Path, rows: list[dict]):
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def frame_db(x, frame=320, hop=160):
    n = 1 + max(0, len(x) - frame) // hop
    idx = np.arange(frame)[None, :] + hop * np.arange(n)[:, None]
    return 10 * np.log10(np.mean(np.asarray(x, np.float64)[idx] ** 2, axis=1) + 1e-12)


def spec_img(ax, x, title):
    ax.specgram(x, NFFT=512, Fs=16000, noverlap=384, cmap="magma", vmin=-130, vmax=-30)
    ax.set_title(title, fontsize=9, loc="left")
    ax.set_ylabel("Hz", fontsize=8)
    ax.tick_params(labelsize=7)


def main():
    args = parse_args()
    torch.set_num_threads(args.cpu_threads)
    models = {k: Path(v) for k, v in (s.split("=", 1) for s in args.model)} if args.model else default_models()
    enh = {name: load_enhancer(path, name=name) for name, path in models.items()}
    out = args.out
    (out / "examples").mkdir(parents=True, exist_ok=True)

    ids = load_ids(args.manifest)[: args.n]
    conditions = [("original", None)] + [(c, s) for s in args.snrs for c in ("constant", "burst")]
    rows = []
    example = None
    t0 = time.time()
    for cond, snr in conditions:
        label = cond if snr is None else f"{cond}@{snr:g}dB"
        items = build_eval_set(ids, args.clean_dir, args.noisy_dir, cond, snr, seed=2026)
        for i, it in enumerate(items):
            clean, noisy = it["clean"], it["noisy"]
            outs = {"noisy": noisy}
            for name, e in enh.items():
                outs[name] = e(noisy)[: len(clean)]
            for name, y in outs.items():
                m = all_metrics(clean, noisy, y)
                rows.append({"condition": label, "kind": cond, "snr": snr, "utt_id": it["utt_id"], "system": name, **m})
            if cond == "burst" and snr == min(args.snrs) and example is None and 2.5 < len(clean) / 16000 < 5:
                example = (it["utt_id"], label, clean, outs)
            if args.throttle_ms:
                time.sleep(args.throttle_ms / 1000)
        print(f"{label:16s} done ({time.time() - t0:.0f} s)", flush=True)

    write_csv(out / "per_utterance.csv", rows)
    metric_cols = [c for c in ["pesq", "stoi", "si_sdr", "nr_pause_db", "peak_pause_dbfs", "speech_level_db"] if c in rows[0]]
    order = [c if s is None else f"{c}@{s:g}dB" for c, s in conditions]
    summ = {}
    for cond in order:
        for sysname in ["noisy", *enh]:
            sel = [r for r in rows if r["condition"] == cond and r["system"] == sysname]
            summ[(cond, sysname)] = {c: float(np.nanmean([np.nan if r[c] is None else r[c] for r in sel])) for c in metric_cols}
    write_csv(out / "summary.csv", [{"condition": k[0], "system": k[1], **v} for k, v in summ.items()])

    # ---- markdown summary
    lines = ["# Benchmark: constant vs burst noise", "",
             f"{len(ids)} VoiceBank-DEMAND test utterances per condition (unseen speakers and noise types). "
             f"Models: " + ", ".join(f"{k} = `{v}`" for k, v in models.items()) + ".", "",
             "| Condition | System | " + " | ".join(metric_cols) + " |",
             "|---|---|" + "---|" * len(metric_cols)]
    for (cond, sysname), r in summ.items():
        lines.append(f"| {cond} | {sysname} | " + " | ".join(f"{r[c]:.3f}" if c in ("stoi", "pesq") else f"{r[c]:.2f}" for c in metric_cols) + " |")
    lines += ["", "## Constant-vs-burst gap (SI-SDR, dB; smaller = handles spikes as well as steady noise)", "",
              "| SNR | " + " | ".join(enh) + " |", "|---|" + "---|" * len(enh)]
    for s in args.snrs:
        gaps = [summ[(f"constant@{s:g}dB", n)]["si_sdr"] - summ[(f"burst@{s:g}dB", n)]["si_sdr"] for n in enh]
        lines.append(f"| {s:g} dB | " + " | ".join(f"{g:.2f}" for g in gaps) + " |")
    lines += ["", "Metric guide: pesq 1-4.6 (perceived quality), stoi 0-1 (intelligibility), si_sdr dB (overall fidelity), "
              "nr_pause_db = noise removed between words (higher = quieter pauses), peak_pause_dbfs = loudest leftover "
              "noise between words (lower = fewer audible spikes), speech_level_db = speech kept (0 = intact)."]
    if not have_pesq():
        lines.append("PESQ not shown: `pip install pesq` to add it.")
    (out / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))

    # ---- grouped bar chart
    systems = ["noisy", *enh]
    panels = [("si_sdr", "SI-SDR (dB) ↑"), ("stoi", "STOI ↑"), ("nr_pause_db", "Noise removed in pauses (dB) ↑"),
              ("peak_pause_dbfs", "Loudest leftover noise in pauses (dBFS) ↓")]
    fig, axes = plt.subplots(len(panels), 1, figsize=(10, 2.6 * len(panels)), constrained_layout=True)
    x = np.arange(len(order))
    w = 0.8 / len(systems)
    for ax, (col, title) in zip(axes, panels):
        for j, s in enumerate(systems):
            vals = [summ[(c, s)][col] for c in order]
            if col == "nr_pause_db" and s == "noisy":
                continue
            ax.bar(x + (j - (len(systems) - 1) / 2) * w, vals, w * 0.92, label=s, color=COLORS.get(s, None))
        ax.set_xticks(x, order, fontsize=8)
        ax.set_title(title, fontsize=10, loc="left")
        ax.grid(axis="y", alpha=0.3)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(ncol=len(systems), fontsize=8, frameon=False, loc="upper right")
    fig.savefig(out / "metrics_by_condition.png", dpi=160)
    plt.close(fig)

    # ---- example burst clip
    if example:
        uid, label, clean, outs = example
        panels = [("noisy", outs["noisy"]), *[(n, outs[n]) for n in enh], ("clean", clean)]
        fig, axes = plt.subplots(len(panels), 1, figsize=(10, 2.0 * len(panels)), sharex=True, constrained_layout=True)
        for ax, (n, y) in zip(axes, panels):
            spec_img(ax, y, f"{n}  ({uid}, {label})")
            sf.write(out / "examples" / f"{uid}_{label}_{n}.wav", y, 16000)
        axes[-1].set_xlabel("Time (s)")
        fig.savefig(out / "example_burst.png", dpi=150)
        plt.close(fig)

    # ---- your own recordings (no aligned clean reference: report level statistics + spectrograms)
    real = sorted(p for p in args.real_dir.glob("*.wav")) if args.real_dir.exists() else []
    real = [p for p in real if "clean" not in p.stem.lower()]
    if real:
        (out / "real").mkdir(exist_ok=True)
        rows_r = []
        fig, axes = plt.subplots(len(real), 1 + len(enh), figsize=(4.2 * (1 + len(enh)), 2.6 * len(real)),
                                 squeeze=False, constrained_layout=True)
        for r, path in enumerate(real):
            x = load_mono_16k(path)
            outs = {"noisy": x, **{n: e(x) for n, e in enh.items()}}
            for c, (n, y) in enumerate(outs.items()):
                db = frame_db(y)
                rows_r.append({"file": path.name, "system": n, "noise_floor_db (p10)": np.percentile(db, 10),
                               "speech_level_db (p95)": np.percentile(db, 95),
                               "contrast_db": np.percentile(db, 95) - np.percentile(db, 10)})
                spec_img(axes[r, c], y, f"{path.stem} — {n}")
                if n != "noisy":
                    sf.write(out / "real" / f"{path.stem}_{n}.wav", y, 16000)
        fig.savefig(out / "real_recordings.png", dpi=130)
        plt.close(fig)
        write_csv(out / "real_recordings.csv", rows_r)
        print("\nYour recordings (no clean reference; higher contrast = speech stands out more from the leftover noise):")
        for r_ in rows_r:
            print(f"  {r_['file']:22s} {r_['system']:6s} floor {r_['noise_floor_db (p10)']:7.1f} dB  "
                  f"speech {r_['speech_level_db (p95)']:7.1f} dB  contrast {r_['contrast_db']:5.1f} dB")


if __name__ == "__main__":
    main()
