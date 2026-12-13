"""v1 vs v2 comparison figures from scripts/compare_models.py outputs -> outputs/figures/.

    python -m scripts.plot_comparison --test outputs/benchmark_test --val outputs/benchmark_val
"""
from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

GRAY, ORANGE, BLUE = "#9c9c9c", "#f47230", "#257de0"
COL = {"noisy": GRAY, "v1": ORANGE, "v2": BLUE}
NAME = {"noisy": "Noisy input", "v1": "v1", "v2": "v2"}
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.family": "Segoe UI", "font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.titlesize": 10, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 0.6,
})


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def summary(path: Path) -> dict:
    out = {}
    for r in read_csv(path / "summary.csv"):
        out[(r["condition"], r["system"])] = {k: float(v) for k, v in r.items() if k not in ("condition", "system")}
    return out


def conditions(s: dict) -> list[str]:
    seen = []
    for c, _ in s:
        if c not in seen:
            seen.append(c)
    return seen


def pretty(c: str) -> str:
    return c.replace("constant@", "steady ").replace("burst@", "burst ").replace("dB", " dB").replace("original", "original")


def grouped_bars(ax, s, conds, metric, systems, fmt="{:.1f}"):
    x = np.arange(len(conds))
    w = 0.8 / len(systems)
    for j, sysn in enumerate(systems):
        vals = [s[(c, sysn)][metric] for c in conds]
        xs = x + (j - (len(systems) - 1) / 2) * w
        bars = ax.bar(xs, vals, w - 0.03, color=COL[sysn], label=NAME[sysn])
        for b, v in zip(bars, vals):
            ax.annotate(fmt.format(v).replace("-0.0", "0.0"), (b.get_x() + b.get_width() / 2, v), xytext=(0, 2 if v >= -0.05 else -9),
                        textcoords="offset points", ha="center", fontsize=7, color=INK)
    ax.set_xticks(x, [pretty(c) for c in conds])
    ax.axhline(0, color=MUTED, linewidth=0.8)


def fig_metrics(s, tag, out: Path, title_set: str):
    conds = conditions(s)
    panels = [("si_sdr", "SI-SDR (dB, higher is better)", ["noisy", "v1", "v2"], "{:.1f}"),
              ("stoi", "STOI intelligibility (higher is better)", ["noisy", "v1", "v2"], "{:.3f}"),
              ("nr_pause_db", "Noise removed between words (dB, higher is better)", ["v1", "v2"], "{:.1f}"),
              ("peak_pause_dbfs", "Loudest leftover noise between words (dBFS, lower is better)", ["noisy", "v1", "v2"], "{:.0f}")]
    fig, axes = plt.subplots(len(panels), 1, figsize=(9, 11), constrained_layout=True)
    for ax, (m, t, systems, fmt) in zip(axes, panels):
        ax.set_title(t)
        if m == "peak_pause_dbfs":  # dBFS has no meaningful zero baseline -> dots, not bars
            x = np.arange(len(conds))
            for j, sysn in enumerate(systems):
                xs = x + (j - 1) * 0.22
                vals = [s[(c, sysn)][m] for c in conds]
                ax.plot(xs, vals, "o", ms=8, color=COL[sysn], markeredgecolor="white", markeredgewidth=1.5)
                for xx, v in zip(xs, vals):
                    ax.annotate(f"{v:.0f}", (xx, v), xytext=(0, 8), textcoords="offset points", ha="center", fontsize=7.5, color=INK)
            ax.set_xticks(x, [pretty(c) for c in conds])
            lo = min(s[(c, k)][m] for c in conds for k in systems)
            hi = max(s[(c, k)][m] for c in conds for k in systems)
            ax.set_ylim(lo - 4, hi + 6)
            continue
        grouped_bars(ax, s, conds, m, systems, fmt)
        if m == "stoi":
            lo = min(s[(c, k)][m] for c in conds for k in systems)
            ax.set_ylim(lo - 0.04, 1.0)
            ax.axhline(lo - 0.04, color=MUTED, linewidth=0.8)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside upper right", ncol=3, frameon=False)
    fig.suptitle(f"v1 vs v2 on the {title_set}", x=0.01, ha="left", fontsize=11, fontweight="bold")
    fig.savefig(out / f"compare_{tag}_metrics.png", dpi=170)
    plt.close(fig)


def fig_gap(s_list, out: Path):
    """Steady vs burst SI-SDR for each model: the slope is how much it loses when the noise turns spiky."""
    fig, axes = plt.subplots(1, len(s_list), figsize=(4.6 * len(s_list), 4.2), constrained_layout=True, squeeze=False)
    for ax, (s, label) in zip(axes[0], s_list):
        snrs = sorted({c.split("@")[1] for c in conditions(s) if "@" in c}, key=lambda v: float(v.replace("dB", "")))
        for sysn in ["v1", "v2"]:
            for k, snr in enumerate(snrs):
                a, b = s[(f"constant@{snr}", sysn)]["si_sdr"], s[(f"burst@{snr}", sysn)]["si_sdr"]
                ls = "-" if k == len(snrs) - 1 else (0, (4, 3))
                ax.plot([0, 1], [a, b], color=COL[sysn], linewidth=2, linestyle=ls, marker="o", ms=6)
                ax.annotate(f"{sysn} @ {snr.replace('dB', ' dB')}: {b - a:+.1f} dB", (1, b), xytext=(8, 0),
                            textcoords="offset points", va="center", fontsize=8.5, color=INK)
        ax.set_xticks([0, 1], ["steady noise", "burst noise"])
        ax.set_xlim(-0.15, 1.9)
        ax.set_ylabel("SI-SDR (dB)")
        ax.set_title(label)
    fig.suptitle("What happens when the same noise turns spiky (same speech, noise recording and SNR)",
                 x=0.01, ha="left", fontsize=10.5, fontweight="bold")
    fig.savefig(out / "compare_steady_vs_burst.png", dpi=170)
    plt.close(fig)


def fig_per_utt(path: Path, tag: str, out: Path):
    rows = read_csv(path / "per_utterance.csv")
    by = {}
    for r in rows:
        by.setdefault((r["condition"], r["utt_id"]), {})[r["system"]] = float(r["si_sdr"])
    conds = []
    for r in rows:
        if r["condition"] not in conds:
            conds.append(r["condition"])
    fig, axes = plt.subplots(1, len(conds), figsize=(2.3 * len(conds), 3.2), sharey=True, constrained_layout=True)
    for ax, c in zip(axes, conds):
        d = np.array([v["v2"] - v["v1"] for (cc, _), v in by.items() if cc == c and "v1" in v and "v2" in v])
        ax.hist(d, bins=25, color=BLUE, edgecolor="white", linewidth=0.6)
        ax.axvline(0, color=INK, linewidth=0.8)
        ax.set_title(f"{pretty(c)}\nv2 better on {(d > 0).mean() * 100:.0f}% of clips", fontsize=9)
        ax.set_xlabel("v2 − v1 SI-SDR (dB)")
    axes[0].set_ylabel("Clips")
    fig.suptitle(f"Per-clip difference, {tag} set (right of 0 = v2 better)", x=0.01, ha="left", fontsize=10, fontweight="bold")
    fig.savefig(out / f"compare_{tag}_per_clip.png", dpi=170)
    plt.close(fig)


def load16(p: Path) -> np.ndarray:
    x, sr = sf.read(p, dtype="float32", always_2d=False)
    if x.ndim > 1:
        x = x.mean(1)
    if sr != 16000:
        g = math.gcd(sr, 16000)
        x = resample_poly(x, 16000 // g, sr // g).astype(np.float32)
    return x


def frame_db(x, frame=320, hop=160):
    n = 1 + (len(x) - frame) // hop
    idx = np.arange(frame)[None, :] + hop * np.arange(n)[:, None]
    return 10 * np.log10(np.mean(np.asarray(x, np.float64)[idx] ** 2, 1) + 1e-12)


def fig_real(real_dir: Path, audio_dir: Path, out: Path):
    files = [p for p in sorted(audio_dir.glob("*.wav")) if "clean" not in p.stem.lower()]
    rows = []
    for f in files:
        sig = {"noisy": load16(f)}
        for m in ("v1", "v2"):
            q = real_dir / f"{f.stem}_{m}.wav"
            if q.exists():
                sig[m] = load16(q)
        n = min(len(v) for v in sig.values())
        sig = {k: v[:n] for k, v in sig.items()}

        # spectrograms
        fig, axes = plt.subplots(len(sig), 1, figsize=(10, 2.1 * len(sig)), sharex=True, constrained_layout=True)
        for ax, (k, y) in zip(axes, sig.items()):
            ax.specgram(y, NFFT=512, Fs=16000, noverlap=384, cmap="magma", vmin=-130, vmax=-30)
            ax.set_title(f"{NAME[k]}", fontsize=9)
            ax.set_ylabel("Hz")
            ax.grid(False)
        axes[-1].set_xlabel("Time (s)")
        fig.suptitle(f"{f.name}: spectrograms (dark = quiet)", x=0.01, ha="left", fontsize=10, fontweight="bold")
        fig.savefig(out / f"real_{f.stem}_spectrograms.png", dpi=150)
        plt.close(fig)

        # level over time
        fig, ax = plt.subplots(figsize=(10, 3.2), constrained_layout=True)
        t = np.arange(len(frame_db(sig["noisy"]))) * 0.01
        for k in sig:
            db = np.maximum(frame_db(sig[k]), -90)
            ax.plot(t, db, color=COL[k], linewidth=0.9 if k == "noisy" else 1.1, label=NAME[k], alpha=0.9)
        ax.set_ylabel("Level (dBFS, 20 ms frames)")
        ax.set_xlabel("Time (s)")
        ax.set_title(f"{f.name}: level over time (dips = noise removed between words)")
        ax.legend(loc="lower right", ncol=3, frameon=False)
        fig.savefig(out / f"real_{f.stem}_levels.png", dpi=150)
        plt.close(fig)

        for k, y in sig.items():
            db = frame_db(y)
            p10, p50, p95 = np.percentile(db, [10, 50, 95])
            rows.append({"file": f.name, "system": k, "floor": p10, "median": p50, "speech": p95, "contrast": p95 - p10})

    if rows:
        fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), constrained_layout=True)
        files_n = list(dict.fromkeys(r["file"] for r in rows))
        x = np.arange(len(files_n))
        for ax, (m, t) in zip(axes, [("floor", "Background level, 10th pct (dBFS, lower = quieter)"),
                                     ("contrast", "Speech above background (dB, higher = clearer)")]):
            for j, k in enumerate(["noisy", "v1", "v2"]):
                vals = [next(r[m] for r in rows if r["file"] == fn and r["system"] == k) for fn in files_n]
                if m == "floor":  # dBFS: dots, no zero baseline
                    xs = x + (j - 1) * 0.22
                    ax.plot(xs, vals, "o", ms=8, color=COL[k], label=NAME[k], markeredgecolor="white", markeredgewidth=1.5)
                    for xx, v in zip(xs, vals):
                        ax.annotate(f"{v:.1f}", (xx, v), xytext=(0, 8), textcoords="offset points", ha="center", fontsize=7.5, color=INK)
                    continue
                bars = ax.bar(x + (j - 1) * 0.27, vals, 0.25, color=COL[k], label=NAME[k])
                for b, v in zip(bars, vals):
                    ax.annotate(f"{v:.1f}", (b.get_x() + b.get_width() / 2, v), xytext=(0, 2),
                                textcoords="offset points", ha="center", fontsize=7.5, color=INK)
            ax.set_xticks(x, [fn.replace(".wav", "") for fn in files_n])
            ax.set_title(t, fontsize=9)
            if m == "floor":
                ax.set_ylim(min(r["floor"] for r in rows) - 4, max(r["floor"] for r in rows) + 6)
            else:
                ax.axhline(0, color=MUTED, linewidth=0.8)
        h, l = axes[1].get_legend_handles_labels()
        fig.legend(h, l, loc="outside upper right", ncol=3, frameon=False)
        fig.savefig(out / "real_levels_summary.png", dpi=170)
        plt.close(fig)
        with (out / "real_levels_summary.csv").open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--test", type=Path, default=Path("outputs/benchmark_test"))
    p.add_argument("--val", type=Path, default=Path("outputs/benchmark_val"))
    p.add_argument("--audio", type=Path, default=Path("testaudio"))
    p.add_argument("--out", type=Path, default=Path("outputs/figures"))
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    sets = []
    for path, tag, label in [(a.test, "test", "test set (unseen speakers and noise types)"),
                             (a.val, "val", "validation speakers p226/p227 (unseen by both models)")]:
        if (path / "summary.csv").exists():
            s = summary(path)
            fig_metrics(s, tag, a.out, label)
            fig_per_utt(path, tag, a.out)
            sets.append((s, label.split(" (")[0].capitalize()))
    if sets:
        fig_gap(sets, a.out)
    if (a.test / "real").exists():
        rows = fig_real(a.test / "real", a.audio, a.out)
        for r in rows:
            print(f"{r['file']:20s} {r['system']:6s} floor {r['floor']:6.1f}  speech {r['speech']:6.1f}  contrast {r['contrast']:5.1f}")
    print(f"figures in {a.out}")


if __name__ == "__main__":
    main()
