"""Figures for "why v1 fails on non-constant noise and how v2 fixes it" -> outputs/figures/.

    python -m scripts.plot_burst_failure

Uses outputs from scripts/compare_models.py (benchmark examples + per_utterance.csv) and
the testaudio outputs (outputs/testaudio_v1, outputs/testaudio_v2).
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from scripts.compare_testaudio import (BLUE, COL, GRAY, INK, MUTED, NAME, ORANGE, SR, band_db, level_db, load16,
                                       stft_power)


def residual_timeline(ax, ex_dir: Path, utt: str, cond: str):
    """Level of what each model gets wrong (output - clean) next to the noise level (noisy - clean)."""
    s = {k: load16(ex_dir / f"{utt}_{cond}_{k}.wav") for k in ("clean", "noisy", "v1", "v2")}
    n = min(len(v) for v in s.values())
    s = {k: v[:n] for k, v in s.items()}
    noise = level_db(s["noisy"] - s["clean"])
    t = np.arange(len(noise)) * 0.01
    ax.fill_between(t, -90, noise, color=GRAY, alpha=0.35, linewidth=0, label="Noise added (noisy − clean)")
    for k in ("v1", "v2"):
        ax.plot(t, level_db(s[k] - s["clean"]), color=COL[k], lw=1.3, label=f"{NAME[k]} error (output − clean)")
    ax.set_ylim(max(-90, min(level_db(s["v2"] - s["clean"]).min(), noise.min()) - 3), noise.max() + 8)
    ax.set_xlim(0, t[-1])
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Level (dBFS, 20 ms frames)")
    ax.set_title(f"Test clip {utt}, burst noise at 0 dB: v1's error jumps with every burst, v2's stays low", fontsize=9)
    ax.legend(loc="upper right", ncol=3, frameon=False, fontsize=8)


def steady_vs_burst(ax, per_utt: Path, snr: str):
    rows = list(csv.DictReader(per_utt.open()))
    val = {(r["kind"], r["snr"], r["utt_id"], r["system"]): float(r["si_sdr"]) for r in rows}
    utts = sorted({r["utt_id"] for r in rows if r["kind"] == "burst" and r["snr"] == snr})
    lo, hi = 0, 0
    for k in ("v1", "v2"):
        x = np.array([val[("constant", snr, u, k)] for u in utts])
        y = np.array([val[("burst", snr, u, k)] for u in utts])
        below = 100 * np.mean(y < x - 1)
        ax.scatter(x, y, s=14, color=COL[k], alpha=0.7, edgecolors="white", linewidths=0.4,
                   label=f"{NAME[k]}: burst ≥1 dB worse on {below:.0f}% of clips")
        lo, hi = min(lo, x.min(), y.min()), max(hi, x.max(), y.max())
    lo, hi = np.floor(lo) - 1, np.ceil(hi) + 1
    ax.plot([lo, hi], [lo, hi], color=MUTED, lw=0.8, ls="--", label="same score on both")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect("equal")
    ax.set_xlabel(f"SI-SDR with steady noise at {float(snr):.0f} dB (dB)")
    ax.set_ylabel(f"SI-SDR with the same noise as bursts (dB)")
    ax.set_title(f"{len(utts)} test clips: below the line = bursts hurt", fontsize=9)
    ax.legend(loc="upper left", frameon=False, fontsize=8)


def gap_bars(ax, summary_csv: Path):
    rows = list(csv.DictReader(summary_csv.open()))
    s = {(r["condition"], r["system"]): float(r["si_sdr"]) for r in rows}
    snrs = sorted({c.split("@")[1] for c, _ in s if "@" in c}, key=lambda v: float(v.replace("dB", "")))
    x = np.arange(len(snrs))
    for j, k in enumerate(("v1", "v2")):
        gaps = [s[(f"constant@{q}", k)] - s[(f"burst@{q}", k)] for q in snrs]
        bars = ax.bar(x + (j - 0.5) * 0.36, gaps, 0.33, color=COL[k], label=NAME[k])
        for b, v in zip(bars, gaps):
            ax.annotate(f"{v:+.1f}", (b.get_x() + b.get_width() / 2, max(v, 0)), xytext=(0, 2),
                        textcoords="offset points", ha="center", fontsize=8, color=INK)
    ax.axhline(0, color=MUTED, lw=0.8)
    ax.set_xticks(x, [f"SNR {q}" for q in snrs])
    ax.set_ylabel("SI-SDR lost when noise turns bursty (dB)")
    ax.set_title("Mean drop from steady to burst (200 clips)", fontsize=9)
    ax.legend(loc="upper right", frameon=False, fontsize=8)


def fig_benchmark(bench: Path, out: Path, utt: str):
    fig = plt.figure(figsize=(11, 8.2), constrained_layout=True)
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.25], width_ratios=[1.25, 1])
    residual_timeline(fig.add_subplot(gs[0, :]), bench / "examples", utt, "burst@0dB")
    steady_vs_burst(fig.add_subplot(gs[1, 0]), bench / "per_utterance.csv", "0.0")
    gap_bars(fig.add_subplot(gs[1, 1]), bench / "summary.csv")
    fig.suptitle("Why v1 fails on non-constant noise: same speech, same noise, only the timing changes",
                 x=0.01, ha="left", fontsize=11, fontweight="bold")
    fig.savefig(out / "v1_burst_failure.png", dpi=160)
    plt.close(fig)


def fig_testaudio(noisy: Path, v1: Path, v2: Path, out: Path, t0: float, t1: float, b0: float, b1: float):
    s = {"noisy": load16(noisy), "v1": load16(v1), "v2": load16(v2)}
    n = min(len(v) for v in s.values())
    a, b = int(t0 * SR), min(int(t1 * SR), n)
    P = {k: stft_power(v[a:b]) for k, v in s.items()}
    fig, axes = plt.subplots(4, 1, figsize=(10, 8.4), sharex=True, constrained_layout=True,
                             gridspec_kw={"height_ratios": [1, 1, 1, 1.1]})
    for ax, k in zip(axes, ("noisy", "v1", "v2")):
        ax.imshow(10 * np.log10(P[k].T), origin="lower", aspect="auto", cmap="magma", vmin=-60, vmax=40,
                  extent=[t0, t0 + len(P[k]) * 0.01, 0, SR / 2000])
        for edge in (b0, b1):
            ax.axvline(edge, color="white", lw=1, ls="--", alpha=0.8)
        ax.set_title(NAME[k], fontsize=9)
        ax.set_ylabel("kHz")
        ax.grid(False)
    ax = axes[3]
    t = t0 + np.arange(len(P["noisy"])) * 0.01
    burst = (t >= b0) & (t <= b1)
    ax.axvspan(b0, b1, color="#f2f2f2", linewidth=0)
    for k in ("noisy", "v1", "v2"):
        h = band_db(P[k], 2000, 8000)
        mean_burst = 10 * np.log10(np.mean(10 ** (h[burst] / 10)))
        ax.plot(t, h, color=COL[k], lw=0.9 if k == "noisy" else 1.2, label=f"{NAME[k]} (burst avg {mean_burst:.1f} dB)")
    ax.set_ylabel("Energy above 2 kHz (dB)")
    ax.set_xlabel(f"Time (s)  (shaded = burst, {b0}–{b1} s)")
    ax.set_title("High band through the burst", fontsize=9)
    ax.legend(loc="lower right", bbox_to_anchor=(1, 1.0), ncol=3, frameon=False, fontsize=8, borderaxespad=0.2)
    fig.suptitle(f"{noisy.name}: the burst at {b0}–{b1} s leaks through v1, v2 removes most of it",
                 x=0.01, ha="left", fontsize=10, fontweight="bold")
    fig.savefig(out / "testaudio_burst_zoom.png", dpi=150)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--bench", type=Path, default=Path("outputs/benchmark_test"))
    p.add_argument("--utt", default="p232_002")
    p.add_argument("--noisy", type=Path, default=Path("testaudio/nonconst_noise.wav"))
    p.add_argument("--v1", type=Path, default=Path("outputs/testaudio_v1/nonconst_noise_denoised.wav"))
    p.add_argument("--v2", type=Path, default=Path("outputs/testaudio_v2/nonconst_noise_denoised.wav"))
    p.add_argument("--window", type=float, nargs=2, default=(10.5, 17.5))
    p.add_argument("--burst", type=float, nargs=2, default=(12.7, 15.3))
    p.add_argument("--out", type=Path, default=Path("outputs/figures"))
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    fig_benchmark(a.bench, a.out, a.utt)
    fig_testaudio(a.noisy, a.v1, a.v2, a.out, *a.window, *a.burst)
    print(f"wrote {a.out / 'v1_burst_failure.png'} and {a.out / 'testaudio_burst_zoom.png'}")


if __name__ == "__main__":
    main()
