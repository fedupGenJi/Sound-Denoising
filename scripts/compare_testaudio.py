"""Compare v1 and v2 denoised copies of real recordings (no aligned clean reference needed).

    python -m scripts.compare_testaudio --noisy testaudio --v1 outputs/testaudio_v1 --v2 outputs/testaudio_v2

Expects <stem>_denoised.wav in each output folder for every <stem>.wav in --noisy.
If clean.wav and both clean_denoised.wav files exist, it also scores how much each
model changes speech that has no noise (SI-SDR against the input, higher = less damage).

Pauses vs speech: a frame counts as speech when the average of the v1 and v2 levels is
within 30 dB of its 95th percentile, so both models are judged on the same frames.
Writes figures, metrics.csv and summary.md to --out.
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
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
COL = {"noisy": GRAY, "v1": ORANGE, "v2": BLUE}
NAME = {"noisy": "Noisy input", "v1": "v1", "v2": "v2"}
SR, FRAME, HOP = 16000, 320, 160
N_FFT = 512

plt.rcParams.update({
    "font.family": "Segoe UI", "font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.titlesize": 10, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 0.6,
})


def load16(p: Path) -> np.ndarray:
    x, sr = sf.read(p, dtype="float32", always_2d=False)
    if x.ndim > 1:
        x = x.mean(1)
    if sr != SR:
        g = math.gcd(sr, SR)
        x = resample_poly(x, SR // g, sr // g).astype(np.float32)
    return x.astype(np.float64)


def frames(x: np.ndarray) -> np.ndarray:
    n = 1 + (len(x) - FRAME) // HOP
    return x[np.arange(FRAME)[None, :] + HOP * np.arange(n)[:, None]]


def level_db(x: np.ndarray) -> np.ndarray:
    return 10 * np.log10(np.mean(frames(x) ** 2, 1) + 1e-12)


def stft_power(x: np.ndarray) -> np.ndarray:
    """Power spectrogram [frames, bins] on the same 20 ms / 10 ms grid as level_db."""
    win = np.hanning(N_FFT)
    pad = np.pad(x, (0, N_FFT))
    n = 1 + (len(x) - FRAME) // HOP
    idx = np.arange(N_FFT)[None, :] + HOP * np.arange(n)[:, None]
    return np.abs(np.fft.rfft(pad[idx] * win, axis=1)) ** 2 + 1e-14


def band_db(P: np.ndarray, lo: float, hi: float) -> np.ndarray:
    f = np.fft.rfftfreq(N_FFT, 1 / SR)
    return 10 * np.log10(P[:, (f >= lo) & (f < hi)].mean(1))


def mean_db(P: np.ndarray, mask: np.ndarray) -> np.ndarray:
    return 10 * np.log10(P[mask].mean(0))


def si_sdr(est: np.ndarray, ref: np.ndarray) -> float:
    n = min(len(est), len(ref))
    est, ref = est[:n] - est[:n].mean(), ref[:n] - ref[:n].mean()
    s = np.dot(est, ref) / np.dot(ref, ref) * ref
    return 10 * np.log10(np.sum(s ** 2) / np.sum((est - s) ** 2))


def analyse(stem: str, sig: dict, out: Path) -> dict:
    lv = {k: level_db(v) for k, v in sig.items()}
    P = {k: stft_power(v) for k, v in sig.items()}
    ref_lv = (lv["v1"] + lv["v2"]) / 2
    speech = ref_lv > np.percentile(ref_lv, 95) - 30
    pause = ~speech
    t = np.arange(len(ref_lv)) * HOP / SR
    hi = {k: band_db(P[k], 2000, 8000) for k in sig}

    m = {"file": f"{stem}.wav", "pause_frames_pct": 100 * pause.mean()}
    for k in sig:
        m[f"{k}_pause_db"] = 10 * np.log10(np.mean(10 ** (lv[k][pause] / 10)))
        m[f"{k}_speech_db"] = 10 * np.log10(np.mean(10 ** (lv[k][speech] / 10)))
        m[f"{k}_pause_hi_db"] = 10 * np.log10(np.mean(10 ** (hi[k][pause] / 10)))
        m[f"{k}_pause_peak_db"] = np.percentile(lv[k][pause], 99)
    for k in ("v1", "v2"):
        m[f"{k}_nr_pause"] = m["noisy_pause_db"] - m[f"{k}_pause_db"]
        m[f"{k}_nr_pause_hi"] = m["noisy_pause_hi_db"] - m[f"{k}_pause_hi_db"]
        m[f"{k}_speech_drop"] = m["noisy_speech_db"] - m[f"{k}_speech_db"]
        m[f"{k}_contrast"] = m[f"{k}_speech_db"] - m[f"{k}_pause_db"]
    m["noisy_contrast"] = m["noisy_speech_db"] - m["noisy_pause_db"]

    # 1. spectrograms
    fig, axes = plt.subplots(3, 1, figsize=(10, 6.6), sharex=True, constrained_layout=True)
    for ax, k in zip(axes, ("noisy", "v1", "v2")):
        ax.imshow(10 * np.log10(P[k].T), origin="lower", aspect="auto", cmap="magma", vmin=-60, vmax=40,
                  extent=[0, t[-1], 0, SR / 2000])
        ax.set_title(NAME[k], fontsize=9)
        ax.set_ylabel("kHz")
        ax.grid(False)
    axes[-1].set_xlabel("Time (s)")
    fig.suptitle(f"{stem}.wav: spectrograms (dark = quiet)", x=0.01, ha="left", fontsize=10, fontweight="bold")
    fig.savefig(out / f"{stem}_spectrograms.png", dpi=150)
    plt.close(fig)

    # 2. level and high band over time, pauses shaded
    fig, axes = plt.subplots(2, 1, figsize=(10, 5.6), sharex=True, constrained_layout=True)
    for ax, series, title in [(axes[0], lv, "Overall level (dBFS, 20 ms frames)"),
                              (axes[1], hi, "Energy above 2 kHz (dB): hiss, clicks and bursts live here")]:
        lo = min(np.percentile(s, 1) for s in series.values()) - 3
        ax.fill_between(t, lo, np.where(pause, 200, lo), color="#f2f2f2", step="mid", linewidth=0)
        for k in ("noisy", "v1", "v2"):
            ax.plot(t, series[k], color=COL[k], lw=0.9 if k == "noisy" else 1.1, label=NAME[k], alpha=0.95)
        ax.set_ylim(lo, max(s.max() for s in series.values()) + 4)
        ax.set_title(title, fontsize=9)
    axes[1].set_xlabel("Time (s)  (shaded = pauses between words)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside upper right", ncol=3, frameon=False)
    fig.suptitle(f"{stem}.wav: level over time", x=0.01, ha="left", fontsize=10, fontweight="bold")
    fig.savefig(out / f"{stem}_levels.png", dpi=150)
    plt.close(fig)

    # 3. average spectrum in pauses (what is left of the noise) and in speech
    f = np.fft.rfftfreq(N_FFT, 1 / SR) / 1000
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), constrained_layout=True)
    for ax, mask, title in [(axes[0], pause, "In pauses: leftover noise (lower = cleaner)"),
                            (axes[1], speech, "In speech: what is kept (gap to input = removed)")]:
        for k in ("noisy", "v1", "v2"):
            ax.plot(f, mean_db(P[k], mask), color=COL[k], lw=1.2, label=NAME[k])
        ax.set_xlabel("Frequency (kHz)")
        ax.set_title(title, fontsize=9)
    axes[0].set_ylabel("Power (dB)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside upper right", ncol=3, frameon=False)
    fig.suptitle(f"{stem}.wav: average spectrum", x=0.01, ha="left", fontsize=10, fontweight="bold")
    fig.savefig(out / f"{stem}_spectrum.png", dpi=150)
    plt.close(fig)
    return m


def fig_summary(rows: list[dict], out: Path):
    panels = [("nr_pause", "Noise removed in pauses (dB, higher = better)"),
              ("nr_pause_hi", "Noise removed above 2 kHz in pauses (dB)"),
              ("contrast", "Speech above background (dB, higher = clearer)"),
              ("speech_drop", "Speech level drop vs input (dB, near 0 = kept)")]
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.5), constrained_layout=True)
    names = [r["file"].replace(".wav", "") for r in rows]
    x = np.arange(len(rows))
    for ax, (key, title) in zip(axes, panels):
        systems = ["noisy", "v1", "v2"] if key == "contrast" else ["v1", "v2"]
        w = 0.8 / len(systems)
        for j, k in enumerate(systems):
            vals = [r[f"{k}_{key}"] for r in rows]
            xs = x + (j - (len(systems) - 1) / 2) * w
            bars = ax.bar(xs, vals, w * 0.92, color=COL[k], label=NAME[k])
            for b, v in zip(bars, vals):
                ax.annotate(f"{v:.1f}", (b.get_x() + b.get_width() / 2, max(v, 0)), xytext=(0, 2),
                            textcoords="offset points", ha="center", fontsize=7.5, color=INK)
        ax.axhline(0, color=MUTED, lw=0.8)
        ax.set_xticks(x, names)
        ax.set_title(title, fontsize=8.5, wrap=True)
    h, l = axes[2].get_legend_handles_labels()
    fig.legend(h, l, loc="outside upper right", ncol=3, frameon=False)
    fig.suptitle("testaudio: v1 vs v2", x=0.01, ha="left", fontsize=10, fontweight="bold")
    fig.savefig(out / "summary.png", dpi=170)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--noisy", type=Path, default=Path("testaudio"))
    p.add_argument("--v1", type=Path, default=Path("outputs/testaudio_v1"))
    p.add_argument("--v2", type=Path, default=Path("outputs/testaudio_v2"))
    p.add_argument("--out", type=Path, default=Path("outputs/testaudio_compare"))
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    rows = []
    for f in sorted(a.noisy.glob("*.wav")):
        if "clean" in f.stem.lower():
            continue
        q = {k: d / f"{f.stem}_denoised.wav" for k, d in (("v1", a.v1), ("v2", a.v2))}
        if not all(v.exists() for v in q.values()):
            print(f"skip {f.name}: missing {[str(v) for v in q.values() if not v.exists()]}")
            continue
        sig = {"noisy": load16(f), **{k: load16(v) for k, v in q.items()}}
        n = min(len(v) for v in sig.values())
        rows.append(analyse(f.stem, {k: v[:n] for k, v in sig.items()}, a.out))
    if not rows:
        raise SystemExit("nothing to compare")
    fig_summary(rows, a.out)

    clean = {}
    cp = a.noisy / "clean.wav"
    if cp.exists():
        ref = load16(cp)
        for k, d in (("v1", a.v1), ("v2", a.v2)):
            if (d / "clean_denoised.wav").exists():
                est = load16(d / "clean_denoised.wav")
                n = min(len(est), len(ref))
                clean[k] = {"si_sdr": si_sdr(est, ref),
                            "level_change": 10 * np.log10(np.mean(est[:n] ** 2) / np.mean(ref[:n] ** 2))}

    with (a.out / "metrics.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows([{k: (round(v, 2) if isinstance(v, float) else v) for k, v in r.items()} for r in rows])

    md = ["# testaudio: v1 vs v2", "",
          "| File | Measure | Noisy | v1 | v2 |", "|---|---|---|---|---|"]
    for r in rows:
        fn = r["file"]
        md += [f"| {fn} | Background in pauses (dBFS) | {r['noisy_pause_db']:.1f} | {r['v1_pause_db']:.1f} | {r['v2_pause_db']:.1f} |",
               f"| | Loudest pause frames, 99th pct (dBFS) | {r['noisy_pause_peak_db']:.1f} | {r['v1_pause_peak_db']:.1f} | {r['v2_pause_peak_db']:.1f} |",
               f"| | Noise removed in pauses (dB) | | {r['v1_nr_pause']:.1f} | {r['v2_nr_pause']:.1f} |",
               f"| | Noise removed above 2 kHz (dB) | | {r['v1_nr_pause_hi']:.1f} | {r['v2_nr_pause_hi']:.1f} |",
               f"| | Speech above background (dB) | {r['noisy_contrast']:.1f} | {r['v1_contrast']:.1f} | {r['v2_contrast']:.1f} |",
               f"| | Speech level drop (dB) | | {r['v1_speech_drop']:.1f} | {r['v2_speech_drop']:.1f} |"]
    if clean:
        md += ["", "Clean speech in, model out (SI-SDR vs the input; higher = speech changed less):", "",
               "| | " + " | ".join(clean) + " |", "|---|" + "---|" * len(clean),
               "| SI-SDR (dB) | " + " | ".join(f"{v['si_sdr']:.1f}" for v in clean.values()) + " |",
               "| Level change (dB) | " + " | ".join(f"{v['level_change']:+.1f}" for v in clean.values()) + " |"]
    (a.out / "summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
    print(f"\nfigures and tables in {a.out}")


if __name__ == "__main__":
    main()
