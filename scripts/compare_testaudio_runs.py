"""Run every model (v1, v2 and the 18 controlled-experiment runs) on the real recordings in testaudio/
and compare them without a clean reference.

    python -m scripts.compare_testaudio_runs --runs kaggle_results/runs

The three recordings are separate takes, not one clean take with noise added afterwards, so there is no
aligned clean signal and SI-SDR / PESQ cannot be computed for the noisy files. Instead:
  - noise left in pauses between words, overall and above 2 kHz (pause frames are fixed once, from the
    original v1 and v2 outputs as in scripts/compare_testaudio.py, so every model is judged on the same frames)
  - the loudest pause frames (99th percentile): sudden sounds that get through show up here
  - energy above 2 kHz during a known burst in nonconst_noise.wav, vs the noisy input
  - speech level drop (does the model eat speech?)
  - DNSMOS P.835 SIG / BAK / OVRL (no reference needed)
  - clean.wav (no noise): SI-SDR of the output against the input, i.e. how much the model changes clean speech

Denoised files are cached in --out/<system>/, so a rerun only scores. Writes summary.md, per_system.csv and
fig_testaudio_2x2.png to --tables.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf

from scripts.compare_testaudio import HOP, SR, band_db, level_db, load16, si_sdr, stft_power

ORANGE, BLUE = "#f47230", "#257de0"
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.titlesize": 9.5, "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 0.6,
})

CELLS = {"A_v1_static": "A: v1 arch + fixed pairs", "B_v1_dynamic": "B: v1 arch + remix/bursts",
         "C_dpcrn_static": "C: v2 arch + fixed pairs", "D_dpcrn_dynamic": "D: v2 arch + remix/bursts"}
ABLATIONS = {"E_v1wide_dynamic_s1": "E: v1 arch widened to v2 size", "F_no_bursts_s1": "F: no bursts in the remix",
             "G_no_compress_s1": "G: no input compression", "H_unbounded_mask_s1": "H: unbounded mask",
             "I_time_only_rnn_s1": "I: no across-frequency GRU", "J_no_asym_loss_s1": "J: no asymmetric loss"}
# (key, header, decimals)
MEASURES = [
    ("nonconst_nr_pause", "Nonconst: noise removed in pauses (dB)", 1),
    ("nonconst_pause_peak", "Nonconst: loudest pause frames (dBFS, lower = better)", 1),
    ("nonconst_burst_hi", "Nonconst: >2 kHz during burst vs input (dB, lower = better)", 1),
    ("nonconst_bak", "Nonconst: DNSMOS BAK", 2),
    ("nonconst_ovrl", "Nonconst: DNSMOS OVRL", 2),
    ("const_nr_pause", "Const: noise removed in pauses (dB)", 1),
    ("const_nr_pause_hi", "Const: noise removed >2 kHz in pauses (dB)", 1),
    ("const_bak", "Const: DNSMOS BAK", 2),
    ("const_ovrl", "Const: DNSMOS OVRL", 2),
    ("speech_drop", "Speech level drop, mean of both (dB)", 1),
    ("clean_si_sdr", "Clean: SI-SDR vs input (dB)", 1),
    ("clean_ovrl", "Clean: DNSMOS OVRL", 2),
]


def denoise_all(systems: dict[str, Path], files: list[Path], out: Path):
    import torch
    from src.enhance import load_enhancer
    torch.set_num_threads(2)
    for name, ck in systems.items():
        d = out / name
        todo = [f for f in files if not (d / f"{f.stem}_denoised.wav").exists()]
        if not todo:
            continue
        d.mkdir(parents=True, exist_ok=True)
        enh = load_enhancer(ck, name=name)
        for f in todo:
            y = enh(load16(f).astype(np.float32))
            peak = float(np.max(np.abs(y)))
            if peak > 1.0:
                y = y / peak * 0.99
            sf.write(d / f"{f.stem}_denoised.wav", y, SR)
        print(f"denoised {name}")
        del enh
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def score(systems: list[str], audio: Path, out: Path, burst: tuple[float, float], dn) -> dict[str, dict]:
    noisy = {s: load16(audio / f"{s}.wav") for s in ("clean", "const_noise", "nonconst_noise")}
    get = lambda name, stem: load16(out / name / f"{stem}_denoised.wav")
    masks = {}
    for stem in ("const_noise", "nonconst_noise"):
        ref = (level_db(get("v1", stem)) + level_db(get("v2", stem))) / 2
        masks[stem] = ref > np.percentile(ref, 95) - 30  # speech frames
    rows = {"noisy": {}}
    for name in ["noisy"] + systems:
        r = rows.setdefault(name, {})
        drops = []
        for stem, tag in (("const_noise", "const"), ("nonconst_noise", "nonconst")):
            x = noisy[stem] if name == "noisy" else get(name, stem)
            nz = noisy[stem]
            n = min(len(x), len(nz), len(masks[stem]) * HOP + 320)
            lv, lv0 = level_db(x[:n]), level_db(nz[:n])
            sp = masks[stem][: len(lv)]
            pa = ~sp
            P, P0 = stft_power(x[:n]), stft_power(nz[:n])
            hi, hi0 = band_db(P, 2000, 8000), band_db(P0, 2000, 8000)
            e = lambda v, m: 10 * np.log10(np.mean(10 ** (v[m] / 10)))
            r[f"{tag}_pause_db"] = e(lv, pa)
            r[f"{tag}_nr_pause"] = e(lv0, pa) - e(lv, pa)
            r[f"{tag}_nr_pause_hi"] = e(hi0, pa) - e(hi, pa)
            r[f"{tag}_pause_peak"] = float(np.percentile(lv[pa], 99))
            drops.append(e(lv0, sp) - e(lv, sp))
            if tag == "nonconst":
                t = np.arange(len(hi)) * HOP / SR
                w = (t >= burst[0]) & (t < burst[1])
                r["nonconst_burst_hi"] = e(hi, w) - e(hi0, w)
            d = dn(x)
            r[f"{tag}_sig"], r[f"{tag}_bak"], r[f"{tag}_ovrl"] = d["dnsmos_sig"], d["dnsmos_bak"], d["dnsmos_ovrl"]
        r["speech_drop"] = float(np.mean(drops))
        c = noisy["clean"] if name == "noisy" else get(name, "clean")
        r["clean_si_sdr"] = np.inf if name == "noisy" else si_sdr(c, noisy["clean"])
        r["clean_ovrl"] = dn(c)["dnsmos_ovrl"]
        print(f"scored {name}")
    return rows


def cell(rows: dict, prefix: str, key: str) -> tuple[float, float, int]:
    v = [r[key] for n, r in rows.items() if n.startswith(prefix + "_s")]
    return float(np.mean(v)), (float(np.std(v, ddof=1)) if len(v) > 1 else np.nan), len(v)


def fmt(v: float, d: int, sign: bool = False) -> str:
    if not np.isfinite(v):
        return "–"
    return f"{v:+.{d}f}" if sign else f"{v:.{d}f}"


def main():
    p = argparse.ArgumentParser()
    import sys
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")  # Windows consoles cannot print some symbols
    p.add_argument("--audio", type=Path, default=Path("testaudio"))
    p.add_argument("--runs", type=Path, default=Path("kaggle_results/runs"))
    p.add_argument("--v1", type=Path, default=Path("checkpoints/best.pt"))
    p.add_argument("--v2", type=Path, default=Path("checkpoints_v2/best.pt"))
    p.add_argument("--burst", type=float, nargs=2, default=(12.7, 15.3), help="a burst in nonconst_noise.wav (s)")
    p.add_argument("--out", type=Path, default=Path("outputs/testaudio_runs"))
    p.add_argument("--tables", type=Path, default=Path("docs/results"))
    a = p.parse_args()

    systems = {"v1": a.v1, "v2": a.v2}
    systems |= {d.name: d / "best.pt" for d in sorted(a.runs.iterdir()) if (d / "best.pt").exists()}
    files = [a.audio / f"{s}.wav" for s in ("clean", "const_noise", "nonconst_noise")]
    denoise_all(systems, files, a.out)

    from src.dnsmos import DNSMOS
    rows = score(list(systems), a.audio, a.out, tuple(a.burst), DNSMOS(threads=2))

    a.tables.mkdir(parents=True, exist_ok=True)
    keys = [k for k, _, _ in MEASURES]
    with (a.tables / "testaudio_runs.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["system"] + keys)
        for n, r in rows.items():
            w.writerow([n] + [round(r[k], 3) if np.isfinite(r[k]) else "" for k in keys])

    md = ["# Real recordings (testaudio/): all models", "",
          "Three separate recordings, so there is no clean reference for the noisy ones: clean.wav (quiet room, no noise), "
          "const_noise.wav (steady background noise while speaking), nonconst_noise.wav (different sounds made at irregular "
          "times while speaking). Pause frames are the same for every model. A-D: mean ± std over 3 seeds.", ""]
    md += ["## 2x2", "", "| Measure | Noisy input | v1 | v2 | " + " | ".join(CELLS.values()) + " |",
           "|---|" + "---|" * (3 + len(CELLS))]
    for k, h, d in MEASURES:
        base = [fmt(rows["noisy"][k], d) if k not in ("speech_drop",) and not k.endswith(("nr_pause", "nr_pause_hi", "burst_hi")) else "–",
                fmt(rows["v1"][k], d), fmt(rows["v2"][k], d)]
        cs = []
        for c in CELLS:
            m, s, _ = cell(rows, c, k)
            cs.append(f"{m:.{d}f} ± {s:.{d}f}")
        md.append(f"| {h} | " + " | ".join(base + cs) + " |")

    md += ["", "Main effects (average change from switching one factor) and interaction (D − C − B + A):", "",
           "| Measure | Data effect (remix + bursts) | Architecture effect (v2) | Interaction |", "|---|---|---|---|"]
    effects = {}
    for k, h, d in MEASURES:
        A, B, C, D = (cell(rows, c, k)[0] for c in CELLS)
        effects[k] = ((B + D - A - C) / 2, (C + D - A - B) / 2, D - C - B + A)
        md.append(f"| {h} | " + " | ".join(fmt(v, d, True) for v in effects[k]) + " |")

    md += ["", "## Ablations (seed 1, change vs D seed 1)", "",
           "| Measure | D seed 1 | " + " | ".join(v.split(":")[0] for v in ABLATIONS.values()) + " |",
           "|---|" + "---|" * (1 + len(ABLATIONS))]
    ref = rows.get("D_dpcrn_dynamic_s1")
    if ref:
        for k, h, d in MEASURES:
            md.append(f"| {h} | {fmt(ref[k], d)} | " + " | ".join(
                fmt(rows[n][k] - ref[k], d, True) if n in rows else "–" for n in ABLATIONS) + " |")
        md += ["", "; ".join(ABLATIONS.values())]
    md += ["", "![2x2 on real recordings](fig_testaudio_2x2.png)", ""]
    (a.tables / "testaudio_runs.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    panels = [("nonconst_nr_pause", "Nonconst: noise removed\nin pauses (dB)"),
              ("nonconst_burst_hi", "Nonconst: >2 kHz in burst vs input\n(dB, lower = better)"),
              ("const_nr_pause", "Const: noise removed\nin pauses (dB)"),
              ("clean_si_sdr", "Clean: SI-SDR vs input (dB)\n(higher = speech changed less)")]
    fig, axes = plt.subplots(1, len(panels), figsize=(3.1 * len(panels), 3.3), constrained_layout=True)
    for ax, (k, t) in zip(axes, panels):
        for arch, cells, color in [("v1 architecture", ["A_v1_static", "B_v1_dynamic"], ORANGE),
                                   ("v2 architecture", ["C_dpcrn_static", "D_dpcrn_dynamic"], BLUE)]:
            st = [cell(rows, c, k) for c in cells]
            ax.errorbar([0, 1], [s[0] for s in st], yerr=[s[1] for s in st], fmt="-o", ms=6, lw=2, capsize=4,
                        color=color, label=arch)
        ax.set_xticks([0, 1], ["fixed pairs", "remix + bursts"])
        ax.set_xlim(-0.3, 1.3)
        ax.set_title(t, fontsize=8.8)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside upper right", ncol=2, frameon=False)
    fig.savefig(a.tables / "fig_testaudio_2x2.png", dpi=170)
    plt.close(fig)
    print("\n".join(md))
    print(f"\nwritten to {a.tables}")


if __name__ == "__main__":
    main()
