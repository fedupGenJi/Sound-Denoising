"""Training curves for v2 from checkpoints_v2/log.csv -> outputs/figures/.

    python -m scripts.plot_training_v2
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.family": "Segoe UI", "font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.titlesize": 10, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "lines.linewidth": 2,
})


def load(path: Path) -> dict[str, list[float]]:
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    cols = {k: [] for k in rows[0]}
    for r in rows:
        for k, v in r.items():
            cols[k].append(v == "True" if k == "best" else float(v))
    return cols


def end_label(ax, x, y, text, color, dy=0.0):
    ax.annotate(text, (x[-1], y[-1]), xytext=(6, dy), textcoords="offset points", va="center",
                fontsize=8.5, color=INK)
    ax.plot([x[-1]], [y[-1]], "o", ms=4, color=color)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--log", type=Path, default=Path("checkpoints_v2/log.csv"))
    p.add_argument("--out", type=Path, default=Path("outputs/figures"))
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    d = load(a.log)
    ep = d["epoch"]
    best_i = max(range(len(ep)), key=lambda i: d["score"][i])
    best_ep = ep[best_i]

    # 1) training loss + learning rate
    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(8, 5.2), sharex=True, height_ratios=[3, 1.3], constrained_layout=True)
    ax.plot(ep, d["loss"], color=BLUE)
    ax.set_title("v2 training loss per epoch")
    ax.set_ylabel("Total loss")
    ax.annotate(f"{d['loss'][0]:.3f}", (ep[0], d["loss"][0]), xytext=(6, 0), textcoords="offset points", fontsize=8.5, color=INK, va="center")
    ax.annotate(f"{d['loss'][-1]:.3f}", (ep[-1], d["loss"][-1]), xytext=(-4, 10), textcoords="offset points", fontsize=8.5, color=INK, ha="right")
    ax2.plot(ep, d["lr"], color=MUTED, linewidth=1.5)
    ax2.set_ylabel("Learning rate")
    ax2.set_xlabel("Epoch")
    ax2.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
    fig.savefig(a.out / "v2_train_loss.png", dpi=180)
    plt.close(fig)

    # 2) loss components (different scales -> small multiples)
    comps = [("spec", "Compressed spectral"), ("asym", "Asymmetric (leftover noise)"),
             ("mr", "Multi-resolution STFT"), ("sisdr", "Negative SI-SDR (dB)")]
    fig, axes = plt.subplots(2, 2, figsize=(8, 4.8), sharex=True, constrained_layout=True)
    for axx, (k, title) in zip(axes.flat, comps):
        axx.plot(ep, d[k], color=BLUE)
        axx.set_title(title, fontsize=9)
    for axx in axes[1]:
        axx.set_xlabel("Epoch")
    fig.suptitle("v2 loss components (each lower is better)", x=0.01, ha="left", fontsize=10, fontweight="bold")
    fig.savefig(a.out / "v2_loss_components.png", dpi=180)
    plt.close(fig)

    # 3) validation metrics: SI-SDR, STOI, noise removed in pauses
    series = [("orig", "original noise", BLUE), ("const", "steady @ 5 dB", ORANGE), ("burst", "burst @ 5 dB", AQUA)]
    panels = [("sisdr", "Validation SI-SDR (dB, higher is better)"), ("stoi", "Validation STOI (higher is better)"),
              ("nr_pause", "Noise removed between words (dB, higher is better)")]
    fig, axes = plt.subplots(3, 1, figsize=(8, 8.4), sharex=True, constrained_layout=True)
    for axx, (m, title) in zip(axes, panels):
        finals = []
        for key, name, col in series:
            y = d[f"{key}_{m}"]
            axx.plot(ep, y, color=col, label=name)
            finals.append((y[-1], name, col))
        # direct labels at the right end, nudged apart
        finals.sort()
        span = axx.get_ylim()[1] - axx.get_ylim()[0]
        last = -1e9
        for y, name, col in finals:
            yy = max(y, last + span * 0.07)
            axx.annotate(name, (ep[-1], y), xytext=(ep[-1] + 1.2, yy), textcoords="data", fontsize=8.5, color=INK, va="center")
            last = yy
        axx.axvline(best_ep, color=MUTED, linewidth=0.8, linestyle=(0, (3, 3)))
        axx.set_title(title)
        axx.set_xlim(0, ep[-1] + 13)
    axes[-1].annotate(f"best.pt (epoch {best_ep:g})", (best_ep, axes[-1].get_ylim()[0]), xytext=(-4, 6),
                      textcoords="offset points", ha="right", fontsize=8, color=MUTED)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside upper right", frameon=False, ncol=3, fontsize=8.5)
    axes[-1].set_xlabel("Epoch")
    fig.savefig(a.out / "v2_validation_curves.png", dpi=180)
    plt.close(fig)
    print(f"wrote 3 figures to {a.out} (best epoch {best_ep:g})")


if __name__ == "__main__":
    main()
