"""Architecture figure for the paper: v1 and v2 side by side, plus what their recurrent layers look at.

    python -m scripts.plot_architecture        # -> docs/results/fig_architecture.{png,pdf}

Stages are drawn in the same columns for both models so the differences line up. Block height follows the
number of frequency bins at that stage (257 -> 33), so the encoder/decoder shape is visible. Shapes are
channels x frequency bins, checked against a forward pass of src/model.py and src/model_v2.py.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

INK, MUTED, RULE = "#191919", "#5b636e", "#c9ced6"
CONV_FILL, CONV_EDGE = "#eceff3", "#5b636e"
V1_EDGE, V1_FILL = "#f47230", "#fde0cf"
V2_EDGE, V2_FILL = "#257de0", "#d6e7fb"
MASK_EDGE, MASK_FILL = "#00a389", "#d2f0e8"
IO_FILL = "#ffffff"

COL = 1.78  # distance between stage columns
W = 1.12  # block width


def height(bins: int) -> float:
    return 0.9 + 2.1 * bins / 257


def block(ax, col, yc, bins, name, shape, kind="conv", rnn_edge=None, rnn_fill=None, h=None):
    x = col * COL
    h = height(bins) if h is None else h
    fill, edge = {"conv": (CONV_FILL, CONV_EDGE), "rnn": (rnn_fill, rnn_edge), "mask": (MASK_FILL, MASK_EDGE),
                  "io": (IO_FILL, INK)}[kind]
    ax.add_patch(FancyBboxPatch((x - W / 2, yc - h / 2), W, h, boxstyle="round,pad=0,rounding_size=0.12",
                                fc=fill, ec=edge, lw=1.4 if kind != "conv" else 1.0, zorder=3))
    ax.text(x, yc - 1.72, name, ha="center", va="top", fontsize=8.4, color=INK, linespacing=1.15)
    if shape:  # fixed line below a two-line label slot, so shapes line up across the row
        ax.text(x, yc - 2.55, shape, ha="center", va="top", fontsize=7.8, color=MUTED, family="monospace")
    return {"x": x, "top": yc + h / 2, "l": x - W / 2, "r": x + W / 2}


def arrow(ax, a, b, yc):
    ax.add_patch(FancyArrowPatch((a["r"], yc), (b["l"], yc), arrowstyle="-|>", mutation_scale=9, lw=1.0,
                                 color=MUTED, zorder=2, shrinkA=1, shrinkB=1))


def skip(ax, a, b, level, yc):
    y = yc + 1.72 + 0.3 * level
    ax.plot([a["x"], a["x"], b["x"]], [a["top"], y, y], color=MUTED, lw=0.9, ls=(0, (3, 2)), zorder=1)
    ax.add_patch(FancyArrowPatch((b["x"], y), (b["x"], b["top"]), arrowstyle="-|>", mutation_scale=8, lw=0.9,
                                 color=MUTED, ls=(0, (3, 2)), zorder=1, shrinkA=0, shrinkB=1))


def row(ax, yc, stages, skips, title):
    ax.text(-0.45 * COL, yc + 3.1, title, ha="left", va="bottom", fontsize=11.5, color=INK, fontweight="bold")
    drawn = {}
    for st in stages:
        drawn[st["col"]] = block(ax, yc=yc, **st)
    cols = sorted(drawn)
    for a, b in zip(cols, cols[1:]):
        arrow(ax, drawn[a], drawn[b], yc)
    for level, (a, b) in enumerate(skips):
        skip(ax, drawn[a], drawn[b], level, yc)
    return drawn


def grid(ax, x0, y0, title, steps, edge, fill):
    """Schematic bottleneck tensor: bands (rows) x frames (columns); highlight what each GRU runs along."""
    nr, nc, s = 7, 12, 0.34
    for i in range(nr):
        for j in range(nc):
            ax.add_patch(Rectangle((x0 + j * s, y0 + i * s), s, s, fc="#f6f7f9", ec=RULE, lw=0.6, zorder=2))
    for kind, idx in steps:
        if kind == "band":  # one frequency band, all frames: GRU along time
            ax.add_patch(Rectangle((x0, y0 + idx * s), nc * s, s, fc=fill, ec=edge, lw=1.3, zorder=3))
            ax.add_patch(FancyArrowPatch((x0 + 0.1, y0 + (idx + 0.5) * s), (x0 + nc * s - 0.1, y0 + (idx + 0.5) * s),
                                         arrowstyle="<|-|>", mutation_scale=8, lw=1.1, color=INK, zorder=4))
        else:  # one frame, all bands: GRU along frequency
            ax.add_patch(Rectangle((x0 + idx * s, y0), s, nr * s, fc=fill, ec=edge, lw=1.3, zorder=3))
            ax.add_patch(FancyArrowPatch((x0 + (idx + 0.5) * s, y0 + 0.1), (x0 + (idx + 0.5) * s, y0 + nr * s - 0.1),
                                         arrowstyle="<|-|>", mutation_scale=8, lw=1.1, color=INK, zorder=4))
    ax.text(x0 + nc * s / 2, y0 - 0.18, "time frames (T) →", ha="center", va="top", fontsize=7.8, color=MUTED)
    ax.text(x0 - 0.15, y0 + nr * s / 2, "frequency\nbands (33)", ha="right", va="center", fontsize=7.8, color=MUTED)
    ax.text(x0 + nc * s / 2, y0 + nr * s + 0.2, title, ha="center", va="bottom", fontsize=9, color=INK, fontweight="bold")
    return x0 + nc * s


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=Path("docs/results/fig_architecture"))
    a = p.parse_args()

    fig, ax = plt.subplots(figsize=(15, 11.2))
    ax.set_xlim(-0.75 * COL, 12.6 * COL)
    ax.set_ylim(0.25, 21.3)
    ax.axis("off")

    y1, y2 = 16.6, 8.9
    v1 = dict(rnn_edge=V1_EDGE, rnn_fill=V1_FILL)
    v2 = dict(rnn_edge=V2_EDGE, rnn_fill=V2_FILL)
    row(ax, y1, [
        dict(col=0, bins=257, name="Noisy STFT\n(raw re, im)", shape="2×257", kind="io"),
        dict(col=2, bins=129, name="Encoder 1", shape="16×129"),
        dict(col=3, bins=65, name="Encoder 2", shape="32×65"),
        dict(col=4, bins=33, name="Encoder 3", shape="64×33"),
        dict(col=5.5, bins=33, name="BiGRU across time\n(per band)", shape="64×33", kind="rnn", **v1),
        dict(col=7, bins=33, name="Decoder 3", shape="32×33"),
        dict(col=8, bins=65, name="Decoder 2", shape="16×65"),
        dict(col=9, bins=129, name="Decoder 1", shape="16×129"),
        dict(col=10, bins=129, name="1×1 conv\n(129 bins)", shape="2×129", kind="mask"),
        dict(col=11, bins=257, name="Resize to 257\n(unbounded)", shape="2×257", kind="mask"),
        dict(col=12, bins=257, name="× noisy STFT\n→ inverse STFT", shape="waveform", kind="io", h=1.2),
    ], [(4, 7), (3, 8), (2, 9)], "(a)  v1: CompactNonCausalCRNUNet  ·  195,138 parameters")
    row(ax, y2, [
        dict(col=0, bins=257, name="Compressed\nSTFT |X|^0.3", shape="3×257", kind="io"),
        dict(col=1, bins=257, name="Stem", shape="32×257"),
        dict(col=2, bins=129, name="Encoder 1", shape="32×129"),
        dict(col=3, bins=65, name="Encoder 2", shape="48×65"),
        dict(col=4, bins=33, name="Encoder 3", shape="64×33"),
        dict(col=5, bins=33, name="Dual-path\nblock 1", shape="64×33", kind="rnn", **v2),
        dict(col=6, bins=33, name="Dual-path\nblock 2", shape="64×33", kind="rnn", **v2),
        dict(col=7, bins=65, name="Decoder 3", shape="48×65"),
        dict(col=8, bins=129, name="Decoder 2", shape="32×129"),
        dict(col=9, bins=257, name="Decoder 1", shape="32×257"),
        dict(col=10, bins=257, name="Decoder 0", shape="32×257"),
        dict(col=11, bins=257, name="Bounded mask\n|M| ≤ 1", shape="2×257", kind="mask"),
        dict(col=12, bins=257, name="× noisy STFT\n→ inverse STFT", shape="waveform", kind="io", h=1.2),
    ], [(4, 7), (3, 8), (2, 9), (1, 10)], "(b)  v2: DPCRN  ·  711,618 parameters")

    # (c) what the recurrent layers look at
    yc = 1.2
    ax.text(-0.45 * COL, yc + 3.75, "(c)  What the recurrent layers look at (bottleneck tensor: 64 channels × 33 frequency bands × T frames)",
            ha="left", va="bottom", fontsize=11.5, color=INK, fontweight="bold")
    xe = grid(ax, 0.9 * COL, yc, "v1: BiGRU along time, per band", [("band", 3)], V1_EDGE, V1_FILL)
    ax.text(xe + 0.35, yc + 1.2, "Each band is processed on its own.\nA sudden broadband burst is judged\nband by band against that band's\nnoise over the whole clip.",
            ha="left", va="center", fontsize=8.4, color=INK, linespacing=1.3)
    xe = grid(ax, 7.0 * COL, yc, "v2 dual-path block (× 2): frequency, then time", [("frame", 5), ("band", 3)], V2_EDGE, V2_FILL)
    ax.text(xe + 0.35, yc + 1.2, "1. BiGRU along frequency inside each frame:\n    sees a burst's broadband shape at once.\n"
            "2. BiGRU along time inside each band:\n    compares it with the noise before and after.",
            ha="left", va="center", fontsize=8.4, color=INK, linespacing=1.3)

    # legend
    lx, ly = -0.45 * COL, 20.95
    for i, (fc, ec, lab) in enumerate([(CONV_FILL, CONV_EDGE, "Conv 3×3 + BatchNorm + activation"),
                                       (V1_FILL, V1_EDGE, "Recurrent (v1)"), (V2_FILL, V2_EDGE, "Recurrent (v2)"),
                                       (MASK_FILL, MASK_EDGE, "Mask output")]):
        x = lx + [0, 4.7, 7.3, 9.9][i]
        ax.add_patch(FancyBboxPatch((x, ly - 0.17), 0.42, 0.34, boxstyle="round,pad=0,rounding_size=0.06", fc=fc, ec=ec, lw=1.1))
        ax.text(x + 0.55, ly, lab, va="center", fontsize=8.2, color=INK)
    ax.plot([lx + 12.5, lx + 12.92], [ly, ly], color=MUTED, lw=0.9, ls=(0, (3, 2)))
    ax.text(lx + 13.05, ly, "Skip connection (concatenated)", va="center", fontsize=8.2, color=INK)
    ax.text(lx, ly - 0.55, "Block height ∝ frequency bins at that stage. Shapes are channels × frequency bins; "
            "every stage keeps all T time frames (125 per second of audio).", va="center", fontsize=8.2, color=MUTED)

    fig.tight_layout(pad=0.4)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out.with_suffix(".png"), dpi=200)
    fig.savefig(a.out.with_suffix(".pdf"))
    print("wrote", a.out.with_suffix(".png"), "and", a.out.with_suffix(".pdf"))


if __name__ == "__main__":
    main()
