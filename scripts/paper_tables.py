"""Tables, significance tests and figures for the paper, from scripts/evaluate.py output.

    python -m scripts.paper_tables --eval eval --out eval/tables

Writes (markdown + CSV, LaTeX for the main tables):
  table_standard     VoiceBank-DEMAND test set, original noise: PESQ CSIG CBAK COVL SSNR STOI SI-SDR
  table_2x2          architecture x training data, mean +- std over seeds, plus main effects and interaction
  table_ablation     single changes to the v2 recipe (D), difference to D
  stats              paired Wilcoxon signed-rank tests + bootstrap 95% CIs of mean differences, Holm-corrected
  fig_snr_sweep.png  SI-SDR / PESQ / STOI vs SNR, steady vs burst noise
  fig_2x2.png        interaction plot (architecture x data), error bars = std over seeds
"""
from __future__ import annotations

import argparse
import csv
import re
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import wilcoxon

GRAY, ORANGE, BLUE, AQUA, PURPLE = "#9c9c9c", "#f47230", "#257de0", "#00a389", "#b8337a"  # validated for colour-blind separation
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.titlesize": 9.5, "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 0.6,
})

CELLS = {"A_v1_static": "v1 arch + fixed pairs", "B_v1_dynamic": "v1 arch + remix/bursts",
         "C_dpcrn_static": "v2 arch + fixed pairs", "D_dpcrn_dynamic": "v2 arch + remix/bursts"}
ABLATIONS = {"E_v1wide_dynamic_s1": "v1 arch widened to v2 size (capacity control)",
             "F_no_bursts_s1": "no bursts/clicks/switches in remix", "G_no_compress_s1": "no input compression",
             "H_unbounded_mask_s1": "unbounded mask", "I_time_only_rnn_s1": "no across-frequency GRU",
             "J_no_asym_loss_s1": "no asymmetric loss"}
STD_METRICS = [("pesq", "PESQ"), ("csig", "CSIG"), ("cbak", "CBAK"), ("covl", "COVL"), ("ssnr", "SSNR"),
               ("stoi", "STOI"), ("si_sdr", "SI-SDR")]
# (suite, condition, metric, header)
COND_COLS = [("standard", "original", "pesq", "PESQ orig"), ("standard", "original", "si_sdr", "SI-SDR orig"),
             ("conditions", "constant@0dB", "si_sdr", "SI-SDR steady 0"), ("conditions", "burst@0dB", "si_sdr", "SI-SDR burst 0"),
             ("conditions", "burst@0dB", "stoi", "STOI burst 0"), ("conditions", "burst@0dB", "pesq", "PESQ burst 0"),
             ("esc50", "esc50@0dB", "si_sdr", "SI-SDR ESC-50 0"), ("esc50", "esc50@0dB", "pesq", "PESQ ESC-50 0")]


def num(v):
    try:
        x = float(v)
        return x if np.isfinite(x) else np.nan
    except (TypeError, ValueError):
        return np.nan


class Results:
    def __init__(self, root: Path):
        self.d = {}  # (suite, cond, system) -> {uid: row}
        for f in (root / "per_utt").glob("*/*/*.csv"):
            suite, cond, system = f.parent.parent.name, f.parent.name, f.stem
            self.d[(suite, cond, system)] = {r["utt_id"]: r for r in csv.DictReader(f.open())}

    def systems(self):
        return sorted({k[2] for k in self.d})

    def vec(self, suite, cond, system, metric, uids=None):
        rows = self.d.get((suite, cond, system))
        if rows is None:
            return None
        uids = uids or sorted(rows)
        return np.array([num(rows[u].get(metric)) if u in rows else np.nan for u in uids])

    def mean(self, suite, cond, system, metric):
        v = self.vec(suite, cond, system, metric)
        return np.nan if v is None or np.all(np.isnan(v)) else float(np.nanmean(v))

    def uids(self, suite, cond, system):
        return sorted(self.d.get((suite, cond, system), {}))


def seeds_of(res: Results, cell: str) -> list[str]:
    return sorted(s for s in res.systems() if re.fullmatch(rf"{cell}_s\d+", s))


def cell_stat(res, cell, suite, cond, metric):
    vals = [res.mean(suite, cond, s, metric) for s in seeds_of(res, cell)]
    vals = [v for v in vals if np.isfinite(v)]
    if not vals:
        return np.nan, np.nan, 0
    return float(np.mean(vals)), float(np.std(vals, ddof=1)) if len(vals) > 1 else np.nan, len(vals)


def cell_vec(res, cell, suite, cond, metric):
    """Per-utterance score averaged over a cell's seeds (for paired tests)."""
    seeds = seeds_of(res, cell)
    if not seeds:
        return None, None
    uids = res.uids(suite, cond, seeds[0])
    vs = np.stack([res.vec(suite, cond, s, metric, uids) for s in seeds])
    if np.all(np.isnan(vs)):
        return None, None
    with np.errstate(all="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            return np.nanmean(vs, axis=0), uids


def fmt(m, s=np.nan, digits=2):
    if not np.isfinite(m):
        return "–"
    return f"{m:.{digits}f}" + (f" ± {s:.{digits}f}" if np.isfinite(s) else "")


def digits_for(metric):
    return 3 if metric in ("stoi",) else 2


def write_table(out: Path, name: str, header: list[str], rows: list[list[str]], note: str = "", latex: bool = True):
    md = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)] + ["| " + " | ".join(r) + " |" for r in rows]
    (out / f"{name}.md").write_text("\n".join(md) + ("\n\n" + note if note else "") + "\n", encoding="utf-8")
    with (out / f"{name}.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    if latex:
        esc = lambda s: s.replace("±", r"$\pm$").replace("_", r"\_").replace("–", "--").replace("%", r"\%")
        tex = [r"\begin{tabular}{l" + "c" * (len(header) - 1) + "}", r"\toprule",
               " & ".join(esc(h) for h in header) + r" \\", r"\midrule"]
        tex += [" & ".join(esc(c) for c in r) + r" \\" for r in rows]
        tex += [r"\bottomrule", r"\end{tabular}"]
        (out / f"{name}.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")
    return "\n".join(md)


# ---------------------------------------------------------------- statistics
def paired(a: np.ndarray, b: np.ndarray, n_boot: int = 10000, seed: int = 0):
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = a[ok], b[ok]
    d = a - b
    if len(d) < 5:
        return dict(n=len(d), diff=np.nan, lo=np.nan, hi=np.nan, p=np.nan, win=np.nan)
    rng = np.random.default_rng(seed)
    boots = d[rng.integers(0, len(d), (n_boot, len(d)))].mean(1)
    p = wilcoxon(a, b).pvalue if np.any(d != 0) else 1.0
    return dict(n=len(d), diff=float(d.mean()), lo=float(np.percentile(boots, 2.5)), hi=float(np.percentile(boots, 97.5)),
                p=float(p), win=float(np.mean(d > 0)))


def holm(ps: list[float]) -> list[float]:
    order = np.argsort(ps)
    m = len(ps)
    adj = np.empty(m)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * ps[i])
        adj[i] = min(1.0, run)
    return list(adj)


# ---------------------------------------------------------------- main
def main():
    import sys
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")  # Windows consoles cannot print some symbols
    p = argparse.ArgumentParser()
    p.add_argument("--eval", type=Path, default=Path("eval"))
    p.add_argument("--out", type=Path, default=None)
    a = p.parse_args()
    out = a.out or a.eval / "tables"
    out.mkdir(parents=True, exist_ok=True)
    res = Results(a.eval)
    systems = res.systems()
    report = [f"# Paper tables ({a.eval})", ""]

    # 1. standard VoiceBank-DEMAND table
    rows = []
    std_systems = [s for s in ["noisy", "v1", "v2"] if s in systems]
    for s in std_systems:
        rows.append([{"noisy": "Noisy input", "v1": "v1 (original)", "v2": "v2 (original)"}[s]] +
                    [fmt(res.mean("standard", "original", s, m), digits=digits_for(m)) for m, _ in STD_METRICS])
    for cell, label in CELLS.items():
        if seeds_of(res, cell):
            stats = [cell_stat(res, cell, "standard", "original", m) for m, _ in STD_METRICS]
            rows.append([f"{label} ({len(seeds_of(res, cell))} seeds)"] + [fmt(m_, s_, digits_for(k)) for (m_, s_, _), (k, _) in zip(stats, STD_METRICS)])
    report += ["## Standard metrics, VoiceBank-DEMAND test set (824 clips, original noise)", "",
               write_table(out, "table_standard", ["System"] + [h for _, h in STD_METRICS], rows,
                           "Published reference row for the noisy input: PESQ 1.97, CSIG 3.35, CBAK 2.44, COVL 2.63, SSNR 1.68. "
                           "Add published baselines from the papers you cite to compare."), ""]

    # 2. 2x2
    rows, bycell = [], {}
    for cell, label in CELLS.items():
        if not seeds_of(res, cell):
            continue
        vals = [cell_stat(res, cell, su, co, m) for su, co, m, _ in COND_COLS]
        st = cell_stat(res, cell, "conditions", "constant@0dB", "si_sdr")
        bu = cell_stat(res, cell, "conditions", "burst@0dB", "si_sdr")
        bycell[cell] = vals
        rows.append([label, str(len(seeds_of(res, cell)))] + [fmt(m_, s_, 3 if "STOI" in h else 2) for (m_, s_, _), (_, _, _, h) in zip(vals, COND_COLS)]
                    + [fmt(st[0] - bu[0])])
    if rows:
        eff = []
        if len(bycell) == 4:
            for j, (_, _, _, h) in enumerate(COND_COLS):
                A, B, C, D = (bycell[c][j][0] for c in CELLS)
                eff.append((h, (B - A + D - C) / 2, (C - A + D - B) / 2, (D - C) - (B - A)))
        note = ("Mean ± standard deviation over seeds. Burst gap = SI-SDR steady 0 dB minus burst 0 dB (smaller = handles sudden "
                "noise as well as steady noise).")
        if eff:
            note += "\n\nMain effects (average change) and interaction:\n\n| Column | Data effect (remix+bursts) | Architecture effect (v2) | Interaction |\n|---|---|---|---|\n"
            note += "\n".join(f"| {h} | {d:+.2f} | {r:+.2f} | {i:+.2f} |" for h, d, r, i in eff)
        report += ["## 2x2: architecture x training data", "",
                   write_table(out, "table_2x2", ["Cell", "Seeds"] + [h for *_, h in COND_COLS] + ["Burst gap 0"], rows, note), ""]

    # 3. ablations
    ref = "D_dpcrn_dynamic_s1"
    if ref in systems:
        rows = []
        refv = [res.mean(su, co, ref, m) for su, co, m, _ in COND_COLS]
        rows.append(["D: v2 recipe (reference)"] + [fmt(v, digits=3 if "STOI" in h else 2) for v, (*_, h) in zip(refv, COND_COLS)])
        for name, label in ABLATIONS.items():
            if name not in systems:
                continue
            v = [res.mean(su, co, name, m) for su, co, m, _ in COND_COLS]
            rows.append([label] + [f"{x:.{3 if 'STOI' in h else 2}f} ({x - r:+.{3 if 'STOI' in h else 2}f})" if np.isfinite(x) else "–"
                                   for x, r, (*_, h) in zip(v, refv, COND_COLS)])
        report += ["## Ablations (single changes to the v2 recipe, seed 1; change vs D in brackets)", "",
                   write_table(out, "table_ablation", ["Variant"] + [h for *_, h in COND_COLS], rows), ""]

    # 4. statistics
    tests = []  # (family, label, a_vec, b_vec)
    for su, co, m, h in COND_COLS:
        if {"v1", "v2"} <= set(systems):
            uids = res.uids(su, co, "v1")
            if uids:
                tests.append(("v2 vs v1 (original models)", h, res.vec(su, co, "v2", m, uids), res.vec(su, co, "v1", m, uids)))
        for x, y in [("D_dpcrn_dynamic", "A_v1_static"), ("B_v1_dynamic", "A_v1_static"), ("C_dpcrn_static", "A_v1_static"),
                     ("D_dpcrn_dynamic", "B_v1_dynamic"), ("D_dpcrn_dynamic", "C_dpcrn_static")]:
            va, ua = cell_vec(res, x, su, co, m)
            vb, ub = cell_vec(res, y, su, co, m)
            if va is not None and vb is not None and ua == ub:
                tests.append((f"{x[0]} vs {y[0]} (2x2, seed-averaged)", h, va, vb))
        for name in ABLATIONS:
            if name in systems and ref in systems:
                uids = res.uids(su, co, ref)
                tests.append((f"{name.rsplit('_s', 1)[0]} vs D (ablation)", h, res.vec(su, co, name, m, uids), res.vec(su, co, ref, m, uids)))
    if tests:
        fams = defaultdict(list)
        for fam, h, va, vb in tests:
            r = paired(va, vb)
            if r["n"] >= 5:  # skip metrics that were not computed (e.g. PESQ without the pesq package)
                fams[fam].append((h, r))
        rows = []
        for fam, items in fams.items():
            adj = holm([r["p"] if np.isfinite(r["p"]) else 1.0 for _, r in items])
            for (h, r), pa in zip(items, adj):
                rows.append([fam, h, str(r["n"]), f"{r['diff']:+.3f}", f"[{r['lo']:+.3f}, {r['hi']:+.3f}]", f"{100 * r['win']:.0f}%",
                             f"{pa:.1e}", "yes" if pa < 0.05 else "no"])
        report += ["## Paired significance tests", "",
                   write_table(out, "stats", ["Comparison", "Metric", "n", "Mean diff", "95% CI (bootstrap)", "First better on",
                                              "p (Wilcoxon, Holm)", "p < 0.05"], rows,
                               "Per-utterance paired tests. Holm correction within each comparison family. Positive diff = first system higher.",
                               latex=False), ""]

    # 5. SNR sweep figure
    sweep = [s for s in ["noisy", "v1", "v2", "A_v1_static_s1", "D_dpcrn_dynamic_s1"] if ("sweep", "constant@0dB", s) in res.d]
    if sweep:
        snrs = sorted({float(c.split("@")[1][:-2]) for (su, c, _) in res.d if su == "sweep"})
        col = {"noisy": GRAY, "v1": ORANGE, "v2": BLUE, "A_v1_static_s1": PURPLE, "D_dpcrn_dynamic_s1": AQUA}
        name = {"noisy": "Noisy input", "v1": "v1 (original)", "v2": "v2 (original)",
                "A_v1_static_s1": "A: v1 arch + fixed pairs", "D_dpcrn_dynamic_s1": "D: v2 arch + remix/bursts"}
        mets = [(m, t) for m, t in [("si_sdr", "SI-SDR (dB)"), ("pesq", "PESQ"), ("stoi", "STOI")]
                if np.isfinite(res.mean("sweep", "constant@0dB", sweep[0], m))]
        fig, axes = plt.subplots(len(mets), 2, figsize=(10, 2.9 * len(mets)), sharex=True, squeeze=False, constrained_layout=True)
        for r, (m, t) in enumerate(mets):
            for c, cond in enumerate(["constant", "burst"]):
                ax = axes[r, c]
                for s in sweep:
                    ys = [res.mean("sweep", f"{cond}@{x:g}dB", s, m) for x in snrs]
                    mk = {"A_v1_static_s1": "s", "D_dpcrn_dynamic_s1": "^"}.get(s, "o")
                    ax.plot(snrs, ys, "-" + mk, ms=4, lw=1.6, color=col[s], label=name[s])
                ax.set_title(f"{t}, {'steady' if cond == 'constant' else 'burst'} noise")
                if r == len(mets) - 1:
                    ax.set_xlabel("Input SNR (dB)")
        h, l = axes[0, 0].get_legend_handles_labels()
        fig.legend(h, l, loc="outside upper right", ncol=len(sweep), frameon=False)
        fig.savefig(out / "fig_snr_sweep.png", dpi=170)
        plt.close(fig)
        report += ["![SNR sweep](fig_snr_sweep.png)", ""]

    # 6. 2x2 interaction figure
    if all(seeds_of(res, c) for c in CELLS):
        panels = [("conditions", "burst@0dB", "si_sdr", "SI-SDR, burst noise 0 dB"), ("standard", "original", "pesq", "PESQ, original noise"),
                  ("esc50", "esc50@0dB", "si_sdr", "SI-SDR, ESC-50 sudden sounds 0 dB")]
        panels = [pn for pn in panels if np.isfinite(cell_stat(res, "A_v1_static", pn[0], pn[1], pn[2])[0])]
        fig, axes = plt.subplots(1, len(panels), figsize=(3.6 * len(panels), 3.3), squeeze=False, constrained_layout=True)
        for ax, (su, co, m, t) in zip(axes[0], panels):
            for arch, cells, color in [("v1 architecture", ["A_v1_static", "B_v1_dynamic"], ORANGE),
                                       ("v2 architecture", ["C_dpcrn_static", "D_dpcrn_dynamic"], BLUE)]:
                st = [cell_stat(res, c, su, co, m) for c in cells]
                ax.errorbar([0, 1], [s[0] for s in st], yerr=[0 if not np.isfinite(s[1]) else s[1] for s in st],
                            fmt="-o", ms=6, lw=2, capsize=4, color=color, label=arch)
            ax.set_xticks([0, 1], ["fixed pairs", "remix + bursts"])
            ax.set_xlim(-0.3, 1.3)
            ax.set_title(t)
        h, l = axes[0, 0].get_legend_handles_labels()
        fig.legend(h, l, loc="outside upper right", ncol=2, frameon=False)
        fig.savefig(out / "fig_2x2.png", dpi=170)
        plt.close(fig)
        report += ["![2x2 interaction](fig_2x2.png)", ""]

    (out / "README.md").write_text("\n".join(report), encoding="utf-8")
    print("\n".join(report))
    print(f"\nwritten to {out}")


if __name__ == "__main__":
    main()
