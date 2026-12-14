"""Mean opinion scores from the listening test (scripts/make_listening_test.py).

    python -m scripts.analyze_listening --key listening_test/key.csv --ratings listening_test/ratings/*.csv

Reports MOS (overall quality) and BAK (background noise) per system and condition with 95% confidence
intervals (t-distribution over all ratings), and paired Wilcoxon tests of v2 vs v1 on per-stimulus-pair means.
"""
from __future__ import annotations

import argparse
import csv
import glob
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import t as student_t
from scipy.stats import wilcoxon


def ci95(v):
    v = np.asarray(v, float)
    if len(v) < 2:
        return np.nan
    return float(student_t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v)))


def main():
    import sys
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")  # Windows consoles cannot print some symbols
    p = argparse.ArgumentParser()
    p.add_argument("--key", type=Path, default=Path("listening_test/key.csv"))
    p.add_argument("--ratings", nargs="+", required=True)
    p.add_argument("--out", type=Path, default=Path("listening_test/results.md"))
    a = p.parse_args()
    key = {r["stimulus"]: r for r in csv.DictReader(a.key.open())}
    files = [f for pat in a.ratings for f in glob.glob(pat)]
    ratings = []
    for f in files:
        for r in csv.DictReader(open(f, encoding="utf-8")):
            if r["stimulus"] in key and r["ovrl"] and r["bak"]:
                ratings.append({**key[r["stimulus"]], "rater": r["rater"], "ovrl": float(r["ovrl"]), "bak": float(r["bak"])})
    raters = sorted({r["rater"] for r in ratings})
    systems = sorted({r["system"] for r in ratings}, key=lambda s: ["noisy", "v1", "v2", "clean"].index(s) if s in ["noisy", "v1", "v2", "clean"] else 9)
    conds = sorted({r["condition"] for r in ratings})
    md = [f"# Listening test: {len(raters)} raters, {len(ratings)} ratings", "",
          "| Condition | System | MOS overall (95% CI) | Background (95% CI) | n |", "|---|---|---|---|---|"]
    for cond in conds + ["all"]:
        for s in systems:
            sel = [r for r in ratings if r["system"] == s and (cond == "all" or r["condition"] == cond)]
            if sel:
                o, b = [r["ovrl"] for r in sel], [r["bak"] for r in sel]
                md.append(f"| {cond} | {s} | {np.mean(o):.2f} ± {ci95(o):.2f} | {np.mean(b):.2f} ± {ci95(b):.2f} | {len(sel)} |")
    if {"v1", "v2"} <= set(systems):
        md += ["", "| Scale | v2 − v1 (mean over item × rater) | Wilcoxon p | pairs |", "|---|---|---|---|"]
        for scale in ("ovrl", "bak"):
            pairs = defaultdict(dict)
            for r in ratings:
                if r["system"] in ("v1", "v2"):
                    pairs[(r["item"], r["condition"], r["rater"])][r["system"]] = r[scale]
            d = [(v["v2"], v["v1"]) for v in pairs.values() if len(v) == 2]
            if len(d) >= 5:
                x, y = np.array(d).T
                pv = wilcoxon(x, y).pvalue if np.any(x != y) else 1.0
                md.append(f"| {scale} | {np.mean(x - y):+.2f} | {pv:.1e} | {len(d)} |")
    a.out.write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
