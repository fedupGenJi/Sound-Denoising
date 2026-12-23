"""Compare the Phase B fine-tunes of v2 (asymmetric loss weight 1, 3, 10, 30) and pick a weight.

    python -m scripts.finetune_summary --runs-dir kaggle_results/finetune/runs --eval kaggle_results/finetune/eval

The weight is chosen on the validation speakers only (last row of each run's log.csv), with a rule fixed before
training: the most noise removed in pauses (mean over original, steady and burst noise) among the weights that lose
at most MAX_SISDR_LOSS dB SI-SDR and MAX_STOI_LOSS STOI against the control (weight 1) in every condition.
The test-set table is reported for the paper and plays no part in the choice.
"""
from __future__ import annotations

import argparse
import csv
import re
import sys
from pathlib import Path

import numpy as np

MAX_SISDR_LOSS, MAX_STOI_LOSS = 0.2, 0.003
VAL = ["orig", "const", "burst"]
TEST = [("standard", "original", "Original"), ("conditions", "constant@0dB", "Steady 0 dB"), ("conditions", "constant@5dB", "Steady 5 dB"),
        ("conditions", "burst@0dB", "Burst 0 dB"), ("esc50", "esc50@0dB", "ESC-50 0 dB")]
METRICS = [("nr_pause_db", "Noise removed in pauses (dB)", 1), ("si_sdr", "SI-SDR (dB)", 2), ("pesq", "PESQ", 3), ("stoi", "STOI", 4),
           ("speech_level_db", "Speech level vs clean (dB, 0 = intact)", 2)]


def table(head, rows):
    return ["| " + " | ".join(head) + " |", "| :--- |" + " ---: |" * (len(head) - 1), *("| " + " | ".join(r) + " |" for r in rows), ""]


def choose(val: dict[int, dict]) -> tuple[int, dict[int, bool]]:
    """(chosen weight, weight -> within the allowed quality loss). val must contain the control, weight 1."""
    ref = val[1]
    ok = {w: all(ref[f"{c}_sisdr"] - r[f"{c}_sisdr"] <= MAX_SISDR_LOSS and ref[f"{c}_stoi"] - r[f"{c}_stoi"] <= MAX_STOI_LOSS for c in VAL)
          for w, r in val.items()}
    return max((w for w in val if ok[w]), key=lambda w: np.mean([val[w][f"{c}_nr_pause"] for c in VAL])), ok


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    p = argparse.ArgumentParser()
    p.add_argument("--runs-dir", type=Path, required=True)
    p.add_argument("--eval", type=Path, default=None, help="evaluate.py output; without it only the validation table is written")
    p.add_argument("--out", type=Path, default=None)
    a = p.parse_args()

    val = {}
    for run in a.runs_dir.glob("P_ft_asym*_s1"):
        if (run / "DONE").exists():
            with (run / "log.csv").open(newline="") as f:
                last = list(csv.DictReader(f))[-1]
            val[int(re.search(r"asym(\d+)", run.name)[1])] = {k: float(v) for k, v in last.items() if k != "best"}
    if 1 not in val:
        raise SystemExit(f"the control run P_ft_asym1_s1 is not finished in {a.runs_dir}")
    val = dict(sorted(val.items()))
    best, ok = choose(val)

    md = ["## Fine-tuning v2 for quieter pauses", "",
          f"Validation speakers (p226, p227), last epoch. Allowed loss against weight 1: {MAX_SISDR_LOSS} dB SI-SDR and {MAX_STOI_LOSS} STOI in every condition.", ""]
    md += table(["Weight", *(f"Pauses {c}" for c in VAL), *(f"SI-SDR {c}" for c in VAL), *(f"STOI {c}" for c in VAL), "Within limits"],
                [[f"**{w}**" if w == best else str(w), *(f"{r[c + '_nr_pause']:.1f}" for c in VAL), *(f"{r[c + '_sisdr']:.2f}" for c in VAL),
                  *(f"{r[c + '_stoi']:.4f}" for c in VAL), "yes" if ok[w] else "no"] for w, r in val.items()])
    md += [f"Chosen weight: **{best}**" + (" (the control: no higher weight gave quieter pauses within the limits)" if best == 1 else "") + ".", ""]

    if a.eval:
        systems = [("v1", "v1"), ("v2", "v2"), *((f"P_ft_asym{w}_s1", f"weight {w}") for w in val)]
        md += ["Test set (824 clips), for reporting only:", ""]
        for key, title, nd in METRICS:
            rows = []
            for s, label in systems:
                cells = []
                for suite, cond, _ in TEST:
                    f = a.eval / "per_utt" / suite / cond / f"{s}.csv"
                    x = [float(r[key]) for r in csv.DictReader(f.open(newline="")) if r[key] not in ("", "None", "nan")] if f.exists() else []
                    cells.append(f"{np.mean(x):.{nd}f}" if x else "–")
                rows.append([label, *cells])
            md += [f"**{title}**", ""] + table(["Model", *(t for *_, t in TEST)], rows)
    text = "\n".join(md)
    print(text)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
