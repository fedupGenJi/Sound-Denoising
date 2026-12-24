"""Compare the Phase B room fine-tunes (control, echo, steady noise, both) and pick one.

    python -m scripts.room_summary --runs-dir kaggle_results_3.0/runs --eval kaggle_results_3.0/eval

The run is chosen on the validation speakers only (last row of each log.csv), with a rule fixed before training:
the highest SI-SDR in simulated rooms (mean of steady and burst noise at 5 dB) among the runs that lose at most
MAX_SISDR_LOSS dB SI-SDR and MAX_STOI_LOSS STOI against the control on dry speech, in every condition.
The test-set tables are reported for the paper and play no part in the choice.
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

from scripts.finetune_summary import METRICS, VAL, table

# wider than for the pause fine-tunes: a small loss on dry studio speech is worth several dB in real rooms
MAX_SISDR_LOSS, MAX_STOI_LOSS = 0.5, 0.005
RUNS = {"control": "Q_room_control_s1", "echo": "Q_room_echo_s1", "steady": "Q_room_steady_s1", "both": "Q_room_both_s1"}
ROOM = ["room_const", "room_burst"]
TEST = [("standard", "original", "Original"), ("conditions", "constant@5dB", "Steady 5 dB"), ("conditions", "burst@0dB", "Burst 0 dB"),
        ("esc50", "esc50@0dB", "ESC-50 0 dB"), ("room", "room_quiet", "Room, no noise"), ("room", "room_constant@15dB", "Room, steady 15 dB"),
        ("room", "room_constant@5dB", "Room, steady 5 dB"), ("room", "room_burst@5dB", "Room, burst 5 dB")]


def choose(val: dict[str, dict]) -> tuple[str, dict[str, bool]]:
    """(chosen run, run -> within the allowed loss on dry speech). val must contain "control"."""
    ref = val["control"]
    ok = {r: all(ref[f"{c}_sisdr"] - v[f"{c}_sisdr"] <= MAX_SISDR_LOSS and ref[f"{c}_stoi"] - v[f"{c}_stoi"] <= MAX_STOI_LOSS for c in VAL)
          for r, v in val.items()}
    return max((r for r in val if ok[r]), key=lambda r: np.mean([val[r][f"{c}_sisdr"] for c in ROOM])), ok


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    p = argparse.ArgumentParser()
    p.add_argument("--runs-dir", type=Path, required=True)
    p.add_argument("--eval", type=Path, default=None, help="evaluate.py output; without it only the validation table is written")
    p.add_argument("--out", type=Path, default=None)
    a = p.parse_args()

    val = {}
    for label, name in RUNS.items():
        if (a.runs_dir / name / "DONE").exists():
            with (a.runs_dir / name / "log.csv").open(newline="") as f:
                val[label] = {k: float(v) for k, v in list(csv.DictReader(f))[-1].items() if k != "best"}
    if "control" not in val:
        raise SystemExit(f"the control run {RUNS['control']} is not finished in {a.runs_dir}")
    best, ok = choose(val)

    md = ["## Fine-tuning for rooms and steady noise", "",
          f"Validation speakers (p226, p227), last epoch. Allowed loss on dry speech against the control: {MAX_SISDR_LOSS} dB SI-SDR and "
          f"{MAX_STOI_LOSS} STOI in every condition.", ""]
    md += table(["Run", "Room steady SI-SDR", "Room burst SI-SDR", "Room no-noise SI-SDR", *(f"Dry {c} SI-SDR" for c in VAL), *(f"Dry {c} STOI" for c in VAL), "Within limits"],
                [[f"**{r}**" if r == best else r, *(f"{v[c + '_sisdr']:.2f}" for c in [*ROOM, "room_quiet", *VAL]),
                  *(f"{v[c + '_stoi']:.4f}" for c in VAL), "yes" if ok[r] else "no"] for r, v in val.items()])
    md += [f"Chosen run: **{best}**.", ""]

    if a.eval:
        systems = [("noisy", "noisy input"), ("v1", "v1"), ("v2", "v2"), ("v2_quiet", "v2, weight 10"), *((RUNS[r], r) for r in val)]
        md += ["Test set (824 clips), for reporting only. In rooms the reference is the speech in the room, without the noise.", ""]
        for key, title, nd in METRICS:
            rows = []
            for s, label in systems:
                cells = []
                for suite, cond, _ in TEST:
                    f = a.eval / "per_utt" / suite / cond / f"{s}.csv"
                    x = [float(r[key]) for r in csv.DictReader(f.open(newline="")) if r[key] not in ("", "None", "nan", "inf")] if f.exists() else []
                    x = [] if s == "noisy" and cond == "room_quiet" else x  # input and reference are identical there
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
