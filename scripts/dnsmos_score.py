"""Score folders of audio with DNSMOS (no clean reference needed) and compare systems file by file.

    python -m scripts.dnsmos_score --system noisy=testaudio --system v1=outputs/testaudio_v1 \
        --system v2=outputs/testaudio_v2 --out outputs/dnsmos_testaudio

Files are matched by name after removing a "_denoised" suffix; anything is resampled to 16 kHz mono.
Writes per_file.csv and summary.md (mean SIG / BAK / OVRL per system; higher is better, 1..5).
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from scripts.compare_testaudio import load16
from src.dnsmos import DEFAULT_MODEL, DNSMOS


def main():
    import sys
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")  # Windows consoles cannot print some symbols
    p = argparse.ArgumentParser()
    p.add_argument("--system", action="append", required=True, help="name=folder, repeatable; the first is the reference set of names")
    p.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    p.add_argument("--skip", nargs="*", default=["clean"], help="skip files whose name contains any of these")
    p.add_argument("--out", type=Path, default=Path("outputs/dnsmos"))
    a = p.parse_args()
    systems = [s.split("=", 1) for s in a.system]
    dn = DNSMOS(a.model)

    def key(f: Path) -> str:
        return f.stem.removesuffix("_denoised")

    first = sorted(Path(systems[0][1]).glob("*.wav"))
    names = [key(f) for f in first if not any(s in f.stem.lower() for s in a.skip)]
    rows = []
    for name, folder in systems:
        files = {key(f): f for f in Path(folder).glob("*.wav")}
        for n in names:
            if n not in files:
                print(f"missing {n} in {folder}")
                continue
            rows.append({"file": n, "system": name, **dn(load16(files[n]))})
            r = rows[-1]
            print(f"{n:24s} {name:10s} SIG {r['dnsmos_sig']:.2f}  BAK {r['dnsmos_bak']:.2f}  OVRL {r['dnsmos_ovrl']:.2f}")

    a.out.mkdir(parents=True, exist_ok=True)
    with (a.out / "per_file.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    md = ["# DNSMOS P.835 (no reference; 1-5, higher is better)", "",
          "| File | System | SIG (speech) | BAK (background) | OVRL (overall) |", "|---|---|---|---|---|"]
    for r in rows:
        md.append(f"| {r['file']} | {r['system']} | {r['dnsmos_sig']:.2f} | {r['dnsmos_bak']:.2f} | {r['dnsmos_ovrl']:.2f} |")
    md += ["", "| Mean | System | SIG | BAK | OVRL |", "|---|---|---|---|---|"]
    for name, _ in systems:
        sel = [r for r in rows if r["system"] == name]
        md.append(f"| {len(sel)} files | {name} | " + " | ".join(
            f"{np.mean([r[k] for r in sel]):.2f}" for k in ("dnsmos_sig", "dnsmos_bak", "dnsmos_ovrl")) + " |")
    (a.out / "summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md[-(len(systems) + 2):]))


if __name__ == "__main__":
    main()
