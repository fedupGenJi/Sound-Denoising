"""Pack everything the Kaggle sessions need into one zip to upload as a private Kaggle dataset.

    python -m scripts.pack_for_kaggle            # -> kaggle_upload.zip (about 2.5 GB)

Contents: data_16k/{train,test,esc50_test}, checkpoints/best.pt (v1), checkpoints_v2/best.pt (v2).
WAV files are stored without compression (they barely compress), so packing is quick and light.
"""
from __future__ import annotations

import argparse
import zipfile
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=Path("kaggle_upload.zip"))
    a = p.parse_args()
    parts = [Path("data_16k/train"), Path("data_16k/test"), Path("data_16k/esc50_test"),
             Path("checkpoints/best.pt"), Path("checkpoints_v2/best.pt")]
    missing = [str(x) for x in parts if not x.exists()]
    if missing:
        raise SystemExit(f"missing: {missing} (build esc50_test with scripts.build_esc50_set first)")
    n = 0
    with zipfile.ZipFile(a.out, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as z:
        for part in parts:
            files = [part] if part.is_file() else sorted(f for f in part.rglob("*") if f.is_file())
            for f in files:
                z.write(f, f.as_posix())
                n += 1
            print(f"{part}: {len(files)} files", flush=True)
    print(f"wrote {a.out} ({a.out.stat().st_size / 1e9:.2f} GB, {n} files)")


if __name__ == "__main__":
    main()
