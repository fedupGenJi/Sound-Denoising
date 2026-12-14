"""Build a real non-constant-noise test set: VoiceBank-DEMAND test speech + real sudden sounds from ESC-50.

No model ever trains on ESC-50, so this is out-of-domain for every system. For each test utterance, 1-3
events (dog barks, door knocks, keyboard typing, glass breaking, car horns, ...) are trimmed to their active
part and placed at random times, then the clip-level SNR is set to 0 or 5 dB. Mixtures are deterministic
(seed per utterance), so every model and every rerun sees the same files.

    python -m scripts.build_esc50_set --esc50 data/downloads/esc50/ESC-50-master

Writes data_16k/esc50_test/{clean,noisy}_{snr}dB/<utt>.wav and manifest.csv (events used per clip).
ESC-50: K. J. Piczak, "ESC: Dataset for Environmental Sound Classification", ACM MM 2015; CC BY-NC 3.0.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from src.dataset import load_ids, read_pair
from src.noise_aug import mix_at_snr

# sudden, non-speech sounds (human vocal sounds such as coughing or laughing are left out)
CATEGORIES = ["dog", "rooster", "door_wood_knock", "mouse_click", "keyboard_typing", "door_wood_creaks",
              "can_opening", "clock_alarm", "glass_breaking", "car_horn", "footsteps", "fireworks"]


def active_part(x: np.ndarray, sr: int = 16000, floor_db: float = 40.0) -> np.ndarray:
    """Trim leading/trailing parts more than floor_db below the loudest 20 ms frame (ESC-50 pads with silence)."""
    f = 320
    n = len(x) // f
    if n == 0:
        return x
    e = 10 * np.log10(np.mean(x[: n * f].reshape(n, f) ** 2, axis=1) + 1e-12)
    on = np.where(e > e.max() - floor_db)[0]
    return x[on[0] * f: (on[-1] + 1) * f]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--esc50", type=Path, default=Path("data/downloads/esc50/ESC-50-master"))
    p.add_argument("--manifest", type=Path, default=Path("data/manifests/test_ids.txt"))
    p.add_argument("--clean-dir", type=Path, default=Path("data_16k/test/clean"))
    p.add_argument("--noisy-dir", type=Path, default=Path("data_16k/test/noisy"))
    p.add_argument("--snrs", type=float, nargs="+", default=[0.0, 5.0])
    p.add_argument("--out", type=Path, default=Path("data_16k/esc50_test"))
    p.add_argument("--seed", type=int, default=2027)
    a = p.parse_args()

    meta = list(csv.DictReader((a.esc50 / "meta" / "esc50.csv").open()))
    missing = set(CATEGORIES) - {m["category"] for m in meta}
    if missing:
        raise SystemExit(f"categories not in ESC-50 meta: {missing}")
    clips = [m for m in meta if m["category"] in CATEGORIES]
    print(f"loading {len(clips)} ESC-50 clips from {len(CATEGORIES)} categories")
    events = []
    for m in clips:
        x, sr = sf.read(a.esc50 / "audio" / m["filename"], dtype="float32")
        if x.ndim > 1:
            x = x.mean(1)
        g = np.gcd(sr, 16000)
        x = resample_poly(x, 16000 // g, sr // g).astype(np.float32)
        x = active_part(x)
        if len(x) >= 1600 and np.max(np.abs(x)) > 0:
            events.append((m["filename"], m["category"], x))
    print(f"{len(events)} usable events")

    ids = load_ids(a.manifest)
    rows = []
    for snr in a.snrs:
        (a.out / f"clean_{snr:g}dB").mkdir(parents=True, exist_ok=True)
        (a.out / f"noisy_{snr:g}dB").mkdir(parents=True, exist_ok=True)
    for i, uid in enumerate(ids):
        clean, _ = read_pair(a.clean_dir, a.noisy_dir, uid)
        rng = np.random.default_rng([a.seed, i])
        noise = np.zeros(len(clean), np.float32)
        used = []
        for _ in range(int(rng.integers(1, 4))):
            name, cat, ev = events[int(rng.integers(0, len(events)))]
            ev = ev[: len(clean)]
            start = int(rng.integers(0, len(clean) - len(ev) + 1))
            gain = 10 ** (rng.uniform(-6, 0) / 20)  # events differ in loudness within a clip
            noise[start: start + len(ev)] += gain * ev / (np.sqrt(np.mean(ev ** 2)) + 1e-9)
            used.append(f"{cat}:{name}@{start / 16000:.2f}s")
        for snr in a.snrs:
            mix, _ = mix_at_snr(clean, noise, snr)
            c = clean.copy()
            peak = float(np.max(np.abs(mix)))
            if peak > 0.99:
                c, mix = c * (0.99 / peak), mix * (0.99 / peak)
            cp, npth = f"clean_{snr:g}dB/{uid}.wav", f"noisy_{snr:g}dB/{uid}.wav"
            sf.write(a.out / cp, c, 16000, subtype="PCM_16")
            sf.write(a.out / npth, mix, 16000, subtype="PCM_16")
            rows.append({"utt_id": uid, "snr": snr, "clean": cp, "noisy": npth, "events": " | ".join(used)})
        if (i + 1) % 200 == 0:
            print(f"{i + 1}/{len(ids)}")
    with (a.out / "manifest.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (a.out / "SOURCE.txt").write_text(
        "Speech: VoiceBank-DEMAND test set. Noise events: ESC-50 (K. J. Piczak, ACM MM 2015), CC BY-NC 3.0.\n"
        f"Categories: {', '.join(CATEGORIES)}. Built by scripts/build_esc50_set.py, seed {a.seed}.\n")
    print(f"wrote {len(rows)} mixtures to {a.out}")


if __name__ == "__main__":
    main()
