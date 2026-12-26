"""Picks the best clean-up for a recording by itself; there is no clean original to compare with.

Two models are tried on up to a minute of the recording:
- "standard" (weight 10) removes most noise, but cuts into voices recorded in an echoey room
- "room" (echo run) keeps those voices, but lets more noise through elsewhere
Where the room model keeps clearly more of the voice, the recording has echo and the room model is used. On held-out
speakers this choice comes within 0.1-0.4 dB SI-SDR of always being right; choosing by DNSMOS is close to a coin flip.
The second pass for steady noise then runs only where such noise is loud enough to hear.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from src.enhance import load_enhancer
from src.steady_cleanup import steady_cleanup

SR = 16000
ROOM_GAP_DB = 0.3  # set on validation speakers: ordinary recordings stay below 0.1, echoey ones are mostly above 0.5
AUDIBLE_DB = 25.0  # noise further than this below the voice is left alone: the second pass would only cost voice


def frame_db(x: np.ndarray, size: int = 320) -> np.ndarray:
    n = len(x) // size
    return 10 * np.log10(np.mean(x[: n * size].reshape(n, size) ** 2, axis=1) + 1e-12)


def voice_gap(standard: np.ndarray, room: np.ndarray) -> float:
    """How much louder (dB) the voice is in the room model's output, over the frames with speech."""
    a, b = frame_db(standard), frame_db(room)
    top = np.maximum(a, b)
    return float(np.median((b - a)[top > np.percentile(top, 95) - 20]))


def noise_below_voice(noisy: np.ndarray, clean: np.ndarray) -> float | None:
    """Level of the gaps in the input below the voice (dB); None without enough gaps."""
    b = frame_db(clean)
    voice = np.percentile(b, 95)
    gaps = b < voice - 30
    if gaps.sum() < 15:
        return None
    return float(voice - 10 * np.log10(np.mean(10 ** (frame_db(noisy)[gaps] / 10))))


def excerpt(x: np.ndarray, parts: int = 3, part_s: float = 20.0) -> np.ndarray:
    """The loudest 20 seconds of each third of a long recording; a short one as it is."""
    size = int(part_s * SR)
    if len(x) <= parts * size:
        return x
    out = []
    for third in np.array_split(x, parts):
        starts = np.arange(0, len(third) - size + 1, SR)
        total = np.concatenate([[0.0], np.cumsum(third.astype(np.float64) ** 2)])
        s = starts[np.argmax(total[starts + size] - total[starts])]
        out.append(third[s: s + size])
    return np.concatenate(out)


class AutoCleaner:
    def __init__(self, standard: Path | str, room: Path | str, device=None):
        self.standard, self.room = load_enhancer(standard, device), load_enhancer(room, device)
        self.device = self.standard.device

    def __call__(self, x: np.ndarray, progress=lambda share: None) -> tuple[np.ndarray, dict]:
        """x: [samples, channels] at 16 kHz -> (cleaned, what was chosen)."""
        sample = np.ascontiguousarray(excerpt(x.mean(axis=1)), dtype=np.float32)
        total = x.size + 2 * len(sample)
        a = self.standard(sample, progress=lambda s: progress(s * len(sample) / total))
        b = self.room(sample, progress=lambda s: progress((1 + s) * len(sample) / total))
        gap = voice_gap(a, b)
        model, first = (self.room, b) if gap > ROOM_GAP_DB else (self.standard, a)
        if x.shape[1] == 1 and len(sample) == len(x):
            out = [first]
        else:
            n = len(x)
            out = [model(np.ascontiguousarray(x[:, c]), progress=lambda s, c=c: progress((2 * len(sample) + (c + s) * n) / total))
                   for c in range(x.shape[1])]
        level = noise_below_voice(x.mean(axis=1), np.mean(out, axis=0))
        second = 0.0
        if level is not None and level < AUDIBLE_DB:
            done = [steady_cleanup(x[:, c], y) for c, y in enumerate(out)]
            out, second = [y for y, _ in done], max(s for _, s in done)
        progress(1.0)
        return np.stack(out, axis=1), {"model": "room" if model is self.room else "standard", "voice_gap_db": round(gap, 2),
                                       "noise_below_voice_db": level and round(level), "second_pass": round(second, 2)}
