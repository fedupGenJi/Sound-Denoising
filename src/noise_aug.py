"""Noise mixing and non-stationary noise generation.

VoiceBank-DEMAND mixtures are additive, so `noisy - clean` recovers the exact noise track of every
utterance (checked: correlation with the speech is ~0). These helpers turn those noise tracks into
"spiky" non-constant noise so the model can be trained and tested on it:

- bursts:    noise is held low and jumps up for short bursts (doors, clatter, passing traffic)
- modulate:  slow random level swings (fans ramping, crowd swells)
- impulses:  very short loud clicks / knocks
- switch:    the noise type changes mid-clip (transition noise)
"""
from __future__ import annotations

import numpy as np


def db_to_amp(db):
    return np.power(10.0, np.asarray(db) / 20.0)


def fit_length(x: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    """Random crop, or loop with a short crossfade, to exactly n samples."""
    if len(x) == 0:
        return np.zeros(n, np.float32)
    if len(x) >= n:
        s = int(rng.integers(0, len(x) - n + 1))
        return x[s : s + n].astype(np.float32, copy=True)
    fade = min(160, len(x) // 4)
    out = x.astype(np.float32, copy=True)
    while len(out) < n:
        nxt = x.astype(np.float32, copy=True)
        if fade > 0:
            ramp = np.linspace(0, 1, fade, dtype=np.float32)
            out[-fade:] = out[-fade:] * (1 - ramp) + nxt[:fade] * ramp
            nxt = nxt[fade:]
        out = np.concatenate([out, nxt])
    return out[:n]


def burst_envelope(n: int, sr: int, rng: np.random.Generator) -> np.ndarray:
    base = db_to_amp(rng.uniform(-35, -15))
    env = np.full(n, base, np.float32)
    secs = n / sr
    n_bursts = max(1, int(rng.poisson(rng.uniform(1.0, 3.5) * secs)))
    t = np.arange(n, dtype=np.float32)
    for _ in range(n_bursts):
        start = int(rng.integers(0, n))
        dur = int(sr * rng.uniform(0.03, 0.6))
        att = max(1, int(sr * rng.uniform(0.001, 0.015)))
        rel = max(1, int(sr * rng.uniform(0.01, 0.15)))
        gain = float(db_to_amp(rng.uniform(-6, 0)))
        b = np.zeros(n, np.float32)
        a_end = min(n, start + att)
        b[start:a_end] = np.linspace(0, gain, a_end - start, dtype=np.float32)
        p_end = min(n, a_end + dur)
        b[a_end:p_end] = gain
        if p_end < n:
            tail = t[: n - p_end]
            b[p_end:] = gain * np.exp(-tail / rel)
        env = np.maximum(env, b)
    return env


def modulation_envelope(n: int, sr: int, rng: np.random.Generator) -> np.ndarray:
    t = np.arange(n, dtype=np.float32) / sr
    depth = rng.uniform(6, 20)
    db = np.zeros(n, np.float32)
    for _ in range(2):
        f = rng.uniform(0.3, 4.0)
        db += np.sin(2 * np.pi * f * t + rng.uniform(0, 2 * np.pi)).astype(np.float32)
    db = -depth * (1 - (db + 2) / 4)  # sum of two sines is in [-2, 2] -> level in [-depth, 0] dB
    return db_to_amp(db).astype(np.float32)


def add_impulses(noise: np.ndarray, sr: int, rng: np.random.Generator) -> np.ndarray:
    out = noise.copy()
    rms = float(np.sqrt(np.mean(noise**2)) + 1e-6)
    n = len(noise)
    for _ in range(int(rng.integers(1, 6))):
        dur = max(8, int(sr * rng.uniform(0.002, 0.03)))
        s = int(rng.integers(0, max(1, n - dur)))
        click = rng.standard_normal(dur).astype(np.float32)
        # crude colouring: first-difference = bright click, cumulative = dull knock
        if rng.random() < 0.5:
            click = np.diff(click, prepend=0.0).astype(np.float32)
        else:
            click = np.cumsum(click).astype(np.float32)
            click -= click.mean()
        click *= np.exp(-np.arange(dur, dtype=np.float32) / (dur / 4))
        click /= np.sqrt(np.mean(click**2)) + 1e-8
        out[s : s + dur] += click[: n - s] * rms * float(db_to_amp(rng.uniform(6, 20)))
    return out


def switch_noise(a: np.ndarray, b: np.ndarray, sr: int, rng: np.random.Generator) -> np.ndarray:
    n = len(a)
    cut = int(rng.uniform(0.25, 0.75) * n)
    fade = min(int(sr * rng.uniform(0.02, 0.2)), cut, n - cut)
    b = b * (np.sqrt(np.mean(a**2) + 1e-10) / np.sqrt(np.mean(b**2) + 1e-10)) * float(db_to_amp(rng.uniform(-3, 9)))
    out = a.copy()
    ramp = np.linspace(0, 1, 2 * fade, dtype=np.float32) if fade > 0 else np.zeros(0, np.float32)
    lo, hi = cut - fade, cut + fade
    out[lo:hi] = a[lo:hi] * (1 - ramp) + b[lo:hi] * ramp
    out[hi:] = b[hi:]
    return out


def make_nonstationary(noise: np.ndarray, sr: int, rng: np.random.Generator, other: np.ndarray | None = None,
                       kinds: tuple[str, ...] | None = None) -> np.ndarray:
    """Apply 1-3 random non-stationary transforms. `kinds` forces a fixed set."""
    if kinds is None:
        pool = ["bursts", "modulate", "impulses"] + (["switch"] if other is not None else [])
        k = int(rng.integers(1, 4))
        kinds = tuple(rng.choice(pool, size=min(k, len(pool)), replace=False))
    out = noise.astype(np.float32, copy=True)
    if "switch" in kinds and other is not None:
        out = switch_noise(out, other.astype(np.float32), sr, rng)
    if "bursts" in kinds:
        out = out * burst_envelope(len(out), sr, rng)
    if "modulate" in kinds:
        out = out * modulation_envelope(len(out), sr, rng)
    if "impulses" in kinds:
        out = add_impulses(out, sr, rng)
    return out


def mix_at_snr(clean: np.ndarray, noise: np.ndarray, snr_db: float) -> tuple[np.ndarray, np.ndarray]:
    """Scale `noise` so that the clip-level SNR equals snr_db; returns (noisy, scaled_noise)."""
    pc = float(np.mean(clean**2)) + 1e-10
    pn = float(np.mean(noise**2)) + 1e-10
    noise = noise * np.sqrt(pc / (pn * 10 ** (snr_db / 10)))
    return (clean + noise).astype(np.float32), noise.astype(np.float32)
