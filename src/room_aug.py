"""Room echo and synthetic steady noise, generated on the fly (no extra data needed).

The model keeps the room: the target is the speech as recorded in the room, and only the noise has to go.

- random_rir:    training rooms. Direct sound, a few random early reflections and a decaying noise tail whose
                 high frequencies die out faster.
- image_rir:     test and validation rooms. Shoebox room, image-source method. A different simulator on purpose,
                 so the room test does not reuse the training generator.
- steady_noise:  hiss, fan and hum: noise with a random smooth spectrum, sometimes with a harmonic hum.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
from scipy.signal import butter, fftconvolve, sosfilt

C = 343.0  # speed of sound, m/s


def random_rir(sr: int, rng: np.random.Generator) -> np.ndarray:
    t60 = rng.uniform(0.15, 0.8)
    n = int(sr * t60)
    t = np.arange(n) / sr
    decay = 10 ** (-3 * t / t60)
    low = sosfilt(butter(2, 2000, "low", fs=sr, output="sos"), rng.standard_normal(n))
    tail = low * decay + (rng.standard_normal(n) - low) * decay ** rng.uniform(1.0, 2.5)
    start = int(sr * rng.uniform(0.002, 0.012))
    tail[:start] = 0
    for _ in range(int(rng.integers(3, 9))):  # early reflections
        tail[int(rng.integers(start, max(start + 1, int(0.05 * sr))))] += rng.choice([-1, 1]) * rng.uniform(1, 5)
    tail *= 10 ** (-rng.uniform(-3, 12) / 20) / (np.sqrt(np.sum(tail**2)) + 1e-9)  # direct-to-reverberant ratio
    tail[0] = 1.0
    return tail.astype(np.float32)


@lru_cache(maxsize=2)
def image_rirs(sr: int = 16000, count: int = 24, seed: int = 11) -> tuple[np.ndarray, ...]:
    return tuple(image_rir(sr, np.random.default_rng([seed, i])) for i in range(count))


def image_rir(sr: int, rng: np.random.Generator) -> np.ndarray:
    room = np.array([rng.uniform(2.8, 7), rng.uniform(2.5, 5.5), rng.uniform(2.3, 3.2)])
    t60 = rng.uniform(0.2, 0.6)
    mic = room * rng.uniform(0.25, 0.75, 3)
    step = rng.standard_normal(3) * [1, 1, 0.3]
    src = np.clip(mic + step / np.linalg.norm(step) * rng.uniform(0.3, 1.5), 0.2, room - 0.2)
    vol, area = room.prod(), 2 * (room[0] * room[1] + room[0] * room[2] + room[1] * room[2])
    beta = np.exp(-0.5 * 0.161 * vol / (area * t60))  # Eyring: wall reflection factor (amplitude)
    n = int(sr * 0.8 * t60)
    reach = C * n / sr
    offs, refl = [], []
    for a in range(3):
        m = np.arange(-int(reach / (2 * room[a])) - 1, int(reach / (2 * room[a])) + 2)
        offs.append(np.concatenate([src[a] + 2 * m * room[a], -src[a] + 2 * m * room[a]]) - mic[a])
        refl.append(np.concatenate([2 * np.abs(m), np.abs(2 * m - 1)]))
    h = np.zeros(n)
    for x, rx in zip(offs[0], refl[0]):
        d = np.sqrt(x * x + offs[1][:, None] ** 2 + offs[2][None, :] ** 2).ravel()
        k = rx + (refl[1][:, None] + refl[2][None, :]).ravel()
        far = k > 0
        d[far] += rng.uniform(-0.04, 0.04, int(far.sum()))  # breaks the artificial flutter of a perfect box
        i = np.rint(d / C * sr).astype(int)
        ok = i < n
        h += np.bincount(i[ok], weights=beta ** k[ok] / np.maximum(d[ok], 0.1), minlength=n)
    direct = int(np.rint(np.linalg.norm(src - mic) / C * sr))
    h = h[direct:] / h[direct]
    return sosfilt(butter(2, 60, "high", fs=sr, output="sos"), h).astype(np.float32)


def add_room(clean: np.ndarray, rir: np.ndarray) -> np.ndarray:
    """Speech in the room, same length and loudness as before."""
    y = fftconvolve(clean, rir)[: len(clean)]
    return (y * np.sqrt((np.mean(clean**2) + 1e-12) / (np.mean(y**2) + 1e-12))).astype(np.float32)


def steady_noise(n: int, sr: int, rng: np.random.Generator) -> np.ndarray:
    f = np.fft.rfftfreq(n, 1 / sr)
    octave = np.log2(np.maximum(f, 40) / 1000)
    knots = np.linspace(octave[0], octave[-1], 9)
    shape_db = rng.uniform(-9, 3) * octave + np.interp(octave, knots, rng.normal(0, 5, 9))
    spec = (rng.standard_normal(len(f)) + 1j * rng.standard_normal(len(f))) * 10 ** (shape_db / 20)
    x = np.fft.irfft(spec, n)
    x /= np.sqrt(np.mean(x**2)) + 1e-9
    t = np.arange(n) / sr
    if rng.random() < 0.4:  # mains hum or a motor
        f0 = float(rng.choice([50, 60, rng.uniform(80, 400)]))
        hum = sum(rng.uniform(0.2, 1) * k ** -rng.uniform(0.3, 1.5) * np.sin(2 * np.pi * k * f0 * t + rng.uniform(0, 2 * np.pi))
                  for k in range(1, 16) if k * f0 < sr / 2)
        x = x + hum / (np.sqrt(np.mean(hum**2)) + 1e-9) * 10 ** (rng.uniform(-12, 6) / 20)
    drift_db = rng.uniform(0, 1.5) * np.sin(2 * np.pi * rng.uniform(0.1, 0.7) * t + rng.uniform(0, 2 * np.pi))
    return (x * 10 ** (drift_db / 20)).astype(np.float32)
