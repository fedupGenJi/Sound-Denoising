"""Optional second pass for steady noise (fan, hiss, hum) that the model leaves under the words.

The model judges noise from its surroundings; steady noise is the same for the whole recording. So its spectrum is
measured in the pauses of the noisy input (the model's output shows where they are), and parts of the model's output
that do not stand out from it are turned down. It lowers the hiss at a small cost to the voice, so it is off by default.
Blocks without enough pauses, or whose noise is not steady, are left as they are.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import uniform_filter, uniform_filter1d
from scipy.signal import istft, stft

N_FFT, HOP = 512, 128
STRENGTH = 0.3  # chosen by listening: 0.1 is gentler, 1 and above clearly damages the voice
FLOOR_DB = -18.0  # never turn anything down by more than this
MIN_PAUSE_S = 0.3
MAX_SPREAD_DB = 10.0  # level spread of the noise in the pauses; above this it is not steady


def _noise_spectrum(X: np.ndarray, Y: np.ndarray, sr: int) -> np.ndarray | None:
    level = 10 * np.log10(np.sum(np.abs(Y) ** 2, axis=0) + 1e-14)
    pause = level <= np.percentile(level, 95) - 30
    pause = uniform_filter1d(pause.astype(float), 9) > 0.99  # keep clear of word edges
    pause &= np.sum(np.abs(X) ** 2, axis=0) > 1e-10  # digital silence (e.g. sound that starts late in a video) is not noise
    if pause.sum() * HOP / sr < MIN_PAUSE_S:
        return None
    power = np.abs(X[:, pause]) ** 2
    if np.std(10 * np.log10(power[8:].sum(axis=0) + 1e-14)) > MAX_SPREAD_DB:
        return None
    return uniform_filter1d(power.mean(axis=1), 3)


def _clean_block(noisy: np.ndarray, denoised: np.ndarray, sr: int, strength: float) -> tuple[np.ndarray, bool]:
    kw = dict(fs=sr, nperseg=N_FFT, noverlap=N_FFT - HOP)
    X, Y = stft(noisy, **kw)[2], stft(denoised, **kw)[2]
    noise = _noise_spectrum(X, Y, sr)
    if noise is None:
        return denoised, False
    stands_out = uniform_filter(np.abs(Y) ** 2, size=(3, 5)) / (noise[:, None] + 1e-14)
    gain = np.maximum(stands_out / (stands_out + strength), 10 ** (FLOOR_DB / 20))
    return istft(Y * gain, **kw)[1][: len(denoised)], True


def steady_cleanup(noisy: np.ndarray, denoised: np.ndarray, sr: int = 16000, strength: float = STRENGTH,
                   block_s: float = 30.0, overlap_s: float = 1.0) -> tuple[np.ndarray, float]:
    """(cleaned audio, share of the recording it was applied to). noisy is the model's input, denoised its output."""
    n = len(denoised)
    if len(noisy) != n:
        raise ValueError(f"noisy and denoised differ in length: {len(noisy)} and {n}")
    block, ov = int(block_s * sr), int(overlap_s * sr)
    out, weight, used = np.zeros(n), np.zeros(n), 0
    start = 0
    while start < n:
        end = n if n - start <= block + 5 * sr else start + block  # no tiny last block
        if end - start < 4 * N_FFT:
            y, ok = denoised[start:end], False
        else:
            y, ok = _clean_block(noisy[start:end], denoised[start:end], sr, strength)
        w = np.ones(end - start)
        if start > 0:
            w[:ov] = np.linspace(0, 1, ov)
        if end < n:
            w[-ov:] = np.linspace(1, 0, ov)
        out[start:end] += y * w
        weight[start:end] += w
        used += ok * (end - start - (ov if start > 0 else 0))
        if end == n:
            break
        start = end - ov
    return (out / np.maximum(weight, 1e-8)).astype(np.float32), used / max(n, 1)
