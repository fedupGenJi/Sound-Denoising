"""Objective speech-enhancement metrics (NumPy, 16 kHz mono float arrays).

- si_sdr:  scale-invariant signal-to-distortion ratio in dB (higher is better).
- stoi:    short-time objective intelligibility, 0..1 (higher is better). Re-implementation of
           Taal et al. 2011 following the reference pystoi settings; if `pystoi` is installed it is used instead.
- pesq_wb: wide-band PESQ (1.0..4.6) if the `pesq` package is installed, otherwise None.
- pause_speech_stats: splits frames into speech / pause using the clean reference and reports
           how much noise is left in the pauses (the "spikes" you hear between words).
"""
from __future__ import annotations

import numpy as np
from scipy.signal import resample_poly

EPS = np.finfo(np.float64).eps

try:  # optional, more exact reference implementations
    from pystoi import stoi as _pystoi
except ImportError:  # pragma: no cover
    _pystoi = None
try:
    from pesq import pesq as _pesq
except ImportError:  # pragma: no cover
    _pesq = None


def have_pesq() -> bool:
    return _pesq is not None


def si_sdr(est: np.ndarray, ref: np.ndarray, eps: float = 1e-8) -> float:
    est = np.asarray(est, np.float64)
    ref = np.asarray(ref, np.float64)
    est = est - est.mean()
    ref = ref - ref.mean()
    target = (est @ ref) / (ref @ ref + eps) * ref
    err = est - target
    return float(10 * np.log10((target @ target + eps) / (err @ err + eps)))


# ---------------------------------------------------------------- STOI
_FS, _N_FRAME, _NFFT, _NUMBAND, _MINFREQ, _N, _BETA, _DYN = 10000, 256, 512, 15, 150, 30, -15.0, 40


def _thirdoct(fs, nfft, num_bands, min_freq):
    f = np.linspace(0, fs, nfft + 1)[: nfft // 2 + 1]
    k = np.arange(num_bands, dtype=np.float64)
    freq_low = min_freq * np.power(2.0, (2 * k - 1) / 6)
    freq_high = min_freq * np.power(2.0, (2 * k + 1) / 6)
    obm = np.zeros((num_bands, len(f)))
    for i in range(num_bands):
        lo = int(np.argmin(np.square(f - freq_low[i])))
        hi = int(np.argmin(np.square(f - freq_high[i])))
        obm[i, lo:hi] = 1
    return obm


_OBM = _thirdoct(_FS, _NFFT, _NUMBAND, _MINFREQ)


def _frames(x, win, hop):
    n = 1 + (len(x) - len(win)) // hop
    if n <= 0:
        return np.zeros((0, len(win)))
    idx = np.arange(len(win))[None, :] + hop * np.arange(n)[:, None]
    return x[idx] * win


def _remove_silent_frames(x, y, dyn_range, framelen, hop):
    w = np.hanning(framelen + 2)[1:-1]
    xf, yf = _frames(x, w, hop), _frames(y, w, hop)
    if len(xf) == 0:
        return x, y
    energies = 20 * np.log10(np.linalg.norm(xf, axis=1) + EPS)
    keep = (np.max(energies) - dyn_range - energies) < 0
    xf, yf = xf[keep], yf[keep]

    def ola(fr):
        n = len(fr)
        out = np.zeros((n - 1) * hop + framelen)
        for i in range(n):
            out[i * hop : i * hop + framelen] += fr[i]
        return out

    return ola(xf), ola(yf)


def _stft_mag(x):
    w = np.hanning(_N_FRAME + 2)[1:-1]
    fr = _frames(x, w, _N_FRAME // 2)
    return np.abs(np.fft.rfft(fr, n=_NFFT, axis=1)).T  # [bins, frames]


def stoi(clean: np.ndarray, est: np.ndarray, fs: int = 16000) -> float:
    if _pystoi is not None:
        return float(_pystoi(clean, est, fs, extended=False))
    x = np.asarray(clean, np.float64)
    y = np.asarray(est, np.float64)
    if fs != _FS:
        x = resample_poly(x, _FS, fs)
        y = resample_poly(y, _FS, fs)
    x, y = _remove_silent_frames(x, y, _DYN, _N_FRAME, _N_FRAME // 2)
    x_spec, y_spec = _stft_mag(x), _stft_mag(y)
    if x_spec.shape[1] < _N:
        return float("nan")
    x_tob = np.sqrt(_OBM @ np.square(x_spec))
    y_tob = np.sqrt(_OBM @ np.square(y_spec))
    m = x_tob.shape[1] - _N + 1
    idx = np.arange(_N)[None, :] + np.arange(m)[:, None]
    x_seg = x_tob[:, idx].transpose(1, 0, 2)  # [M, bands, N]
    y_seg = y_tob[:, idx].transpose(1, 0, 2)
    norm = np.linalg.norm(x_seg, axis=2, keepdims=True) / (np.linalg.norm(y_seg, axis=2, keepdims=True) + EPS)
    y_n = y_seg * norm
    clip = 10 ** (-_BETA / 20)
    y_p = np.minimum(y_n, x_seg * (1 + clip))
    y_p = y_p - y_p.mean(axis=2, keepdims=True)
    x_c = x_seg - x_seg.mean(axis=2, keepdims=True)
    y_p = y_p / (np.linalg.norm(y_p, axis=2, keepdims=True) + EPS)
    x_c = x_c / (np.linalg.norm(x_c, axis=2, keepdims=True) + EPS)
    return float(np.sum(y_p * x_c) / (_NUMBAND * m))


def pesq_wb(clean: np.ndarray, est: np.ndarray, fs: int = 16000) -> float | None:
    if _pesq is None:
        return None
    try:
        return float(_pesq(fs, clean, est, "wb"))
    except Exception:  # pesq raises on clips with no detectable speech
        return None


# ---------------------------------------------------------------- pause / speech split
def frame_energy(x: np.ndarray, frame: int = 320, hop: int = 160) -> np.ndarray:
    x = np.asarray(x, np.float64)
    if len(x) < frame:
        x = np.pad(x, (0, frame - len(x)))
    n = 1 + (len(x) - frame) // hop
    idx = np.arange(frame)[None, :] + hop * np.arange(n)[:, None]
    return np.mean(x[idx] ** 2, axis=1) + 1e-12


def pause_speech_stats(clean: np.ndarray, noisy: np.ndarray, est: np.ndarray, dyn_range_db: float = 40.0) -> dict:
    """20 ms frames. Pause = clean frame more than `dyn_range_db` below the loudest clean frame.

    nr_pause_db:      average noise removed in pauses (10log10 noisy/est energy). Higher = less leftover noise.
    peak_pause_dbfs:  95th-percentile frame level of the estimate inside pauses. Captures leftover spikes. Lower = better.
    speech_level_db:  estimate vs clean energy in speech frames. Close to 0 = speech kept intact; negative = speech removed.
    """
    ec, en, ee = frame_energy(clean), frame_energy(noisy), frame_energy(est)
    n = min(len(ec), len(en), len(ee))
    ec, en, ee = ec[:n], en[:n], ee[:n]
    lvl = 10 * np.log10(ec)
    pause = lvl < lvl.max() - dyn_range_db
    speech = ~pause
    out = {"pause_frac": float(pause.mean())}
    if pause.sum() >= 3:
        out["nr_pause_db"] = float(10 * np.log10(en[pause].mean() / ee[pause].mean()))
        out["peak_pause_dbfs"] = float(np.percentile(10 * np.log10(ee[pause]), 95))
    else:
        out["nr_pause_db"] = float("nan")
        out["peak_pause_dbfs"] = float("nan")
    out["speech_level_db"] = float(10 * np.log10(ee[speech].mean() / ec[speech].mean())) if speech.any() else float("nan")
    return out


def all_metrics(clean: np.ndarray, noisy: np.ndarray, est: np.ndarray, fs: int = 16000, with_pesq: bool = True) -> dict:
    m = {"si_sdr": si_sdr(est, clean), "stoi": stoi(clean, est, fs)}
    if with_pesq and have_pesq():
        m["pesq"] = pesq_wb(clean, est, fs)
    m.update(pause_speech_stats(clean, noisy, est))
    return m
