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


# ---------------------------------------------------------------- composite measures (Hu & Loizou 2008)
# Port of Loizou's composite.m / wss.m / llr.m / snr.m (30 ms Hann frames, 75% overlap). The PESQ term uses
# wide-band PESQ at 16 kHz, as the common Python ports used for VoiceBank-DEMAND tables do. Scores are
# clipped to 1..5. Reference "Noisy" row on the VoiceBank-DEMAND test set: PESQ 1.97, CSIG 3.35, CBAK 2.44,
# COVL 2.63, SSNR 1.68 (scripts/evaluate.py --check-noisy compares against these).
_CENT = np.array([50.0, 120.0, 190.0, 260.0, 330.0, 400.0, 470.0, 540.0, 617.372, 703.378, 798.717, 904.554,
                  1020.38, 1148.30, 1288.72, 1442.54, 1610.70, 1794.16, 1993.93, 2211.08, 2446.71, 2701.97,
                  2978.04, 3276.17, 3597.63])
_BW = np.array([70.0, 70.0, 70.0, 70.0, 70.0, 70.0, 70.0, 77.3724, 86.0056, 95.3398, 105.411, 116.256, 127.914,
                140.423, 153.823, 168.154, 183.457, 199.776, 217.153, 235.631, 255.255, 276.072, 298.126, 321.465,
                346.136])


def _loizou_frames(x: np.ndarray, fs: int):
    win = int(round(30 * fs / 1000))
    skip = win // 4
    n = int(np.floor(len(x) / skip - win / skip))
    if n <= 0:
        return np.zeros((0, win)), win
    idx = np.arange(win)[None, :] + skip * np.arange(n)[:, None]
    w = 0.5 * (1 - np.cos(2 * np.pi * np.arange(1, win + 1) / (win + 1)))
    return x[idx] * w, win


def _wss_frames(clean: np.ndarray, proc: np.ndarray, fs: int) -> np.ndarray:
    cf, win = _loizou_frames(clean, fs)
    pf, _ = _loizou_frames(proc, fs)
    if len(cf) == 0:
        return np.zeros(0)
    n_fft = int(2 ** np.ceil(np.log2(2 * win)))
    half = n_fft // 2
    max_f = fs / 2
    j = np.arange(half)
    min_factor = np.exp(-30.0 / (2.0 * 2.303))
    filt = np.zeros((25, half))
    for i in range(25):
        f0 = np.floor(_CENT[i] / max_f * half)
        bw = _BW[i] / max_f * half
        row = np.exp(-11 * ((j - f0) / bw) ** 2 + np.log(_BW[0]) - np.log(_BW[i]))
        filt[i] = row * (row > min_factor)
    cs = np.abs(np.fft.fft(cf, n_fft, axis=1))[:, :half] ** 2
    ps = np.abs(np.fft.fft(pf, n_fft, axis=1))[:, :half] ** 2
    ce = 10 * np.log10(np.maximum(cs @ filt.T, 1e-10))  # [frames, 25]
    pe = 10 * np.log10(np.maximum(ps @ filt.T, 1e-10))
    cslope, pslope = np.diff(ce, axis=1), np.diff(pe, axis=1)  # [frames, 24]

    def loc_peak(energy, slope):
        out = np.empty_like(slope)
        nb = energy.shape[1]
        for f in range(len(energy)):
            e, s = energy[f], slope[f]
            for i in range(nb - 1):
                n = i
                if s[i] > 0:
                    while n < nb - 1 and s[n] > 0:
                        n += 1
                    out[f, i] = e[n - 1]
                else:
                    while n >= 0 and s[n] <= 0:
                        n -= 1
                    out[f, i] = e[n + 1]
        return out

    cpk, ppk = loc_peak(ce, cslope), loc_peak(pe, pslope)
    kmax, klocmax = 20.0, 1.0
    wc = kmax / (kmax + ce.max(1, keepdims=True) - ce[:, :-1]) * (klocmax / (klocmax + cpk - ce[:, :-1]))
    wp = kmax / (kmax + pe.max(1, keepdims=True) - pe[:, :-1]) * (klocmax / (klocmax + ppk - pe[:, :-1]))
    w = (wc + wp) / 2.0
    return np.sum(w * (cslope - pslope) ** 2, axis=1) / np.sum(w, axis=1)


def _lpc(frames: np.ndarray, order: int):
    """Autocorrelation + Levinson-Durbin per frame -> (R [n, P+1], A [n, P+1] with A[:,0]=1)."""
    n, L = frames.shape
    R = np.stack([np.sum(frames[:, : L - k] * frames[:, k:], axis=1) for k in range(order + 1)], axis=1)
    a = np.zeros((n, order))
    E = R[:, 0].copy()
    for i in range(order):
        acc = np.sum(a[:, :i] * R[:, i:0:-1], axis=1) if i > 0 else 0.0
        k = (R[:, i + 1] - acc) / E
        prev = a[:, :i].copy()
        a[:, i] = k
        if i > 0:
            a[:, :i] = prev - k[:, None] * prev[:, ::-1]
        E = (1 - k * k) * E
    return R, np.concatenate([np.ones((n, 1)), -a], axis=1)


def _llr_frames(clean: np.ndarray, proc: np.ndarray, fs: int) -> np.ndarray:
    cf, _ = _loizou_frames(clean, fs)
    pf, _ = _loizou_frames(proc, fs)
    if len(cf) == 0:
        return np.zeros(0)
    order = 10 if fs < 10000 else 16
    rc, ac = _lpc(cf, order)
    _, ap = _lpc(pf, order)
    lag = np.abs(np.arange(order + 1)[:, None] - np.arange(order + 1)[None, :])
    T = rc[:, lag]  # Toeplitz of the clean autocorrelation per frame [n, P+1, P+1]
    num = np.einsum("ni,nij,nj->n", ap, T, ap)
    den = np.einsum("ni,nij,nj->n", ac, T, ac)
    return np.log(num / den)


def _segsnr_frames(clean: np.ndarray, proc: np.ndarray, fs: int) -> np.ndarray:
    cf, _ = _loizou_frames(clean, fs)
    pf, _ = _loizou_frames(proc, fs)
    sig = np.sum(cf ** 2, axis=1)
    noise = np.sum((cf - pf) ** 2, axis=1)
    seg = 10 * np.log10(sig / (noise + EPS) + EPS)
    return np.clip(seg, -10, 35)


def composite(clean: np.ndarray, est: np.ndarray, fs: int = 16000) -> dict:
    """CSIG, CBAK, COVL (1..5), SSNR (dB) and the PESQ used for them. CSIG/CBAK/COVL are None without `pesq`."""
    n = min(len(clean), len(est))
    x = np.asarray(clean[:n], np.float64) + EPS
    y = np.asarray(est[:n], np.float64) + EPS
    alpha = 0.95
    wss = np.sort(_wss_frames(x, y, fs))
    wss_m = float(np.mean(wss[: int(round(len(wss) * alpha))])) if len(wss) else float("nan")
    llr = np.sort(_llr_frames(x, y, fs))
    llr_m = float(np.mean(llr[: int(round(len(llr) * alpha))])) if len(llr) else float("nan")
    ssnr = float(np.mean(_segsnr_frames(x, y, fs)))
    out = {"ssnr": ssnr, "llr": llr_m, "wss": wss_m, "csig": None, "cbak": None, "covl": None}
    p = pesq_wb(clean[:n], est[:n], fs)
    out["pesq"] = p
    if p is not None:
        trim = lambda v: float(min(max(v, 1.0), 5.0))
        out["csig"] = trim(3.093 - 1.029 * llr_m + 0.603 * p - 0.009 * wss_m)
        out["cbak"] = trim(1.634 + 0.478 * p - 0.007 * wss_m + 0.063 * ssnr)
        out["covl"] = trim(1.594 + 0.805 * p - 0.512 * llr_m - 0.007 * wss_m)
    return out
