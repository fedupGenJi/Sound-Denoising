"""Signal-domain losses for the v2 model.

total = w_spec  * compressed spectral loss      (what the speech should look like, quiet parts included)
      + w_asym  * asymmetric over-estimation loss (extra penalty for energy left where there should be none:
                                                   residual noise and spikes, not missing speech)
      + w_mr    * multi-resolution STFT loss      (short FFTs see fast bursts, long FFTs see harmonics)
      + w_sisdr * negative SI-SDR                 (overall waveform fidelity)
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F


def _stft(x: torch.Tensor, n_fft: int, hop: int) -> torch.Tensor:
    win = torch.hann_window(n_fft, device=x.device)
    return torch.stft(x, n_fft, hop, window=win, return_complex=True)


def compressed_spectral_loss(est: torch.Tensor, ref: torch.Tensor, p: float = 0.3, alpha: float = 0.3):
    em, rm = est.abs().clamp_min(1e-8), ref.abs().clamp_min(1e-8)
    ec, rc = est * em.pow(p - 1), ref * rm.pow(p - 1)
    l_cplx = (ec - rc).abs().pow(2).mean()
    l_mag = (em.pow(p) - rm.pow(p)).pow(2).mean()
    return alpha * l_cplx + (1 - alpha) * l_mag


def asymmetric_loss(est: torch.Tensor, ref: torch.Tensor, p: float = 0.3):
    over = F.relu(est.abs().clamp_min(1e-8).pow(p) - ref.abs().clamp_min(1e-8).pow(p))
    return over.pow(2).mean()


def multi_resolution_stft_loss(est_wav, ref_wav, ffts=(128, 256, 512, 1024)):
    total = 0.0
    for n in ffts:
        e = _stft(est_wav, n, n // 4).abs()
        r = _stft(ref_wav, n, n // 4).abs()
        sc = torch.linalg.norm(r - e, dim=(-2, -1)) / (torch.linalg.norm(r, dim=(-2, -1)) + 1e-7)
        logmag = (torch.log(r + 1e-7) - torch.log(e + 1e-7)).abs().mean(dim=(-2, -1))
        total = total + (sc + logmag).mean()
    return total / len(ffts)


def neg_si_sdr(est, ref, eps=1e-8):
    est = est - est.mean(-1, keepdim=True)
    ref = ref - ref.mean(-1, keepdim=True)
    t = (est * ref).sum(-1, keepdim=True) / ((ref * ref).sum(-1, keepdim=True) + eps) * ref
    e = est - t
    val = 10 * torch.log10(((t * t).sum(-1) + eps) / ((e * e).sum(-1) + eps))
    return -val.mean()


@dataclass
class LossWeights:
    spec: float = 1.0
    asym: float = 1.0
    mr: float = 0.1
    sisdr: float = 0.002


def v2_loss(est_wav, est_spec, clean_wav, clean_spec, w: LossWeights):
    parts = {
        "spec": compressed_spectral_loss(est_spec, clean_spec),
        "asym": asymmetric_loss(est_spec, clean_spec),
        "mr": multi_resolution_stft_loss(est_wav, clean_wav),
        "sisdr": neg_si_sdr(est_wav, clean_wav),
    }
    total = w.spec * parts["spec"] + w.asym * parts["asym"] + w.mr * parts["mr"] + w.sisdr * parts["sisdr"]
    return total, {k: float(v.detach()) for k, v in parts.items()}
