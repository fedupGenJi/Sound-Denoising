from pathlib import Path
import numpy as np
import soundfile as sf
import torch

CLEAN_WAV = Path("data/train datasets/clean_trainset_28spk_wav/p226_001.wav")
NOISY_WAV = Path("data/train datasets/noisy_trainset_28spk_wav/p226_001.wav")

N_FFT = 512
HOP_LENGTH = 128
EPS = 1e-8
CLAMP_BOUND = 10.0  # try e.g. 5.0, 10.0, 20.0
TANH_K = 10.0
TANH_C = 0.1  # common CRM compression scaling factor


def compute_ideal_crm(noisy_stft: torch.Tensor, clean_stft: torch.Tensor, eps: float = EPS):
    xr, xi = noisy_stft.real, noisy_stft.imag
    sr, si = clean_stft.real, clean_stft.imag
    denom = xr.pow(2) + xi.pow(2) + eps
    crm_r = (xr * sr + xi * si) / denom
    crm_i = (xi * sr - xr * si) / denom
    return crm_r, crm_i


def apply_crm_and_istft(
    noisy_stft: torch.Tensor,
    crm_r: torch.Tensor,
    crm_i: torch.Tensor,
    window: torch.Tensor,
    length: int,
) -> torch.Tensor:
    xr, xi = noisy_stft.real, noisy_stft.imag
    est_r = xr * crm_r - xi * crm_i
    est_i = xr * crm_i + xi * crm_r
    est_stft = torch.complex(est_r, est_i)
    return torch.istft(
        est_stft, n_fft=N_FFT, hop_length=HOP_LENGTH, window=window, length=length
    )


def main():
    assert CLEAN_WAV.exists(), f"Missing {CLEAN_WAV}"
    assert NOISY_WAV.exists(), f"Missing {NOISY_WAV}"

    clean, _ = sf.read(CLEAN_WAV, dtype="float32")
    noisy, _ = sf.read(NOISY_WAV, dtype="float32")
    if clean.ndim > 1:
        clean = np.mean(clean, axis=-1)
    if noisy.ndim > 1:
        noisy = np.mean(noisy, axis=-1)

    n = min(len(clean), len(noisy))
    s_t = torch.from_numpy(clean[:n])
    x_t = torch.from_numpy(noisy[:n])
    window = torch.hann_window(N_FFT)

    X = torch.stft(x_t, n_fft=N_FFT, hop_length=HOP_LENGTH, window=window, return_complex=True)
    S = torch.stft(s_t, n_fft=N_FFT, hop_length=HOP_LENGTH, window=window, return_complex=True)

    raw_r, raw_i = compute_ideal_crm(X, S)

    # 1. Unclamped
    rec_raw = apply_crm_and_istft(X, raw_r, raw_i, window, n)

    # 2. Hard clamp to [-CLAMP_BOUND, +CLAMP_BOUND]
    clamp_r = torch.clamp(raw_r, -CLAMP_BOUND, CLAMP_BOUND)
    clamp_i = torch.clamp(raw_i, -CLAMP_BOUND, CLAMP_BOUND)
    rec_clamp = apply_crm_and_istft(X, clamp_r, clamp_i, window, n)

    # 3. Bounded tanh compression + inverse round-trip (simulating bounded network output)
    comp_r = TANH_K * torch.tanh(TANH_C * raw_r)
    comp_i = TANH_K * torch.tanh(TANH_C * raw_i)
    # Clamp slightly inside (-TANH_K, +TANH_K) to avoid inf in atanh
    safe_r = torch.clamp(comp_r / TANH_K, -0.99999, 0.99999)
    safe_i = torch.clamp(comp_i / TANH_K, -0.99999, 0.99999)
    inv_r = torch.atanh(safe_r) / TANH_C
    inv_i = torch.atanh(safe_i) / TANH_C
    rec_tanh = apply_crm_and_istft(X, inv_r, inv_i, window, n)

    for name, rec in [
        ("unclamped", rec_raw),
        (f"clamp_[-{CLAMP_BOUND}, {CLAMP_BOUND}]", rec_clamp),
        (f"tanh(K={TANH_K}, c={TANH_C})", rec_tanh),
    ]:
        mse = torch.mean((s_t - rec).pow(2)).item()
        max_abs_err = torch.max(torch.abs(s_t - rec)).item()
        print(f"{name:28s} | MSE: {mse:.3e} | MaxAbsErr: {max_abs_err:.3e}")


if __name__ == "__main__":
    main()