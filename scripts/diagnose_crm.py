from pathlib import Path
import numpy as np
import soundfile as sf
import torch

MANIFEST_TRAIN = Path("data/manifests/train_ids.txt")
CLEAN_DIR = Path("data/train datasets/clean_trainset_28spk_wav")
NOISY_DIR = Path("data/train datasets/noisy_trainset_28spk_wav")

SAMPLE_SIZE = 30
SEED = 42
N_FFT = 512
HOP_LENGTH = 128
EPS = 1e-8
CLAMP_BOUNDS = [2.0, 5.0, 10.0]
TANH_K = 10.0
TANH_C = 0.1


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


def summarize_percentiles(label: str, arr: np.ndarray):
    pcts = np.percentile(arr, [0, 1, 5, 50, 95, 99, 100])
    print(
        f"{label:8s} | min={pcts[0]:8.2f} | p1={pcts[1]:7.2f} | p5={pcts[2]:7.2f} | "
        f"p50={pcts[3]:6.2f} | p95={pcts[4]:7.2f} | p99={pcts[5]:7.2f} | max={pcts[6]:8.2f}"
    )


def main():
    assert MANIFEST_TRAIN.exists(), f"Missing {MANIFEST_TRAIN}"
    all_ids = [
        line.strip()
        for line in MANIFEST_TRAIN.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    rng = np.random.default_rng(SEED)
    chosen_ids = rng.choice(all_ids, size=min(SAMPLE_SIZE, len(all_ids)), replace=False)

    window = torch.hann_window(N_FFT)
    all_r, all_i = [], []

    mse_accum = {
        "unclamped": [],
        **{f"clamp_{b}": [] for b in CLAMP_BOUNDS},
        "tanh_inv": [],
        "tanh_direct": [],
    }

    for uid in chosen_ids:
        c_path = CLEAN_DIR / f"{uid}.wav"
        n_path = NOISY_DIR / f"{uid}.wav"
        clean, _ = sf.read(c_path, dtype="float32")
        noisy, _ = sf.read(n_path, dtype="float32")
        if clean.ndim > 1:
            clean = np.mean(clean, axis=-1)
        if noisy.ndim > 1:
            noisy = np.mean(noisy, axis=-1)

        n = min(len(clean), len(noisy))
        s_t = torch.from_numpy(clean[:n])
        x_t = torch.from_numpy(noisy[:n])

        X = torch.stft(x_t, n_fft=N_FFT, hop_length=HOP_LENGTH, window=window, return_complex=True)
        S = torch.stft(s_t, n_fft=N_FFT, hop_length=HOP_LENGTH, window=window, return_complex=True)

        raw_r, raw_i = compute_ideal_crm(X, S)
        all_r.append(raw_r.numpy().ravel())
        all_i.append(raw_i.numpy().ravel())

        # Unclamped baseline
        rec_raw = apply_crm_and_istft(X, raw_r, raw_i, window, n)
        mse_accum["unclamped"].append(torch.mean((s_t - rec_raw).pow(2)).item())

        # Hard clamps
        for b in CLAMP_BOUNDS:
            rec_b = apply_crm_and_istft(
                X, torch.clamp(raw_r, -b, b), torch.clamp(raw_i, -b, b), window, n
            )
            mse_accum[f"clamp_{b}"].append(torch.mean((s_t - rec_b).pow(2)).item())

        # Compressed CRM via tanh + inverse round-trip
        comp_r = TANH_K * torch.tanh(TANH_C * raw_r)
        comp_i = TANH_K * torch.tanh(TANH_C * raw_i)
        inv_r = torch.atanh(torch.clamp(comp_r / TANH_K, -0.99999, 0.99999)) / TANH_C
        inv_i = torch.atanh(torch.clamp(comp_i / TANH_K, -0.99999, 0.99999)) / TANH_C
        rec_inv = apply_crm_and_istft(X, inv_r, inv_i, window, n)
        mse_accum["tanh_inv"].append(torch.mean((s_t - rec_inv).pow(2)).item())

        # Using bounded tanh output directly as a mask (e.g. network outputting [-1, 1] or [-K, K])
        rec_direct = apply_crm_and_istft(X, comp_r, comp_i, window, n)
        mse_accum["tanh_direct"].append(torch.mean((s_t - rec_direct).pow(2)).item())

    cat_r = np.concatenate(all_r)
    cat_i = np.concatenate(all_i)

    print(f"\nSampled {len(chosen_ids)} utterances (seed={SEED}, eps={EPS}):")
    summarize_percentiles("CRM_real", cat_r)
    summarize_percentiles("CRM_imag", cat_i)

    print("\nMean Round-Trip Waveform MSE:")
    for k, vals in mse_accum.items():
        print(f"  {k:14s}: {np.mean(vals):.3e}")


if __name__ == "__main__":
    main()