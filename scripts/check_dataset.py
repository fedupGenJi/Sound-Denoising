from pathlib import Path
import numpy as np
import soundfile as sf
import torch

# Adjust to "train datasets" or "test datasets" as needed
SPLIT_DIR = Path("data/test datasets")
CLEAN_DIR = SPLIT_DIR / "clean_testset_wav"
NOISY_DIR = SPLIT_DIR / "noisy_testset_wav"

EXPECTED_SR = 48000  # VoiceBank-DEMAND raw WAVs are typically 48 kHz; set to 16000 if resampled
N_FFT = 512
HOP_LENGTH = 128

assert CLEAN_DIR.exists(), f"Missing CLEAN_DIR: {CLEAN_DIR}"
assert NOISY_DIR.exists(), f"Missing NOISY_DIR: {NOISY_DIR}"

utterance_ids = sorted(p.stem for p in CLEAN_DIR.glob("*.wav"))


# 1. Check duplicates in the provided list
unique_ids = list(dict.fromkeys(utterance_ids))
if len(unique_ids) != len(utterance_ids):
    print(f"[WARN] Found {len(utterance_ids) - len(unique_ids)} duplicate IDs in list.")

missing_clean, missing_noisy = [], []
sr_mismatches, len_mismatches, bad_signals = [], [], []

for uid in unique_ids:
    c_path = CLEAN_DIR / f"{uid}.wav"
    n_path = NOISY_DIR / f"{uid}.wav"

    if not c_path.exists():
        missing_clean.append(uid)
        continue
    if not n_path.exists():
        missing_noisy.append(uid)
        continue

    clean, sr_c = sf.read(c_path, dtype="float32")
    noisy, sr_n = sf.read(n_path, dtype="float32")

    # Collapse stereo to mono if needed, or flag multi-channel
    if clean.ndim > 1 or noisy.ndim > 1:
        bad_signals.append((uid, "multi-channel"))
        clean = np.mean(clean, axis=-1)
        noisy = np.mean(noisy, axis=-1)

    if sr_c != EXPECTED_SR or sr_n != EXPECTED_SR or sr_c != sr_n:
        sr_mismatches.append((uid, sr_c, sr_n))

    if len(clean) != len(noisy):
        len_mismatches.append((uid, len(clean), len(noisy)))

    if (
        len(clean) == 0
        or not np.isfinite(clean).all()
        or not np.isfinite(noisy).all()
        or np.max(np.abs(clean)) < 1e-6
    ):
        bad_signals.append((uid, "empty/non-finite/near-silent clean"))

print(f"Checked {len(unique_ids)} unique IDs.")
print(f"Missing clean: {len(missing_clean)} | Missing noisy: {len(missing_noisy)}")
print(f"SR mismatches: {len(sr_mismatches)} | Length mismatches: {len(len_mismatches)}")
print(f"Bad signals: {len(bad_signals)}")

# 2. Smoke-test STFT -> Complex Ratio Mask (CRM) -> iSTFT round-trip on one valid pair
for uid in unique_ids:
    c_path = CLEAN_DIR / f"{uid}.wav"
    n_path = NOISY_DIR / f"{uid}.wav"
    if c_path.exists() and n_path.exists():
        x, _ = sf.read(n_path, dtype="float32")
        s, _ = sf.read(c_path, dtype="float32")
        min_len = min(len(x), len(s))
        x_t = torch.from_numpy(x[:min_len])
        s_t = torch.from_numpy(s[:min_len])

        window = torch.hann_window(N_FFT)
        X = torch.stft(x_t, n_fft=N_FFT, hop_length=HOP_LENGTH, window=window, return_complex=True)
        S = torch.stft(s_t, n_fft=N_FFT, hop_length=HOP_LENGTH, window=window, return_complex=True)

        # Ideal CRM: M = (X_r*S_r + X_i*S_i) / (|X|^2 + eps), (X_r*S_i - X_i*S_r) / (|X|^2 + eps)
        eps = 1e-8
        denom = X.real.pow(2) + X.imag.pow(2) + eps
        crm_real = (X.real * S.real + X.imag * S.imag) / denom
        crm_imag = (X.imag * S.real - X.real * S.imag) / denom

        # Reconstruct S_hat from X and ideal CRM
        S_hat_real = X.real * crm_real - X.imag * crm_imag
        S_hat_imag = X.real * crm_imag + X.imag * crm_real
        S_hat = torch.complex(S_hat_real, S_hat_imag)

        s_rec = torch.istft(S_hat, n_fft=N_FFT, hop_length=HOP_LENGTH, window=window, length=min_len)
        recon_err = torch.mean((s_t - s_rec).pow(2)).item()
        print(f"STFT/CRM/iSTFT smoke test ({uid}) MSE: {recon_err:.2e}")
        break