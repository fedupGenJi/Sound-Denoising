from pathlib import Path
import numpy as np
import soundfile as sf
import torch
from torch.utils.data import Dataset


def load_ids(manifest_path: Path) -> list[str]:
    assert manifest_path.exists(), f"Missing manifest: {manifest_path}"
    return [
        line.strip()
        for line in manifest_path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.startswith("#")
    ]


def compute_crm_targets(
    noisy_stft: torch.Tensor,
    clean_stft: torch.Tensor,
    eps: float = 1e-8,
    clamp_bound: float | None = 10.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute real and imaginary Complex Ratio Mask (CRM) targets from STFTs."""
    xr, xi = noisy_stft.real, noisy_stft.imag
    sr, si = clean_stft.real, clean_stft.imag
    denom = xr.pow(2) + xi.pow(2) + eps

    crm_r = (xr * sr + xi * si) / denom
    crm_i = (xi * sr - xr * si) / denom

    if clamp_bound is not None:
        crm_r = torch.clamp(crm_r, -clamp_bound, clamp_bound)
        crm_i = torch.clamp(crm_i, -clamp_bound, clamp_bound)

    return crm_r, crm_i


class VoiceBankDemandDataset(Dataset):
    def __init__(
        self,
        manifest_path: Path,
        clean_dir: Path,
        noisy_dir: Path,
        is_train: bool = True,
        segment_samples: int | None = 96000,  # e.g. 2.0s at 48kHz; None for full length
        n_fft: int = 512,
        hop_length: int = 128,
        eps: float = 1e-8,
        clamp_bound: float | None = 10.0,
    ):
        self.utt_ids = load_ids(manifest_path)
        self.clean_dir = Path(clean_dir)
        self.noisy_dir = Path(noisy_dir)
        self.is_train = is_train
        self.segment_samples = segment_samples
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.eps = eps
        self.clamp_bound = clamp_bound
        self.window = torch.hann_window(n_fft)

    def __len__(self) -> int:
        return len(self.utt_ids)

    @staticmethod
    def _read_mono(path: Path) -> np.ndarray:
        wav, _ = sf.read(path, dtype="float32")
        if wav.ndim > 1:
            wav = np.mean(wav, axis=-1)
        return wav

    def _crop_or_pad(self, noisy: np.ndarray, clean: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        n = min(len(noisy), len(clean))
        noisy = noisy[:n]
        clean = clean[:n]

        if self.segment_samples is None:
            return noisy, clean

        target_len = self.segment_samples
        if n > target_len:
            start = int(np.random.randint(0, n - target_len + 1)) if self.is_train else 0
            return noisy[start : start + target_len], clean[start : start + target_len]

        if n < target_len:
            pad_len = target_len - n
            return (
                np.pad(noisy, (0, pad_len), mode="constant"),
                np.pad(clean, (0, pad_len), mode="constant"),
            )

        return noisy, clean

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor | str]:
        uid = self.utt_ids[idx]
        clean_path = self.clean_dir / f"{uid}.wav"
        noisy_path = self.noisy_dir / f"{uid}.wav"

        clean_np = self._read_mono(clean_path)
        noisy_np = self._read_mono(noisy_path)
        noisy_np, clean_np = self._crop_or_pad(noisy_np, clean_np)

        noisy_wav = torch.from_numpy(noisy_np)
        clean_wav = torch.from_numpy(clean_np)

        noisy_stft = torch.stft(
            noisy_wav,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            window=self.window,
            return_complex=True,
        )
        clean_stft = torch.stft(
            clean_wav,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            window=self.window,
            return_complex=True,
        )

        crm_r, crm_i = compute_crm_targets(
            noisy_stft, clean_stft, eps=self.eps, clamp_bound=self.clamp_bound
        )

        # Model input: [2, Freq, Frames] (real and imaginary parts of noisy STFT)
        feat_in = torch.stack([noisy_stft.real, noisy_stft.imag], dim=0)
        # CRM target: [2, Freq, Frames]
        crm_target = torch.stack([crm_r, crm_i], dim=0)

        return {
            "utt_id": uid,
            "feat_in": feat_in,
            "crm_target": crm_target,
            "noisy_wav": noisy_wav,
            "clean_wav": clean_wav,
        }