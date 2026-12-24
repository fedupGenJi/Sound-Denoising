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

# --------------------------------------------------------------------------- v2: waveform datasets
import os

from src.noise_aug import fit_length, make_nonstationary, mix_at_snr
from src.room_aug import add_room, image_rirs, random_rir, steady_noise


def read_pair(clean_dir: Path, noisy_dir: Path, uid: str) -> tuple[np.ndarray, np.ndarray]:
    clean = VoiceBankDemandDataset._read_mono(Path(clean_dir) / f"{uid}.wav")
    noisy = VoiceBankDemandDataset._read_mono(Path(noisy_dir) / f"{uid}.wav")
    n = min(len(clean), len(noisy))
    return clean[:n], noisy[:n]


class DynamicMixDataset(Dataset):
    """Waveform pairs for v2 training with on-the-fly remixing.

    Each item is either the original VoiceBank pair (prob `p_original`) or the clean utterance
    mixed with the noise track of another random utterance (noise = noisy - clean) at a random SNR.
    With prob `p_nonstationary` that noise is turned into bursts / level swings / clicks / a noise switch.
    A random gain is applied so the model does not depend on the recording level.

    Phase B (both off by default, and then the random draws are the same as before they existed):
    `p_reverb` puts the speech in a random simulated room; the target keeps the room, only the noise must go.
    `p_steady` replaces the unchanged noise tracks (never the non-stationary ones) with synthetic hiss, fan or hum,
    at SNRs up to 10 dB above snr_range, because faint steady noise under speech is what the model leaves behind.
    """

    def __init__(
        self,
        manifest_path: Path,
        clean_dir: Path,
        noisy_dir: Path,
        segment_samples: int = 48000,
        sample_rate: int = 16000,
        p_original: float = 0.3,
        p_nonstationary: float = 0.5,
        snr_range: tuple[float, float] = (-5.0, 15.0),
        gain_range_db: tuple[float, float] = (-10.0, 6.0),
        p_reverb: float = 0.0,
        p_steady: float = 0.0,
    ):
        self.utt_ids = load_ids(manifest_path)
        self.clean_dir, self.noisy_dir = Path(clean_dir), Path(noisy_dir)
        self.seg = segment_samples
        self.sr = sample_rate
        self.p_original = p_original
        self.p_nonstationary = p_nonstationary
        self.snr_range = snr_range
        self.gain_range_db = gain_range_db
        self.p_reverb = p_reverb
        self.p_steady = p_steady
        self._rng = None
        self._pid = None

    def __len__(self) -> int:
        return len(self.utt_ids)

    @property
    def rng(self) -> np.random.Generator:
        if self._rng is None or self._pid != os.getpid():
            self._rng = np.random.default_rng(torch.initial_seed() % (2**32))
            self._pid = os.getpid()
        return self._rng

    def _noise_track(self, uid: str) -> np.ndarray:
        clean, noisy = read_pair(self.clean_dir, self.noisy_dir, uid)
        return noisy - clean

    def _crop_pair(self, clean, noisy):
        n = len(clean)
        if n >= self.seg:
            s = int(self.rng.integers(0, n - self.seg + 1))
            return clean[s : s + self.seg], noisy[s : s + self.seg]
        pad = self.seg - n
        return np.pad(clean, (0, pad)), np.pad(noisy, (0, pad))

    def __getitem__(self, idx: int) -> dict:
        rng = self.rng
        uid = self.utt_ids[idx]
        clean, noisy = read_pair(self.clean_dir, self.noisy_dir, uid)
        if self.p_reverb > 0 and rng.random() < self.p_reverb:  # before cropping, so the crop keeps earlier echo
            wet = add_room(clean, random_rir(self.sr, rng))
            clean, noisy = wet, wet + (noisy - clean)
        clean, noisy = self._crop_pair(clean, noisy)

        if rng.random() >= self.p_original:
            other = self.utt_ids[int(rng.integers(0, len(self.utt_ids)))]
            noise = fit_length(self._noise_track(other), self.seg, rng)
            snr_max = self.snr_range[1]
            if rng.random() < self.p_nonstationary:
                second = None
                if rng.random() < 0.5:
                    second = fit_length(self._noise_track(self.utt_ids[int(rng.integers(0, len(self.utt_ids)))]), self.seg, rng)
                noise = make_nonstationary(noise, self.sr, rng, other=second)
            elif self.p_steady > 0 and rng.random() < self.p_steady:
                noise = steady_noise(self.seg, self.sr, rng)
                snr_max += 10
            noisy, _ = mix_at_snr(clean, noise, float(rng.uniform(self.snr_range[0], snr_max)))

        g = float(10 ** (rng.uniform(*self.gain_range_db) / 20))
        clean, noisy = clean * g, noisy * g
        peak = float(np.max(np.abs(noisy))) if len(noisy) else 0.0
        if peak > 0.99:
            clean, noisy = clean * (0.99 / peak), noisy * (0.99 / peak)

        return {
            "utt_id": uid,
            "noisy_wav": torch.from_numpy(noisy.astype(np.float32)),
            "clean_wav": torch.from_numpy(clean.astype(np.float32)),
        }


def build_eval_set(
    ids: list[str],
    clean_dir: Path,
    noisy_dir: Path,
    condition: str,
    snr_db: float | None = None,
    seed: int = 1234,
    sample_rate: int = 16000,
) -> list[dict]:
    """Deterministic full-length evaluation mixtures.

    condition:
      "original" - the dataset's own noisy file
      "constant" - clean + the (unchanged) noise track of a different utterance, at snr_db
      "burst"    - the same clean + the same noise track made non-stationary (bursts + clicks), at the same snr_db
    "constant" and "burst" share clean speech, noise recording and overall SNR, so the only difference
    between them is how the noise changes over time.
    "room_constant" / "room_burst" are the same mixtures with the speech in a simulated room (image-source method,
    not the training simulator); "room_quiet" has the room and no noise. The reference keeps the room.
    """
    items = []
    n_ids = len(ids)
    room = condition.startswith("room_")
    condition = condition.removeprefix("room_")
    for i, uid in enumerate(ids):
        clean, noisy = read_pair(clean_dir, noisy_dir, uid)
        if room:
            rirs = image_rirs(sample_rate)
            clean = add_room(clean, rirs[i % len(rirs)])
            clean = clean * min(1.0, 0.99 / (float(np.max(np.abs(clean))) + 1e-9))
            if condition == "quiet":
                items.append({"utt_id": uid, "clean": clean, "noisy": clean.copy()})
                continue
        if condition == "original":
            items.append({"utt_id": uid, "clean": clean, "noisy": noisy})
            continue
        rng = np.random.default_rng([seed, i])
        donor = ids[(i + 1 + int(rng.integers(0, n_ids - 1))) % n_ids]
        if donor == uid:
            donor = ids[(i + 1) % n_ids]
        dc, dn = read_pair(clean_dir, noisy_dir, donor)
        noise = fit_length(dn - dc, len(clean), rng)
        if condition == "burst":
            noise = make_nonstationary(noise, sample_rate, rng, kinds=("bursts", "impulses"))
        elif condition != "constant":
            raise ValueError(condition)
        mix, _ = mix_at_snr(clean, noise, float(snr_db))
        peak = float(np.max(np.abs(mix)))
        if peak > 0.99:
            clean, mix = clean * (0.99 / peak), mix * (0.99 / peak)
        items.append({"utt_id": uid, "clean": clean.astype(np.float32), "noisy": mix.astype(np.float32)})
    return items
