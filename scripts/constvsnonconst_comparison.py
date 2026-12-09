import argparse
from pathlib import Path
import numpy as np
import soundfile as sf
import matplotlib.pyplot as plt
import math
from scipy.signal import resample_poly


def resample_to_sr(wav: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    if orig_sr == target_sr:
        return wav
    g = math.gcd(orig_sr, target_sr)
    return resample_poly(wav, target_sr // g, orig_sr // g).astype(np.float32)


def load_mono(path: Path) -> tuple[np.ndarray, int]:
    wav, sr = sf.read(path, always_2d=False)
    if wav.ndim > 1:
        wav = np.mean(wav, axis=-1)
    return wav.astype(np.float32), sr


def frame_rms_db(wav: np.ndarray, sr: int, win_ms: float = 25.0, hop_ms: float = 10.0, floor_db: float = -80.0):
    win = max(1, int(sr * win_ms / 1000.0))
    hop = max(1, int(sr * hop_ms / 1000.0))
    if len(wav) < win:
        wav = np.pad(wav, (0, win - len(wav)))
    n_frames = 1 + (len(wav) - win) // hop
    frames = np.lib.stride_tricks.sliding_window_view(wav[: hop * (n_frames - 1) + win], win)[::hop]
    rms = np.sqrt(np.mean(frames ** 2, axis=-1) + 1e-12)
    db = np.maximum(20.0 * np.log10(rms + 1e-12), floor_db)
    times = np.arange(n_frames) * (hop / sr)
    return times, db


def plot_case(title: str, noisy_path: Path, denoised_path: Path, ref_path: Path, out_png: Path):
    noisy, sr_n = load_mono(noisy_path)
    den, sr_d = load_mono(denoised_path)
    ref, sr_r = load_mono(ref_path)
    target_sr = min(sr_n, sr_d, sr_r)  # or max(sr_n, sr_d, sr_r) to keep 48 kHz detail
    noisy = resample_to_sr(noisy, sr_n, target_sr)
    den = resample_to_sr(den, sr_d, target_sr)
    ref = resample_to_sr(ref, sr_r, target_sr)
    sr_n = sr_d = sr_r = target_sr
    assert sr_n == sr_d == sr_r, f"Sample rates differ: {sr_n}, {sr_d}, {sr_r}"

    min_len = min(len(noisy), len(den), len(ref))
    noisy, den, ref = noisy[:min_len], den[:min_len], ref[:min_len]

    t, db_n = frame_rms_db(noisy, sr_n)
    _, db_d = frame_rms_db(den, sr_d)
    _, db_r = frame_rms_db(ref, sr_r)

    # Approximate noise attenuation in dB (relative to local reference floor)
    attenuation_mean = float(np.mean((db_n - db_r) - (db_d - db_r)))
    print(f"[{title}] Mean Noise Reduction vs Ref: {attenuation_mean:.2f} dB | "
          f"Noisy Mean: {np.mean(db_n):.1f} dBFS | Denoised Mean: {np.mean(db_d):.1f} dBFS | Ref Mean: {np.mean(db_r):.1f} dBFS")

    fig, axes = plt.subplots(2, 1, figsize=(10, 6.2), sharex=False)

    # Top panel: RMS energy envelope over time
    axes[0].plot(t, db_n, label="Noisy Input", alpha=0.75, linewidth=1.2)
    axes[0].plot(t, db_d, label="Denoised Output (VoiceBank-DEMAND Model)", linewidth=1.4)
    axes[0].plot(t, db_r, label="Local No-Noise / Clean Reference", linestyle="--", linewidth=1.2)
    axes[0].set_title(f"{title} — Frame RMS Energy Over Time")
    axes[0].set_ylabel("Level (dBFS)")
    axes[0].set_xlabel("Time (s)")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(loc="upper right")

    # Bottom panel: Spectrogram of Denoised Output showing residual bursts/transitions
    axes[1].specgram(den, NFFT=512, Fs=sr_d, noverlap=384)
    axes[1].set_title(f"{title} — Denoised Spectrogram (Residual Noise & Transitions)")
    axes[1].set_ylabel("Frequency (Hz)")
    axes[1].set_xlabel("Time (s)")

    plt.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_png, dpi=200)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--const-noisy", type=Path, required=True)
    p.add_argument("--const-denoised", type=Path, required=True)
    p.add_argument("--const-ref", type=Path, required=True)
    p.add_argument("--nonconst-noisy", type=Path, required=True)
    p.add_argument("--nonconst-denoised", type=Path, required=True)
    p.add_argument("--nonconst-ref", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, default=Path("outputs/week3_plots"))
    args = p.parse_args()

    plot_case("Constant Noise", args.const_noisy, args.const_denoised, args.const_ref, args.out_dir / "constant_noise.png")
    plot_case("Non-Constant / Transition Noise", args.nonconst_noisy, args.nonconst_denoised, args.nonconst_ref, args.out_dir / "nonconstant_noise.png")


if __name__ == "__main__":
    main()