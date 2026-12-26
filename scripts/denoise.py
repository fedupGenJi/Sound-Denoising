import argparse
from pathlib import Path
import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F

from src.enhance import load_enhancer
from src.model import CompactNonCausalCRNUNet
from src.steady_cleanup import steady_cleanup


def to_mono_16k(wav: np.ndarray, sr: int, target_sr: int = 16000) -> np.ndarray:
    """Convert audio array to 1D float32 mono at target_sr."""
    if wav.ndim > 1:
        wav = np.mean(wav, axis=-1)
    wav = wav.astype(np.float32)

    if sr != target_sr:
        tensor_wav = torch.from_numpy(wav).unsqueeze(0)
        try:
            import torchaudio.functional as AF
            tensor_wav = AF.resample(tensor_wav, orig_freq=sr, new_freq=target_sr)
        except ImportError:
            from scipy.signal import resample_poly
            import math
            g = math.gcd(sr, target_sr)
            resampled = resample_poly(wav, target_sr // g, sr // g).astype(np.float32)
            return resampled
        wav = tensor_wav.squeeze(0).cpu().numpy().astype(np.float32)

    return wav


def apply_crm_complex(
    noisy_stft: torch.Tensor,
    pred_crm: torch.Tensor,
    n_fft: int,
    hop_length: int,
    window: torch.Tensor,
    length: int,
) -> torch.Tensor:
    """
    Args:
        noisy_stft: [B, 2, F, T] (real, imag)
        pred_crm:   [B, 2, F, T] (crm_real, crm_imag)
    Returns:
        est_wav: [B, length]
    """
    xr, xi = noisy_stft[:, 0], noisy_stft[:, 1]
    mr, mi = pred_crm[:, 0], pred_crm[:, 1]

    est_r = xr * mr - xi * mi
    est_i = xr * mi + xi * mr
    est_spec = torch.complex(est_r, est_i)

    return torch.istft(
        est_spec,
        n_fft=n_fft,
        hop_length=hop_length,
        window=window,
        length=length,
    )


@torch.no_grad()
def denoise_waveform(
    model: torch.nn.Module,
    wav_16k: np.ndarray,
    device: torch.device,
    n_fft: int = 512,
    hop_length: int = 128,
    chunk_seconds: float | None = 10.0,
    sample_rate: int = 16000,
) -> np.ndarray:
    """Denoise a 1D 16 kHz float32 waveform, optionally in chunks for long files."""
    model.eval()
    window = torch.hann_window(n_fft, device=device)
    total_len = len(wav_16k)
    if total_len == 0:
        return wav_16k

    if chunk_seconds is not None and chunk_seconds > 0:
        chunk_len = int(chunk_seconds * sample_rate)
    else:
        chunk_len = total_len

    out_chunks: list[np.ndarray] = []

    for start in range(0, total_len, chunk_len):
        end = min(start + chunk_len, total_len)
        seg = torch.from_numpy(wav_16k[start:end]).to(device).unsqueeze(0)  # [1, seg_len]
        seg_len = seg.shape[-1]

        spec = torch.stft(
            seg,
            n_fft=n_fft,
            hop_length=hop_length,
            window=window,
            return_complex=True,
        )
        feat_in = torch.stack([spec.real, spec.imag], dim=1)  # [1, 2, F, T]
        pred_crm = model(feat_in)
        est_seg = apply_crm_complex(
            noisy_stft=feat_in,
            pred_crm=pred_crm,
            n_fft=n_fft,
            hop_length=hop_length,
            window=window,
            length=seg_len,
        )
        out_chunks.append(est_seg.squeeze(0).cpu().numpy())

    denoised = np.concatenate(out_chunks, axis=0)
    # Prevent clipping if model boosts peaks slightly
    peak = np.max(np.abs(denoised))
    if peak > 1.0:
        denoised = denoised / peak * 0.99
    return denoised.astype(np.float32)


def collect_audio_files(input_path: Path) -> list[Path]:
    if input_path.is_file():
        return [input_path]
    if input_path.is_dir():
        return sorted(
            p for p in input_path.iterdir()
            if p.is_file() and p.suffix.lower() in {".wav", ".flac", ".ogg"}
        )
    raise FileNotFoundError(f"Input path does not exist: {input_path}")


def parse_args():
    parser = argparse.ArgumentParser(description="Denoise custom audio files using trained CRN-UNet")
    parser.add_argument("--input", type=Path, required=True, help="Path to a .wav file or folder of audio files")
    parser.add_argument("--output", type=Path, required=True, help="Output .wav file path or output directory")
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/best.pt"))
    parser.add_argument("--n-fft", type=int, default=512)
    parser.add_argument("--hop-length", type=int, default=128)
    parser.add_argument("--base-channels", type=int, default=16)
    parser.add_argument("--rnn-hidden", type=int, default=64)
    parser.add_argument("--chunk-seconds", type=float, default=20.0, help="Chunk length for long files; chunks overlap by 1 s and are crossfaded")
    parser.add_argument("--steady-cleanup", action="store_true",
                        help="second pass against steady noise (fan, hiss, hum) left under the words; costs a little voice quality")
    parser.add_argument("--keep-orig-sr", action="store_true", help="Resample output back to original input sample rate")
    return parser.parse_args()


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Works with v1 (bare state_dict) and v2 (checkpoints_v2/*.pt) checkpoints
    enhancer = load_enhancer(args.checkpoint, device=device)

    files = collect_audio_files(args.input)
    if not files:
        print(f"No audio files found in {args.input}")
        return

    single_file_mode = args.input.is_file() and args.output.suffix.lower() == ".wav"
    if not single_file_mode:
        args.output.mkdir(parents=True, exist_ok=True)

    print(f"Running inference on {device} using {enhancer.kind} checkpoint: {args.checkpoint}")

    for src_file in files:
        wav, orig_sr = sf.read(src_file, always_2d=False)
        wav_16k = to_mono_16k(wav, orig_sr, target_sr=16000)
        chunk = args.chunk_seconds if args.chunk_seconds and args.chunk_seconds > 0 else 1e9
        denoised_16k = enhancer(wav_16k.astype(np.float32), chunk_s=chunk)
        if args.steady_cleanup:
            denoised_16k, share = steady_cleanup(wav_16k, denoised_16k)
            print(f"{src_file.name}: steady clean-up applied to {share:.0%} of the recording"
                  + (" (no steady noise or too few pauses in the rest)" if share < 0.99 else ""))
        peak = float(np.max(np.abs(denoised_16k))) if len(denoised_16k) else 0.0
        if peak > 1.0:
            denoised_16k = denoised_16k / peak * 0.99

        out_wav = denoised_16k
        out_sr = 16000
        if args.keep_orig_sr and orig_sr != 16000:
            try:
                import torchaudio.functional as AF
                t_out = AF.resample(torch.from_numpy(denoised_16k).unsqueeze(0), orig_freq=16000, new_freq=orig_sr)
                out_wav = t_out.squeeze(0).cpu().numpy().astype(np.float32)
            except ImportError:
                from scipy.signal import resample_poly
                import math
                g = math.gcd(16000, orig_sr)
                out_wav = resample_poly(denoised_16k, orig_sr // g, 16000 // g).astype(np.float32)
            out_sr = orig_sr

        if single_file_mode:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            out_path = args.output
        else:
            out_path = args.output / f"{src_file.stem}_denoised.wav"

        sf.write(out_path, out_wav, out_sr)
        print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()