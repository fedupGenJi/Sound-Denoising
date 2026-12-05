from math import gcd
from pathlib import Path
import numpy as np
from scipy.signal import resample_poly
import soundfile as sf

TARGET_SR = 16000

PAIRS = [
    (Path("data/train datasets/clean_trainset_28spk_wav"), Path("data_16k/train/clean")),
    (Path("data/train datasets/noisy_trainset_28spk_wav"), Path("data_16k/train/noisy")),
    (Path("data/test datasets/clean_testset_wav"), Path("data_16k/test/clean")),
    (Path("data/test datasets/noisy_testset_wav"), Path("data_16k/test/noisy")),
]


def resample_to_16k(audio: np.ndarray, orig_sr: int) -> np.ndarray:
    if audio.ndim > 1:
        audio = np.mean(audio, axis=-1)
    audio = audio.astype(np.float32, copy=False)
    if orig_sr == TARGET_SR:
        return audio
    divisor = gcd(orig_sr, TARGET_SR)
    up = TARGET_SR // divisor
    down = orig_sr // divisor
    return resample_poly(audio, up=up, down=down).astype(np.float32)


def main():
    for src_dir, dst_dir in PAIRS:
        assert src_dir.exists(), f"Missing source directory: {src_dir}"
        dst_dir.mkdir(parents=True, exist_ok=True)
        wav_files = sorted(src_dir.glob("*.wav"))
        assert len(wav_files) > 0, f"No .wav files found in {src_dir}"

        for wav_path in wav_files:
            audio, sr = sf.read(wav_path, dtype="float32")
            resampled = resample_to_16k(audio, sr)
            sf.write(dst_dir / wav_path.name, resampled, TARGET_SR)

        print(f"Resampled {len(wav_files)} files -> {dst_dir} ({TARGET_SR} Hz)")


if __name__ == "__main__":
    main()