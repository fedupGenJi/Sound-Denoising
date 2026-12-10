# Speech Enhancement Project

A collaborative deep learning project focused on removing background noise from speech recordings so spoken audio is clearer and easier to understand.

## Overview

Real-world recordings frequently suffer from ambient noise, chatter, traffic, and room acoustics that degrade intelligibility and listening quality. This project develops a neural audio denoising solution using paired clean and noisy speech data from the **VoiceBank-DEMAND** dataset.

## Dataset & Verification Results

This project uses the **VoiceBank-DEMAND** dataset via Kaggle:
[VoiceBank-DEMAND on Kaggle](https://www.kaggle.com/datasets/jiangwq666/voicebank-demand)

Audio files are resampled to **16 kHz** for training and evaluation (`data_16k/`, kept out of version control). Integrity and round-trip checks on the dataset splits produced the following results:

| Split | Utterances Checked | Missing Files | SR / Length Mismatches | Bad Signals | STFT/CRM/iSTFT Smoke Test MSE |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Train | 11,572 | 0 clean / 0 noisy | 0 / 0 | 0 | `1.12e-04` (`p226_001`) |
| Test | 824 | 0 clean / 0 noisy | 0 / 0 | 0 | `1.28e-05` (`p232_001`) |

### CRM Range & Bounding Check (30-Utterance Sample, `seed=42`, `eps=1e-08`)

- **CRM Real percentiles:** `min=-4471.36`, `p1=-0.92`, `p5=-0.22`, `p50=0.15`, `p95=1.16`, `p99=1.84`, `max=2424.73`
- **CRM Imag percentiles:** `min=-165.94`, `p1=-1.25`, `p5=-0.48`, `p50=0.00`, `p95=0.48`, `p99=1.26`, `max=310.54`
- **Mean round-trip waveform MSE:**
  - `unclamped`: `4.173e-04`
  - `clamp_2.0`: `4.247e-04`
  - `clamp_5.0`: `4.206e-04`
  - `clamp_10.0`: `4.191e-04`
  - `tanh_inv`: `4.175e-04`
  - `tanh_direct`: `4.203e-04`

## Model & Training Results

- **Architecture:** `CompactNonCausalCRNUNet` in `src/model.py` (195,138 parameters) predicting 2-channel Complex Ratio Masks (real and imaginary components) from STFT inputs (`n_fft=512`, `hop_length=128`, Hann window).
- **Dataset Pipeline:** `VoiceBankDemandDataset` in `src/dataset.py` loading 16 kHz utterance pairs from `data/manifests/` with fixed-length cropping/padding for training.
- **Training & Evaluation:** `src/train.py` runs CRM L1 plus time-domain waveform L1 loss (`wav_weight=10.0`), saves checkpoints (`checkpoints/best.pt` and `checkpoints/last.pt`), and exports sample denoised audio under `outputs/samples/`.
- **Custom Audio Inference:** `scripts/denoise.py` loads a trained checkpoint (defaulting to `checkpoints/best.pt`), converts input audio to mono 16 kHz, applies STFT/CRM/iSTFT inference in optional time chunks, and saves denoised `.wav` files (with `--keep-orig-sr` to resample back to the original sample rate).
- **Constant vs. Non-Constant Noise Comparison:** `scripts/constvsnonconst_comparison.py` compares noisy, denoised, and clean/no-noise reference audio across constant and non-constant/transition noise recordings, outputting RMS/spectrogram plots (`outputs/week3_plots/`) and dBFS attenuation summaries.
- **Hardware Acceleration:** `src/train.py` and `scripts/denoise.py` automatically detect and use a CUDA-enabled GPU when available (verified on NVIDIA GeForce RTX 4060 Laptop GPU, CUDA 13.2) and fall back to CPU otherwise.

### Training Benchmarks

| Run | Split Sizes | Batch Size | Epochs | Start -> End Train Loss | Best Val Loss (Epoch) | Best Val Wav L1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline Smoke Test** | 128 train / 32 val | 8 | 2 | `0.7461` -> `0.5660` | `0.6146` (Epoch 02) | `0.0241` |
| **Full-Dataset Run** | 10,830 train / 824 val | 16 | 40 | `0.3955` -> `0.2967` | `0.2759` (Epoch 30) | `0.0055` |

### Constant vs. Non-Constant Noise Findings

| Noise Condition | Mean Noise Reduction vs. Ref (dB) | Noisy Mean (dBFS) | Denoised Mean (dBFS) | Reference Mean (dBFS) |
| :--- | :---: | :---: | :---: | :---: |
| **Constant Noise** | `7.68 dB` | `-34.2 dBFS` | `-41.9 dBFS` | `-38.1 dBFS` |
| **Non-Constant / Transition Noise** | `6.79 dB` | `-36.2 dBFS` | `-43.0 dBFS` | `-38.1 dBFS` |

## Goals

- **Cleaner speech:** Suppress unwanted background noise while preserving natural vocal clarity and timbre.
- **Practical usability:** Build a clean, reproducible codebase that supports both experimentation and everyday audio cleanup.
- **Team collaboration:** Keep project files, dependencies, and repository conventions organized for smooth work across contributors.

## Repository Structure

- `src/` — PyTorch dataset (`dataset.py`), model (`model.py`), and training/evaluation (`train.py`) modules.
- `scripts/` — Data verification, resampling, manifest generation, CRM diagnostic scripts, custom audio inference (`denoise.py`), and noise comparison plotting (`constvsnonconst_comparison.py`).
- `data/manifests/` — Tracked utterance split lists (`train_ids.txt` and `test_ids.txt`).
- `requirements.txt` — Core Python packages needed to run the project.
- `.gitignore` — Rules to keep large audio files, checkpoints, and local environment files out of version control.

## Getting Started

1. **Clone the repository** and navigate to the project root.

2. **Create and activate a virtual environment, then install dependencies:**

`pip install -r requirements.txt`

By default, `pip install -r requirements.txt` installs the standard CPU PyTorch build. If you have an NVIDIA GPU, install a CUDA-enabled PyTorch wheel matching your driver—for example:

`pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu132`

3. **Download the VoiceBank-DEMAND dataset from Kaggle:** Fetch the paired clean and noisy speech files and place them in your local `data/` directory (kept ignored in Git).

4. **Resample audio to 16 kHz into `data_16k/`:** Run the offline resampling script once so all training and evaluation clips are standardized at 16 kHz in `data_16k/`:

`python scripts/resample_16k.py`

5. **Run training from the repository root:** Running with `-m` ensures Python resolves `src.*` module imports properly. By default, `src.train` uses the full dataset splits (`--max-train-samples` and `--max-val-samples` default to `None`), or you can pass subset flags for quick smoke tests:

`python -m src.train --epochs 40 --batch-size 16`

For a fast 2-epoch smoke test:

`python -m src.train --epochs 2 --max-train-samples 128 --max-val-samples 32 --batch-size 8`

6. **Denoise custom audio files:** Run `scripts.denoise` with a trained checkpoint (default `checkpoints/best.pt`) on a single `.wav` file or a folder of audio files:

`python -m scripts.denoise --input path/to/noisy_voice.wav --output outputs/custom/clean_voice.wav`

To process a folder and keep each file's original sample rate:

`python -m scripts.denoise --input path/to/noisy_folder --output outputs/custom_denoised --keep-orig-sr`

7. **Train the v2 model (better on bursty / non-constant noise):** `src/train_v2.py` trains `DPCRN` (`src/model_v2.py`, 712k parameters: compressed-spectrum input, dual-path time + frequency GRUs, full-resolution bounded mask) on dynamically remixed noise, where about half of the noise is turned into bursts, clicks, level swings or noise switches (`src/noise_aug.py`). It validates on the held-out speakers in `val_ids.txt` with SI-SDR and STOI under steady and burst noise, and saves to `checkpoints_v2/`. The defaults are intentionally light (2 s clips, batch 8, 2 workers, 40 ms pause per step).

`python -m src.train_v2 --epochs 60`

Resume after an interruption:

`python -m src.train_v2 --epochs 60 --resume checkpoints_v2/last.pt`

8. **Benchmark v1 vs v2:** `scripts/compare_models.py` scores unprocessed audio, v1 and v2 on the same test clips under the original noise, steady noise and burst noise at equal SNR. It reports SI-SDR, STOI, PESQ (if `pesq` is installed), noise removed between words, and the loudest leftover noise between words. It also runs your `testaudio/` recordings and writes tables, charts and example `.wav` files to `outputs/benchmark/`.

`python -m scripts.compare_models --n 200`

`scripts/denoise.py` accepts v2 checkpoints too, for example `--checkpoint checkpoints_v2/best.pt`.

9. **Compare constant vs. non-constant noise outputs:** Run `scripts.constvsnonconst_comparison` with your constant, non-constant/transition, and reference `.wav` files to generate comparison charts and summary metrics:

`python -m scripts.constvsnonconst_comparison --const-noisy path/to/const_noisy.wav --const-denoised path/to/const_denoised.wav --const-ref path/to/const_ref.wav --nonconst-noisy path/to/nonconst_noisy.wav --nonconst-denoised path/to/nonconst_denoised.wav --nonconst-ref path/to/nonconst_ref.wav --out-dir outputs/week3_plots`