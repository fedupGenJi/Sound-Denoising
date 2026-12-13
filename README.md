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
| **Full-Dataset Run** | 10,830 train / 824 val* | 16 | 40 | `0.3955` -> `0.2967` | `0.2759` (Epoch 30) | `0.0055` |

\* v1's "val" split was the 824-utterance **test** set (the `--val-manifest` default), so v1's `best.pt` was chosen on test data. On the full test set at full length, v1 scores SI-SDR 8.45 dB (noisy) -> 19.20 dB (denoised).

### Constant vs. Non-Constant Noise Findings

| Noise Condition | Mean Noise Reduction vs. Ref (dB) | Noisy Mean (dBFS) | Denoised Mean (dBFS) | Reference Mean (dBFS) |
| :--- | :---: | :---: | :---: | :---: |
| **Constant Noise** | `7.68 dB` | `-34.2 dBFS` | `-41.9 dBFS` | `-38.1 dBFS` |
| **Non-Constant / Transition Noise** | `6.79 dB` | `-36.2 dBFS` | `-43.0 dBFS` | `-38.1 dBFS` |

## v2 Model & Training Results

- **Architecture:** `DPCRN` in `src/model_v2.py` (711,618 parameters). Power-law compressed STFT input (`|X|^0.3` real, imaginary and magnitude), 4 convolutional encoder stages, 2 dual-path blocks (BiGRU across frequency in each frame, then across time in each band), and a decoder that predicts a full-resolution, bounded complex mask (`|M| <= 1`). Waveform in, waveform out.
- **Data:** `DynamicMixDataset` in `src/dataset.py` remixes every clip on the fly. 30% of clips are the original VoiceBank pair; 70% use the clean speech with another utterance's noise track (`noisy - clean`) at a random SNR from -5 to 15 dB. Half of those remixes get non-stationary noise from `src/noise_aug.py` (bursts, level swings, clicks, noise switches), plus a random -10 to +6 dB gain.
- **Loss:** `src/losses.py`: compressed spectral loss + asymmetric loss (extra penalty for leftover noise) + 0.1 x multi-resolution STFT loss + 0.002 x negative SI-SDR.
- **Training:** `src/train_v2.py`, 60 epochs, AdamW (lr 1e-3, 1,000 warm-up steps, cosine decay to 1e-5), batch 8 x 2 s, bf16 mixed precision, about 4.9 hours on the RTX 4060 Laptop GPU. `scripts/train_until_done.py` resumed it automatically after crashes.

### How v1 and v2 differ in training and choosing `best.pt`

| | v1 (`src/train.py`) | v2 (`src/train_v2.py`) |
| :--- | :--- | :--- |
| **Training data** | Fixed VoiceBank noisy/clean pairs, random 2 s crop | Pairs remixed every epoch with new noise and SNR; about 35% of clips have bursty, non-constant noise |
| **Loss** | L1 on clamped complex-mask targets + 10 x waveform L1 | Compressed spectral + asymmetric (leftover noise) + multi-resolution STFT + SI-SDR |
| **Validation set** | Test set (824 utterances, speakers p232/p257) | Held-out training speakers p226 and p227 (`val_ids.txt`); the test set is never used |
| **What is scored** | First 2 s of each clip | Full-length clips, 150 utterances x 3 conditions: original noise, steady noise at 5 dB, burst noise at 5 dB |
| **Score used to pick `best.pt`** | Lowest validation loss | Highest mean SI-SDR across the three conditions (STOI and leftover noise between words are logged too) |
| **Learning rate** | Constant 1e-3 | Warm-up then cosine decay |
| **Checkpoint contents** | Weights only | Weights, model settings, optimizer, epoch, metrics (resumable) |

### v2 Validation Results (`checkpoints_v2/log.csv`)

Best epoch: **59** (mean SI-SDR 16.56 dB). Validation speakers p226/p227, full-length clips; "steady" and "burst" use the same speech and noise recordings at the same 5 dB SNR.

| Epoch | Train Loss | SI-SDR original (dB) | SI-SDR steady (dB) | SI-SDR burst (dB) | STOI burst | Noise removed between words, burst (dB) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | `0.221` | 10.12 | 9.43 | 10.54 | 0.843 | 16.5 |
| 10 | `0.102` | 15.45 | 14.98 | 15.91 | 0.900 | 21.3 |
| 30 | `0.087` | 16.07 | 15.56 | 16.63 | 0.906 | 21.7 |
| **59 (best)** | `0.079` | **16.51** | **16.07** | **17.11** | **0.911** | **22.5** |

v2 scores as well on burst noise as on steady noise (17.11 vs 16.07 dB). On the same kind of test, v1 dropped 6 to 8 dB on bursts in an early 4-clip check. Burst can score slightly higher than steady because, at the same average SNR, burst noise has quiet stretches between the spikes. Gains after epoch 40 are small (16.46 -> 16.56 dB mean SI-SDR).

### v1 vs v2 Benchmark

`scripts/compare_models.py` ran the noisy input, v1 and v2 on the same clips. "Steady" and "burst" use the same speech, the same recorded noise and the same SNR; only the timing of the noise differs. Full write-up with figures: `docs/v1_vs_v2_report.pdf` (figures from `scripts/plot_training_v2.py` and `scripts/plot_comparison.py`).

| Condition (200 test clips) | SI-SDR noisy | SI-SDR v1 | SI-SDR v2 | STOI v1 | STOI v2 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Original noise | 8.47 | 19.89 | **20.42** | 0.934 | **0.948** |
| Steady, 0 dB | 0.00 | 14.66 | **16.02** | 0.898 | **0.928** |
| Burst, 0 dB | 0.00 | 6.29 | **16.88** | 0.851 | **0.940** |
| Steady, 5 dB | 5.00 | 18.10 | **18.86** | 0.928 | **0.946** |
| Burst, 5 dB | 5.00 | 11.07 | **19.67** | 0.896 | **0.955** |

- From steady to burst noise, v1 loses 7.0 to 8.4 dB SI-SDR; v2 gains 0.8 to 0.9 dB. v2 is better on 100% of clips in both burst conditions. The 150 validation-speaker clips (p226/p227, unseen by both models) show the same pattern.
- On `testaudio/nonconst_noise.wav`, during the loudest burst (12.7–15.3 s), energy above 2 kHz drops 5.2 dB with v1 and 10.6 dB with v2 (see below).
- Trade-off: on steady noise, v1 removes 4 to 7 dB more noise between words than v2, but keeps the speech less intact (lower SI-SDR and STOI).
- v1's `best.pt` was chosen on the test set, so these test numbers favour v1.

### Why v1 Fails on Non-Constant Noise and How v2 Fixes It

**What goes wrong.** v1 handles steady noise well but lets sudden noise through: clicks, bursts and noise that switches on mid-sentence. The test that shows it keeps the speech, the recorded noise and the SNR identical and only changes the noise's timing (`scripts/plot_burst_failure.py` -> `outputs/figures/v1_burst_failure.png`, `outputs/figures/testaudio_burst_zoom.png`):

| Evidence | v1 | v2 |
| :--- | :---: | :---: |
| Mean SI-SDR lost when the same noise turns bursty (0 dB / 5 dB SNR, 200 test clips) | 8.4 / 7.0 dB | -0.9 / -0.8 dB |
| Test clips where bursts score at least 1 dB worse than steady noise (0 dB) | 96% | 13% |
| Error level during the loudest 5% of noise frames, clip p232_002 burst@0dB (noise there: -15.8 dBFS) | -19.7 dBFS | **-35.3 dBFS** |
| Error level in the other 95% of frames, same clip | -44.0 dBFS | -46.3 dBFS |
| `testaudio/nonconst_noise.wav`, energy above 2 kHz during the 12.7–15.3 s burst (input -16.2 dB) | -21.4 dB | **-26.8 dB** |
| `testaudio/nonconst_noise.wav`, noise removed between words | 16.3 dB | **23.9 dB** |
| `testaudio/const_noise.wav`, noise removed between words | 18.0 dB | 19.3 dB |

Between bursts the two models are almost equally good (-44 vs -46 dBFS error). The whole difference is what happens when the noise jumps: v1's error rises with the noise, while v2's stays about 15 dB lower. On the real recordings, v1 is close to v2 on the constant-noise file and falls well behind on the non-constant one.

**Why it happens, and what v2 changes.** The likely causes, from how v1 was built and trained:

| Cause in v1 | Effect on non-constant noise | v2 change |
| :--- | :--- | :--- |
| Trained only on the fixed VoiceBank pairs. Over a 2 s crop that noise is mostly steady, and it never switches on or off mid-clip. | The model learns "estimate a steady noise floor and subtract it". A burst that does not match the floor it estimated from the surrounding audio passes through. | `DynamicMixDataset` remixes every clip each epoch at -5 to 15 dB SNR, and about 35% of clips get bursts, level swings, clicks or noise switches (`src/noise_aug.py`). |
| Raw (linear) real/imag STFT input. | A burst 20 dB louder makes the input 10x larger, a range the model rarely saw in training. | Power-law compressed input (magnitude^0.3), so a 20 dB jump becomes about 6 dB, plus random -10 to +6 dB input gain in training. |
| One BiGRU across time per frequency band, after the frequency axis is downsampled 4x. | Each band's noise estimate comes from the whole clip, so a sudden broadband burst is under-suppressed. | Dual-path GRUs: one across frequency within each frame (sees the burst's broadband shape in that frame) and one across time. |
| Mask predicted at 129 frequency bins and interpolated to 257; unbounded (targets clipped at ±10). | It cannot cut narrow hum lines (the 1–2 kHz lines stay in v1's `nonconst` output), and noisy frames can be passed or boosted. | Full-resolution 257-bin mask, bounded to magnitude ≤ 1, so it can only remove energy. |
| Loss = mask L1 + waveform L1; `best.pt` chosen by loss on the first 2 s of test clips with the original noise only. | Nothing in training or checkpoint choice rewarded handling bursts. | Asymmetric loss that penalises leftover noise, plus SI-SDR and multi-resolution STFT terms. `best.pt` is chosen on held-out speakers with burst noise in the score. |

These are design-level explanations. The benchmark measures the combined effect, not each cause on its own; an ablation (for example, v1 retrained with dynamic mixing only) would be needed to say how much each one contributes.

## Goals

- **Cleaner speech:** Suppress unwanted background noise while preserving natural vocal clarity and timbre.
- **Practical usability:** Build a clean, reproducible codebase that supports both experimentation and everyday audio cleanup.
- **Team collaboration:** Keep project files, dependencies, and repository conventions organized for smooth work across contributors.

## Repository Structure

- `src/` — Dataset loaders (`dataset.py`), v1 model and training (`model.py`, `train.py`), v2 model, losses and training (`model_v2.py`, `losses.py`, `train_v2.py`), noise augmentation (`noise_aug.py`), metrics (`metrics.py`), and a loader that runs either checkpoint (`enhance.py`).
- `scripts/` — Data verification, resampling, manifest generation, CRM diagnostic scripts, custom audio inference (`denoise.py`), noise comparison plotting (`constvsnonconst_comparison.py`), v1 vs v2 benchmark (`compare_models.py`), v1 vs v2 figures (`plot_comparison.py`, `plot_training_v2.py`, `plot_burst_failure.py`), real-recording comparison (`compare_testaudio.py`), and crash-tolerant training (`train_until_done.py`).
- `docs/` — Workflow review and improvement report (`denoising_workflow_report.pdf`).
- `data/manifests/` — Tracked utterance split lists (`train_ids.txt`, `val_ids.txt` and `test_ids.txt`).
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

On a machine that crashes during long runs, let a wrapper restart from `last.pt` automatically until all epochs are done:

`python -m scripts.train_until_done --epochs 60`

8. **Benchmark v1 vs v2:** `scripts/compare_models.py` scores unprocessed audio, v1 and v2 on the same test clips under the original noise, steady noise and burst noise at equal SNR. It reports SI-SDR, STOI, PESQ (if `pesq` is installed), noise removed between words, and the loudest leftover noise between words. It also runs your `testaudio/` recordings and writes tables, charts and example `.wav` files to `outputs/benchmark/`.

`python -m scripts.compare_models --n 200`

`scripts/denoise.py` accepts v2 checkpoints too, for example `--checkpoint checkpoints_v2/best.pt`.

Figures from the benchmark: `python -m scripts.plot_comparison --test outputs/benchmark_test --val outputs/benchmark_val` and `python -m scripts.plot_burst_failure`. To compare your own denoised recordings (`<name>_denoised.wav` in each folder), run `python -m scripts.compare_testaudio --noisy testaudio --v1 outputs/testaudio_v1 --v2 outputs/testaudio_v2`. It writes figures and tables to `outputs/testaudio_compare/`.

9. **Compare constant vs. non-constant noise outputs:** Run `scripts.constvsnonconst_comparison` with your constant, non-constant/transition, and reference `.wav` files to generate comparison charts and summary metrics:

`python -m scripts.constvsnonconst_comparison --const-noisy path/to/const_noisy.wav --const-denoised path/to/const_denoised.wav --const-ref path/to/const_ref.wav --nonconst-noisy path/to/nonconst_noisy.wav --nonconst-denoised path/to/nonconst_denoised.wav --nonconst-ref path/to/nonconst_ref.wav --out-dir outputs/week3_plots`