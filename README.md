# Speech Enhancement Project

**Try it: [Puremic](https://puremic.gentleplant-b4a6977f.eastasia.azurecontainerapps.io)**. Add an audio or video file and get it back with the background noise turned down. The first visit can take about half a minute while the site starts.

A collaborative deep learning project focused on removing background noise from speech recordings so spoken audio is clearer and easier to understand.

## Overview

Real-world recordings frequently suffer from ambient noise, chatter, traffic, and room acoustics that degrade intelligibility and listening quality. This project develops a neural audio denoising solution using paired clean and noisy speech data from the **VoiceBank-DEMAND** dataset.

## Dataset

### VoiceBank-DEMAND

The project uses **VoiceBank-DEMAND** (Valentini-Botinhao et al., 2016), the standard benchmark for speech denoising, downloaded from [Kaggle](https://www.kaggle.com/datasets/jiangwq666/voicebank-demand). It pairs clean read English sentences from the VoiceBank corpus (VCTK speakers) with the same sentences mixed with recorded noise.

| | Training set | Test set |
| :--- | :--- | :--- |
| **Speakers** | 28 (14 female, 14 male) | 2 unseen speakers: p232 (male), p257 (female) |
| **Utterances** | 11,572 | 824 |
| **Noise** | 10 types: 8 recordings from the DEMAND database plus artificial speech-shaped noise and babble | 5 other DEMAND recordings, none used in training: living room, office, bus, café, public square |
| **SNRs** | 15, 10, 5 and 0 dB | 17.5, 12.5, 7.5 and 2.5 dB |
| **Clip length** | 1.1–15.1 s, median 2.7 s (9.4 hours in total) | 1.2–9.8 s, median 2.3 s (0.6 hours) |

The files come at 48 kHz mono. `scripts/resample_16k.py` converts everything once to **16 kHz** mono (`data_16k/`, kept out of Git), the rate used throughout. Each noisy file is time-aligned with its clean file, so `noisy − clean` is that clip's noise track; v2's training remix and the steady/burst test conditions both use this.

### Our Splits

The split lists are tracked in `data/manifests/`. Splitting by speaker means no voice is shared between training, validation and test.

| Split | File | Speakers | Utterances | Used for |
| :--- | :--- | :--- | ---: | :--- |
| Train | `train_ids.txt` | 26 (p228 … p287) | 10,830 | Training every model (v1, v2 and all 18 experiment runs) |
| Validation | `val_ids.txt` | 2 held-out training speakers: p226, p227 | 742 | Choosing `best.pt` for v2 and the experiment runs (150 utterances × original, steady 5 dB and burst 5 dB noise) |
| Test | `test_ids.txt` | p232, p257 | 824 | Final evaluation only. The exception is v1's original `best.pt`, which the old `src/train.py` chose on this set |

### How the Training Data Is Used

- **Fixed pairs (v1, and cells A/C of the 2×2):** each step takes a random 2 s crop of an original noisy/clean pair. The model only ever sees the 10 training noises at the 4 training SNRs.
- **Remix with bursts (v2, and cells B/D):** `DynamicMixDataset` (`src/dataset.py`) builds new mixtures every epoch. 30% of clips are the original pair. The other 70% pair the clean speech with the noise track of another random training utterance, at a random SNR from −5 to 15 dB. Half of those remixes pass the noise through `src/noise_aug.py`, which turns it into bursts, level swings, clicks or a mid-clip noise switch. Every clip then gets a random gain from −10 to +6 dB. Only training-set noise is used.

### Evaluation Sets

All are built from the 824 test utterances, so both speakers and noise types are unseen. Mixtures are deterministic (fixed seeds), so every model gets identical inputs.

| Set | How it is made | Size |
| :--- | :--- | :--- |
| **Original noise** | The dataset's own noisy test files (the standard benchmark) | 824 |
| **Steady noise, 0 and 5 dB** | Clean test speech + the unchanged noise track of a different test utterance, rescaled to the SNR | 824 per SNR |
| **Burst noise, 0 and 5 dB** | The same speech and the same noise track, turned into bursts and clicks, at the same overall SNR. Only the timing of the noise differs from the steady condition | 824 per SNR |
| **ESC-50 real sudden sounds, 0 and 5 dB** | `scripts/build_esc50_set.py`: test speech + 1–3 real events from 12 ESC-50 categories (dog, rooster, door knock, mouse click, keyboard typing, creaking door, can opening, clock alarm, glass breaking, car horn, footsteps, fireworks). No model trains on ESC-50 (Piczak 2015, CC BY-NC 3.0) | 824 per SNR |
| **SNR sweep** | Steady and burst noise at −5, 0, 5, 10, 15 and 20 dB | 200 per condition |
| **Own recordings** (`testaudio/`) | Three separate recordings, 21–22 s at 48 kHz, with no noise added in software: `clean.wav` (quiet room, no noise), `const_noise.wav` (a steady background noise during the recording) and `nonconst_noise.wav` (different sounds made at irregular times during the recording). The noisy takes have no aligned clean reference, so they are judged with DNSMOS, spectrograms and level measurements; `clean.wav` checks how much a model changes speech that has no noise | 3 |

### Verification

Integrity and round-trip checks on the dataset splits produced the following results:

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

## Model Architectures

Both models are **mask-based** speech enhancers working on the short-time Fourier transform (STFT). The noisy audio is turned into a spectrogram (512-sample Hann window = 32 ms, hop 128 = 8 ms, giving 257 frequency bins per frame). The network predicts a complex mask, the mask is multiplied with the noisy spectrogram, and the inverse STFT gives the clean waveform. Both are U-Nets: convolutions shrink the frequency axis (never time), recurrent layers in the middle look at context, and a decoder with skip connections grows it back. Both are **non-causal**: their bidirectional GRUs look at the whole clip, past and future, so they suit files rather than live audio.

![v1 and v2 architectures](docs/results/fig_architecture.png)

Both models stage by stage, in matching columns (`python -m scripts.plot_architecture` redraws it; a vector PDF for the paper is next to the PNG). Panel (c) shows the key difference: v1's GRU runs only along time inside each frequency band, while v2's dual-path block first runs along frequency inside each frame, then along time.

Shapes below are channels × frequency bins × frames (T frames = 125 per second of audio).

### v1: `CompactNonCausalCRNUNet` (`src/model.py`, 195,138 parameters)

| Stage | Layers | Output | Parameters |
| :--- | :--- | :--- | ---: |
| Input | Real and imaginary parts of the noisy STFT, unscaled | 2 × 257 × T | |
| Encoder 1 | Conv 3×3 → BatchNorm → ELU, then the same with stride 2 along frequency | 16 × 129 × T | 2,656 |
| Encoder 2 | Same pattern | 32 × 65 × T | 13,952 |
| Encoder 3 | Same pattern | 64 × 33 × T | 55,552 |
| Bottleneck | One BiGRU (64 units each way) runs across time, separately in each of the 33 bands; 1×1 conv back to 64 channels, added to its input | 64 × 33 × T | 58,176 |
| Decoder 3 | Transposed conv (upsamples frequency) → BatchNorm → ELU, resized to the skip's size, concatenated with Encoder 3's output, Conv 3×3 | 32 × 33 × T | 46,208 |
| Decoder 2 | Same, with Encoder 2's output | 16 × 65 × T | 11,584 |
| Decoder 1 | Same, with Encoder 1's output | 16 × 129 × T | 6,976 |
| Mask | 1×1 conv → 2 channels, then bilinear interpolation from 129 to 257 bins | 2 × 257 × T | 34 |
| Output | Unbounded complex ratio mask × noisy STFT → inverse STFT | waveform | |

The first decoder stage upsamples to 66 bins and is resized straight back to 33 to match its skip connection, so the decoder ends at 129 bins and the mask is interpolated to full resolution. v1 is trained on mask targets clipped to ±10, and the STFT and inverse STFT are done outside the network.

### v2: `DPCRN` (`src/model_v2.py`, 711,618 parameters)

| Stage | Layers | Output | Parameters |
| :--- | :--- | :--- | ---: |
| Input | Power-law compressed STFT: \|X\|^0.3 with the noisy phase (real and imaginary parts) plus the compressed magnitude \|X\|^0.3 | 3 × 257 × T | |
| Stem | 2 × (Conv 3×3 → BatchNorm → PReLU), full resolution | 32 × 257 × T | 10,272 |
| Encoder 1 | Conv 3×3 with stride 2 along frequency, then Conv 3×3 (each → BatchNorm → PReLU) | 32 × 129 × T | 18,624 |
| Encoder 2 | Same pattern | 48 × 65 × T | 34,848 |
| Encoder 3 | Same pattern | 64 × 33 × T | 64,896 |
| Dual-path block × 2 | **Across frequency:** a BiGRU (96 units each way) runs over the 33 bands inside each frame → Linear → LayerNorm, added to the input. **Across time:** a BiGRU (96 units) runs over the frames inside each band → Linear → LayerNorm, added to the input | 64 × 33 × T | 423,168 |
| Decoder 3 | Concatenate Encoder 3's output, Conv 3×3, transposed conv (upsamples frequency) | 48 × 65 × T | 76,320 |
| Decoder 2 | Same, with Encoder 2's output | 32 × 129 × T | 37,056 |
| Decoder 1 | Same, with Encoder 1's output | 32 × 257 × T | 27,840 |
| Decoder 0 | Concatenate the stem's output, Conv 3×3 (no upsampling) | 32 × 257 × T | 18,528 |
| Mask | 1×1 conv → 2 channels (real, imaginary) at all 257 bins | 2 × 257 × T | 66 |
| Output | Bounded complex mask: magnitude squashed to tanh(\|m\|) ≤ 1, phase free; mask × noisy STFT → inverse STFT | waveform | |

The dual-path blocks hold 59% of v2's parameters. v2 takes and returns waveforms (the STFT is inside the network), and its GRUs always run in 32-bit floats, even under mixed precision.

### What Differs, and Whether It Mattered

The controlled experiments (see [Results of the Controlled Experiments](#results-of-the-controlled-experiments)) tested most of these differences one at a time:

| Design choice | v1 | v2 | Effect when removed from v2 |
| :--- | :--- | :--- | :--- |
| Recurrence | Time only, per band | Across frequency per frame **and** across time per band | Across-frequency GRU removed: −0.14 PESQ, −1.8 dB SI-SDR on real sudden sounds. **The most useful architecture part** |
| Size | 195k parameters | 712k parameters | v1 widened to 701k gains only +0.02 PESQ. **Size is not the reason** |
| Input scaling | Raw STFT | Compressed, \|X\|^0.3 | No measurable effect |
| Mask range | Unbounded | Bounded, \|M\| ≤ 1 | Unbounded is slightly better (+0.06 PESQ) |
| Mask resolution | 129 bins, interpolated | All 257 bins | Not tested on its own |
| Activations and normalisation | ELU, BatchNorm | PReLU, BatchNorm; LayerNorm in the GRU blocks | Not tested on its own |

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

## Paper Experiments: 2x2 Design, Ablations and Evaluation

v1 and v2 differ in many ways at once (architecture, size, input, mask, training data, loss, schedule, checkpoint choice), so the v1 vs v2 benchmark shows that v2 is better as a whole system, not why. These experiments separate the causes. Every run uses `src/train_v2.py` with the same loss, 20-epoch schedule, batch, validation speakers and `best.pt` rule; only the named factor changes (`python -m scripts.run_experiments --list`):

| Group | Runs | What it answers |
| :--- | :--- | :--- |
| 2x2 (3 seeds each) | A: v1 architecture + fixed pairs · B: v1 architecture + remix/bursts · C: v2 architecture + fixed pairs · D: v2 architecture + remix/bursts | Is the gain from the training data, the architecture, or both? |
| Capacity | E: v1 architecture widened to v2's size (700,674 vs 711,618 parameters), remix/bursts | Is v2 better only because it is bigger? |
| Ablations of D | F: no bursts in the remix · G: no input compression · H: unbounded mask · I: no across-frequency GRU · J: no asymmetric loss | Which v2 design choices matter? |

"Fixed pairs" is v1's data (the original VoiceBank pairs, no remix, no gain change). All 2x2 cells use v2's loss, so the architecture and data effects are not mixed with the loss change; the loss is tested separately in J.

**Evaluation** (`scripts/evaluate.py`, cached per utterance, resumable):

- **Standard VoiceBank-DEMAND table:** all 824 test clips with wide-band PESQ, CSIG, CBAK, COVL (Loizou's composite measures, ported in `src/metrics.py`), SSNR, STOI and SI-SDR. Our noisy-input SSNR is 1.683 dB against the published 1.68. PESQ and the composite measures need the `pesq` package, which has no Windows build for Python 3.14, so they run on Kaggle (Linux).
- **Steady vs burst noise** at 0 and 5 dB SNR on all 824 clips, and an **SNR sweep** from -5 to 20 dB.
- **Real sudden sounds:** `scripts/build_esc50_set.py` mixes the test speech with 1–3 real events from ESC-50 at 0 and 5 dB SNR. The 12 categories include dog barks, door knocks, keyboard typing, glass breaking and car horns. No model trains on ESC-50 (Piczak 2015, CC BY-NC 3.0).
- **Statistics:** `scripts/paper_tables.py` builds the tables (Markdown, CSV and LaTeX) with mean ± std over seeds and main effects plus the interaction for the 2x2. It runs paired Wilcoxon tests with bootstrap 95% confidence intervals and Holm correction, and draws the SNR-sweep and interaction figures.
- **No-reference quality for real recordings:** DNSMOS P.835 (`scripts/dnsmos_score.py`, model from microsoft/DNS-Challenge). On `testaudio/`, the background score (BAK) is 2.88 for the noisy input, 3.78 for v1 and 4.09 for v2. On `nonconst_noise.wav` alone it is 1.98, 3.26 and 4.05.
- **Efficiency:** `scripts/efficiency.py` reports parameters, GMAC per second of audio, and real-time factor on CPU and GPU. v1 needs 1.31 GMAC/s and v2 6.11. Both are non-causal (offline only).
- **Listening test:** a blinded P.808-style absolute category rating test of noisy, v1, v2 and clean audio. `python -m scripts.make_listening_test` builds `listening_test/`: 16 items (6 burst noise, 4 ESC-50 sudden sounds and 4 original-noise test clips at 0 dB, plus 8 s from each of your two recordings), 62 clips in all, 3.7 minutes of audio. Every clip gets a random file name and the same loudness (−26 dBFS). Each rater hears them in their own random order and rates overall quality and background noise from 1 to 5. Answers are kept in the browser, so a reload or break loses nothing. Raters press *Download my answers* and send the CSV back. `key.csv` maps file names to systems; keep it private. `python -m scripts.analyze_listening --ratings listening_test/ratings/*.csv` computes MOS with 95% confidence intervals and a paired Wilcoxon test of v2 against v1. It also drops raters whose clean references do not outscore the noisy clips, as P.808 screening does.

**Running on Kaggle** (free GPU; this laptop's CPU is unreliable under long loads):

1. `python -m scripts.pack_for_kaggle` writes `kaggle_upload.zip` (about 2.5 GB: `data_16k/` including `esc50_test/`, plus both `best.pt` files). Upload it as a private Kaggle dataset.
2. Create a notebook with GPU (T4 x2 or P100) and Internet on, add the dataset, and run one cell:
   `!git clone -q https://github.com/fedupGenJi/Sound-Denoising.git /kaggle/working/Sound-Denoising && cd /kaggle/working/Sound-Denoising && python kaggle/run_on_kaggle.py --data /kaggle/input/<dataset>`
   Use *Save Version → Save & Run All* so it runs in the background (Kaggle stops a session at 12 hours; the script stops cleanly before that).
3. For each next session, add the previous version's output as an input and append `--prev /kaggle/input/<previous-output>`. Finished runs are skipped and unfinished ones resume. Once all runs are done, the same command runs the evaluation, tables, figures and efficiency measurement into `/kaggle/working/eval/`.

Runs are scheduled in priority order: the four 2x2 cells with seed 1, then E, then F–J, then seeds 2 and 3.

### Results of the Controlled Experiments

All 18 runs and the evaluation ran on Kaggle (Tesla T4, two Kaggle sessions). Every table, the statistics and the figures are in [`docs/results/`](docs/results/) (`all_tables.md` collects them; `.tex` versions are ready for the paper). All numbers below are on the 824-clip VoiceBank-DEMAND test set, which no run trained on.

**The metric code reproduces the published noisy row exactly:** PESQ 1.97, CSIG 3.35, CBAK 2.44, COVL 2.63, SSNR 1.68, so our scores can be compared with published results.

**Standard benchmark** (original test noise; 2x2 cells are mean ± std over 3 seeds, 20 epochs each):

> **Test data:** the 824 noisy test files of VoiceBank-DEMAND exactly as published, nothing remixed. Speakers p232 and p257. The noise is the official test noise: 5 DEMAND recordings (living room, office, bus, cafe, public square) at 17.5, 12.5, 7.5 and 2.5 dB SNR. No model trained on these speakers or these noise recordings. This is the test every published VoiceBank-DEMAND paper reports, so the rows compare directly with the literature.

| System | PESQ | CSIG | CBAK | COVL | SSNR | STOI | SI-SDR |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Noisy input | 1.97 | 3.35 | 2.44 | 2.63 | 1.68 | 0.921 | 8.45 |
| v1 (original checkpoint) | 2.66 | 3.28 | 3.33 | 2.95 | 10.29 | 0.935 | 19.20 |
| v2 (original checkpoint, 60 epochs) | 3.09 | 4.46 | 3.64 | 3.81 | 10.45 | 0.953 | 19.55 |
| A: v1 architecture + fixed pairs | 2.71 ± 0.02 | 3.95 ± 0.02 | 3.38 ± 0.01 | 3.33 ± 0.02 | 9.74 ± 0.05 | 0.938 | 18.69 ± 0.03 |
| B: v1 architecture + remix/bursts | 2.75 ± 0.01 | 3.96 ± 0.01 | 3.39 ± 0.01 | 3.36 ± 0.01 | 9.65 ± 0.03 | 0.936 | 18.57 ± 0.02 |
| C: v2 architecture + fixed pairs | 3.05 ± 0.01 | 4.45 ± 0.01 | 3.61 ± 0.00 | 3.77 ± 0.01 | 10.30 ± 0.05 | 0.952 | 19.39 ± 0.06 |
| D: v2 architecture + remix/bursts | 3.05 ± 0.02 | 4.43 ± 0.02 | 3.61 ± 0.01 | 3.77 ± 0.02 | 10.20 ± 0.02 | 0.951 | 19.29 ± 0.02 |

**2x2 under sudden noise** (0 dB SNR; burst = our synthetic bursts, ESC-50 = real sudden sounds no model trained on):

> **Test data:** the same 824 clean test sentences, in three new noisy versions. Each is built with a fixed seed (2026), so every model hears identical files, and set to 0 dB SNR over the whole clip (`src/dataset.py` `build_eval_set`, `scripts/build_esc50_set.py`).
>
> - **Steady:** the clean sentence plus the noise of a *different* test clip (its noisy minus clean signal), unchanged.
> - **Burst:** the same sentence, the same noise and the same SNR, but the noise is switched on and off in bursts, with clicks added. The only difference from steady is how the noise changes over time.
> - **ESC-50:** the same sentence plus 1–3 real sudden sounds from ESC-50 (12 categories, such as dog barks, door knocks, keyboard typing, glass breaking and car horns), placed at random times. No model trained on ESC-50.
>
> Values are means over the 3 seeds; the 5 dB results are in [`all_tables.md`](docs/results/all_tables.md).
>
> **Caveat:** B and D trained with bursts made by the same kind of code that builds the burst test. They used training noise, not test noise, but the burst style is familiar to them, so the burst column favours them somewhat. The ESC-50 column is the fair test of sudden noise, because those sounds are new to every model.

| Cell | SI-SDR steady | SI-SDR burst | PESQ burst | SI-SDR ESC-50 | PESQ ESC-50 | Steady − burst gap |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| A: v1 architecture + fixed pairs | 14.43 | 6.08 | 1.36 | 4.80 | 1.26 | 8.35 dB |
| B: v1 architecture + remix/bursts | 14.41 | 14.82 | 2.17 | 8.23 | 1.39 | −0.40 dB |
| C: v2 architecture + fixed pairs | 15.63 | 7.31 | 1.50 | 6.82 | 1.42 | 8.32 dB |
| D: v2 architecture + remix/bursts | 15.57 | 16.16 | 2.72 | 10.78 | 1.73 | −0.58 dB |

![2x2 interaction](docs/results/fig_2x2.png)

What the experiments show:

1. **The architecture explains the gain on the standard benchmark; the training data does not change it.** Changing the architecture adds about +0.32 PESQ and +0.5 CSIG. Changing the data changes PESQ by +0.02 on average, and D vs C differs by −0.002 PESQ (paired Wilcoxon, not significant). So training with bursts costs nothing on standard noise.
2. **The training data explains robustness to sudden noise.** At 0 dB burst noise, the data change adds +8.8 dB SI-SDR and +1.0 PESQ, against +1.3 dB and +0.35 from the architecture. Burst noise stops being harder than steady noise (the gap goes from 8.3 dB to about −0.5 dB). Ablation F (remix without bursts) loses 8.7 dB of the burst gain, so the bursts are what matter, not the remixing itself.
3. **On real sudden sounds the two changes add up.** ESC-50 SI-SDR rises from 4.80 dB (A) to 10.78 dB (D). Each change helps on its own, and together they help more than the sum: +0.54 dB SI-SDR and +0.18 PESQ beyond adding the two. Bursts made in software carry over to real events the models never heard.
4. **Size is not the reason.** v1's architecture widened to v2's size (E, 700,674 parameters) is still 0.26 PESQ and 2.2 dB ESC-50 SI-SDR behind D, and only +0.02 PESQ above the small v1 (B).
5. **Ablations of the v2 recipe** (one seed each; the seed-to-seed spread is about ±0.02 PESQ, so only larger differences count):

   | Removed from D | PESQ orig | SI-SDR burst 0 | SI-SDR ESC-50 0 | PESQ ESC-50 0 | Verdict |
   | :--- | ---: | ---: | ---: | ---: | :--- |
   | Bursts in the remix (F) | +0.02 | −8.69 | −3.77 | −0.29 | essential for sudden noise |
   | Across-frequency GRU (I, 500k params) | −0.14 | −0.24 | −1.79 | −0.26 | the most useful architecture part |
   | Asymmetric leftover-noise loss (J) | −0.02 | −0.16 | −0.31 | −0.02 | small effect on these scores |
   | Input compression (G) | +0.01 | −0.02 | +0.24 | +0.01 | no measurable effect |
   | Bounded mask → unbounded (H) | +0.06 | +0.09 | +0.59 | +0.03 | the bound slightly hurts |

   The asymmetric loss targets the noise left in pauses, which these scores do not measure directly; its training logs show the effect there.
6. **v1's low CSIG came mostly from its old training loss.** The original v1 scores CSIG 3.28, below the noisy input, meaning it distorted speech. Retrained with v2's loss (A), the same architecture reaches 3.95. Of the +1.18 CSIG gap between the original v1 and v2, about 0.67 comes from the loss and 0.50 from the architecture.
7. **The comparison is stable.** The three seeds agree closely (PESQ std ≤ 0.02). Best epochs were 16–20, with at most +0.21 validation score gained over the last five epochs ([`training_summary.md`](docs/results/training_summary.md)). The original 60-epoch v2 scores slightly higher than D (3.09 vs 3.05 PESQ), so longer training helps a little but changes no ranking.

![SNR sweep](docs/results/fig_snr_sweep.png)

SNR sweep (200 test clips, −5 to 20 dB): D beats A on PESQ at every SNR, in steady and in burst noise. Under burst noise, A and v1 improve PESQ by only 0.00 to +0.14 over the noisy input, while D improves it by +1.19 to +1.60. Under steady noise the advantage narrows as the SNR rises (+0.38 PESQ at −5 dB, +0.17 at 20 dB), and on steady-noise SI-SDR A and D are level at 20 dB (24.7 dB).

**Efficiency** (Kaggle: Tesla T4 and a 4-thread CPU; real-time factor = processing time ÷ audio length, on a 10 s clip):

| Model | Parameters | GMAC per s of audio | RTF CPU | RTF GPU |
| :--- | ---: | ---: | ---: | ---: |
| v1 | 195,138 | 1.31 | 0.051 | 0.0033 |
| v2 | 711,618 | 6.11 | 0.174 | 0.0095 |
| v1 widened (E) | 700,674 | 4.61 | 0.107 | 0.0061 |
| v2 without across-frequency GRU (I) | 500,034 | 4.48 | 0.127 | 0.0077 |

Both models run far faster than real time even on a small CPU, but both are non-causal (bidirectional GRUs), so they suit offline files, not live calls.

**Statistics.** [`stats.md`](docs/results/stats.md) gives every comparison with a paired Wilcoxon test over the 824 utterances, a bootstrap 95% confidence interval and Holm correction. These p-values cover variation between utterances, not training randomness; the seed spread above covers that, and the ablations have one seed each.

### Real Recordings: All Models on `testaudio/`

`python -m scripts.compare_testaudio_runs` runs v1, v2 and all 18 experiment runs on the three recordings. Full tables, including the ablations, are in [`testaudio_runs.md`](docs/results/testaudio_runs.md).

> **Test data:** three separate recordings, 21–22 s each, with no noise added in software:
>
> - `clean.wav`: recorded in a quiet room, no noise.
> - `const_noise.wav`: a steady background noise during the recording.
> - `nonconst_noise.wav`: different sounds made at irregular times during the recording.
>
> The noisy takes have no aligned clean reference, so SI-SDR and PESQ cannot be computed for them. Instead we measure:
>
> - the noise left in the pauses between words (the same pause frames for every model);
> - the energy above 2 kHz during a burst at 12.7–15.3 s in `nonconst_noise.wav`, compared with the input;
> - DNSMOS background (BAK) scores.
>
> On `clean.wav`, SI-SDR of the output against the input shows how much a model changes speech that has no noise. This is one recording per condition: a case study, not a statistical test. The ± is the spread over 3 seeds.

| System | Nonconst: noise removed in pauses (dB) | Nonconst: >2 kHz in burst vs input (dB) | Nonconst: DNSMOS BAK | Const: noise removed in pauses (dB) | Const: DNSMOS BAK | Clean: SI-SDR vs input (dB) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Noisy input | – | – | 1.98 | – | 2.81 | – |
| v1 (original checkpoint) | 16.0 | −4.6 | 3.26 | 17.5 | 3.93 | 12.8 |
| v2 (original checkpoint) | 23.9 | −10.2 | 4.05 | 19.3 | 4.09 | 12.1 |
| A: v1 architecture + fixed pairs | 12.5 ± 0.7 | −2.8 ± 0.6 | 3.19 ± 0.08 | 12.6 ± 1.0 | 3.70 ± 0.07 | 13.7 ± 0.2 |
| B: v1 architecture + remix/bursts | 19.0 ± 0.9 | −8.9 ± 0.4 | 3.55 ± 0.12 | 14.7 ± 1.2 | 3.79 ± 0.12 | 13.4 ± 0.1 |
| C: v2 architecture + fixed pairs | 23.3 ± 0.7 | −10.0 ± 0.0 | 3.98 ± 0.04 | 18.6 ± 1.0 | 4.10 ± 0.00 | 12.6 ± 0.1 |
| D: v2 architecture + remix/bursts | 22.3 ± 2.3 | −10.6 ± 0.3 | 4.01 ± 0.05 | 19.1 ± 0.7 | 4.07 ± 0.01 | 12.5 ± 0.1 |

Higher is better, except for the burst column, where lower means more of the burst was removed.

![2x2 on real recordings](docs/results/fig_testaudio_2x2.png)

What the recordings show:

1. **The architecture matters most on real recordings, for both kinds of noise.**
   - Switching to the v2 architecture removes 7.1 dB more noise in the pauses of `nonconst_noise.wav` and 5.2 dB more in `const_noise.wav`.
   - It raises the background score by 0.63 and 0.34.
2. **Training with bursts rescues the v1 architecture but adds nothing to v2's.**
   - On `nonconst_noise.wav`, going from A to B removes 6.5 dB more noise in the pauses, takes the burst from −2.8 to −8.9 dB, and lifts BAK from 3.19 to 3.55.
   - C and D are level: 23.3 vs 22.3 ± 2.3 dB in the pauses, and −10.0 vs −10.6 dB on the burst. The v2 architecture trained on the original pairs already handles the sounds in this recording.
   - On ESC-50 the data change still added +3.7 dB. That difference may come from the sounds themselves: those in this recording may be less abrupt than the ESC-50 events. One recording cannot settle it; a larger set of real recordings would.
3. **The price is a slightly larger change to clean speech.**
   - On `clean.wav`, the v2 architecture's output is 12.5–12.6 dB SI-SDR from the input, against 13.4–13.7 dB for the v1 architecture.
   - DNSMOS overall quality on `clean.wav` still rises for every model (2.90 for the input, 3.01–3.12 after), and speech level drops only 0.4–0.6 dB. So the change does not make clean speech sound worse.
4. **Ablations:** single seeds are too noisy here. D's own seeds differ by ±2.3 dB in the pauses of `nonconst_noise.wav`. Two signals are clear:
   - **E**, v1's architecture widened to v2's size, removes 3.3 dB less steady noise and scores 0.41 lower BAK on `nonconst_noise.wav`, so size is again not the reason.
   - **I**, without the across-frequency GRU, lets the most burst energy through of all the ablations: 1.6 dB more than D above 2 kHz.

## Phase B: Quieter Pauses for v2

v2 leaves more noise between words than v1 on original and steady noise (19.6 vs 24.1 dB removed on the original test noise, 28.6 vs 32.4 dB on steady noise at 0 dB). The asymmetric loss term targets exactly this leftover noise, but at weight 1 it adds only about 0.6–1.1 dB of pause cleaning (cell D vs ablation J, seed 1). So the finished v2 is fine-tuned with higher weights:

- **Runs:** weights 3, 10 and 30, plus weight 1 as the control for the extra training. 8 epochs each from `checkpoints_v2/best.pt`, learning rate 2e-4 with cosine decay, one seed. The last epoch is kept, because choosing by SI-SDR would favour the least changed model.
- **Choosing the weight (fixed before training):** on the validation speakers, the most noise removed in pauses among the weights that lose at most 0.2 dB SI-SDR and 0.003 STOI against the control in every condition. The test set is only reported.

On Kaggle, with the same dataset as before (no `--prev` needed):

`!git clone -q https://github.com/fedupGenJi/Sound-Denoising.git /kaggle/working/Sound-Denoising && cd /kaggle/working/Sound-Denoising && python kaggle/run_on_kaggle.py --data /kaggle/input/<dataset> --groups finetune`

**Result: weight 10** (all tables: [`docs/results/finetune.md`](docs/results/finetune.md)). On the 824 test clips, against v2:

| | v2 | Weight 10 | Weight 30 |
| :--- | ---: | ---: | ---: |
| Noise removed in pauses, original / steady 0 dB / ESC-50 0 dB (dB) | 19.6 / 28.6 / 17.1 | 20.1 / 29.6 / 19.3 | 22.1 / 32.1 / 21.5 |
| SI-SDR, original / ESC-50 0 dB (dB) | 19.55 / 11.35 | 19.54 / 11.88 | 19.58 / 12.08 |
| PESQ, original | 3.09 | 3.15 | 3.16 |
| STOI, original | 0.953 | 0.953 | 0.952 |

A modest gain. Weight 30 is quieter still but lost more STOI on the validation speakers than the rule allows. On our own two noisy recordings, weight 10 removes about 1.5 dB more in pauses, while DNSMOS overall drops by about 0.06.

## Phase B: Rooms and Faint Steady Noise

On `testaudio/const_noise.wav`, the noise that is still audible is not in the pauses but under the words (1–5 kHz), and no loss weight removes it. The model also changes speech in echoey rooms: with no noise at all, its output matches VoiceBank speech at about 35 dB SI-SDR, but the same speech in a small simulated room at only 14 dB. All training speech so far was dry studio speech. So the weight-10 model is fine-tuned with two additions (`src/room_aug.py`), in a 2x2 with one seed:

- **Room echo:** half of the clips are placed in a random simulated room. The target keeps the room; only the noise has to go.
- **Steady noise:** half of the unchanged noise tracks are replaced by synthetic hiss, fan or hum, at up to 25 dB SNR. The share of bursts stays the same.
- **Runs:** control (neither), echo, steady, both. 10 epochs each, learning rate 2e-4, asymmetric loss weight 10, last epoch kept.
- **Room test:** the test speech in 24 rooms made with a different simulator (image-source method) than the training rooms, with no noise, steady noise at 5 and 15 dB, and burst noise at 5 dB. The reference is the speech in the room.
- **Choosing the run (fixed before training):** on the validation speakers, the highest SI-SDR in rooms with steady and burst noise, among the runs that lose at most 0.5 dB SI-SDR and 0.005 STOI on dry speech against the control. The test set is only reported.

On Kaggle, add two inputs: the same dataset as before, and the output of the finetune notebook (these runs start from its `P_ft_asym10_s1`):

`!git clone -q https://github.com/fedupGenJi/Sound-Denoising.git /kaggle/working/Sound-Denoising && cd /kaggle/working/Sound-Denoising && python kaggle/run_on_kaggle.py --data /kaggle/input --groups rooms`

**Result: echo** wins by the rule (all tables: [`docs/results/room.md`](docs/results/room.md)), but it is not a clear improvement on real recordings:

| | Weight 10 | Echo |
| :--- | ---: | ---: |
| Test speech in rooms, steady / burst noise at 5 dB: SI-SDR (dB) | 5.15 / 5.52 | 18.47 / 18.84 |
| Dry test speech, original noise: SI-SDR (dB) / PESQ | 19.54 / 3.15 | 19.48 / 3.14 |
| ESC-50 at 0 dB: SI-SDR (dB) | 11.88 | 10.36 |
| `const_noise.wav`: noise removed in pauses (dB) / DNSMOS overall | 20.9 / 2.94 | 13.8 / 3.08 |
| `nonconst_noise.wav`: noise removed in pauses (dB) / DNSMOS overall | 25.3 / 2.96 | 11.3 / 2.98 |

- Synthetic steady noise in training made almost no difference, and no run lowers the hiss under the words of `const_noise.wav`. Between 1 and 4 kHz the voice in that recording is only about 3 dB above the noise.
- **Limitation:** training and test put the echo on the speech only, not on the noise. With both in a room (40 test clips, 5 dB SNR), the gain over weight 10 shrinks from about 14 dB to 7–8 dB. A corrected run should put the noise in the room too.
- `clean.wav` is not evidence of a room problem: most of what the models change in it is background rumble below 120 Hz, which is as loud in the pauses as in the speech.
- **Which one is used:** weight 10 is the one to pass to `scripts/denoise.py`, because it removes more noise on our real recordings. The web app chooses between the two for each file (see [Web App](#web-app)).

### Optional Clean-Up for Steady Noise

`src/steady_cleanup.py` is a second pass without training. It measures the spectrum of steady noise in the pauses of the recording and turns down the parts of the model's output that do not stand out from it. Use it with `--steady-cleanup`:

`python -m scripts.denoise --input noisy.wav --output clean.wav --checkpoint <checkpoint> --steady-cleanup`

On `const_noise.wav` it lowers the 1–5 kHz level in the quieter speech frames by about 7 dB, and we preferred the result by ear. It is off by default because it is a trade: on 15 mixtures from the validation speakers it cost 0.3–0.5 dB SI-SDR, and DNSMOS overall did not improve. It skips blocks whose noise is not steady, such as `nonconst_noise.wav`.

## Web App

A page where people add an audio or video file and get the cleaned version back. There is nothing to choose: the app picks the best clean-up for each file.

**The two models.** Both are v2 (`DPCRN`, 711,618 parameters), fine-tuned as described above. Test set, 824 clips, each model on its own; higher is better in every row:

| | Noisy input | Standard (weight 10) | Room (echo) |
| :--- | ---: | ---: | ---: |
| PESQ, original noise | 1.97 | **3.15** | 3.14 |
| STOI, original noise | 0.921 | **0.953** | 0.952 |
| SI-SDR, original noise (dB) | 8.45 | **19.54** | 19.48 |
| Noise removed in pauses, original noise (dB) | 0.0 | 20.1 | **20.4** |
| SI-SDR, everyday sounds (ESC-50) at 0 dB (dB) | 0.03 | **11.88** | 10.36 |
| SI-SDR, echoey room with steady noise at 5 dB (dB) | 5.00 | 5.15 | **18.47** |

The room row flatters the room model: only the voice had echo in that test. With echo on the noise too, its lead shrinks from about 14 dB to 7–8 dB. The complete app, with its second pass for steady noise, has not been scored on the test set. All conditions: [`docs/results/room.md`](docs/results/room.md).

**How it picks** (`src/auto.py`): there is no clean original to compare with, so two models are tried on up to a minute of the recording. The weight-10 model removes the most noise, but cuts into voices recorded in an echoey room; the echo model keeps them. Where the echo model keeps clearly more of the voice (over 0.3 dB), it is used. The second pass for steady noise runs only where the noise is loud enough to hear. SI-SDR (dB) with the reference known:

| | Weight 10 | Echo | **Automatic** | Always right |
| :--- | ---: | ---: | ---: | ---: |
| Validation speakers, 72 mixtures (cut-off chosen here) | 10.79 | 18.86 | **18.86** | 18.90 |
| Test speakers, 160 mixtures | 11.84 | 19.87 | **19.58** | |
| ESC-50 at 0 dB, 103 clips | 12.46 | 10.48 | **11.84** | |
| ESC-50 at 5 dB, 103 clips | 15.82 | 14.28 | **15.57** | |

About two thirds of the mixtures in the first two rows are in simulated rooms, which favours the echo model. These figures are for the choice of model only, without the second pass. Choosing by DNSMOS was close to a coin flip (12.85 dB on the validation mixtures).

**Run it on your own computer.** It needs [ffmpeg](https://ffmpeg.org/). The two models are in `webapp/models/`.

`python -m webapp.server`, then open `http://127.0.0.1:8000`

**Host it.** `python -m scripts.pack_webapp --keep-models` makes `deploy/`, which holds everything a host needs, including a Dockerfile (port 7860, or `$PORT`). GitHub builds and tests it on every change (`.github/workflows/webapp.yml`, `scripts/test_webapp.py`). It needs no graphics card: with two processor threads, a 2-minute recording took 23 seconds. It must run as a single instance behind the host's HTTPS proxy.

| | Own computer | Hosted (`--public`) |
| :--- | :--- | :--- |
| Longest / largest file | 30 minutes / 2 GB | 10 minutes / 200 MB |
| Files at a time per person | no real limit | 2 |
| Files deleted | when starting over, or after 3 hours without use | when starting over, or after 30 minutes without use |

- **Video:** the picture is copied unchanged and only the sound is replaced, in step with the picture.
- **Stereo and loudness** are kept. The model works at 16 kHz, so nothing above 8 kHz survives: fine for speech, dull for music.
- **Code:** `src/media.py` (reading and writing files), `src/auto.py` (choosing and cleaning), `webapp/server.py` (standard-library server, one file at a time), `webapp/static/` (the page).

## Goals

- **Cleaner speech:** Suppress unwanted background noise while preserving natural vocal clarity and timbre.
- **Practical usability:** Build a clean, reproducible codebase that supports both experimentation and everyday audio cleanup.
- **Team collaboration:** Keep project files, dependencies, and repository conventions organized for smooth work across contributors.

## Repository Structure

- `src/` — Dataset loaders (`dataset.py`), v1 model and training (`model.py`, `train.py`), v2 model, losses and training (`model_v2.py`, `losses.py`, `train_v2.py`), noise augmentation (`noise_aug.py`), room echo and synthetic steady noise (`room_aug.py`), the optional steady-noise clean-up (`steady_cleanup.py`), audio and video files (`media.py`), automatic choice of the clean-up (`auto.py`), metrics including Loizou's composite measures (`metrics.py`), DNSMOS (`dnsmos.py`), a model factory for all experiment variants (`models.py`), and a loader that runs any checkpoint (`enhance.py`).
- `webapp/` — The web app: server (`server.py`), page (`static/`) and hosting files (`Dockerfile`, `requirements.txt`).
- `scripts/` — Data verification, resampling, manifest generation, CRM diagnostic scripts, custom audio inference (`denoise.py`), noise comparison plotting (`constvsnonconst_comparison.py`), v1 vs v2 benchmark (`compare_models.py`), v1 vs v2 figures (`plot_comparison.py`, `plot_training_v2.py`, `plot_burst_failure.py`), real-recording comparison (`compare_testaudio.py`; all 20 models: `compare_testaudio_runs.py`), architecture figure (`plot_architecture.py`), crash-tolerant training (`train_until_done.py`), and the paper pipeline: experiment queue (`run_experiments.py`), evaluation (`evaluate.py`), tables and statistics (`paper_tables.py`), ESC-50 test set (`build_esc50_set.py`), DNSMOS (`dnsmos_score.py`), efficiency (`efficiency.py`), listening test (`make_listening_test.py`, `analyze_listening.py`), web app packing and testing (`pack_webapp.py`, `test_webapp.py`) and Kaggle packing (`pack_for_kaggle.py`).
- `kaggle/` — `run_on_kaggle.py`, the one-command Kaggle session (setup, training queue, evaluation).
- `docs/` — Workflow review and improvement report (`denoising_workflow_report.pdf`) and the v1 vs v2 report (`v1_vs_v2_report.pdf`).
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