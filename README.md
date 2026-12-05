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

* **CRM Real percentiles:** `min=-4471.36`, `p1=-0.92`, `p5=-0.22`, `p50=0.15`, `p95=1.16`, `p99=1.84`, `max=2424.73`
* **CRM Imag percentiles:** `min=-165.94`, `p1=-1.25`, `p5=-0.48`, `p50=0.00`, `p95=0.48`, `p99=1.26`, `max=310.54`
* **Mean round-trip waveform MSE:**
  * `unclamped`: `4.173e-04`
  * `clamp_2.0`: `4.247e-04`
  * `clamp_5.0`: `4.206e-04`
  * `clamp_10.0`: `4.191e-04`
  * `tanh_inv`: `4.175e-04`
  * `tanh_direct`: `4.203e-04`

## Goals

* **Cleaner speech:** Suppress unwanted background noise while preserving natural vocal clarity and timbre.
* **Practical usability:** Build a clean, reproducible codebase that supports both experimentation and everyday audio cleanup.
* **Team collaboration:** Keep project files, dependencies, and repository conventions organized for smooth work across contributors.

## Repository Structure

* `src/` — PyTorch dataset, model, and training/evaluation modules.
* `scripts/` — Data verification, resampling, manifest generation, and CRM diagnostic scripts.
* `data/manifests/` — Tracked utterance split lists (`train_ids.txt` and `test_ids.txt`).
* `requirements.txt` — Core Python packages needed to run the project.
* `.gitignore` — Rules to keep large audio files, checkpoints, and local environment files out of version control.

## Getting Started

1. Clone the repository and navigate to the project root.
2. Create and activate a virtual environment, then install dependencies:
   ```bash
   pip install -r requirements.txt