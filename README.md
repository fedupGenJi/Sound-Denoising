# Speech Enhancement Project

A collaborative deep learning project focused on removing background noise from speech recordings so spoken audio is clearer and easier to understand.

## Overview

Real-world recordings frequently suffer from ambient noise, chatter, traffic, and room acoustics that degrade intelligibility and listening quality. This project develops a neural audio denoising solution using paired clean and noisy speech data from the **VoiceBank-DEMAND** dataset.

## Dataset & Verification Results

This project uses the **VoiceBank-DEMAND** dataset via Kaggle:
[VoiceBank-DEMAND on Kaggle](https://www.kaggle.com/datasets/jiangwq666/voicebank-demand)

Initial integrity and round-trip checks on the local dataset splits produced the following results:

| Split | Utterances Checked | Missing Files | SR / Length Mismatches | Bad Signals | STFT/CRM/iSTFT Smoke Test MSE |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Train | 11,572 | 0 clean / 0 noisy | 0 / 0 | 0 | `1.12e-04` (`p226_001`) |
| Test | 824 | 0 clean / 0 noisy | 0 / 0 | 0 | `1.28e-05` (`p232_001`) |

## Goals

* **Cleaner speech:** Suppress unwanted background noise while preserving natural vocal clarity and timbre.
* **Practical usability:** Build a clean, reproducible codebase that supports both experimentation and everyday audio cleanup.
* **Team collaboration:** Keep project files, dependencies, and repository conventions organized for smooth work across contributors.

## Repository Structure

* `scripts/` — Helper utilities and verification scripts for working with the project workspace.
* `requirements.txt` — Core Python packages needed to run the project.
* `.gitignore` — Rules to keep large audio files, checkpoints, and local environment files out of version control.

## Getting Started

1. Clone the repository and navigate to the project root.
2. Create and activate a virtual environment, then install dependencies:
   ```bash
   pip install -r requirements.txt