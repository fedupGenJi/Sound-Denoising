# Real recordings (testaudio/): all models

Three separate recordings, so there is no clean reference for the noisy ones: clean.wav (quiet room, no noise), const_noise.wav (steady background noise while speaking), nonconst_noise.wav (different sounds made at irregular times while speaking). Pause frames are the same for every model. A-D: mean ± std over 3 seeds.

## 2x2

| Measure | Noisy input | v1 | v2 | A: v1 arch + fixed pairs | B: v1 arch + remix/bursts | C: v2 arch + fixed pairs | D: v2 arch + remix/bursts |
|---|---|---|---|---|---|---|---|
| Nonconst: noise removed in pauses (dB) | – | 16.0 | 23.9 | 12.5 ± 0.7 | 19.0 ± 0.9 | 23.3 ± 0.7 | 22.3 ± 2.3 |
| Nonconst: loudest pause frames (dBFS, lower = better) | -34.0 | -45.0 | -54.8 | -42.3 ± 1.5 | -49.8 ± 1.7 | -54.4 ± 0.5 | -52.1 ± 4.9 |
| Nonconst: >2 kHz during burst vs input (dB, lower = better) | – | -4.6 | -10.2 | -2.8 ± 0.6 | -8.9 ± 0.4 | -10.0 ± 0.0 | -10.6 ± 0.3 |
| Nonconst: DNSMOS BAK | 1.98 | 3.26 | 4.05 | 3.19 ± 0.08 | 3.55 ± 0.12 | 3.98 ± 0.04 | 4.01 ± 0.05 |
| Nonconst: DNSMOS OVRL | 1.97 | 2.78 | 3.02 | 2.75 ± 0.05 | 2.83 ± 0.05 | 2.96 ± 0.07 | 2.95 ± 0.07 |
| Const: noise removed in pauses (dB) | – | 17.5 | 19.3 | 12.6 ± 1.0 | 14.7 ± 1.2 | 18.6 ± 1.0 | 19.1 ± 0.7 |
| Const: noise removed >2 kHz in pauses (dB) | – | 4.7 | 8.6 | 2.1 ± 0.1 | 4.0 ± 0.8 | 8.3 ± 0.4 | 8.6 ± 0.1 |
| Const: DNSMOS BAK | 2.81 | 3.93 | 4.09 | 3.70 ± 0.07 | 3.79 ± 0.12 | 4.10 ± 0.00 | 4.07 ± 0.01 |
| Const: DNSMOS OVRL | 2.60 | 2.89 | 3.00 | 2.94 ± 0.03 | 2.87 ± 0.01 | 3.02 ± 0.02 | 2.93 ± 0.02 |
| Speech level drop, mean of both (dB) | – | 0.5 | 0.5 | 0.4 ± 0.1 | 0.5 ± 0.0 | 0.5 ± 0.0 | 0.6 ± 0.0 |
| Clean: SI-SDR vs input (dB) | – | 12.8 | 12.1 | 13.7 ± 0.2 | 13.4 ± 0.1 | 12.6 ± 0.1 | 12.5 ± 0.1 |
| Clean: DNSMOS OVRL | 2.90 | 3.08 | 3.12 | 3.01 ± 0.02 | 3.05 ± 0.02 | 3.09 ± 0.01 | 3.04 ± 0.01 |

Main effects (average change from switching one factor) and interaction (D − C − B + A):

| Measure | Data effect (remix + bursts) | Architecture effect (v2) | Interaction |
|---|---|---|---|
| Nonconst: noise removed in pauses (dB) | +2.8 | +7.1 | -7.5 |
| Nonconst: loudest pause frames (dBFS, lower = better) | -2.6 | -7.2 | +9.8 |
| Nonconst: >2 kHz during burst vs input (dB, lower = better) | -3.3 | -4.5 | +5.5 |
| Nonconst: DNSMOS BAK | +0.20 | +0.63 | -0.32 |
| Nonconst: DNSMOS OVRL | +0.04 | +0.17 | -0.09 |
| Const: noise removed in pauses (dB) | +1.3 | +5.2 | -1.6 |
| Const: noise removed >2 kHz in pauses (dB) | +1.1 | +5.4 | -1.7 |
| Const: DNSMOS BAK | +0.03 | +0.34 | -0.12 |
| Const: DNSMOS OVRL | -0.08 | +0.06 | -0.02 |
| Speech level drop, mean of both (dB) | +0.1 | +0.1 | -0.1 |
| Clean: SI-SDR vs input (dB) | -0.2 | -1.0 | +0.2 |
| Clean: DNSMOS OVRL | -0.01 | +0.03 | -0.09 |

## Ablations (seed 1, change vs D seed 1)

| Measure | D seed 1 | E | F | G | H | I | J |
|---|---|---|---|---|---|---|---|
| Nonconst: noise removed in pauses (dB) | 19.7 | +0.6 | +2.8 | +3.4 | +4.6 | +2.0 | +3.9 |
| Nonconst: loudest pause frames (dBFS, lower = better) | -46.5 | -5.0 | -6.9 | -6.7 | -8.2 | -6.2 | -8.3 |
| Nonconst: >2 kHz during burst vs input (dB, lower = better) | -11.0 | +0.9 | +0.6 | +0.8 | +0.5 | +1.6 | +1.0 |
| Nonconst: DNSMOS BAK | 3.99 | -0.41 | +0.02 | -0.03 | -0.07 | -0.11 | +0.03 |
| Nonconst: DNSMOS OVRL | 2.90 | -0.07 | +0.12 | +0.08 | -0.01 | +0.08 | +0.07 |
| Const: noise removed in pauses (dB) | 18.4 | -3.3 | -0.2 | -0.1 | +1.0 | +0.1 | +0.1 |
| Const: noise removed >2 kHz in pauses (dB) | 8.4 | -3.9 | -0.0 | +0.0 | +0.4 | -0.9 | +0.1 |
| Const: DNSMOS BAK | 4.07 | -0.23 | +0.01 | -0.01 | +0.00 | -0.02 | +0.01 |
| Const: DNSMOS OVRL | 2.95 | -0.01 | +0.07 | +0.05 | +0.00 | -0.01 | +0.04 |
| Speech level drop, mean of both (dB) | 0.5 | -0.0 | +0.0 | +0.0 | -0.1 | -0.0 | +0.0 |
| Clean: SI-SDR vs input (dB) | 12.6 | +0.5 | +0.1 | +0.0 | -0.3 | +0.1 | +0.2 |
| Clean: DNSMOS OVRL | 3.04 | +0.01 | +0.08 | +0.03 | +0.06 | +0.04 | +0.03 |

E: v1 arch widened to v2 size; F: no bursts in the remix; G: no input compression; H: unbounded mask; I: no across-frequency GRU; J: no asymmetric loss

![2x2 on real recordings](fig_testaudio_2x2.png)

