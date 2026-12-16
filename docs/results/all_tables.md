# Paper tables (Kaggle, Tesla T4; evaluation of all 18 runs)

## Standard metrics, VoiceBank-DEMAND test set (824 clips, original noise)

| System | PESQ | CSIG | CBAK | COVL | SSNR | STOI | SI-SDR |
|---|---|---|---|---|---|---|---|
| Noisy input | 1.97 | 3.35 | 2.44 | 2.63 | 1.68 | 0.921 | 8.45 |
| v1 (original) | 2.66 | 3.28 | 3.33 | 2.95 | 10.29 | 0.935 | 19.20 |
| v2 (original) | 3.09 | 4.46 | 3.64 | 3.81 | 10.45 | 0.953 | 19.55 |
| v1 arch + fixed pairs (3 seeds) | 2.71 ± 0.02 | 3.95 ± 0.02 | 3.38 ± 0.01 | 3.33 ± 0.02 | 9.74 ± 0.05 | 0.938 ± 0.000 | 18.69 ± 0.03 |
| v1 arch + remix/bursts (3 seeds) | 2.75 ± 0.01 | 3.96 ± 0.01 | 3.39 ± 0.01 | 3.36 ± 0.01 | 9.65 ± 0.03 | 0.936 ± 0.001 | 18.57 ± 0.02 |
| v2 arch + fixed pairs (3 seeds) | 3.05 ± 0.01 | 4.45 ± 0.01 | 3.61 ± 0.00 | 3.77 ± 0.01 | 10.30 ± 0.05 | 0.952 ± 0.001 | 19.39 ± 0.06 |
| v2 arch + remix/bursts (3 seeds) | 3.05 ± 0.02 | 4.43 ± 0.02 | 3.61 ± 0.01 | 3.77 ± 0.02 | 10.20 ± 0.02 | 0.951 ± 0.000 | 19.29 ± 0.02 |

## 2x2: architecture x training data

| Cell | Seeds | PESQ orig | SI-SDR orig | SI-SDR steady 0 | SI-SDR burst 0 | STOI burst 0 | PESQ burst 0 | SI-SDR ESC-50 0 | PESQ ESC-50 0 | Burst gap 0 |
|---|---|---|---|---|---|---|---|---|---|---|
| v1 arch + fixed pairs | 3 | 2.71 ± 0.02 | 18.69 ± 0.03 | 14.43 ± 0.06 | 6.08 ± 0.11 | 0.847 ± 0.001 | 1.36 ± 0.01 | 4.80 ± 0.14 | 1.26 ± 0.00 | 8.35 |
| v1 arch + remix/bursts | 3 | 2.75 ± 0.01 | 18.57 ± 0.02 | 14.41 ± 0.01 | 14.82 ± 0.01 | 0.911 ± 0.001 | 2.17 ± 0.02 | 8.23 ± 0.06 | 1.39 ± 0.00 | -0.40 |
| v2 arch + fixed pairs | 3 | 3.05 ± 0.01 | 19.39 ± 0.06 | 15.63 ± 0.09 | 7.31 ± 0.41 | 0.872 ± 0.003 | 1.50 ± 0.01 | 6.82 ± 0.06 | 1.42 ± 0.00 | 8.32 |
| v2 arch + remix/bursts | 3 | 3.05 ± 0.02 | 19.29 ± 0.02 | 15.57 ± 0.03 | 16.16 ± 0.01 | 0.939 ± 0.000 | 2.72 ± 0.02 | 10.78 ± 0.10 | 1.73 ± 0.02 | -0.58 |

## Ablations (single changes to the v2 recipe, seed 1; change vs D in brackets)

| Variant | PESQ orig | SI-SDR orig | SI-SDR steady 0 | SI-SDR burst 0 | STOI burst 0 | PESQ burst 0 | SI-SDR ESC-50 0 | PESQ ESC-50 0 |
|---|---|---|---|---|---|---|---|---|
| D: v2 recipe (reference) | 3.03 | 19.27 | 15.57 | 16.16 | 0.938 | 2.70 | 10.80 | 1.73 |
| v1 arch widened to v2 size (capacity control) | 2.77 (-0.26) | 18.75 (-0.52) | 14.63 (-0.94) | 15.18 (-0.99) | 0.915 (-0.024) | 2.24 (-0.47) | 8.63 (-2.16) | 1.41 (-0.32) |
| no bursts/clicks/switches in remix | 3.06 (+0.02) | 19.29 (+0.01) | 15.44 (-0.14) | 7.47 (-8.69) | 0.874 (-0.064) | 1.50 (-1.20) | 7.02 (-3.77) | 1.44 (-0.29) |
| no input compression | 3.04 (+0.01) | 19.27 (-0.00) | 15.54 (-0.03) | 16.15 (-0.02) | 0.938 (-0.000) | 2.71 (+0.01) | 11.03 (+0.24) | 1.74 (+0.01) |
| unbounded mask | 3.09 (+0.06) | 19.38 (+0.10) | 15.69 (+0.11) | 16.26 (+0.09) | 0.939 (+0.001) | 2.75 (+0.04) | 11.38 (+0.59) | 1.76 (+0.03) |
| no across-frequency GRU | 2.90 (-0.14) | 19.13 (-0.14) | 15.34 (-0.23) | 15.93 (-0.24) | 0.926 (-0.012) | 2.44 (-0.26) | 9.00 (-1.79) | 1.47 (-0.26) |
| no asymmetric loss | 3.02 (-0.02) | 19.15 (-0.13) | 15.39 (-0.18) | 16.01 (-0.16) | 0.939 (+0.001) | 2.69 (-0.01) | 10.48 (-0.31) | 1.71 (-0.02) |

## Paired significance tests

| Comparison | Metric | n | Mean diff | 95% CI (bootstrap) | First better on | p (Wilcoxon, Holm) | p < 0.05 |
|---|---|---|---|---|---|---|---|
| v2 vs v1 (original models) | PESQ orig | 824 | +0.437 | [+0.412, +0.461] | 87% | 1.8e-110 | yes |
| v2 vs v1 (original models) | SI-SDR orig | 824 | +0.357 | [+0.307, +0.408] | 74% | 1.6e-49 | yes |
| v2 vs v1 (original models) | SI-SDR steady 0 | 824 | +0.907 | [+0.836, +0.979] | 84% | 3.2e-103 | yes |
| v2 vs v1 (original models) | SI-SDR burst 0 | 824 | +10.491 | [+10.217, +10.763] | 100% | 1.3e-135 | yes |
| v2 vs v1 (original models) | STOI burst 0 | 824 | +0.100 | [+0.096, +0.103] | 99% | 1.3e-135 | yes |
| v2 vs v1 (original models) | PESQ burst 0 | 824 | +1.466 | [+1.431, +1.502] | 100% | 1.3e-135 | yes |
| v2 vs v1 (original models) | SI-SDR ESC-50 0 | 824 | +6.212 | [+5.872, +6.550] | 94% | 9.7e-129 | yes |
| v2 vs v1 (original models) | PESQ ESC-50 0 | 824 | +0.556 | [+0.523, +0.589] | 99% | 5.3e-135 | yes |
| D vs A (2x2, seed-averaged) | PESQ orig | 824 | +0.339 | [+0.322, +0.356] | 91% | 1.3e-118 | yes |
| D vs A (2x2, seed-averaged) | SI-SDR orig | 824 | +0.606 | [+0.556, +0.658] | 86% | 3.3e-91 | yes |
| D vs A (2x2, seed-averaged) | SI-SDR steady 0 | 824 | +1.145 | [+1.078, +1.211] | 94% | 4.0e-125 | yes |
| D vs A (2x2, seed-averaged) | SI-SDR burst 0 | 824 | +10.078 | [+9.808, +10.350] | 100% | 1.3e-135 | yes |
| D vs A (2x2, seed-averaged) | STOI burst 0 | 824 | +0.092 | [+0.089, +0.095] | 99% | 1.3e-135 | yes |
| D vs A (2x2, seed-averaged) | PESQ burst 0 | 824 | +1.361 | [+1.326, +1.396] | 100% | 1.3e-135 | yes |
| D vs A (2x2, seed-averaged) | SI-SDR ESC-50 0 | 824 | +5.977 | [+5.664, +6.284] | 96% | 7.8e-133 | yes |
| D vs A (2x2, seed-averaged) | PESQ ESC-50 0 | 824 | +0.476 | [+0.448, +0.505] | 99% | 4.9e-135 | yes |
| B vs A (2x2, seed-averaged) | PESQ orig | 824 | +0.036 | [+0.025, +0.046] | 65% | 2.1e-23 | yes |
| B vs A (2x2, seed-averaged) | SI-SDR orig | 824 | -0.112 | [-0.132, -0.093] | 29% | 2.8e-36 | yes |
| B vs A (2x2, seed-averaged) | SI-SDR steady 0 | 824 | -0.012 | [-0.032, +0.007] | 44% | 4.0e-03 | yes |
| B vs A (2x2, seed-averaged) | SI-SDR burst 0 | 824 | +8.741 | [+8.460, +9.029] | 100% | 1.4e-135 | yes |
| B vs A (2x2, seed-averaged) | STOI burst 0 | 824 | +0.064 | [+0.061, +0.067] | 98% | 7.2e-135 | yes |
| B vs A (2x2, seed-averaged) | PESQ burst 0 | 824 | +0.809 | [+0.780, +0.838] | 100% | 1.4e-135 | yes |
| B vs A (2x2, seed-averaged) | SI-SDR ESC-50 0 | 824 | +3.421 | [+3.200, +3.639] | 90% | 3.0e-120 | yes |
| B vs A (2x2, seed-averaged) | PESQ ESC-50 0 | 824 | +0.132 | [+0.120, +0.144] | 90% | 5.4e-110 | yes |
| C vs A (2x2, seed-averaged) | PESQ orig | 824 | +0.342 | [+0.323, +0.359] | 90% | 1.0e-117 | yes |
| C vs A (2x2, seed-averaged) | SI-SDR orig | 824 | +0.702 | [+0.656, +0.749] | 92% | 2.3e-119 | yes |
| C vs A (2x2, seed-averaged) | SI-SDR steady 0 | 824 | +1.201 | [+1.135, +1.268] | 95% | 1.4e-128 | yes |
| C vs A (2x2, seed-averaged) | SI-SDR burst 0 | 824 | +1.228 | [+1.141, +1.316] | 93% | 9.6e-120 | yes |
| C vs A (2x2, seed-averaged) | STOI burst 0 | 824 | +0.025 | [+0.024, +0.027] | 94% | 1.5e-116 | yes |
| C vs A (2x2, seed-averaged) | PESQ burst 0 | 824 | +0.143 | [+0.132, +0.154] | 93% | 9.0e-125 | yes |
| C vs A (2x2, seed-averaged) | SI-SDR ESC-50 0 | 824 | +2.016 | [+1.843, +2.204] | 87% | 4.3e-102 | yes |
| C vs A (2x2, seed-averaged) | PESQ ESC-50 0 | 824 | +0.164 | [+0.148, +0.182] | 92% | 2.8e-118 | yes |
| D vs B (2x2, seed-averaged) | PESQ orig | 824 | +0.303 | [+0.284, +0.322] | 88% | 1.3e-106 | yes |
| D vs B (2x2, seed-averaged) | SI-SDR orig | 824 | +0.719 | [+0.672, +0.767] | 92% | 1.2e-112 | yes |
| D vs B (2x2, seed-averaged) | SI-SDR steady 0 | 824 | +1.157 | [+1.090, +1.221] | 95% | 1.1e-127 | yes |
| D vs B (2x2, seed-averaged) | SI-SDR burst 0 | 824 | +1.337 | [+1.273, +1.403] | 97% | 1.9e-130 | yes |
| D vs B (2x2, seed-averaged) | STOI burst 0 | 824 | +0.028 | [+0.026, +0.029] | 96% | 3.3e-126 | yes |
| D vs B (2x2, seed-averaged) | PESQ burst 0 | 824 | +0.552 | [+0.533, +0.571] | 98% | 7.7e-133 | yes |
| D vs B (2x2, seed-averaged) | SI-SDR ESC-50 0 | 824 | +2.557 | [+2.339, +2.774] | 84% | 4.8e-92 | yes |
| D vs B (2x2, seed-averaged) | PESQ ESC-50 0 | 824 | +0.345 | [+0.321, +0.369] | 92% | 1.4e-124 | yes |
| D vs C (2x2, seed-averaged) | PESQ orig | 824 | -0.002 | [-0.011, +0.006] | 47% | 2.7e-01 | no |
| D vs C (2x2, seed-averaged) | SI-SDR orig | 824 | -0.096 | [-0.117, -0.076] | 31% | 1.5e-29 | yes |
| D vs C (2x2, seed-averaged) | SI-SDR steady 0 | 824 | -0.057 | [-0.079, -0.036] | 33% | 2.5e-18 | yes |
| D vs C (2x2, seed-averaged) | SI-SDR burst 0 | 824 | +8.851 | [+8.548, +9.152] | 100% | 1.4e-135 | yes |
| D vs C (2x2, seed-averaged) | STOI burst 0 | 824 | +0.066 | [+0.063, +0.069] | 99% | 5.3e-135 | yes |
| D vs C (2x2, seed-averaged) | PESQ burst 0 | 824 | +1.218 | [+1.180, +1.256] | 100% | 1.4e-135 | yes |
| D vs C (2x2, seed-averaged) | SI-SDR ESC-50 0 | 824 | +3.961 | [+3.688, +4.233] | 91% | 2.3e-118 | yes |
| D vs C (2x2, seed-averaged) | PESQ ESC-50 0 | 824 | +0.312 | [+0.288, +0.336] | 92% | 2.2e-121 | yes |
| E_v1wide_dynamic vs D (ablation) | PESQ orig | 824 | -0.261 | [-0.281, -0.241] | 14% | 3.6e-93 | yes |
| E_v1wide_dynamic vs D (ablation) | SI-SDR orig | 824 | -0.522 | [-0.571, -0.474] | 15% | 3.4e-86 | yes |
| E_v1wide_dynamic vs D (ablation) | SI-SDR steady 0 | 824 | -0.942 | [-1.003, -0.881] | 8% | 2.3e-121 | yes |
| E_v1wide_dynamic vs D (ablation) | SI-SDR burst 0 | 824 | -0.989 | [-1.049, -0.932] | 7% | 2.3e-121 | yes |
| E_v1wide_dynamic vs D (ablation) | STOI burst 0 | 824 | -0.024 | [-0.025, -0.022] | 5% | 1.2e-121 | yes |
| E_v1wide_dynamic vs D (ablation) | PESQ burst 0 | 824 | -0.468 | [-0.486, -0.448] | 4% | 1.5e-127 | yes |
| E_v1wide_dynamic vs D (ablation) | SI-SDR ESC-50 0 | 824 | -2.164 | [-2.393, -1.939] | 21% | 5.4e-69 | yes |
| E_v1wide_dynamic vs D (ablation) | PESQ ESC-50 0 | 824 | -0.316 | [-0.340, -0.292] | 10% | 2.4e-113 | yes |
| F_no_bursts vs D (ablation) | PESQ orig | 824 | +0.022 | [+0.010, +0.036] | 54% | 4.0e-02 | yes |
| F_no_bursts vs D (ablation) | SI-SDR orig | 824 | +0.013 | [-0.019, +0.045] | 43% | 4.0e-02 | yes |
| F_no_bursts vs D (ablation) | SI-SDR steady 0 | 824 | -0.138 | [-0.173, -0.105] | 32% | 7.9e-32 | yes |
| F_no_bursts vs D (ablation) | SI-SDR burst 0 | 824 | -8.693 | [-8.979, -8.400] | 0% | 1.3e-135 | yes |
| F_no_bursts vs D (ablation) | STOI burst 0 | 824 | -0.064 | [-0.067, -0.062] | 2% | 1.3e-134 | yes |
| F_no_bursts vs D (ablation) | PESQ burst 0 | 824 | -1.203 | [-1.241, -1.165] | 0% | 1.3e-135 | yes |
| F_no_bursts vs D (ablation) | SI-SDR ESC-50 0 | 824 | -3.773 | [-4.054, -3.494] | 11% | 1.8e-110 | yes |
| F_no_bursts vs D (ablation) | PESQ ESC-50 0 | 824 | -0.289 | [-0.315, -0.263] | 11% | 5.0e-103 | yes |
| G_no_compress vs D (ablation) | PESQ orig | 824 | +0.006 | [-0.007, +0.018] | 53% | 3.6e-01 | no |
| G_no_compress vs D (ablation) | SI-SDR orig | 824 | -0.000 | [-0.024, +0.022] | 47% | 3.6e-01 | no |
| G_no_compress vs D (ablation) | SI-SDR steady 0 | 824 | -0.031 | [-0.063, -0.001] | 45% | 6.8e-02 | no |
| G_no_compress vs D (ablation) | SI-SDR burst 0 | 824 | -0.017 | [-0.046, +0.012] | 44% | 1.0e-02 | yes |
| G_no_compress vs D (ablation) | STOI burst 0 | 824 | -0.000 | [-0.001, +0.001] | 46% | 4.9e-01 | no |
| G_no_compress vs D (ablation) | PESQ burst 0 | 824 | +0.005 | [-0.006, +0.017] | 51% | 4.9e-01 | no |
| G_no_compress vs D (ablation) | SI-SDR ESC-50 0 | 824 | +0.239 | [+0.135, +0.348] | 54% | 2.7e-04 | yes |
| G_no_compress vs D (ablation) | PESQ ESC-50 0 | 824 | +0.010 | [-0.003, +0.023] | 54% | 4.9e-01 | no |
| H_unbounded_mask vs D (ablation) | PESQ orig | 824 | +0.059 | [+0.045, +0.072] | 66% | 2.7e-24 | yes |
| H_unbounded_mask vs D (ablation) | SI-SDR orig | 824 | +0.102 | [+0.079, +0.126] | 65% | 5.3e-23 | yes |
| H_unbounded_mask vs D (ablation) | SI-SDR steady 0 | 824 | +0.111 | [+0.082, +0.140] | 68% | 3.7e-28 | yes |
| H_unbounded_mask vs D (ablation) | SI-SDR burst 0 | 824 | +0.094 | [+0.065, +0.125] | 64% | 2.5e-16 | yes |
| H_unbounded_mask vs D (ablation) | STOI burst 0 | 824 | +0.001 | [+0.000, +0.001] | 58% | 1.2e-05 | yes |
| H_unbounded_mask vs D (ablation) | PESQ burst 0 | 824 | +0.043 | [+0.031, +0.055] | 60% | 1.5e-11 | yes |
| H_unbounded_mask vs D (ablation) | SI-SDR ESC-50 0 | 824 | +0.586 | [+0.450, +0.727] | 64% | 1.4e-18 | yes |
| H_unbounded_mask vs D (ablation) | PESQ ESC-50 0 | 824 | +0.034 | [+0.021, +0.046] | 58% | 3.6e-07 | yes |
| I_time_only_rnn vs D (ablation) | PESQ orig | 824 | -0.136 | [-0.155, -0.117] | 26% | 3.1e-47 | yes |
| I_time_only_rnn vs D (ablation) | SI-SDR orig | 824 | -0.143 | [-0.178, -0.110] | 33% | 1.3e-26 | yes |
| I_time_only_rnn vs D (ablation) | SI-SDR steady 0 | 824 | -0.233 | [-0.277, -0.191] | 27% | 8.2e-43 | yes |
| I_time_only_rnn vs D (ablation) | SI-SDR burst 0 | 824 | -0.238 | [-0.280, -0.196] | 29% | 2.7e-39 | yes |
| I_time_only_rnn vs D (ablation) | STOI burst 0 | 824 | -0.012 | [-0.014, -0.011] | 16% | 2.1e-88 | yes |
| I_time_only_rnn vs D (ablation) | PESQ burst 0 | 824 | -0.260 | [-0.278, -0.243] | 12% | 6.7e-108 | yes |
| I_time_only_rnn vs D (ablation) | SI-SDR ESC-50 0 | 824 | -1.792 | [-2.041, -1.549] | 27% | 5.8e-45 | yes |
| I_time_only_rnn vs D (ablation) | PESQ ESC-50 0 | 824 | -0.259 | [-0.282, -0.237] | 15% | 1.7e-98 | yes |
| J_no_asym_loss vs D (ablation) | PESQ orig | 824 | -0.018 | [-0.028, -0.007] | 43% | 4.1e-06 | yes |
| J_no_asym_loss vs D (ablation) | SI-SDR orig | 824 | -0.129 | [-0.148, -0.109] | 21% | 6.3e-56 | yes |
| J_no_asym_loss vs D (ablation) | SI-SDR steady 0 | 824 | -0.180 | [-0.205, -0.156] | 17% | 6.0e-73 | yes |
| J_no_asym_loss vs D (ablation) | SI-SDR burst 0 | 824 | -0.159 | [-0.188, -0.128] | 25% | 3.1e-49 | yes |
| J_no_asym_loss vs D (ablation) | STOI burst 0 | 824 | +0.001 | [+0.000, +0.001] | 48% | 6.8e-01 | no |
| J_no_asym_loss vs D (ablation) | PESQ burst 0 | 824 | -0.011 | [-0.022, +0.000] | 41% | 7.4e-06 | yes |
| J_no_asym_loss vs D (ablation) | SI-SDR ESC-50 0 | 824 | -0.314 | [-0.429, -0.199] | 38% | 1.4e-11 | yes |
| J_no_asym_loss vs D (ablation) | PESQ ESC-50 0 | 824 | -0.018 | [-0.029, -0.007] | 43% | 1.3e-05 | yes |

![SNR sweep](fig_snr_sweep.png)

![2x2 interaction](fig_2x2.png)
