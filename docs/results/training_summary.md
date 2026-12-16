# Training summary (20 epochs per run)

Validation score = the `best.pt` selection score of `src/train_v2.py` (mean SI-SDR over original, steady and burst noise on the held-out speakers).

| Run | Best epoch | Best score | Change over last 5 epochs |
|---|---|---|---|
| A_v1_static_s1 | 20/20 | 12.98 | +0.21 |
| A_v1_static_s2 | 18/20 | 13.02 | -0.01 |
| A_v1_static_s3 | 17/20 | 12.96 | +0.08 |
| B_v1_dynamic_s1 | 18/20 | 14.65 | +0.08 |
| B_v1_dynamic_s2 | 18/20 | 14.66 | +0.07 |
| B_v1_dynamic_s3 | 20/20 | 14.60 | +0.09 |
| C_dpcrn_static_s1 | 20/20 | 14.33 | +0.08 |
| C_dpcrn_static_s2 | 18/20 | 14.35 | +0.05 |
| C_dpcrn_static_s3 | 19/20 | 14.39 | +0.11 |
| D_dpcrn_dynamic_s1 | 19/20 | 16.13 | +0.06 |
| D_dpcrn_dynamic_s2 | 20/20 | 16.15 | +0.12 |
| D_dpcrn_dynamic_s3 | 20/20 | 16.07 | +0.13 |
| E_v1wide_dynamic_s1 | 19/20 | 15.04 | +0.05 |
| F_no_bursts_s1 | 16/20 | 14.19 | -0.02 |
| G_no_compress_s1 | 19/20 | 16.13 | +0.05 |
| H_unbounded_mask_s1 | 18/20 | 16.20 | +0.08 |
| I_time_only_rnn_s1 | 20/20 | 15.94 | +0.10 |
| J_no_asym_loss_s1 | 19/20 | 15.93 | +0.05 |
