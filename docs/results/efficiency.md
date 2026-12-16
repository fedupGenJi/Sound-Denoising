| Model | Parameters | GMAC per s of audio | RTF CPU | RTF GPU |
|---|---|---|---|---|
| v1 | 195,138 | 1.31 | 0.051 | 0.0033 |
| v2 | 711,618 | 6.11 | 0.174 | 0.0095 |
| A_v1_static | 195,138 | 1.31 | 0.057 | 0.0035 |
| C_dpcrn_static | 711,618 | 6.11 | 0.180 | 0.0094 |
| E_v1wide_dynamic | 700,674 | 4.61 | 0.107 | 0.0061 |
| G_no_compress | 711,618 | 6.11 | 0.158 | 0.0094 |
| H_unbounded_mask | 711,618 | 6.11 | 0.155 | 0.0095 |
| I_time_only_rnn | 500,034 | 4.48 | 0.127 | 0.0077 |

GPU: Tesla T4; CPU: x86_64, 4 threads; torch 2.11.0+cu130. RTF on a 10 s clip, median of 5. Both architectures are non-causal (bidirectional GRUs): offline processing only, no streaming.
