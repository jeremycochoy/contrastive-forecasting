**10k stop** of `timestral_w8192_align_rep1c_cov_d2z80k` (the second stage: L_align with covariates, the shares of Timestral arm 3, D2Z over 80,000 steps, from the 80k save of the synthetic L_align run). Lower is better.

| Context | GM-MASE | GM-CRPS | short GM-MASE / GM-CRPS | medium GM-MASE / GM-CRPS | long GM-MASE / GM-CRPS |
|---|---|---|---|---|---|
| full (8,192) | 0.8109 | 0.5538 | 0.7964 / 0.5872 | 0.8166 / 0.5187 | 0.8441 / 0.5074 |
| 1,024 | 0.8619 | 0.5927 | 0.8104 / 0.5989 | 0.9265 / 0.5975 | 0.9423 / 0.5724 |

Against Timestral arm 3 (`synthetic8h_moirai_cov_32k`, card 25, context 8192) at 10k. Noise thresholds of our runs: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Score | Ours (full context) | Arm 3 | Diff (ours minus arm 3) |
|---|---|---|---|
| GM-MASE | 0.8109 | 0.8213 | -0.0104 (within noise) |
| GM-CRPS | 0.5538 | 0.5642 | -0.0104 (within noise) |

Full context curves (GM-MASE / GM-CRPS):

| Stop | Ours | Arm 3 |
|---|---|---|
| 10k | 0.8109 / 0.5538 | 0.8213 / 0.5642 |
