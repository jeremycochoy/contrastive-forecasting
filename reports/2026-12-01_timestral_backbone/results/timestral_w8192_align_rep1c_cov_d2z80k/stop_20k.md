**20k stop** of `timestral_w8192_align_rep1c_cov_d2z80k` (the second stage: L_align with covariates, the shares of Timestral arm 3, D2Z over 80,000 steps, from the 80k save of the synthetic L_align run). Lower is better.

| Context | GM-MASE | GM-CRPS | short GM-MASE / GM-CRPS | medium GM-MASE / GM-CRPS | long GM-MASE / GM-CRPS |
|---|---|---|---|---|---|
| full (8,192) | 0.8225 | 0.5598 | 0.8079 / 0.5902 | 0.8256 / 0.5287 | 0.8589 / 0.5162 |
| 1,024 | 0.8645 | 0.5918 | 0.8169 / 0.6016 | 0.9192 / 0.5886 | 0.9430 / 0.5699 |

Against Timestral arm 3 (`synthetic8h_moirai_cov_32k`, card 25, context 8192) at 20k. Noise thresholds of our runs: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Score | Ours (full context) | Arm 3 | Diff (ours minus arm 3) |
|---|---|---|---|
| GM-MASE | 0.8225 | 0.8019 | +0.0206 (worse) |
| GM-CRPS | 0.5598 | 0.5442 | +0.0156 (worse) |

Full context curves (GM-MASE / GM-CRPS):

| Stop | Ours | Arm 3 |
|---|---|---|
| 10k | 0.8109 / 0.5538 | 0.8213 / 0.5642 |
| 20k | 0.8225 / 0.5598 | 0.8019 / 0.5442 |
