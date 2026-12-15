**20k stop** of `timestral_w8192_d192h8_align_cov_rep0_scratch_d2z80k` (L_align with covariates and no L_rep, from scratch, width 192, 8 heads of size 24, the shares of moirai_cov8h_d2z, D2Z over 80,000 steps). Lower is better.

| Context | GM-MASE | GM-CRPS | short GM-MASE / GM-CRPS | medium GM-MASE / GM-CRPS | long GM-MASE / GM-CRPS | Head and score code |
|---|---|---|---|---|---|---|
| full (8,192) | 0.8264 | 0.5643 | 0.8136 / 0.6052 | 0.8343 / 0.5205 | 0.8526 / 0.5093 | 384eda78 |
| 1,024 | 0.8623 | 0.5942 | 0.8191 / 0.6127 | 0.9138 / 0.5820 | 0.9309 / 0.5598 | 384eda78 |

Against the Timestral run `moirai_cov8h_d2z` (card 25, context 8192) at 20k. Noise thresholds of our runs: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Score | Ours (full context) | Timestral 8k | Diff (ours minus theirs) |
|---|---|---|---|
| GM-MASE | 0.8264 | 0.8015 | +0.0249 (worse) |
| GM-CRPS | 0.5643 | 0.5508 | +0.0135 (worse) |

Against `timestral_w8192_align_cov_rep0_d2z80k` at the same stop (20k), with the same 2 contexts.

| Context | Score | This run | That run | Diff (this minus that) |
|---|---|---|---|---|
| full (8,192) | GM-MASE | 0.8264 | 0.8121 | +0.0143 (within noise) |
| full (8,192) | GM-CRPS | 0.5643 | 0.5551 | +0.0092 (within noise) |
| 1,024 | GM-MASE | 0.8623 | 0.8639 | -0.0016 (within noise) |
| 1,024 | GM-CRPS | 0.5942 | 0.5983 | -0.0041 (within noise) |

Full context curves (GM-MASE / GM-CRPS, with the code of our heads and scores):

| Stop | Ours | That run | Timestral 8k |
|---|---|---|---|
| 10k | 0.8532 / 0.5771 (04a7ce72) | 0.8131 / 0.5497 (fa01ce5e) | 0.8362 / 0.5650 |
| 20k | 0.8264 / 0.5643 (384eda78) | 0.8121 / 0.5551 (fa01ce5e) | 0.8015 / 0.5508 |
