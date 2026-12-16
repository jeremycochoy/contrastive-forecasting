**80k stop** of `timestral_w8192_align_cov_rep0_d2z80k` (the second stage with no L_rep (--rep-weight 0), all other flags and the start as timestral_w8192_align_rep1c_cov_d2z80k). Lower is better.

| Context | GM-MASE | GM-CRPS | short GM-MASE / GM-CRPS | medium GM-MASE / GM-CRPS | long GM-MASE / GM-CRPS | Head and score code |
|---|---|---|---|---|---|---|
| full (8,192) | 0.8155 | 0.5594 | 0.7873 / 0.5819 | 0.8407 / 0.5349 | 0.8676 / 0.5273 | 04a7ce72 |
| 1,024 | 0.8499 | 0.5829 | 0.7911 / 0.5864 | 0.9174 / 0.5834 | 0.9497 / 0.5733 | 04a7ce72 |

Against Timestral arm 3 (`synthetic8h_moirai_cov_32k`, card 25, context 8192) at 80k. Noise thresholds of our runs: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Score | Ours (full context) | Arm 3 | Diff (ours minus arm 3) |
|---|---|---|---|
| GM-MASE | 0.8155 | 0.7675 | +0.0480 (worse) |
| GM-CRPS | 0.5594 | 0.5282 | +0.0312 (worse) |

Against `timestral_w8192_align_rep1c_cov_d2z80k` at the same stop (80k), with the same 2 contexts.

| Context | Score | This run | That run | Diff (this minus that) |
|---|---|---|---|---|
| full (8,192) | GM-MASE | 0.8155 | 0.8277 | -0.0122 (within noise) |
| full (8,192) | GM-CRPS | 0.5594 | 0.5656 | -0.0062 (within noise) |
| 1,024 | GM-MASE | 0.8499 | 0.8544 | -0.0045 (within noise) |
| 1,024 | GM-CRPS | 0.5829 | 0.5835 | -0.0006 (within noise) |

Full context curves (GM-MASE / GM-CRPS, with the code of our heads and scores):

| Stop | Ours | That run | Arm 3 |
|---|---|---|---|
| 10k | 0.8131 / 0.5497 (fa01ce5e) | 0.8109 / 0.5538 (fa01ce5e) | 0.8213 / 0.5642 |
| 20k | 0.8121 / 0.5551 (fa01ce5e) | 0.8225 / 0.5598 (fa01ce5e) | 0.8019 / 0.5442 |
| 40k | 0.8095 / 0.5538 (fa01ce5e) | 0.8085 / 0.5535 (fa01ce5e) | 0.7944 / 0.5440 |
| 60k | 0.8098 / 0.5584 (04a7ce72) | 0.8211 / 0.5640 (04a7ce72) | 0.7760 / 0.5325 |
| 80k | 0.8155 / 0.5594 (04a7ce72) | 0.8277 / 0.5656 (04a7ce72) | 0.7675 / 0.5282 |
