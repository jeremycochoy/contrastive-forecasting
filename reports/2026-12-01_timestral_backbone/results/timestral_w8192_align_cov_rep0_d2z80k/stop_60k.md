**60k stop** of `timestral_w8192_align_cov_rep0_d2z80k` (the second stage with no L_rep (--rep-weight 0), all other flags and the start as timestral_w8192_align_rep1c_cov_d2z80k). Lower is better.

| Context | GM-MASE | GM-CRPS | short GM-MASE / GM-CRPS | medium GM-MASE / GM-CRPS | long GM-MASE / GM-CRPS | Head and score code |
|---|---|---|---|---|---|---|
| full (8,192) | 0.8098 | 0.5584 | 0.7900 / 0.5848 | 0.8212 / 0.5285 | 0.8519 / 0.5228 | 04a7ce72 |
| 1,024 | 0.8572 | 0.5868 | 0.8002 / 0.5921 | 0.9192 / 0.5824 | 0.9572 / 0.5777 | 04a7ce72 |

Against Timestral arm 3 (`synthetic8h_moirai_cov_32k`, card 25, context 8192) at 60k. Noise thresholds of our runs: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Score | Ours (full context) | Arm 3 | Diff (ours minus arm 3) |
|---|---|---|---|
| GM-MASE | 0.8098 | 0.7760 | +0.0338 (worse) |
| GM-CRPS | 0.5584 | 0.5325 | +0.0259 (worse) |

Against `timestral_w8192_align_rep1c_cov_d2z80k` at the same stop (60k), with the same 2 contexts.

| Context | Score | This run | That run | Diff (this minus that) |
|---|---|---|---|---|
| full (8,192) | GM-MASE | 0.8098 | 0.8211 | -0.0113 (within noise) |
| full (8,192) | GM-CRPS | 0.5584 | 0.5640 | -0.0056 (within noise) |
| 1,024 | GM-MASE | 0.8572 | 0.8606 | -0.0034 (within noise) |
| 1,024 | GM-CRPS | 0.5868 | 0.5862 | +0.0006 (within noise) |

Full context curves (GM-MASE / GM-CRPS, with the code of our heads and scores):

| Stop | Ours | That run | Arm 3 |
|---|---|---|---|
| 10k | 0.8131 / 0.5497 (fa01ce5e) | 0.8109 / 0.5538 (fa01ce5e) | 0.8213 / 0.5642 |
| 20k | 0.8121 / 0.5551 (fa01ce5e) | 0.8225 / 0.5598 (fa01ce5e) | 0.8019 / 0.5442 |
| 40k | 0.8095 / 0.5538 (fa01ce5e) | 0.8085 / 0.5535 (fa01ce5e) | 0.7944 / 0.5440 |
| 60k | 0.8098 / 0.5584 (04a7ce72) | 0.8211 / 0.5640 (04a7ce72) | 0.7760 / 0.5325 |
