**60k stop** of `timestral_w8192_d192h8_align_cov_rep0_scratch_d2z80k` (L_align with covariates and no L_rep, from scratch, width 192, 8 heads of size 24, the shares of moirai_cov8h_d2z, D2Z over 80,000 steps). Lower is better.

| Context | GM-MASE | GM-CRPS | short GM-MASE / GM-CRPS | medium GM-MASE / GM-CRPS | long GM-MASE / GM-CRPS | Head and score code |
|---|---|---|---|---|---|---|
| full (8,192) | 0.8330 | 0.5673 | 0.8004 / 0.5883 | 0.8716 / 0.5477 | 0.8839 / 0.5342 | 384eda78 |
| 1,024 | 0.8651 | 0.5901 | 0.8133 / 0.5969 | 0.9250 / 0.5900 | 0.9511 / 0.5727 | 384eda78 |

Against the Timestral run `moirai_cov8h_d2z` (card 25, context 8192) at 60k. Noise thresholds of our runs: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Score | Ours (full context) | Timestral 8k | Diff (ours minus theirs) |
|---|---|---|---|
| GM-MASE | 0.8330 | 0.8057 | +0.0273 (worse) |
| GM-CRPS | 0.5673 | 0.5437 | +0.0236 (worse) |

Against `timestral_w8192_align_cov_rep0_d2z80k` at the same stop (60k), with the same 2 contexts.

| Context | Score | This run | That run | Diff (this minus that) |
|---|---|---|---|---|
| full (8,192) | GM-MASE | 0.8330 | 0.8098 | +0.0232 (worse) |
| full (8,192) | GM-CRPS | 0.5673 | 0.5584 | +0.0089 (within noise) |
| 1,024 | GM-MASE | 0.8651 | 0.8572 | +0.0079 (within noise) |
| 1,024 | GM-CRPS | 0.5901 | 0.5868 | +0.0033 (within noise) |

Full context curves (GM-MASE / GM-CRPS, with the code of our heads and scores):

| Stop | Ours | That run | Timestral 8k |
|---|---|---|---|
| 10k | 0.8532 / 0.5771 (04a7ce72) | 0.8131 / 0.5497 (fa01ce5e) | 0.8362 / 0.5650 |
| 20k | 0.8264 / 0.5643 (384eda78) | 0.8121 / 0.5551 (fa01ce5e) | 0.8015 / 0.5508 |
| 40k | 0.8377 / 0.6013 (384eda78) | 0.8095 / 0.5538 (fa01ce5e) | 0.8106 / 0.5492 |
| 60k | 0.8330 / 0.5673 (384eda78) | 0.8098 / 0.5584 (04a7ce72) | 0.8057 / 0.5437 |
