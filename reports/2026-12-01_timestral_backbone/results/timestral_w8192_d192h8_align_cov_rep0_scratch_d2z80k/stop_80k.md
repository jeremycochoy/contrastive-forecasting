**80k stop** of `timestral_w8192_d192h8_align_cov_rep0_scratch_d2z80k` (L_align with covariates and no L_rep, from scratch, width 192, 8 heads of size 24, the shares of moirai_cov8h_d2z, D2Z over 80,000 steps). Lower is better.

| Context | GM-MASE | GM-CRPS | short GM-MASE / GM-CRPS | medium GM-MASE / GM-CRPS | long GM-MASE / GM-CRPS | Head and score code |
|---|---|---|---|---|---|---|
| full (8,192) | 0.8370 | 0.5653 | 0.8080 / 0.5910 | 0.8730 / 0.5415 | 0.8803 / 0.5254 | 384eda78 |
| 1,024 | 0.8671 | 0.5884 | 0.8209 / 0.5986 | 0.9198 / 0.5847 | 0.9433 / 0.5661 | 384eda78 |

Against the Timestral run `moirai_cov8h_d2z` (card 25, context 8192) at 80k. Noise thresholds of our runs: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Score | Ours (full context) | Timestral 8k | Diff (ours minus theirs) |
|---|---|---|---|
| GM-MASE | 0.8370 | 0.8068 | +0.0302 (worse) |
| GM-CRPS | 0.5653 | 0.5416 | +0.0237 (worse) |

Against `timestral_w8192_align_cov_rep0_d2z80k` at the same stop (80k), with the same 2 contexts.

| Context | Score | This run | That run | Diff (this minus that) |
|---|---|---|---|---|
| full (8,192) | GM-MASE | 0.8370 | 0.8155 | +0.0215 (worse) |
| full (8,192) | GM-CRPS | 0.5653 | 0.5594 | +0.0059 (within noise) |
| 1,024 | GM-MASE | 0.8671 | 0.8499 | +0.0172 (within noise) |
| 1,024 | GM-CRPS | 0.5884 | 0.5829 | +0.0055 (within noise) |

Full context curves (GM-MASE / GM-CRPS, with the code of our heads and scores):

| Stop | Ours | That run | Timestral 8k |
|---|---|---|---|
| 10k | 0.8532 / 0.5771 (04a7ce72) | 0.8131 / 0.5497 (fa01ce5e) | 0.8362 / 0.5650 |
| 20k | 0.8264 / 0.5643 (384eda78) | 0.8121 / 0.5551 (fa01ce5e) | 0.8015 / 0.5508 |
| 40k | 0.8377 / 0.6013 (384eda78) | 0.8095 / 0.5538 (fa01ce5e) | 0.8106 / 0.5492 |
| 60k | 0.8330 / 0.5673 (384eda78) | 0.8098 / 0.5584 (04a7ce72) | 0.8057 / 0.5437 |
| 80k | 0.8370 / 0.5653 (384eda78) | 0.8155 / 0.5594 (04a7ce72) | 0.8068 / 0.5416 |
