**10k stop** of `timestral_w8192_d192h8_align_cov_rep0_scratch_d2z80k` (L_align with covariates and no L_rep, from scratch, width 192, 8 heads of size 24, the shares of moirai_cov8h_d2z, D2Z over 80,000 steps). Lower is better.

| Context | GM-MASE | GM-CRPS | short GM-MASE / GM-CRPS | medium GM-MASE / GM-CRPS | long GM-MASE / GM-CRPS | Head and score code |
|---|---|---|---|---|---|---|
| full (8,192) | 0.8532 | 0.5771 | 0.8500 / 0.6194 | 0.8478 / 0.5329 | 0.8671 / 0.5193 | 04a7ce72 |
| 1,024 | 0.8849 | 0.6067 | 0.8496 / 0.6261 | 0.9280 / 0.5991 | 0.9389 / 0.5655 | 04a7ce72 |

Against the Timestral run `moirai_cov8h_d2z` (card 25, context 8192) at 10k. Noise thresholds of our runs: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Score | Ours (full context) | Timestral 8k | Diff (ours minus theirs) |
|---|---|---|---|
| GM-MASE | 0.8532 | 0.8362 | +0.0170 (within noise) |
| GM-CRPS | 0.5771 | 0.5650 | +0.0121 (worse) |

Against `timestral_w8192_align_cov_rep0_d2z80k` at the same stop (10k), with the same 2 contexts.

| Context | Score | This run | That run | Diff (this minus that) |
|---|---|---|---|---|
| full (8,192) | GM-MASE | 0.8532 | 0.8131 | +0.0401 (worse) |
| full (8,192) | GM-CRPS | 0.5771 | 0.5497 | +0.0274 (worse) |
| 1,024 | GM-MASE | 0.8849 | 0.8589 | +0.0260 (worse) |
| 1,024 | GM-CRPS | 0.6067 | 0.5874 | +0.0193 (worse) |

Full context curves (GM-MASE / GM-CRPS, with the code of our heads and scores):

| Stop | Ours | That run | Timestral 8k |
|---|---|---|---|
| 10k | 0.8532 / 0.5771 (04a7ce72) | 0.8131 / 0.5497 (fa01ce5e) | 0.8362 / 0.5650 |
