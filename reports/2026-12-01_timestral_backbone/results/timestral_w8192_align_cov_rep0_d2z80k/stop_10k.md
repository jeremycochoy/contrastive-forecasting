**10k stop** of `timestral_w8192_align_cov_rep0_d2z80k` (the second stage with no L_rep (--rep-weight 0), all other flags and the start as timestral_w8192_align_rep1c_cov_d2z80k). Lower is better.

| Context | GM-MASE | GM-CRPS | short GM-MASE / GM-CRPS | medium GM-MASE / GM-CRPS | long GM-MASE / GM-CRPS |
|---|---|---|---|---|---|
| full (8,192) | 0.8131 | 0.5497 | 0.8001 / 0.5832 | 0.8158 / 0.5145 | 0.8454 / 0.5028 |
| 1,024 | 0.8589 | 0.5874 | 0.8112 / 0.5933 | 0.9171 / 0.5928 | 0.9341 / 0.5670 |

Against Timestral arm 3 (`synthetic8h_moirai_cov_32k`, card 25, context 8192) at 10k. Noise thresholds of our runs: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Score | Ours (full context) | Arm 3 | Diff (ours minus arm 3) |
|---|---|---|---|
| GM-MASE | 0.8131 | 0.8213 | -0.0082 (within noise) |
| GM-CRPS | 0.5497 | 0.5642 | -0.0145 (better) |

Against `timestral_w8192_align_rep1c_cov_d2z80k` at the same stop (10k), with the same 2 contexts.

| Context | Score | This run | That run | Diff (this minus that) |
|---|---|---|---|---|
| full (8,192) | GM-MASE | 0.8131 | 0.8109 | +0.0022 (within noise) |
| full (8,192) | GM-CRPS | 0.5497 | 0.5538 | -0.0041 (within noise) |
| 1,024 | GM-MASE | 0.8589 | 0.8619 | -0.0030 (within noise) |
| 1,024 | GM-CRPS | 0.5874 | 0.5927 | -0.0053 (within noise) |

Full context curves (GM-MASE / GM-CRPS):

| Stop | Ours | That run | Arm 3 |
|---|---|---|---|
| 10k | 0.8131 / 0.5497 | 0.8109 / 0.5538 | 0.8213 / 0.5642 |
