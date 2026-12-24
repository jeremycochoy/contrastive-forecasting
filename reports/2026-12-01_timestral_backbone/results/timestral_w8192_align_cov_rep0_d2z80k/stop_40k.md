**40k stop** of `timestral_w8192_align_cov_rep0_d2z80k` (the second stage with no L_rep (--rep-weight 0), all other flags and the start as timestral_w8192_align_rep1c_cov_d2z80k). Lower is better.

| Context | GM-MASE | GM-CRPS | short GM-MASE / GM-CRPS | medium GM-MASE / GM-CRPS | long GM-MASE / GM-CRPS | Head and score code |
|---|---|---|---|---|---|---|
| full (8,192) | 0.8095 | 0.5538 | 0.7924 / 0.5848 | 0.8121 / 0.5164 | 0.8535 / 0.5151 | fa01ce5e |
| 1,024 | 0.8583 | 0.5872 | 0.8052 / 0.5946 | 0.9162 / 0.5835 | 0.9504 / 0.5719 | fa01ce5e |

Against Timestral arm 3 (`synthetic8h_moirai_cov_32k`, card 25, context 8192) at 40k. Noise thresholds of our runs: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Score | Ours (full context) | Arm 3 | Diff (ours minus arm 3) |
|---|---|---|---|
| GM-MASE | 0.8095 | 0.7944 | +0.0151 (within noise) |
| GM-CRPS | 0.5538 | 0.5440 | +0.0098 (within noise) |

Against `timestral_w8192_align_rep1c_cov_d2z80k` at the same stop (40k), with the same 2 contexts.

| Context | Score | This run | That run | Diff (this minus that) |
|---|---|---|---|---|
| full (8,192) | GM-MASE | 0.8095 | 0.8085 | +0.0010 (within noise) |
| full (8,192) | GM-CRPS | 0.5538 | 0.5535 | +0.0003 (within noise) |
| 1,024 | GM-MASE | 0.8583 | 0.8512 | +0.0071 (within noise) |
| 1,024 | GM-CRPS | 0.5872 | 0.5815 | +0.0057 (within noise) |

Full context curves (GM-MASE / GM-CRPS, with the code of our heads and scores):

| Stop | Ours | That run | Arm 3 |
|---|---|---|---|
| 10k | 0.8131 / 0.5497 (fa01ce5e) | 0.8109 / 0.5538 (fa01ce5e) | 0.8213 / 0.5642 |
| 20k | 0.8121 / 0.5551 (fa01ce5e) | 0.8225 / 0.5598 (fa01ce5e) | 0.8019 / 0.5442 |
| 40k | 0.8095 / 0.5538 (fa01ce5e) | 0.8085 / 0.5535 (fa01ce5e) | 0.7944 / 0.5440 |
