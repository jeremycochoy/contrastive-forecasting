**40k stop** of `timestral_w8192_align_rep1c_cov_d2z80k` (the second stage: L_align with covariates, the shares of Timestral arm 3, D2Z over 80,000 steps, from the 80k save of the synthetic L_align run). Lower is better.

| Context | GM-MASE | GM-CRPS | short GM-MASE / GM-CRPS | medium GM-MASE / GM-CRPS | long GM-MASE / GM-CRPS | Head and score code |
|---|---|---|---|---|---|---|
| full (8,192) | 0.8085 | 0.5535 | 0.7872 / 0.5792 | 0.8215 / 0.5233 | 0.8534 / 0.5197 | fa01ce5e |
| 1,024 | 0.8512 | 0.5815 | 0.7958 / 0.5885 | 0.9154 / 0.5776 | 0.9441 / 0.5674 | fa01ce5e |

Against Timestral arm 3 (`synthetic8h_moirai_cov_32k`, card 25, context 8192) at 40k. Noise thresholds of our runs: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Score | Ours (full context) | Arm 3 | Diff (ours minus arm 3) |
|---|---|---|---|
| GM-MASE | 0.8085 | 0.7944 | +0.0141 (within noise) |
| GM-CRPS | 0.5535 | 0.5440 | +0.0095 (within noise) |

Full context curves (GM-MASE / GM-CRPS, with the code of our heads and scores):

| Stop | Ours | Arm 3 |
|---|---|---|
| 10k | 0.8109 / 0.5538 (fa01ce5e) | 0.8213 / 0.5642 |
| 20k | 0.8225 / 0.5598 (fa01ce5e) | 0.8019 / 0.5442 |
| 40k | 0.8085 / 0.5535 (fa01ce5e) | 0.7944 / 0.5440 |
