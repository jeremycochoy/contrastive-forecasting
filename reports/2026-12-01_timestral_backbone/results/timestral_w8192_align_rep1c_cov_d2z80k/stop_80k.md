**80k stop** of `timestral_w8192_align_rep1c_cov_d2z80k` (the second stage: L_align with covariates, the shares of Timestral arm 3, D2Z over 80,000 steps, from the 80k save of the synthetic L_align run). Lower is better.

| Context | GM-MASE | GM-CRPS | short GM-MASE / GM-CRPS | medium GM-MASE / GM-CRPS | long GM-MASE / GM-CRPS | Head and score code |
|---|---|---|---|---|---|---|
| full (8,192) | 0.8277 | 0.5656 | 0.8002 / 0.5909 | 0.8557 / 0.5370 | 0.8744 / 0.5311 | 04a7ce72 |
| 1,024 | 0.8544 | 0.5835 | 0.8040 / 0.5957 | 0.9095 / 0.5726 | 0.9411 / 0.5634 | 04a7ce72 |

Against Timestral arm 3 (`synthetic8h_moirai_cov_32k`, card 25, context 8192) at 80k. Noise thresholds of our runs: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Score | Ours (full context) | Arm 3 | Diff (ours minus arm 3) |
|---|---|---|---|
| GM-MASE | 0.8277 | 0.7675 | +0.0602 (worse) |
| GM-CRPS | 0.5656 | 0.5282 | +0.0374 (worse) |

Full context curves (GM-MASE / GM-CRPS, with the code of our heads and scores):

| Stop | Ours | Arm 3 |
|---|---|---|
| 10k | 0.8109 / 0.5538 (fa01ce5e) | 0.8213 / 0.5642 |
| 20k | 0.8225 / 0.5598 (fa01ce5e) | 0.8019 / 0.5442 |
| 40k | 0.8085 / 0.5535 (fa01ce5e) | 0.7944 / 0.5440 |
| 60k | 0.8211 / 0.5640 (04a7ce72) | 0.7760 / 0.5325 |
| 80k | 0.8277 / 0.5656 (04a7ce72) | 0.7675 / 0.5282 |
