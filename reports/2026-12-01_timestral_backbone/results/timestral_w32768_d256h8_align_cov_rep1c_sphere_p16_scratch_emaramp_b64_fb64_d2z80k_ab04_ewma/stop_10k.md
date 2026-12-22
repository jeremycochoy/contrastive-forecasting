**10k stop** of `timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k_ab04_ewma`: row 4 of the ablation, the FLAGS of [E+Lrep] `timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k` with one change: `--norm ewma`. 97 configs, GM-MASE / GM-CRPS. Lower is better.

The decodes: the Timestral decode with score.py of f2c21236 for this run, and with score.py of f2c21236 for the reference. The head: train_head.py of f2c21236, D2Z 15k. n/a: no score at this step.

| Context | Row 4 at 10k | [E+Lrep] at 10k |
|---|---|---|
| 32,768 | 0.9071 / 0.6375 | 0.8531 / 0.5836 |
| 8,192 | 0.9070 / 0.6368 | 0.8543 / 0.5841 |
| 1,024 | 0.9397 / 0.6548 | 0.9068 / 0.6173 |

Row 4 minus [E+Lrep] at the same context (32,768, 8,192 and 1,024). Noise thresholds: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Context | Score | Row | Reference | Diff | Verdict |
|---|---|---|---|---|---|
| 32,768 | GM-MASE | 0.9071 | 0.8531 | +0.0540 | worse |
| 32,768 | GM-CRPS | 0.6375 | 0.5836 | +0.0539 | worse |
| 8,192 | GM-MASE | 0.9070 | 0.8543 | +0.0527 | worse |
| 8,192 | GM-CRPS | 0.6368 | 0.5841 | +0.0527 | worse |
| 1,024 | GM-MASE | 0.9397 | 0.9068 | +0.0329 | worse |
| 1,024 | GM-CRPS | 0.6548 | 0.6173 | +0.0375 | worse |

The terms (GM-MASE / GM-CRPS):

| Run and context | short | medium | long |
|---|---|---|---|
| Row 4 at 10k, 32,768 | 0.8775 / 0.6602 | 0.9660 / 0.6408 | 0.9289 / 0.5786 |
| Row 4 at 10k, 8,192 | 0.8772 / 0.6595 | 0.9662 / 0.6396 | 0.9293 / 0.5783 |
| Row 4 at 10k, 1,024 | 0.8944 / 0.6721 | 1.0177 / 0.6618 | 0.9877 / 0.6051 |
| [E+Lrep] at 10k, 32,768 | 0.8737 / 0.6392 | 0.8207 / 0.5256 | 0.8331 / 0.5104 |
| [E+Lrep] at 10k, 8,192 | 0.8696 / 0.6374 | 0.8279 / 0.5281 | 0.8416 / 0.5140 |
| [E+Lrep] at 10k, 1,024 | 0.8818 / 0.6462 | 0.9311 / 0.5898 | 0.9503 / 0.5731 |
