**10k stop** of `timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k_ab10_dropout01`: row 10 of the ablation, the FLAGS of [E+Lrep] `timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k` with one change: `--dropout 0.1`. 97 configs, GM-MASE / GM-CRPS. Lower is better.

The decodes: the Timestral decode with score.py of df669ea0 for this run, and with score.py of f2c21236 for the reference. The head: train_head.py of f2c21236, D2Z 15k. n/a: no score at this step.

| Context | Row 10 at 10k | [E+Lrep] at 10k |
|---|---|---|
| 32,768 | 0.8338 / 0.5675 | 0.8531 / 0.5836 |
| 8,192 | 0.8348 / 0.5688 | 0.8543 / 0.5841 |
| 1,024 | 0.9012 / 0.6083 | 0.9068 / 0.6173 |

Row 10 minus [E+Lrep] at the same context (32,768, 8,192 and 1,024). Noise thresholds: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Context | Score | Row | Reference | Diff | Verdict |
|---|---|---|---|---|---|
| 32,768 | GM-MASE | 0.8338 | 0.8531 | -0.0193 | better |
| 32,768 | GM-CRPS | 0.5675 | 0.5836 | -0.0161 | better |
| 8,192 | GM-MASE | 0.8348 | 0.8543 | -0.0195 | better |
| 8,192 | GM-CRPS | 0.5688 | 0.5841 | -0.0153 | better |
| 1,024 | GM-MASE | 0.9012 | 0.9068 | -0.0056 | within noise |
| 1,024 | GM-CRPS | 0.6083 | 0.6173 | -0.0090 | within noise |

The terms (GM-MASE / GM-CRPS):

| Run and context | short | medium | long |
|---|---|---|---|
| Row 10 at 10k, 32,768 | 0.8497 / 0.6180 | 0.8078 / 0.5163 | 0.8191 / 0.4990 |
| Row 10 at 10k, 8,192 | 0.8456 / 0.6166 | 0.8133 / 0.5191 | 0.8284 / 0.5045 |
| Row 10 at 10k, 1,024 | 0.8704 / 0.6300 | 0.9332 / 0.5908 | 0.9534 / 0.5717 |
| [E+Lrep] at 10k, 32,768 | 0.8737 / 0.6392 | 0.8207 / 0.5256 | 0.8331 / 0.5104 |
| [E+Lrep] at 10k, 8,192 | 0.8696 / 0.6374 | 0.8279 / 0.5281 | 0.8416 / 0.5140 |
| [E+Lrep] at 10k, 1,024 | 0.8818 / 0.6462 | 0.9311 / 0.5898 | 0.9503 / 0.5731 |
