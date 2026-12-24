**10k stop** of `timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k_ab09_dropkey01`: row 9 of the ablation, the FLAGS of [E+Lrep] `timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k` with one change: `--dropkey 0.1`. 97 configs, GM-MASE / GM-CRPS. Lower is better.

The decodes: the Timestral decode with score.py of f2c21236 for this run, and with score.py of f2c21236 for the reference. The head: train_head.py of f2c21236, D2Z 15k. n/a: no score at this step.

| Context | Row 9 at 10k | [E+Lrep] at 10k |
|---|---|---|
| 32,768 | 0.8338 / 0.5707 | 0.8531 / 0.5836 |
| 8,192 | 0.8345 / 0.5702 | 0.8543 / 0.5841 |
| 1,024 | 0.8977 / 0.6079 | 0.9068 / 0.6173 |

Row 9 minus [E+Lrep] at the same context (32,768, 8,192 and 1,024). Noise thresholds: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Context | Score | Row | Reference | Diff | Verdict |
|---|---|---|---|---|---|
| 32,768 | GM-MASE | 0.8338 | 0.8531 | -0.0193 | better |
| 32,768 | GM-CRPS | 0.5707 | 0.5836 | -0.0129 | better |
| 8,192 | GM-MASE | 0.8345 | 0.8543 | -0.0198 | better |
| 8,192 | GM-CRPS | 0.5702 | 0.5841 | -0.0139 | better |
| 1,024 | GM-MASE | 0.8977 | 0.9068 | -0.0091 | within noise |
| 1,024 | GM-CRPS | 0.6079 | 0.6173 | -0.0094 | within noise |

The terms (GM-MASE / GM-CRPS):

| Run and context | short | medium | long |
|---|---|---|---|
| Row 9 at 10k, 32,768 | 0.8516 / 0.6216 | 0.8048 / 0.5177 | 0.8172 / 0.5031 |
| Row 9 at 10k, 8,192 | 0.8476 / 0.6181 | 0.8096 / 0.5186 | 0.8256 / 0.5075 |
| Row 9 at 10k, 1,024 | 0.8770 / 0.6348 | 0.9155 / 0.5830 | 0.9360 / 0.5658 |
| [E+Lrep] at 10k, 32,768 | 0.8737 / 0.6392 | 0.8207 / 0.5256 | 0.8331 / 0.5104 |
| [E+Lrep] at 10k, 8,192 | 0.8696 / 0.6374 | 0.8279 / 0.5281 | 0.8416 / 0.5140 |
| [E+Lrep] at 10k, 1,024 | 0.8818 / 0.6462 | 0.9311 / 0.5898 | 0.9503 / 0.5731 |
