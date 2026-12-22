**10k stop** of `timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k_ab00_seed2`: row 0 of the ablation, the FLAGS of [E+Lrep] `timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k` with one change: `--seed 2`. 97 configs, GM-MASE / GM-CRPS. Lower is better.

The decodes: the Timestral decode with score.py of f2c21236 for this run, and with score.py of f2c21236 for the reference. The head: train_head.py of f2c21236, D2Z 15k. n/a: no score at this step.

| Context | Row 0 at 10k | [E+Lrep] at 10k |
|---|---|---|
| 32,768 | 0.8597 / 0.5797 | 0.8531 / 0.5836 |
| 8,192 | 0.8608 / 0.5798 | 0.8543 / 0.5841 |
| 1,024 | 0.9202 / 0.6202 | 0.9068 / 0.6173 |

Row 0 minus [E+Lrep] at the same context (32,768, 8,192 and 1,024). Noise thresholds: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Context | Score | Row | Reference | Diff | Verdict |
|---|---|---|---|---|---|
| 32,768 | GM-MASE | 0.8597 | 0.8531 | +0.0066 | within noise |
| 32,768 | GM-CRPS | 0.5797 | 0.5836 | -0.0039 | within noise |
| 8,192 | GM-MASE | 0.8608 | 0.8543 | +0.0065 | within noise |
| 8,192 | GM-CRPS | 0.5798 | 0.5841 | -0.0043 | within noise |
| 1,024 | GM-MASE | 0.9202 | 0.9068 | +0.0134 | within noise |
| 1,024 | GM-CRPS | 0.6202 | 0.6173 | +0.0029 | within noise |

The terms (GM-MASE / GM-CRPS):

| Run and context | short | medium | long |
|---|---|---|---|
| Row 0 at 10k, 32,768 | 0.8813 / 0.6330 | 0.8253 / 0.5223 | 0.8391 / 0.5109 |
| Row 0 at 10k, 8,192 | 0.8782 / 0.6303 | 0.8294 / 0.5244 | 0.8477 / 0.5149 |
| Row 0 at 10k, 1,024 | 0.8913 / 0.6407 | 0.9452 / 0.5996 | 0.9742 / 0.5890 |
| [E+Lrep] at 10k, 32,768 | 0.8737 / 0.6392 | 0.8207 / 0.5256 | 0.8331 / 0.5104 |
| [E+Lrep] at 10k, 8,192 | 0.8696 / 0.6374 | 0.8279 / 0.5281 | 0.8416 / 0.5140 |
| [E+Lrep] at 10k, 1,024 | 0.8818 / 0.6462 | 0.9311 / 0.5898 | 0.9503 / 0.5731 |
