**10k stop** of `timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k_ab13_nosigregh`: row 13 of the ablation, the FLAGS of [E+Lrep] `timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k` with one change: `--sigreg-h 0`. 97 configs, GM-MASE / GM-CRPS. Lower is better.

The decodes: the Timestral decode with score.py of f2c21236 for this run, and with score.py of f2c21236 for the reference. The head: train_head.py of f2c21236, D2Z 15k. n/a: no score at this step.

| Context | Row 13 at 10k | [E+Lrep] at 10k |
|---|---|---|
| 32,768 | 0.8291 / 0.5743 | 0.8531 / 0.5836 |
| 8,192 | 0.8326 / 0.5754 | 0.8543 / 0.5841 |
| 1,024 | 0.8950 / 0.6161 | 0.9068 / 0.6173 |

Row 13 minus [E+Lrep] at the same context (32,768, 8,192 and 1,024). Noise thresholds: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Context | Score | Row | Reference | Diff | Verdict |
|---|---|---|---|---|---|
| 32,768 | GM-MASE | 0.8291 | 0.8531 | -0.0240 | better |
| 32,768 | GM-CRPS | 0.5743 | 0.5836 | -0.0093 | within noise |
| 8,192 | GM-MASE | 0.8326 | 0.8543 | -0.0217 | better |
| 8,192 | GM-CRPS | 0.5754 | 0.5841 | -0.0087 | within noise |
| 1,024 | GM-MASE | 0.8950 | 0.9068 | -0.0118 | within noise |
| 1,024 | GM-CRPS | 0.6161 | 0.6173 | -0.0012 | within noise |

The terms (GM-MASE / GM-CRPS):

| Run and context | short | medium | long |
|---|---|---|---|
| Row 13 at 10k, 32,768 | 0.8435 / 0.6329 | 0.8017 / 0.5126 | 0.8197 / 0.4989 |
| Row 13 at 10k, 8,192 | 0.8407 / 0.6310 | 0.8109 / 0.5155 | 0.8334 / 0.5044 |
| Row 13 at 10k, 1,024 | 0.8686 / 0.6493 | 0.9130 / 0.5793 | 0.9491 / 0.5713 |
| [E+Lrep] at 10k, 32,768 | 0.8737 / 0.6392 | 0.8207 / 0.5256 | 0.8331 / 0.5104 |
| [E+Lrep] at 10k, 8,192 | 0.8696 / 0.6374 | 0.8279 / 0.5281 | 0.8416 / 0.5140 |
| [E+Lrep] at 10k, 1,024 | 0.8818 / 0.6462 | 0.9311 / 0.5898 | 0.9503 / 0.5731 |
