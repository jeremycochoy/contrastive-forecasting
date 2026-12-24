**10k stop** of `timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k_ab08_noconv`: row 8 of the ablation, the FLAGS of [E+Lrep] `timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k` with one change: `--conv-kernel 0`. 97 configs, GM-MASE / GM-CRPS. Lower is better.

The decodes: the Timestral decode with score.py of f2c21236 for this run, and with score.py of f2c21236 for the reference. The head: train_head.py of f2c21236, D2Z 15k. n/a: no score at this step.

| Context | Row 8 at 10k | [E+Lrep] at 10k |
|---|---|---|
| 32,768 | 0.8413 / 0.5699 | 0.8531 / 0.5836 |
| 8,192 | 0.8432 / 0.5691 | 0.8543 / 0.5841 |
| 1,024 | 0.9001 / 0.6088 | 0.9068 / 0.6173 |

Row 8 minus [E+Lrep] at the same context (32,768, 8,192 and 1,024). Noise thresholds: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Context | Score | Row | Reference | Diff | Verdict |
|---|---|---|---|---|---|
| 32,768 | GM-MASE | 0.8413 | 0.8531 | -0.0118 | within noise |
| 32,768 | GM-CRPS | 0.5699 | 0.5836 | -0.0137 | better |
| 8,192 | GM-MASE | 0.8432 | 0.8543 | -0.0111 | within noise |
| 8,192 | GM-CRPS | 0.5691 | 0.5841 | -0.0150 | better |
| 1,024 | GM-MASE | 0.9001 | 0.9068 | -0.0067 | within noise |
| 1,024 | GM-CRPS | 0.6088 | 0.6173 | -0.0085 | within noise |

The terms (GM-MASE / GM-CRPS):

| Run and context | short | medium | long |
|---|---|---|---|
| Row 8 at 10k, 32,768 | 0.8633 / 0.6262 | 0.8110 / 0.5122 | 0.8157 / 0.4954 |
| Row 8 at 10k, 8,192 | 0.8563 / 0.6214 | 0.8202 / 0.5138 | 0.8326 / 0.5007 |
| Row 8 at 10k, 1,024 | 0.8730 / 0.6358 | 0.9245 / 0.5839 | 0.9495 / 0.5664 |
| [E+Lrep] at 10k, 32,768 | 0.8737 / 0.6392 | 0.8207 / 0.5256 | 0.8331 / 0.5104 |
| [E+Lrep] at 10k, 8,192 | 0.8696 / 0.6374 | 0.8279 / 0.5281 | 0.8416 / 0.5140 |
| [E+Lrep] at 10k, 1,024 | 0.8818 / 0.6462 | 0.9311 / 0.5898 | 0.9503 / 0.5731 |
