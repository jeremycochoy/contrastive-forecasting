**10k stop** of `timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k_ab17_nosigreg`: row 17 of the ablation, the FLAGS of [E+Lrep] `timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k` with one change: `--sigreg-e 0 --sigreg-h 0`. 97 configs, GM-MASE / GM-CRPS. Lower is better.

The decodes: the Timestral decode with score.py of f2c21236 for this run, and with score.py of f2c21236 for the reference. The head: train_head.py of f2c21236, D2Z 15k. n/a: no score at this step.

| Context | Row 17 at 10k | [E+Lrep] at 10k |
|---|---|---|
| 32,768 | 0.8076 / 0.5672 | 0.8531 / 0.5836 |
| 8,192 | 0.8096 / 0.5684 | 0.8543 / 0.5841 |
| 1,024 | 0.8894 / 0.6142 | 0.9068 / 0.6173 |

Row 17 minus [E+Lrep] at the same context (32,768, 8,192 and 1,024). Noise thresholds: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Context | Score | Row | Reference | Diff | Verdict |
|---|---|---|---|---|---|
| 32,768 | GM-MASE | 0.8076 | 0.8531 | -0.0455 | better |
| 32,768 | GM-CRPS | 0.5672 | 0.5836 | -0.0164 | better |
| 8,192 | GM-MASE | 0.8096 | 0.8543 | -0.0447 | better |
| 8,192 | GM-CRPS | 0.5684 | 0.5841 | -0.0157 | better |
| 1,024 | GM-MASE | 0.8894 | 0.9068 | -0.0174 | within noise |
| 1,024 | GM-CRPS | 0.6142 | 0.6173 | -0.0031 | within noise |

The terms (GM-MASE / GM-CRPS):

| Run and context | short | medium | long |
|---|---|---|---|
| Row 17 at 10k, 32,768 | 0.8261 / 0.6243 | 0.7746 / 0.5069 | 0.7937 / 0.4936 |
| Row 17 at 10k, 8,192 | 0.8223 / 0.6224 | 0.7798 / 0.5085 | 0.8069 / 0.5009 |
| Row 17 at 10k, 1,024 | 0.8558 / 0.6414 | 0.9189 / 0.5853 | 0.9523 / 0.5755 |
| [E+Lrep] at 10k, 32,768 | 0.8737 / 0.6392 | 0.8207 / 0.5256 | 0.8331 / 0.5104 |
| [E+Lrep] at 10k, 8,192 | 0.8696 / 0.6374 | 0.8279 / 0.5281 | 0.8416 / 0.5140 |
| [E+Lrep] at 10k, 1,024 | 0.8818 / 0.6462 | 0.9311 / 0.5898 | 0.9503 / 0.5731 |
