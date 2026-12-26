**10k stop** of `timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k_ab11_noema`: row 11 of the ablation, the FLAGS of [E+Lrep] `timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k` with one change: `--ema-tau 0`. 97 configs, GM-MASE / GM-CRPS. Lower is better.

The decodes: the Timestral decode with score.py of f2c21236 for this run, and with score.py of f2c21236 for the reference. The head: train_head.py of f2c21236, D2Z 15k. n/a: no score at this step.

| Context | Row 11 at 10k | [E+Lrep] at 10k |
|---|---|---|
| 32,768 | 1.2694 / 0.8600 | 0.8531 / 0.5836 |
| 8,192 | 1.2449 / 0.8480 | 0.8543 / 0.5841 |
| 1,024 | 1.2876 / 0.8720 | 0.9068 / 0.6173 |

Row 11 minus [E+Lrep] at the same context (32,768, 8,192 and 1,024). Noise thresholds: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Context | Score | Row | Reference | Diff | Verdict |
|---|---|---|---|---|---|
| 32,768 | GM-MASE | 1.2694 | 0.8531 | +0.4163 | worse |
| 32,768 | GM-CRPS | 0.8600 | 0.5836 | +0.2764 | worse |
| 8,192 | GM-MASE | 1.2449 | 0.8543 | +0.3906 | worse |
| 8,192 | GM-CRPS | 0.8480 | 0.5841 | +0.2639 | worse |
| 1,024 | GM-MASE | 1.2876 | 0.9068 | +0.3808 | worse |
| 1,024 | GM-CRPS | 0.8720 | 0.6173 | +0.2547 | worse |

The terms (GM-MASE / GM-CRPS):

| Run and context | short | medium | long |
|---|---|---|---|
| Row 11 at 10k, 32,768 | 1.3857 / 1.0026 | 1.1437 / 0.7269 | 1.1201 / 0.6807 |
| Row 11 at 10k, 8,192 | 1.3585 / 0.9888 | 1.1187 / 0.7177 | 1.1021 / 0.6700 |
| Row 11 at 10k, 1,024 | 1.3693 / 0.9945 | 1.1874 / 0.7531 | 1.1885 / 0.7155 |
| [E+Lrep] at 10k, 32,768 | 0.8737 / 0.6392 | 0.8207 / 0.5256 | 0.8331 / 0.5104 |
| [E+Lrep] at 10k, 8,192 | 0.8696 / 0.6374 | 0.8279 / 0.5281 | 0.8416 / 0.5140 |
| [E+Lrep] at 10k, 1,024 | 0.8818 / 0.6462 | 0.9311 / 0.5898 | 0.9503 / 0.5731 |
