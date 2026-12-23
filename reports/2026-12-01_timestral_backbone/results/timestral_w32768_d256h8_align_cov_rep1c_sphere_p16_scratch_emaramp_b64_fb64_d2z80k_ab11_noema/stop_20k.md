**20k stop** of `timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k_ab11_noema`: row 11 of the ablation, the FLAGS of [E+Lrep] `timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k` with one change: `--ema-tau 0`. 97 configs, GM-MASE / GM-CRPS. Lower is better.

The decodes: the Timestral decode with score.py of f2c21236 for this run, and with score.py of f2c21236 for the reference. The head: train_head.py of f2c21236, D2Z 15k. n/a: no score at this step.

| Context | Row 11 at 20k | [E+Lrep] at 20k |
|---|---|---|
| 32,768 | 1.8004 / 1.2143 | 0.7982 / 0.5511 |
| 8,192 | 1.7084 / 1.1554 | 0.8055 / 0.5571 |
| 1,024 | 1.5718 / 1.0605 | 0.8768 / 0.5962 |

Row 11 minus [E+Lrep] at the same context (32,768, 8,192 and 1,024). Noise thresholds: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Context | Score | Row | Reference | Diff | Verdict |
|---|---|---|---|---|---|
| 32,768 | GM-MASE | 1.8004 | 0.7982 | +1.0022 | worse |
| 32,768 | GM-CRPS | 1.2143 | 0.5511 | +0.6632 | worse |
| 8,192 | GM-MASE | 1.7084 | 0.8055 | +0.9029 | worse |
| 8,192 | GM-CRPS | 1.1554 | 0.5571 | +0.5983 | worse |
| 1,024 | GM-MASE | 1.5718 | 0.8768 | +0.6950 | worse |
| 1,024 | GM-CRPS | 1.0605 | 0.5962 | +0.4643 | worse |

The terms (GM-MASE / GM-CRPS):

| Run and context | short | medium | long |
|---|---|---|---|
| Row 11 at 20k, 32,768 | 1.8485 / 1.3447 | 1.7621 / 1.1154 | 1.7168 / 1.0120 |
| Row 11 at 20k, 8,192 | 1.7770 / 1.2956 | 1.6468 / 1.0443 | 1.5987 / 0.9468 |
| Row 11 at 20k, 1,024 | 1.6595 / 1.1990 | 1.4695 / 0.9335 | 1.4583 / 0.8736 |
| [E+Lrep] at 20k, 32,768 | 0.8103 / 0.5937 | 0.7761 / 0.5063 | 0.7893 / 0.4937 |
| [E+Lrep] at 20k, 8,192 | 0.8098 / 0.5942 | 0.7891 / 0.5161 | 0.8110 / 0.5081 |
| [E+Lrep] at 20k, 1,024 | 0.8348 / 0.6105 | 0.9278 / 0.5862 | 0.9420 / 0.5696 |

The full-context GM-MASE / GM-CRPS of the other scored stops of Row 11: 10k 1.2694 / 0.8600, 40k 1.7928 / 1.2083, 80k 1.7475 / 1.1749.
