**20k stop** of `timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k_ab09_dropkey01`: row 9 of the ablation, the FLAGS of [E+Lrep] `timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k` with one change: `--dropkey 0.1`. 97 configs, GM-MASE / GM-CRPS. Lower is better.

The decodes: the Timestral decode with score.py of f2c21236 for this run, and with score.py of f2c21236 for the reference. The head: train_head.py of f2c21236, D2Z 15k. n/a: no score at this step.

| Context | Row 9 at 20k | [E+Lrep] at 20k |
|---|---|---|
| 32,768 | 0.7981 / 0.5459 | 0.7982 / 0.5511 |
| 8,192 | 0.8046 / 0.5518 | 0.8055 / 0.5571 |
| 1,024 | 0.8765 / 0.5947 | 0.8768 / 0.5962 |

Row 9 minus [E+Lrep] at the same context (32,768, 8,192 and 1,024). Noise thresholds: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Context | Score | Row | Reference | Diff | Verdict |
|---|---|---|---|---|---|
| 32,768 | GM-MASE | 0.7981 | 0.7982 | -0.0001 | within noise |
| 32,768 | GM-CRPS | 0.5459 | 0.5511 | -0.0052 | within noise |
| 8,192 | GM-MASE | 0.8046 | 0.8055 | -0.0009 | within noise |
| 8,192 | GM-CRPS | 0.5518 | 0.5571 | -0.0053 | within noise |
| 1,024 | GM-MASE | 0.8765 | 0.8768 | -0.0003 | within noise |
| 1,024 | GM-CRPS | 0.5947 | 0.5962 | -0.0015 | within noise |

The terms (GM-MASE / GM-CRPS):

| Run and context | short | medium | long |
|---|---|---|---|
| Row 9 at 20k, 32,768 | 0.8122 / 0.5928 | 0.7740 / 0.4976 | 0.7858 / 0.4827 |
| Row 9 at 20k, 8,192 | 0.8099 / 0.5932 | 0.7869 / 0.5061 | 0.8085 / 0.4976 |
| Row 9 at 20k, 1,024 | 0.8376 / 0.6124 | 0.9194 / 0.5792 | 0.9411 / 0.5655 |
| [E+Lrep] at 20k, 32,768 | 0.8103 / 0.5937 | 0.7761 / 0.5063 | 0.7893 / 0.4937 |
| [E+Lrep] at 20k, 8,192 | 0.8098 / 0.5942 | 0.7891 / 0.5161 | 0.8110 / 0.5081 |
| [E+Lrep] at 20k, 1,024 | 0.8348 / 0.6105 | 0.9278 / 0.5862 | 0.9420 / 0.5696 |

The full-context GM-MASE / GM-CRPS of the other scored stops of Row 9: 10k 0.8338 / 0.5707, 40k 0.8010 / 0.5502, 80k 0.7917 / 0.5407.
