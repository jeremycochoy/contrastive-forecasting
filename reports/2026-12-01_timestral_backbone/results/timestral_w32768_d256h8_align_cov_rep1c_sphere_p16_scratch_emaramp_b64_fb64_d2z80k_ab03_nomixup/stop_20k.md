**20k stop** of `timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k_ab03_nomixup`: row 3 of the ablation, the FLAGS of [E+Lrep] `timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k` with one change: `--mixup-p 0`. 97 configs, GM-MASE / GM-CRPS. Lower is better.

The decodes: the Timestral decode with score.py of f2c21236 for this run, and with score.py of f2c21236 for the reference. The head: train_head.py of f2c21236, D2Z 15k. n/a: no score at this step.

| Context | Row 3 at 20k | [E+Lrep] at 20k |
|---|---|---|
| 32,768 | 0.8123 / 0.5468 | 0.7982 / 0.5511 |
| 8,192 | 0.8162 / 0.5506 | 0.8055 / 0.5571 |
| 1,024 | 0.8773 / 0.5948 | 0.8768 / 0.5962 |

Row 3 minus [E+Lrep] at the same context (32,768, 8,192 and 1,024). Noise thresholds: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Context | Score | Row | Reference | Diff | Verdict |
|---|---|---|---|---|---|
| 32,768 | GM-MASE | 0.8123 | 0.7982 | +0.0141 | within noise |
| 32,768 | GM-CRPS | 0.5468 | 0.5511 | -0.0043 | within noise |
| 8,192 | GM-MASE | 0.8162 | 0.8055 | +0.0107 | within noise |
| 8,192 | GM-CRPS | 0.5506 | 0.5571 | -0.0065 | within noise |
| 1,024 | GM-MASE | 0.8773 | 0.8768 | +0.0005 | within noise |
| 1,024 | GM-CRPS | 0.5948 | 0.5962 | -0.0014 | within noise |

The terms (GM-MASE / GM-CRPS):

| Run and context | short | medium | long |
|---|---|---|---|
| Row 3 at 20k, 32,768 | 0.8238 / 0.5928 | 0.7919 / 0.4979 | 0.8033 / 0.4859 |
| Row 3 at 20k, 8,192 | 0.8197 / 0.5907 | 0.7977 / 0.5043 | 0.8260 / 0.4998 |
| Row 3 at 20k, 1,024 | 0.8375 / 0.6094 | 0.9182 / 0.5838 | 0.9467 / 0.5686 |
| [E+Lrep] at 20k, 32,768 | 0.8103 / 0.5937 | 0.7761 / 0.5063 | 0.7893 / 0.4937 |
| [E+Lrep] at 20k, 8,192 | 0.8098 / 0.5942 | 0.7891 / 0.5161 | 0.8110 / 0.5081 |
| [E+Lrep] at 20k, 1,024 | 0.8348 / 0.6105 | 0.9278 / 0.5862 | 0.9420 / 0.5696 |

The full-context GM-MASE / GM-CRPS of the other scored stops of Row 3: 10k 0.8513 / 0.5756, 40k 0.7972 / 0.5516, 80k 0.8090 / 0.5585.
