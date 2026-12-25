**20k stop** of `timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k_ab18_emaconst`: row 18 of the ablation, the FLAGS of [E+Lrep] `timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k` with one change: `--ema-schedule constant`. 97 configs, GM-MASE / GM-CRPS. Lower is better.

The decodes: the Timestral decode with score.py of f2c21236 for this run, and with score.py of f2c21236 for the reference. The head: train_head.py of f2c21236, D2Z 15k. n/a: no score at this step.

| Context | Row 18 at 20k | [E+Lrep] at 20k |
|---|---|---|
| 32,768 | 0.8026 / 0.5467 | 0.7982 / 0.5511 |
| 8,192 | 0.8104 / 0.5526 | 0.8055 / 0.5571 |
| 1,024 | 0.8792 / 0.5980 | 0.8768 / 0.5962 |

Row 18 minus [E+Lrep] at the same context (32,768, 8,192 and 1,024). Noise thresholds: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Context | Score | Row | Reference | Diff | Verdict |
|---|---|---|---|---|---|
| 32,768 | GM-MASE | 0.8026 | 0.7982 | +0.0044 | within noise |
| 32,768 | GM-CRPS | 0.5467 | 0.5511 | -0.0044 | within noise |
| 8,192 | GM-MASE | 0.8104 | 0.8055 | +0.0049 | within noise |
| 8,192 | GM-CRPS | 0.5526 | 0.5571 | -0.0045 | within noise |
| 1,024 | GM-MASE | 0.8792 | 0.8768 | +0.0024 | within noise |
| 1,024 | GM-CRPS | 0.5980 | 0.5962 | +0.0018 | within noise |

The terms (GM-MASE / GM-CRPS):

| Run and context | short | medium | long |
|---|---|---|---|
| Row 18 at 20k, 32,768 | 0.8056 / 0.5882 | 0.7950 / 0.5047 | 0.8023 / 0.4890 |
| Row 18 at 20k, 8,192 | 0.8048 / 0.5890 | 0.8085 / 0.5125 | 0.8269 / 0.5044 |
| Row 18 at 20k, 1,024 | 0.8291 / 0.6062 | 0.9409 / 0.5964 | 0.9581 / 0.5785 |
| [E+Lrep] at 20k, 32,768 | 0.8103 / 0.5937 | 0.7761 / 0.5063 | 0.7893 / 0.4937 |
| [E+Lrep] at 20k, 8,192 | 0.8098 / 0.5942 | 0.7891 / 0.5161 | 0.8110 / 0.5081 |
| [E+Lrep] at 20k, 1,024 | 0.8348 / 0.6105 | 0.9278 / 0.5862 | 0.9420 / 0.5696 |

The full-context GM-MASE / GM-CRPS of the other scored stops of Row 18: 10k 0.8513 / 0.5930, 40k 0.7922 / 0.5468, 80k 0.7758 / 0.5420.
