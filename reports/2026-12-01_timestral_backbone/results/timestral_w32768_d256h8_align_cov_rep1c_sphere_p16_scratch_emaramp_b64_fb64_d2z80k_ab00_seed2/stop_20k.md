**20k stop** of `timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k_ab00_seed2`: row 0 of the ablation, the FLAGS of [E+Lrep] `timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k` with one change: `--seed 2`. 97 configs, GM-MASE / GM-CRPS. Lower is better.

The decodes: the Timestral decode with score.py of f2c21236 for this run, and with score.py of f2c21236 for the reference. The head: train_head.py of f2c21236, D2Z 15k. n/a: no score at this step.

| Context | Row 0 at 20k | [E+Lrep] at 20k |
|---|---|---|
| 32,768 | 0.8142 / 0.5530 | 0.7982 / 0.5511 |
| 8,192 | 0.8192 / 0.5564 | 0.8055 / 0.5571 |
| 1,024 | 0.8776 / 0.5957 | 0.8768 / 0.5962 |

Row 0 minus [E+Lrep] at the same context (32,768, 8,192 and 1,024). Noise thresholds: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Context | Score | Row | Reference | Diff | Verdict |
|---|---|---|---|---|---|
| 32,768 | GM-MASE | 0.8142 | 0.7982 | +0.0160 | within noise |
| 32,768 | GM-CRPS | 0.5530 | 0.5511 | +0.0019 | within noise |
| 8,192 | GM-MASE | 0.8192 | 0.8055 | +0.0137 | within noise |
| 8,192 | GM-CRPS | 0.5564 | 0.5571 | -0.0007 | within noise |
| 1,024 | GM-MASE | 0.8776 | 0.8768 | +0.0008 | within noise |
| 1,024 | GM-CRPS | 0.5957 | 0.5962 | -0.0005 | within noise |

The terms (GM-MASE / GM-CRPS):

| Run and context | short | medium | long |
|---|---|---|---|
| Row 0 at 20k, 32,768 | 0.8234 / 0.5984 | 0.7947 / 0.5032 | 0.8099 / 0.4941 |
| Row 0 at 20k, 8,192 | 0.8232 / 0.5982 | 0.8042 / 0.5094 | 0.8240 / 0.5027 |
| Row 0 at 20k, 1,024 | 0.8411 / 0.6148 | 0.9124 / 0.5770 | 0.9437 / 0.5661 |
| [E+Lrep] at 20k, 32,768 | 0.8103 / 0.5937 | 0.7761 / 0.5063 | 0.7893 / 0.4937 |
| [E+Lrep] at 20k, 8,192 | 0.8098 / 0.5942 | 0.7891 / 0.5161 | 0.8110 / 0.5081 |
| [E+Lrep] at 20k, 1,024 | 0.8348 / 0.6105 | 0.9278 / 0.5862 | 0.9420 / 0.5696 |

The full-context GM-MASE / GM-CRPS of the other scored stops of Row 0: 10k 0.8597 / 0.5797, 40k 0.8037 / 0.5617, 80k 0.7956 / 0.5509.
