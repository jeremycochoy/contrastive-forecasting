**20k stop** of `timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k_ab02_nocrossfade`: row 2 of the ablation, the FLAGS of [E+Lrep] `timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k` with one change: `--crossfade-ratio 0`. 97 configs, GM-MASE / GM-CRPS. Lower is better.

The decodes: the Timestral decode with score.py of f2c21236 for this run, and with score.py of f2c21236 for the reference. The head: train_head.py of f2c21236, D2Z 15k. n/a: no score at this step.

| Context | Row 2 at 20k | [E+Lrep] at 20k |
|---|---|---|
| 32,768 | 0.8021 / 0.5509 | 0.7982 / 0.5511 |
| 8,192 | 0.8067 / 0.5538 | 0.8055 / 0.5571 |
| 1,024 | 0.8733 / 0.5947 | 0.8768 / 0.5962 |

Row 2 minus [E+Lrep] at the same context (32,768, 8,192 and 1,024). Noise thresholds: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Context | Score | Row | Reference | Diff | Verdict |
|---|---|---|---|---|---|
| 32,768 | GM-MASE | 0.8021 | 0.7982 | +0.0039 | within noise |
| 32,768 | GM-CRPS | 0.5509 | 0.5511 | -0.0002 | within noise |
| 8,192 | GM-MASE | 0.8067 | 0.8055 | +0.0012 | within noise |
| 8,192 | GM-CRPS | 0.5538 | 0.5571 | -0.0033 | within noise |
| 1,024 | GM-MASE | 0.8733 | 0.8768 | -0.0035 | within noise |
| 1,024 | GM-CRPS | 0.5947 | 0.5962 | -0.0015 | within noise |

The terms (GM-MASE / GM-CRPS):

| Run and context | short | medium | long |
|---|---|---|---|
| Row 2 at 20k, 32,768 | 0.8072 / 0.5943 | 0.7886 / 0.5040 | 0.8026 / 0.4937 |
| Row 2 at 20k, 8,192 | 0.8061 / 0.5936 | 0.7968 / 0.5081 | 0.8181 / 0.5032 |
| Row 2 at 20k, 1,024 | 0.8310 / 0.6121 | 0.9212 / 0.5816 | 0.9427 / 0.5640 |
| [E+Lrep] at 20k, 32,768 | 0.8103 / 0.5937 | 0.7761 / 0.5063 | 0.7893 / 0.4937 |
| [E+Lrep] at 20k, 8,192 | 0.8098 / 0.5942 | 0.7891 / 0.5161 | 0.8110 / 0.5081 |
| [E+Lrep] at 20k, 1,024 | 0.8348 / 0.6105 | 0.9278 / 0.5862 | 0.9420 / 0.5696 |

The full-context GM-MASE / GM-CRPS of the other scored stops of Row 2: 10k 0.8461 / 0.5770, 40k 0.8098 / 0.5539, 80k 0.7863 / 0.5419.
