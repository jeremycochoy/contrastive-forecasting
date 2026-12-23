**20k stop** of `timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k_ab17_nosigreg`: row 17 of the ablation, the FLAGS of [E+Lrep] `timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k` with one change: `--sigreg-e 0 --sigreg-h 0`. 97 configs, GM-MASE / GM-CRPS. Lower is better.

The decodes: the Timestral decode with score.py of f2c21236 for this run, and with score.py of f2c21236 for the reference. The head: train_head.py of f2c21236, D2Z 15k. n/a: no score at this step.

| Context | Row 17 at 20k | [E+Lrep] at 20k |
|---|---|---|
| 32,768 | 0.7830 / 0.5387 | 0.7982 / 0.5511 |
| 8,192 | 0.7909 / 0.5444 | 0.8055 / 0.5571 |
| 1,024 | 0.8651 / 0.5901 | 0.8768 / 0.5962 |

Row 17 minus [E+Lrep] at the same context (32,768, 8,192 and 1,024). Noise thresholds: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Context | Score | Row | Reference | Diff | Verdict |
|---|---|---|---|---|---|
| 32,768 | GM-MASE | 0.7830 | 0.7982 | -0.0152 | within noise |
| 32,768 | GM-CRPS | 0.5387 | 0.5511 | -0.0124 | better |
| 8,192 | GM-MASE | 0.7909 | 0.8055 | -0.0146 | within noise |
| 8,192 | GM-CRPS | 0.5444 | 0.5571 | -0.0127 | better |
| 1,024 | GM-MASE | 0.8651 | 0.8768 | -0.0117 | within noise |
| 1,024 | GM-CRPS | 0.5901 | 0.5962 | -0.0061 | within noise |

The terms (GM-MASE / GM-CRPS):

| Run and context | short | medium | long |
|---|---|---|---|
| Row 17 at 20k, 32,768 | 0.8025 / 0.5869 | 0.7472 / 0.4850 | 0.7692 / 0.4780 |
| Row 17 at 20k, 8,192 | 0.8030 / 0.5874 | 0.7639 / 0.4958 | 0.7870 / 0.4899 |
| Row 17 at 20k, 1,024 | 0.8276 / 0.6060 | 0.9023 / 0.5762 | 0.9317 / 0.5636 |
| [E+Lrep] at 20k, 32,768 | 0.8103 / 0.5937 | 0.7761 / 0.5063 | 0.7893 / 0.4937 |
| [E+Lrep] at 20k, 8,192 | 0.8098 / 0.5942 | 0.7891 / 0.5161 | 0.8110 / 0.5081 |
| [E+Lrep] at 20k, 1,024 | 0.8348 / 0.6105 | 0.9278 / 0.5862 | 0.9420 / 0.5696 |

The full-context GM-MASE / GM-CRPS of the other scored stops of Row 17: 10k 0.8076 / 0.5672, 40k 0.7781 / 0.5356, 80k 0.7695 / 0.5440.
