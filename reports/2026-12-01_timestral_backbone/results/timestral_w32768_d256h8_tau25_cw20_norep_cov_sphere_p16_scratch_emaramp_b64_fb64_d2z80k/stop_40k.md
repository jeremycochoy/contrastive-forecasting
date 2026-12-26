**40k stop** of `timestral_w32768_d256h8_tau25_cw20_norep_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k`: [BN] (an extra head job of the shared queue), the FLAGS of blue with the sphere `timestral_w32768_d256h8_tau25_cw20_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k` with one change: `--representation-pair false`. 97 configs, GM-MASE / GM-CRPS. Lower is better.

The decodes: the Timestral decode with score.py of f2c21236 for this run, and with score.py of f2c21236 for the reference. The head: train_head.py of f2c21236, D2Z 15k. n/a: no score at this step.

| Context | [BN] at 40k | blue with the sphere at 40k |
|---|---|---|
| 32,768 | 0.7834 / 0.5466 | 0.7766 / 0.5417 |
| 8,192 | 0.7885 / 0.5515 | 0.7833 / 0.5465 |
| 1,024 | 0.8541 / 0.5852 | 0.8619 / 0.5924 |

[BN] minus blue with the sphere at the same context (32,768, 8,192 and 1,024). Noise thresholds: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Context | Score | Row | Reference | Diff | Verdict |
|---|---|---|---|---|---|
| 32,768 | GM-MASE | 0.7834 | 0.7766 | +0.0068 | within noise |
| 32,768 | GM-CRPS | 0.5466 | 0.5417 | +0.0049 | within noise |
| 8,192 | GM-MASE | 0.7885 | 0.7833 | +0.0052 | within noise |
| 8,192 | GM-CRPS | 0.5515 | 0.5465 | +0.0050 | within noise |
| 1,024 | GM-MASE | 0.8541 | 0.8619 | -0.0078 | within noise |
| 1,024 | GM-CRPS | 0.5852 | 0.5924 | -0.0072 | within noise |

The terms (GM-MASE / GM-CRPS):

| Run and context | short | medium | long |
|---|---|---|---|
| [BN] at 40k, 32,768 | 0.7875 / 0.5858 | 0.7706 / 0.5059 | 0.7858 / 0.4927 |
| [BN] at 40k, 8,192 | 0.7853 / 0.5855 | 0.7823 / 0.5146 | 0.8032 / 0.5051 |
| [BN] at 40k, 1,024 | 0.8040 / 0.5939 | 0.9162 / 0.5847 | 0.9329 / 0.5636 |
| blue with the sphere at 40k, 32,768 | 0.7923 / 0.5904 | 0.7491 / 0.4898 | 0.7638 / 0.4780 |
| blue with the sphere at 40k, 8,192 | 0.7909 / 0.5902 | 0.7611 / 0.4968 | 0.7861 / 0.4915 |
| blue with the sphere at 40k, 1,024 | 0.8196 / 0.6096 | 0.9179 / 0.5829 | 0.9233 / 0.5587 |

The full-context GM-MASE / GM-CRPS of the other scored stops of [BN]: 10k 0.8580 / 0.5922.
