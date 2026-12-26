**40k stop** of `timestral_w32768_d256h8_tau25_cw20_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k_abC4_nosphere`: row C4 of the ablation, the FLAGS of blue with the sphere `timestral_w32768_d256h8_tau25_cw20_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k` with one change: `--latent-sphere false`. 97 configs, GM-MASE / GM-CRPS. Lower is better.

The decodes: the Timestral decode with score.py of f2c21236 for this run, and with score.py of f2c21236 for the reference. The head: train_head.py of f2c21236, D2Z 15k. n/a: no score at this step.

| Context | Row C4 at 40k | blue with the sphere at 40k |
|---|---|---|
| 32,768 | 0.7844 / 0.5482 | 0.7766 / 0.5417 |
| 8,192 | 0.7894 / 0.5528 | 0.7833 / 0.5465 |
| 1,024 | 0.8705 / 0.5996 | 0.8619 / 0.5924 |

Row C4 minus blue with the sphere at the same context (32,768, 8,192 and 1,024). Noise thresholds: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Context | Score | Row | Reference | Diff | Verdict |
|---|---|---|---|---|---|
| 32,768 | GM-MASE | 0.7844 | 0.7766 | +0.0078 | within noise |
| 32,768 | GM-CRPS | 0.5482 | 0.5417 | +0.0065 | within noise |
| 8,192 | GM-MASE | 0.7894 | 0.7833 | +0.0061 | within noise |
| 8,192 | GM-CRPS | 0.5528 | 0.5465 | +0.0063 | within noise |
| 1,024 | GM-MASE | 0.8705 | 0.8619 | +0.0086 | within noise |
| 1,024 | GM-CRPS | 0.5996 | 0.5924 | +0.0072 | within noise |

The terms (GM-MASE / GM-CRPS):

| Run and context | short | medium | long |
|---|---|---|---|
| Row C4 at 40k, 32,768 | 0.8072 / 0.6039 | 0.7480 / 0.4880 | 0.7631 / 0.4780 |
| Row C4 at 40k, 8,192 | 0.8050 / 0.6042 | 0.7571 / 0.4945 | 0.7821 / 0.4894 |
| Row C4 at 40k, 1,024 | 0.8356 / 0.6241 | 0.9144 / 0.5819 | 0.9221 / 0.5563 |
| blue with the sphere at 40k, 32,768 | 0.7923 / 0.5904 | 0.7491 / 0.4898 | 0.7638 / 0.4780 |
| blue with the sphere at 40k, 8,192 | 0.7909 / 0.5902 | 0.7611 / 0.4968 | 0.7861 / 0.4915 |
| blue with the sphere at 40k, 1,024 | 0.8196 / 0.6096 | 0.9179 / 0.5829 | 0.9233 / 0.5587 |

The full-context GM-MASE / GM-CRPS of the other scored stops of Row C4: 10k 0.8387 / 0.5714.
