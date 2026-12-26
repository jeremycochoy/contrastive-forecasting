**40k stop** of `timestral_w32768_d256h8_tau25_cw20_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k_abC6_nosigreg`: row C6 of the ablation, the FLAGS of blue with the sphere `timestral_w32768_d256h8_tau25_cw20_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k` with one change: `--sigreg-e 0 --sigreg-h 0`. 97 configs, GM-MASE / GM-CRPS. Lower is better.

The decodes: the Timestral decode with score.py of f2c21236 for this run, and with score.py of f2c21236 for the reference. The head: train_head.py of f2c21236, D2Z 15k. n/a: no score at this step.

| Context | Row C6 at 40k | blue with the sphere at 40k |
|---|---|---|
| 32,768 | 0.8014 / 0.5540 | 0.7766 / 0.5417 |
| 8,192 | 0.8057 / 0.5558 | 0.7833 / 0.5465 |
| 1,024 | 0.8679 / 0.5910 | 0.8619 / 0.5924 |

Row C6 minus blue with the sphere at the same context (32,768, 8,192 and 1,024). Noise thresholds: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Context | Score | Row | Reference | Diff | Verdict |
|---|---|---|---|---|---|
| 32,768 | GM-MASE | 0.8014 | 0.7766 | +0.0248 | worse |
| 32,768 | GM-CRPS | 0.5540 | 0.5417 | +0.0123 | worse |
| 8,192 | GM-MASE | 0.8057 | 0.7833 | +0.0224 | worse |
| 8,192 | GM-CRPS | 0.5558 | 0.5465 | +0.0093 | within noise |
| 1,024 | GM-MASE | 0.8679 | 0.8619 | +0.0060 | within noise |
| 1,024 | GM-CRPS | 0.5910 | 0.5924 | -0.0014 | within noise |

The terms (GM-MASE / GM-CRPS):

| Run and context | short | medium | long |
|---|---|---|---|
| Row C6 at 40k, 32,768 | 0.8114 / 0.5992 | 0.7777 / 0.5060 | 0.7994 / 0.4937 |
| Row C6 at 40k, 8,192 | 0.8086 / 0.5970 | 0.7864 / 0.5091 | 0.8179 / 0.5031 |
| Row C6 at 40k, 1,024 | 0.8273 / 0.6085 | 0.9174 / 0.5784 | 0.9308 / 0.5594 |
| blue with the sphere at 40k, 32,768 | 0.7923 / 0.5904 | 0.7491 / 0.4898 | 0.7638 / 0.4780 |
| blue with the sphere at 40k, 8,192 | 0.7909 / 0.5902 | 0.7611 / 0.4968 | 0.7861 / 0.4915 |
| blue with the sphere at 40k, 1,024 | 0.8196 / 0.6096 | 0.9179 / 0.5829 | 0.9233 / 0.5587 |

The full-context GM-MASE / GM-CRPS of the other scored stops of Row C6: 10k 0.8637 / 0.6030.
