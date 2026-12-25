**40k stop** of `timestral_w32768_d256h8_tau25_cw20_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k_abC0_seed2`: row C0 of the ablation, the FLAGS of blue with the sphere `timestral_w32768_d256h8_tau25_cw20_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k` with one change: `--seed 2`. 97 configs, GM-MASE / GM-CRPS. Lower is better.

The decodes: the Timestral decode with score.py of f2c21236 for this run, and with score.py of f2c21236 for the reference. The head: train_head.py of f2c21236, D2Z 15k. n/a: no score at this step.

| Context | Row C0 at 40k | blue with the sphere at 40k |
|---|---|---|
| 32,768 | 0.8180 / 0.5618 | 0.7766 / 0.5417 |
| 8,192 | 0.8221 / 0.5643 | 0.7833 / 0.5465 |
| 1,024 | 0.8752 / 0.5971 | 0.8619 / 0.5924 |

Row C0 minus blue with the sphere at the same context (32,768, 8,192 and 1,024). Noise thresholds: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Context | Score | Row | Reference | Diff | Verdict |
|---|---|---|---|---|---|
| 32,768 | GM-MASE | 0.8180 | 0.7766 | +0.0414 | worse |
| 32,768 | GM-CRPS | 0.5618 | 0.5417 | +0.0201 | worse |
| 8,192 | GM-MASE | 0.8221 | 0.7833 | +0.0388 | worse |
| 8,192 | GM-CRPS | 0.5643 | 0.5465 | +0.0178 | worse |
| 1,024 | GM-MASE | 0.8752 | 0.8619 | +0.0133 | within noise |
| 1,024 | GM-CRPS | 0.5971 | 0.5924 | +0.0047 | within noise |

The terms (GM-MASE / GM-CRPS):

| Run and context | short | medium | long |
|---|---|---|---|
| Row C0 at 40k, 32,768 | 0.8227 / 0.6068 | 0.8053 / 0.5136 | 0.8188 / 0.5019 |
| Row C0 at 40k, 8,192 | 0.8202 / 0.6050 | 0.8159 / 0.5196 | 0.8334 / 0.5107 |
| Row C0 at 40k, 1,024 | 0.8409 / 0.6175 | 0.9160 / 0.5825 | 0.9285 / 0.5603 |
| blue with the sphere at 40k, 32,768 | 0.7923 / 0.5904 | 0.7491 / 0.4898 | 0.7638 / 0.4780 |
| blue with the sphere at 40k, 8,192 | 0.7909 / 0.5902 | 0.7611 / 0.4968 | 0.7861 / 0.4915 |
| blue with the sphere at 40k, 1,024 | 0.8196 / 0.6096 | 0.9179 / 0.5829 | 0.9233 / 0.5587 |

The full-context GM-MASE / GM-CRPS of the other scored stops of Row C0: 10k 0.8724 / 0.5880, 20k 0.8244 / 0.5621.
