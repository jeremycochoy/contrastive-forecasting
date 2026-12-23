**40k stop** of `timestral_w32768_d256h8_tau25_cw20_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k_abC5_noema`: row C5 of the ablation, the FLAGS of blue with the sphere `timestral_w32768_d256h8_tau25_cw20_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k` with one change: `--ema-tau 0`. 97 configs, GM-MASE / GM-CRPS. Lower is better.

The decodes: the Timestral decode with score.py of f2c21236 for this run, and with score.py of f2c21236 for the reference. The head: train_head.py of f2c21236, D2Z 15k. n/a: no score at this step.

| Context | Row C5 at 40k | blue with the sphere at 40k |
|---|---|---|
| 32,768 | 1.7908 / 1.2057 | 0.7766 / 0.5417 |
| 8,192 | 1.6970 / 1.1505 | 0.7833 / 0.5465 |
| 1,024 | 1.5716 / 1.0597 | 0.8619 / 0.5924 |

Row C5 minus blue with the sphere at the same context (32,768, 8,192 and 1,024). Noise thresholds: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Context | Score | Row | Reference | Diff | Verdict |
|---|---|---|---|---|---|
| 32,768 | GM-MASE | 1.7908 | 0.7766 | +1.0142 | worse |
| 32,768 | GM-CRPS | 1.2057 | 0.5417 | +0.6640 | worse |
| 8,192 | GM-MASE | 1.6970 | 0.7833 | +0.9137 | worse |
| 8,192 | GM-CRPS | 1.1505 | 0.5465 | +0.6040 | worse |
| 1,024 | GM-MASE | 1.5716 | 0.8619 | +0.7097 | worse |
| 1,024 | GM-CRPS | 1.0597 | 0.5924 | +0.4673 | worse |

The terms (GM-MASE / GM-CRPS):

| Run and context | short | medium | long |
|---|---|---|---|
| Row C5 at 40k, 32,768 | 1.8370 / 1.3358 | 1.7618 / 1.1062 | 1.7028 / 1.0047 |
| Row C5 at 40k, 8,192 | 1.7655 / 1.2923 | 1.6329 / 1.0362 | 1.5901 / 0.9420 |
| Row C5 at 40k, 1,024 | 1.6555 / 1.1997 | 1.4783 / 0.9333 | 1.4579 / 0.8693 |
| blue with the sphere at 40k, 32,768 | 0.7923 / 0.5904 | 0.7491 / 0.4898 | 0.7638 / 0.4780 |
| blue with the sphere at 40k, 8,192 | 0.7909 / 0.5902 | 0.7611 / 0.4968 | 0.7861 / 0.4915 |
| blue with the sphere at 40k, 1,024 | 0.8196 / 0.6096 | 0.9179 / 0.5829 | 0.9233 / 0.5587 |

The full-context GM-MASE / GM-CRPS of the other scored stops of Row C5: 10k 1.3521 / 0.9250.
