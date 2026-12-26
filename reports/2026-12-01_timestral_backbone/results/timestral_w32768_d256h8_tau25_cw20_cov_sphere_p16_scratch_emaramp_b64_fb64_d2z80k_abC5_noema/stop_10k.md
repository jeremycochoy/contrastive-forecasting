**10k stop** of `timestral_w32768_d256h8_tau25_cw20_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k_abC5_noema`: row C5 of the ablation, the FLAGS of blue with the sphere `timestral_w32768_d256h8_tau25_cw20_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k` with one change: `--ema-tau 0`. 97 configs, GM-MASE / GM-CRPS. Lower is better.

The decodes: the Timestral decode with score.py of f2c21236 for this run, and with score.py of f2c21236 for the reference. The head: train_head.py of f2c21236, D2Z 15k. n/a: no score at this step.

| Context | Row C5 at 10k | blue with the sphere at 10k |
|---|---|---|
| 32,768 | 1.3521 / 0.9250 | 0.8299 / 0.5770 |
| 8,192 | 1.3071 / 0.8992 | 0.8299 / 0.5765 |
| 1,024 | 1.3140 / 0.8895 | 0.9117 / 0.6300 |

Row C5 minus blue with the sphere at the same context (32,768, 8,192 and 1,024). Noise thresholds: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Context | Score | Row | Reference | Diff | Verdict |
|---|---|---|---|---|---|
| 32,768 | GM-MASE | 1.3521 | 0.8299 | +0.5222 | worse |
| 32,768 | GM-CRPS | 0.9250 | 0.5770 | +0.3480 | worse |
| 8,192 | GM-MASE | 1.3071 | 0.8299 | +0.4772 | worse |
| 8,192 | GM-CRPS | 0.8992 | 0.5765 | +0.3227 | worse |
| 1,024 | GM-MASE | 1.3140 | 0.9117 | +0.4023 | worse |
| 1,024 | GM-CRPS | 0.8895 | 0.6300 | +0.2595 | worse |

The terms (GM-MASE / GM-CRPS):

| Run and context | short | medium | long |
|---|---|---|---|
| Row C5 at 10k, 32,768 | 1.4516 / 1.0545 | 1.2440 / 0.8093 | 1.2201 / 0.7500 |
| Row C5 at 10k, 8,192 | 1.4150 / 1.0331 | 1.1835 / 0.7751 | 1.1730 / 0.7253 |
| Row C5 at 10k, 1,024 | 1.3997 / 1.0123 | 1.2128 / 0.7712 | 1.2066 / 0.7314 |
| blue with the sphere at 10k, 32,768 | 0.8550 / 0.6410 | 0.7918 / 0.5089 | 0.8044 / 0.4965 |
| blue with the sphere at 10k, 8,192 | 0.8499 / 0.6378 | 0.7954 / 0.5100 | 0.8138 / 0.5002 |
| blue with the sphere at 10k, 1,024 | 0.8797 / 0.6600 | 0.9491 / 0.6017 | 0.9614 / 0.5841 |
