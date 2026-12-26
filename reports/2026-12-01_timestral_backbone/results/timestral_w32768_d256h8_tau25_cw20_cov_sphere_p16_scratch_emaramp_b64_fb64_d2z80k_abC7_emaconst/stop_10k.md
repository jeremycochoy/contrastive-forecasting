**10k stop** of `timestral_w32768_d256h8_tau25_cw20_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k_abC7_emaconst`: row C7 of the ablation, the FLAGS of blue with the sphere `timestral_w32768_d256h8_tau25_cw20_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k` with one change: `--ema-schedule constant`. 97 configs, GM-MASE / GM-CRPS. Lower is better.

The decodes: the Timestral decode with score.py of f2c21236 for this run, and with score.py of f2c21236 for the reference. The head: train_head.py of f2c21236, D2Z 15k. n/a: no score at this step.

| Context | Row C7 at 10k | blue with the sphere at 10k |
|---|---|---|
| 32,768 | 0.8388 / 0.5773 | 0.8299 / 0.5770 |
| 8,192 | 0.8388 / 0.5770 | 0.8299 / 0.5765 |
| 1,024 | 0.9082 / 0.6248 | 0.9117 / 0.6300 |

Row C7 minus blue with the sphere at the same context (32,768, 8,192 and 1,024). Noise thresholds: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Context | Score | Row | Reference | Diff | Verdict |
|---|---|---|---|---|---|
| 32,768 | GM-MASE | 0.8388 | 0.8299 | +0.0089 | within noise |
| 32,768 | GM-CRPS | 0.5773 | 0.5770 | +0.0003 | within noise |
| 8,192 | GM-MASE | 0.8388 | 0.8299 | +0.0089 | within noise |
| 8,192 | GM-CRPS | 0.5770 | 0.5765 | +0.0005 | within noise |
| 1,024 | GM-MASE | 0.9082 | 0.9117 | -0.0035 | within noise |
| 1,024 | GM-CRPS | 0.6248 | 0.6300 | -0.0052 | within noise |

The terms (GM-MASE / GM-CRPS):

| Run and context | short | medium | long |
|---|---|---|---|
| Row C7 at 10k, 32,768 | 0.8596 / 0.6386 | 0.8056 / 0.5109 | 0.8193 / 0.5006 |
| Row C7 at 10k, 8,192 | 0.8546 / 0.6361 | 0.8079 / 0.5119 | 0.8294 / 0.5040 |
| Row C7 at 10k, 1,024 | 0.8797 / 0.6544 | 0.9408 / 0.5972 | 0.9529 / 0.5792 |
| blue with the sphere at 10k, 32,768 | 0.8550 / 0.6410 | 0.7918 / 0.5089 | 0.8044 / 0.4965 |
| blue with the sphere at 10k, 8,192 | 0.8499 / 0.6378 | 0.7954 / 0.5100 | 0.8138 / 0.5002 |
| blue with the sphere at 10k, 1,024 | 0.8797 / 0.6600 | 0.9491 / 0.6017 | 0.9614 / 0.5841 |
