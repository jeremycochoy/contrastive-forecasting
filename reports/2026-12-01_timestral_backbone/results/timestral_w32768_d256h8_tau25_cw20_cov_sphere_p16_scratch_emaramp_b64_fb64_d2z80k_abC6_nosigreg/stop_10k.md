**10k stop** of `timestral_w32768_d256h8_tau25_cw20_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k_abC6_nosigreg`: row C6 of the ablation, the FLAGS of blue with the sphere `timestral_w32768_d256h8_tau25_cw20_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k` with one change: `--sigreg-e 0 --sigreg-h 0`. 97 configs, GM-MASE / GM-CRPS. Lower is better.

The decodes: the Timestral decode with score.py of f2c21236 for this run, and with score.py of f2c21236 for the reference. The head: train_head.py of f2c21236, D2Z 15k. n/a: no score at this step.

| Context | Row C6 at 10k | blue with the sphere at 10k |
|---|---|---|
| 32,768 | 0.8637 / 0.6030 | 0.8299 / 0.5770 |
| 8,192 | 0.8607 / 0.6009 | 0.8299 / 0.5765 |
| 1,024 | 0.9222 / 0.6438 | 0.9117 / 0.6300 |

Row C6 minus blue with the sphere at the same context (32,768, 8,192 and 1,024). Noise thresholds: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Context | Score | Row | Reference | Diff | Verdict |
|---|---|---|---|---|---|
| 32,768 | GM-MASE | 0.8637 | 0.8299 | +0.0338 | worse |
| 32,768 | GM-CRPS | 0.6030 | 0.5770 | +0.0260 | worse |
| 8,192 | GM-MASE | 0.8607 | 0.8299 | +0.0308 | worse |
| 8,192 | GM-CRPS | 0.6009 | 0.5765 | +0.0244 | worse |
| 1,024 | GM-MASE | 0.9222 | 0.9117 | +0.0105 | within noise |
| 1,024 | GM-CRPS | 0.6438 | 0.6300 | +0.0138 | worse |

The terms (GM-MASE / GM-CRPS):

| Run and context | short | medium | long |
|---|---|---|---|
| Row C6 at 10k, 32,768 | 0.8800 / 0.6695 | 0.8366 / 0.5338 | 0.8492 / 0.5181 |
| Row C6 at 10k, 8,192 | 0.8729 / 0.6656 | 0.8361 / 0.5321 | 0.8540 / 0.5193 |
| Row C6 at 10k, 1,024 | 0.8939 / 0.6800 | 0.9533 / 0.6102 | 0.9680 / 0.5885 |
| blue with the sphere at 10k, 32,768 | 0.8550 / 0.6410 | 0.7918 / 0.5089 | 0.8044 / 0.4965 |
| blue with the sphere at 10k, 8,192 | 0.8499 / 0.6378 | 0.7954 / 0.5100 | 0.8138 / 0.5002 |
| blue with the sphere at 10k, 1,024 | 0.8797 / 0.6600 | 0.9491 / 0.6017 | 0.9614 / 0.5841 |
