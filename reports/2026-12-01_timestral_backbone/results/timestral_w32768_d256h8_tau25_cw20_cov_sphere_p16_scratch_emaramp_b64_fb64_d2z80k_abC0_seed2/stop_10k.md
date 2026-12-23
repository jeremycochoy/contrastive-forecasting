**10k stop** of `timestral_w32768_d256h8_tau25_cw20_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k_abC0_seed2`: row C0 of the ablation, the FLAGS of blue with the sphere `timestral_w32768_d256h8_tau25_cw20_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k` with one change: `--seed 2`. 97 configs, GM-MASE / GM-CRPS. Lower is better.

The decodes: the Timestral decode with score.py of f2c21236 for this run, and with score.py of f2c21236 for the reference. The head: train_head.py of f2c21236, D2Z 15k. n/a: no score at this step.

| Context | Row C0 at 10k | blue with the sphere at 10k |
|---|---|---|
| 32,768 | 0.8724 / 0.5880 | 0.8299 / 0.5770 |
| 8,192 | 0.8697 / 0.5855 | 0.8299 / 0.5765 |
| 1,024 | 0.9146 / 0.6223 | 0.9117 / 0.6300 |

Row C0 minus blue with the sphere at the same context (32,768, 8,192 and 1,024). Noise thresholds: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Context | Score | Row | Reference | Diff | Verdict |
|---|---|---|---|---|---|
| 32,768 | GM-MASE | 0.8724 | 0.8299 | +0.0425 | worse |
| 32,768 | GM-CRPS | 0.5880 | 0.5770 | +0.0110 | worse |
| 8,192 | GM-MASE | 0.8697 | 0.8299 | +0.0398 | worse |
| 8,192 | GM-CRPS | 0.5855 | 0.5765 | +0.0090 | within noise |
| 1,024 | GM-MASE | 0.9146 | 0.9117 | +0.0029 | within noise |
| 1,024 | GM-CRPS | 0.6223 | 0.6300 | -0.0077 | within noise |

The terms (GM-MASE / GM-CRPS):

| Run and context | short | medium | long |
|---|---|---|---|
| Row C0 at 10k, 32,768 | 0.8757 / 0.6359 | 0.8663 / 0.5423 | 0.8700 / 0.5193 |
| Row C0 at 10k, 8,192 | 0.8691 / 0.6326 | 0.8670 / 0.5397 | 0.8739 / 0.5185 |
| Row C0 at 10k, 1,024 | 0.8916 / 0.6471 | 0.9387 / 0.6035 | 0.9524 / 0.5795 |
| blue with the sphere at 10k, 32,768 | 0.8550 / 0.6410 | 0.7918 / 0.5089 | 0.8044 / 0.4965 |
| blue with the sphere at 10k, 8,192 | 0.8499 / 0.6378 | 0.7954 / 0.5100 | 0.8138 / 0.5002 |
| blue with the sphere at 10k, 1,024 | 0.8797 / 0.6600 | 0.9491 / 0.6017 | 0.9614 / 0.5841 |
