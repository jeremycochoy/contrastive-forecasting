**20k stop** of `timestral_w32768_d256h8_tau25_cw20_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k_abC0_seed2`: row C0 of the ablation, the FLAGS of blue with the sphere `timestral_w32768_d256h8_tau25_cw20_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k` with one change: `--seed 2`. 97 configs, GM-MASE / GM-CRPS. Lower is better.

The decodes: the Timestral decode with score.py of f2c21236 for this run, and with score.py of f2c21236 for the reference. The head: train_head.py of f2c21236, D2Z 15k. n/a: no score at this step.

| Context | Row C0 at 20k | blue with the sphere at 20k |
|---|---|---|
| 32,768 | 0.8244 / 0.5621 | 0.7925 / 0.5469 |
| 8,192 | 0.8293 / 0.5658 | 0.7976 / 0.5494 |
| 1,024 | 0.8832 / 0.6020 | 0.8851 / 0.6006 |

Row C0 minus blue with the sphere at the same context (32,768, 8,192 and 1,024). Noise thresholds: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Context | Score | Row | Reference | Diff | Verdict |
|---|---|---|---|---|---|
| 32,768 | GM-MASE | 0.8244 | 0.7925 | +0.0319 | worse |
| 32,768 | GM-CRPS | 0.5621 | 0.5469 | +0.0152 | worse |
| 8,192 | GM-MASE | 0.8293 | 0.7976 | +0.0317 | worse |
| 8,192 | GM-CRPS | 0.5658 | 0.5494 | +0.0164 | worse |
| 1,024 | GM-MASE | 0.8832 | 0.8851 | -0.0019 | within noise |
| 1,024 | GM-CRPS | 0.6020 | 0.6006 | +0.0014 | within noise |

The terms (GM-MASE / GM-CRPS):

| Run and context | short | medium | long |
|---|---|---|---|
| Row C0 at 20k, 32,768 | 0.8252 / 0.6063 | 0.8197 / 0.5180 | 0.8269 / 0.5003 |
| Row C0 at 20k, 8,192 | 0.8243 / 0.6075 | 0.8285 / 0.5224 | 0.8432 / 0.5086 |
| Row C0 at 20k, 1,024 | 0.8465 / 0.6205 | 0.9205 / 0.5871 | 0.9468 / 0.5703 |
| blue with the sphere at 20k, 32,768 | 0.8143 / 0.5957 | 0.7563 / 0.4940 | 0.7734 / 0.4839 |
| blue with the sphere at 20k, 8,192 | 0.8130 / 0.5944 | 0.7650 / 0.4972 | 0.7911 / 0.4941 |
| blue with the sphere at 20k, 1,024 | 0.8492 / 0.6176 | 0.9296 / 0.5907 | 0.9390 / 0.5678 |

The full-context GM-MASE / GM-CRPS of the other scored stops of Row C0: 10k 0.8724 / 0.5880.
