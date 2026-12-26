**20k stop** of `timestral_w32768_d256h8_tau25_cw20_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k_abC7_emaconst`: row C7 of the ablation, the FLAGS of blue with the sphere `timestral_w32768_d256h8_tau25_cw20_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k` with one change: `--ema-schedule constant`. 97 configs, GM-MASE / GM-CRPS. Lower is better.

The decodes: the Timestral decode with score.py of f2c21236 for this run, and with score.py of f2c21236 for the reference. The head: train_head.py of f2c21236, D2Z 15k. n/a: no score at this step.

| Context | Row C7 at 20k | blue with the sphere at 20k |
|---|---|---|
| 32,768 | 0.7953 / 0.5486 | 0.7925 / 0.5469 |
| 8,192 | 0.7995 / 0.5512 | 0.7976 / 0.5494 |
| 1,024 | 0.8795 / 0.5959 | 0.8851 / 0.6006 |

Row C7 minus blue with the sphere at the same context (32,768, 8,192 and 1,024). Noise thresholds: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Context | Score | Row | Reference | Diff | Verdict |
|---|---|---|---|---|---|
| 32,768 | GM-MASE | 0.7953 | 0.7925 | +0.0028 | within noise |
| 32,768 | GM-CRPS | 0.5486 | 0.5469 | +0.0017 | within noise |
| 8,192 | GM-MASE | 0.7995 | 0.7976 | +0.0019 | within noise |
| 8,192 | GM-CRPS | 0.5512 | 0.5494 | +0.0018 | within noise |
| 1,024 | GM-MASE | 0.8795 | 0.8851 | -0.0056 | within noise |
| 1,024 | GM-CRPS | 0.5959 | 0.6006 | -0.0047 | within noise |

The terms (GM-MASE / GM-CRPS):

| Run and context | short | medium | long |
|---|---|---|---|
| Row C7 at 20k, 32,768 | 0.8192 / 0.5995 | 0.7584 / 0.4956 | 0.7716 / 0.4815 |
| Row C7 at 20k, 8,192 | 0.8175 / 0.5985 | 0.7649 / 0.4983 | 0.7883 / 0.4914 |
| Row C7 at 20k, 1,024 | 0.8492 / 0.6163 | 0.9162 / 0.5794 | 0.9255 / 0.5609 |
| blue with the sphere at 20k, 32,768 | 0.8143 / 0.5957 | 0.7563 / 0.4940 | 0.7734 / 0.4839 |
| blue with the sphere at 20k, 8,192 | 0.8130 / 0.5944 | 0.7650 / 0.4972 | 0.7911 / 0.4941 |
| blue with the sphere at 20k, 1,024 | 0.8492 / 0.6176 | 0.9296 / 0.5907 | 0.9390 / 0.5678 |

The full-context GM-MASE / GM-CRPS of the other scored stops of Row C7: 10k 0.8388 / 0.5773, 40k 0.7861 / 0.5465, 80k 0.7831 / 0.5470.
