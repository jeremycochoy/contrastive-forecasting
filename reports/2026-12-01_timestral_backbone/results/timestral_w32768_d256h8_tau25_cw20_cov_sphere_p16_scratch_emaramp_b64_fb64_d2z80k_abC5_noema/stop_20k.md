**20k stop** of `timestral_w32768_d256h8_tau25_cw20_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k_abC5_noema`: row C5 of the ablation, the FLAGS of blue with the sphere `timestral_w32768_d256h8_tau25_cw20_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k` with one change: `--ema-tau 0`. 97 configs, GM-MASE / GM-CRPS. Lower is better.

The decodes: the Timestral decode with score.py of f2c21236 for this run, and with score.py of f2c21236 for the reference. The head: train_head.py of f2c21236, D2Z 15k. n/a: no score at this step.

| Context | Row C5 at 20k | blue with the sphere at 20k |
|---|---|---|
| 32,768 | 1.8011 / 1.2163 | 0.7925 / 0.5469 |
| 8,192 | 1.7190 / 1.1611 | 0.7976 / 0.5494 |
| 1,024 | 1.5783 / 1.0616 | 0.8851 / 0.6006 |

Row C5 minus blue with the sphere at the same context (32,768, 8,192 and 1,024). Noise thresholds: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Context | Score | Row | Reference | Diff | Verdict |
|---|---|---|---|---|---|
| 32,768 | GM-MASE | 1.8011 | 0.7925 | +1.0086 | worse |
| 32,768 | GM-CRPS | 1.2163 | 0.5469 | +0.6694 | worse |
| 8,192 | GM-MASE | 1.7190 | 0.7976 | +0.9214 | worse |
| 8,192 | GM-CRPS | 1.1611 | 0.5494 | +0.6117 | worse |
| 1,024 | GM-MASE | 1.5783 | 0.8851 | +0.6932 | worse |
| 1,024 | GM-CRPS | 1.0616 | 0.6006 | +0.4610 | worse |

The terms (GM-MASE / GM-CRPS):

| Run and context | short | medium | long |
|---|---|---|---|
| Row C5 at 20k, 32,768 | 1.8487 / 1.3426 | 1.7692 / 1.1221 | 1.7124 / 1.0180 |
| Row C5 at 20k, 8,192 | 1.7871 / 1.2981 | 1.6635 / 1.0571 | 1.6046 / 0.9522 |
| Row C5 at 20k, 1,024 | 1.6638 / 1.1983 | 1.4848 / 0.9374 | 1.4612 / 0.8755 |
| blue with the sphere at 20k, 32,768 | 0.8143 / 0.5957 | 0.7563 / 0.4940 | 0.7734 / 0.4839 |
| blue with the sphere at 20k, 8,192 | 0.8130 / 0.5944 | 0.7650 / 0.4972 | 0.7911 / 0.4941 |
| blue with the sphere at 20k, 1,024 | 0.8492 / 0.6176 | 0.9296 / 0.5907 | 0.9390 / 0.5678 |

The full-context GM-MASE / GM-CRPS of the other scored stops of Row C5: 10k 1.3521 / 0.9250, 40k 1.7908 / 1.2057, 80k 1.6978 / 1.1660.
