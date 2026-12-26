**80k stop** of `timestral_w32768_d256h8_tau25_cw20_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k_abC7_emaconst`: row C7 of the ablation, the FLAGS of blue with the sphere `timestral_w32768_d256h8_tau25_cw20_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k` with one change: `--ema-schedule constant`. 97 configs, GM-MASE / GM-CRPS. Lower is better.

The decodes: the Timestral decode with score.py of f2c21236 for this run, and with score.py of f2c21236 for the reference. The head: train_head.py of f2c21236, D2Z 15k. n/a: no score at this step.

| Context | Row C7 at 80k | blue with the sphere at 80k |
|---|---|---|
| 32,768 | 0.7831 / 0.5470 | 0.7728 / 0.5368 |
| 8,192 | 0.7884 / 0.5512 | 0.7793 / 0.5419 |
| 1,024 | 0.8639 / 0.5930 | 0.8579 / 0.5916 |

Row C7 minus blue with the sphere at the same context (32,768, 8,192 and 1,024). Noise thresholds: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Context | Score | Row | Reference | Diff | Verdict |
|---|---|---|---|---|---|
| 32,768 | GM-MASE | 0.7831 | 0.7728 | +0.0103 | within noise |
| 32,768 | GM-CRPS | 0.5470 | 0.5368 | +0.0102 | within noise |
| 8,192 | GM-MASE | 0.7884 | 0.7793 | +0.0091 | within noise |
| 8,192 | GM-CRPS | 0.5512 | 0.5419 | +0.0093 | within noise |
| 1,024 | GM-MASE | 0.8639 | 0.8579 | +0.0060 | within noise |
| 1,024 | GM-CRPS | 0.5930 | 0.5916 | +0.0014 | within noise |

The terms (GM-MASE / GM-CRPS):

| Run and context | short | medium | long |
|---|---|---|---|
| Row C7 at 80k, 32,768 | 0.7979 / 0.5979 | 0.7577 / 0.4921 | 0.7704 / 0.4817 |
| Row C7 at 80k, 8,192 | 0.7953 / 0.5973 | 0.7674 / 0.4982 | 0.7917 / 0.4939 |
| Row C7 at 80k, 1,024 | 0.8231 / 0.6138 | 0.9156 / 0.5802 | 0.9251 / 0.5536 |
| blue with the sphere at 80k, 32,768 | 0.7835 / 0.5790 | 0.7545 / 0.4921 | 0.7638 / 0.4802 |
| blue with the sphere at 80k, 8,192 | 0.7828 / 0.5793 | 0.7641 / 0.4991 | 0.7856 / 0.4939 |
| blue with the sphere at 80k, 1,024 | 0.8125 / 0.6004 | 0.9128 / 0.5805 | 0.9298 / 0.5801 |

The full-context GM-MASE / GM-CRPS of the other scored stops of Row C7: 10k 0.8388 / 0.5773, 40k 0.7861 / 0.5465.
