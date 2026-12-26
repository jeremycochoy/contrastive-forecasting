**80k stop** of `timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k_ab18_emaconst`: row 18 of the ablation, the FLAGS of [E+Lrep] `timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k` with one change: `--ema-schedule constant`. 97 configs, GM-MASE / GM-CRPS. Lower is better.

The decodes: the Timestral decode with score.py of f2c21236 for this run, and with score.py of f2c21236 for the reference. The head: train_head.py of f2c21236, D2Z 15k. n/a: no score at this step.

| Context | Row 18 at 80k | [E+Lrep] at 80k |
|---|---|---|
| 32,768 | 0.7758 / 0.5420 | 0.7717 / 0.5336 |
| 8,192 | 0.7822 / 0.5465 | 0.7807 / 0.5396 |
| 1,024 | 0.8545 / 0.5848 | 0.8574 / 0.5850 |

Row 18 minus [E+Lrep] at the same context (32,768, 8,192 and 1,024). Noise thresholds: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Context | Score | Row | Reference | Diff | Verdict |
|---|---|---|---|---|---|
| 32,768 | GM-MASE | 0.7758 | 0.7717 | +0.0041 | within noise |
| 32,768 | GM-CRPS | 0.5420 | 0.5336 | +0.0084 | within noise |
| 8,192 | GM-MASE | 0.7822 | 0.7807 | +0.0015 | within noise |
| 8,192 | GM-CRPS | 0.5465 | 0.5396 | +0.0069 | within noise |
| 1,024 | GM-MASE | 0.8545 | 0.8574 | -0.0029 | within noise |
| 1,024 | GM-CRPS | 0.5848 | 0.5850 | -0.0002 | within noise |

The terms (GM-MASE / GM-CRPS):

| Run and context | short | medium | long |
|---|---|---|---|
| Row 18 at 80k, 32,768 | 0.7846 / 0.5843 | 0.7573 / 0.4977 | 0.7716 / 0.4846 |
| Row 18 at 80k, 8,192 | 0.7834 / 0.5836 | 0.7683 / 0.5045 | 0.7932 / 0.4984 |
| Row 18 at 80k, 1,024 | 0.8095 / 0.5996 | 0.9086 / 0.5757 | 0.9263 / 0.5566 |
| [E+Lrep] at 80k, 32,768 | 0.7785 / 0.5721 | 0.7574 / 0.4941 | 0.7686 / 0.4803 |
| [E+Lrep] at 80k, 8,192 | 0.7792 / 0.5731 | 0.7732 / 0.5029 | 0.7920 / 0.4946 |
| [E+Lrep] at 80k, 1,024 | 0.8068 / 0.5912 | 0.9173 / 0.5876 | 0.9400 / 0.5664 |

The full-context GM-MASE / GM-CRPS of the other scored stops of Row 18: 10k 0.8513 / 0.5930, 40k 0.7922 / 0.5468.
