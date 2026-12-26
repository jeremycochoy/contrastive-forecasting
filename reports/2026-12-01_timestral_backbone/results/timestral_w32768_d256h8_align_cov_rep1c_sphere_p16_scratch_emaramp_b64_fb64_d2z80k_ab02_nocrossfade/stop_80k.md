**80k stop** of `timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k_ab02_nocrossfade`: row 2 of the ablation, the FLAGS of [E+Lrep] `timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k` with one change: `--crossfade-ratio 0`. 97 configs, GM-MASE / GM-CRPS. Lower is better.

The decodes: the Timestral decode with score.py of f2c21236 for this run, and with score.py of f2c21236 for the reference. The head: train_head.py of f2c21236, D2Z 15k. n/a: no score at this step.

| Context | Row 2 at 80k | [E+Lrep] at 80k |
|---|---|---|
| 32,768 | 0.7863 / 0.5419 | 0.7717 / 0.5336 |
| 8,192 | 0.7936 / 0.5472 | 0.7807 / 0.5396 |
| 1,024 | 0.8559 / 0.5863 | 0.8574 / 0.5850 |

Row 2 minus [E+Lrep] at the same context (32,768, 8,192 and 1,024). Noise thresholds: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Context | Score | Row | Reference | Diff | Verdict |
|---|---|---|---|---|---|
| 32,768 | GM-MASE | 0.7863 | 0.7717 | +0.0146 | within noise |
| 32,768 | GM-CRPS | 0.5419 | 0.5336 | +0.0083 | within noise |
| 8,192 | GM-MASE | 0.7936 | 0.7807 | +0.0129 | within noise |
| 8,192 | GM-CRPS | 0.5472 | 0.5396 | +0.0076 | within noise |
| 1,024 | GM-MASE | 0.8559 | 0.8574 | -0.0015 | within noise |
| 1,024 | GM-CRPS | 0.5863 | 0.5850 | +0.0013 | within noise |

The terms (GM-MASE / GM-CRPS):

| Run and context | short | medium | long |
|---|---|---|---|
| Row 2 at 80k, 32,768 | 0.7874 / 0.5828 | 0.7781 / 0.4969 | 0.7917 / 0.4883 |
| Row 2 at 80k, 8,192 | 0.7869 / 0.5826 | 0.7937 / 0.5073 | 0.8112 / 0.5009 |
| Row 2 at 80k, 1,024 | 0.8076 / 0.5975 | 0.9178 / 0.5841 | 0.9293 / 0.5599 |
| [E+Lrep] at 80k, 32,768 | 0.7785 / 0.5721 | 0.7574 / 0.4941 | 0.7686 / 0.4803 |
| [E+Lrep] at 80k, 8,192 | 0.7792 / 0.5731 | 0.7732 / 0.5029 | 0.7920 / 0.4946 |
| [E+Lrep] at 80k, 1,024 | 0.8068 / 0.5912 | 0.9173 / 0.5876 | 0.9400 / 0.5664 |

The full-context GM-MASE / GM-CRPS of the other scored stops of Row 2: 10k 0.8461 / 0.5770, 40k 0.8098 / 0.5539.
