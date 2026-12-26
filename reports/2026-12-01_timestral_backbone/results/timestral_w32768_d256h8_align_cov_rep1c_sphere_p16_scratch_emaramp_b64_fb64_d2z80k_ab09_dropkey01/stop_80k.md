**80k stop** of `timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k_ab09_dropkey01`: row 9 of the ablation, the FLAGS of [E+Lrep] `timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k` with one change: `--dropkey 0.1`. 97 configs, GM-MASE / GM-CRPS. Lower is better.

The decodes: the Timestral decode with score.py of f2c21236 for this run, and with score.py of f2c21236 for the reference. The head: train_head.py of f2c21236, D2Z 15k. n/a: no score at this step.

| Context | Row 9 at 80k | [E+Lrep] at 80k |
|---|---|---|
| 32,768 | 0.7917 / 0.5407 | 0.7717 / 0.5336 |
| 8,192 | 0.8008 / 0.5477 | 0.7807 / 0.5396 |
| 1,024 | 0.8573 / 0.5859 | 0.8574 / 0.5850 |

Row 9 minus [E+Lrep] at the same context (32,768, 8,192 and 1,024). Noise thresholds: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Context | Score | Row | Reference | Diff | Verdict |
|---|---|---|---|---|---|
| 32,768 | GM-MASE | 0.7917 | 0.7717 | +0.0200 | worse |
| 32,768 | GM-CRPS | 0.5407 | 0.5336 | +0.0071 | within noise |
| 8,192 | GM-MASE | 0.8008 | 0.7807 | +0.0201 | worse |
| 8,192 | GM-CRPS | 0.5477 | 0.5396 | +0.0081 | within noise |
| 1,024 | GM-MASE | 0.8573 | 0.8574 | -0.0001 | within noise |
| 1,024 | GM-CRPS | 0.5859 | 0.5850 | +0.0009 | within noise |

The terms (GM-MASE / GM-CRPS):

| Run and context | short | medium | long |
|---|---|---|---|
| Row 9 at 80k, 32,768 | 0.7928 / 0.5835 | 0.7905 / 0.4971 | 0.7901 / 0.4815 |
| Row 9 at 80k, 8,192 | 0.7925 / 0.5837 | 0.8076 / 0.5086 | 0.8163 / 0.4992 |
| Row 9 at 80k, 1,024 | 0.8087 / 0.5970 | 0.9230 / 0.5852 | 0.9277 / 0.5584 |
| [E+Lrep] at 80k, 32,768 | 0.7785 / 0.5721 | 0.7574 / 0.4941 | 0.7686 / 0.4803 |
| [E+Lrep] at 80k, 8,192 | 0.7792 / 0.5731 | 0.7732 / 0.5029 | 0.7920 / 0.4946 |
| [E+Lrep] at 80k, 1,024 | 0.8068 / 0.5912 | 0.9173 / 0.5876 | 0.9400 / 0.5664 |

The full-context GM-MASE / GM-CRPS of the other scored stops of Row 9: 10k 0.8338 / 0.5707, 40k 0.8010 / 0.5502.
