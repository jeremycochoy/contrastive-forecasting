**80k stop** of `timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k_ab03_nomixup`: row 3 of the ablation, the FLAGS of [E+Lrep] `timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k` with one change: `--mixup-p 0`. 97 configs, GM-MASE / GM-CRPS. Lower is better.

The decodes: the Timestral decode with score.py of f2c21236 for this run, and with score.py of f2c21236 for the reference. The head: train_head.py of f2c21236, D2Z 15k. n/a: no score at this step.

| Context | Row 3 at 80k | [E+Lrep] at 80k |
|---|---|---|
| 32,768 | 0.8090 / 0.5585 | 0.7717 / 0.5336 |
| 8,192 | 0.8169 / 0.5640 | 0.7807 / 0.5396 |
| 1,024 | 0.8643 / 0.5933 | 0.8574 / 0.5850 |

Row 3 minus [E+Lrep] at the same context (32,768, 8,192 and 1,024). Noise thresholds: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Context | Score | Row | Reference | Diff | Verdict |
|---|---|---|---|---|---|
| 32,768 | GM-MASE | 0.8090 | 0.7717 | +0.0373 | worse |
| 32,768 | GM-CRPS | 0.5585 | 0.5336 | +0.0249 | worse |
| 8,192 | GM-MASE | 0.8169 | 0.7807 | +0.0362 | worse |
| 8,192 | GM-CRPS | 0.5640 | 0.5396 | +0.0244 | worse |
| 1,024 | GM-MASE | 0.8643 | 0.8574 | +0.0069 | within noise |
| 1,024 | GM-CRPS | 0.5933 | 0.5850 | +0.0083 | within noise |

The terms (GM-MASE / GM-CRPS):

| Run and context | short | medium | long |
|---|---|---|---|
| Row 3 at 80k, 32,768 | 0.8058 / 0.6006 | 0.8068 / 0.5139 | 0.8198 / 0.5018 |
| Row 3 at 80k, 8,192 | 0.8051 / 0.6011 | 0.8244 / 0.5242 | 0.8411 / 0.5138 |
| Row 3 at 80k, 1,024 | 0.8209 / 0.6115 | 0.9174 / 0.5823 | 0.9319 / 0.5587 |
| [E+Lrep] at 80k, 32,768 | 0.7785 / 0.5721 | 0.7574 / 0.4941 | 0.7686 / 0.4803 |
| [E+Lrep] at 80k, 8,192 | 0.7792 / 0.5731 | 0.7732 / 0.5029 | 0.7920 / 0.4946 |
| [E+Lrep] at 80k, 1,024 | 0.8068 / 0.5912 | 0.9173 / 0.5876 | 0.9400 / 0.5664 |

The full-context GM-MASE / GM-CRPS of the other scored stops of Row 3: 10k 0.8513 / 0.5756, 40k 0.7972 / 0.5516.
