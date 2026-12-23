**80k stop** of `timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k_ab13_nosigregh`: row 13 of the ablation, the FLAGS of [E+Lrep] `timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k` with one change: `--sigreg-h 0`. 97 configs, GM-MASE / GM-CRPS. Lower is better.

The decodes: the Timestral decode with score.py of f2c21236 for this run, and with score.py of f2c21236 for the reference. The head: train_head.py of f2c21236, D2Z 15k. n/a: no score at this step.

| Context | Row 13 at 80k | [E+Lrep] at 80k |
|---|---|---|
| 32,768 | 0.7737 / 0.5466 | 0.7717 / 0.5336 |
| 8,192 | 0.7832 / 0.5539 | 0.7807 / 0.5396 |
| 1,024 | 0.8538 / 0.5954 | 0.8574 / 0.5850 |

Row 13 minus [E+Lrep] at the same context (32,768, 8,192 and 1,024). Noise thresholds: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Context | Score | Row | Reference | Diff | Verdict |
|---|---|---|---|---|---|
| 32,768 | GM-MASE | 0.7737 | 0.7717 | +0.0020 | within noise |
| 32,768 | GM-CRPS | 0.5466 | 0.5336 | +0.0130 | worse |
| 8,192 | GM-MASE | 0.7832 | 0.7807 | +0.0025 | within noise |
| 8,192 | GM-CRPS | 0.5539 | 0.5396 | +0.0143 | worse |
| 1,024 | GM-MASE | 0.8538 | 0.8574 | -0.0036 | within noise |
| 1,024 | GM-CRPS | 0.5954 | 0.5850 | +0.0104 | within noise |

The terms (GM-MASE / GM-CRPS):

| Run and context | short | medium | long |
|---|---|---|---|
| Row 13 at 80k, 32,768 | 0.7794 / 0.5985 | 0.7560 / 0.4896 | 0.7770 / 0.4811 |
| Row 13 at 80k, 8,192 | 0.7795 / 0.5997 | 0.7746 / 0.5008 | 0.8021 / 0.4974 |
| Row 13 at 80k, 1,024 | 0.8083 / 0.6202 | 0.9123 / 0.5784 | 0.9226 / 0.5509 |
| [E+Lrep] at 80k, 32,768 | 0.7785 / 0.5721 | 0.7574 / 0.4941 | 0.7686 / 0.4803 |
| [E+Lrep] at 80k, 8,192 | 0.7792 / 0.5731 | 0.7732 / 0.5029 | 0.7920 / 0.4946 |
| [E+Lrep] at 80k, 1,024 | 0.8068 / 0.5912 | 0.9173 / 0.5876 | 0.9400 / 0.5664 |

The full-context GM-MASE / GM-CRPS of the other scored stops of Row 13: 10k 0.8291 / 0.5743, 40k 0.7906 / 0.5446.
