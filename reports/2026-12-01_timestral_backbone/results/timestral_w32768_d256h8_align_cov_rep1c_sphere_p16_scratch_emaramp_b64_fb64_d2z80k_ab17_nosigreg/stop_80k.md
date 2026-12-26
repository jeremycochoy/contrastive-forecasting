**80k stop** of `timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k_ab17_nosigreg`: row 17 of the ablation, the FLAGS of [E+Lrep] `timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k` with one change: `--sigreg-e 0 --sigreg-h 0`. 97 configs, GM-MASE / GM-CRPS. Lower is better.

The decodes: the Timestral decode with score.py of f2c21236 for this run, and with score.py of f2c21236 for the reference. The head: train_head.py of f2c21236, D2Z 15k. n/a: no score at this step.

| Context | Row 17 at 80k | [E+Lrep] at 80k |
|---|---|---|
| 32,768 | 0.7695 / 0.5440 | 0.7717 / 0.5336 |
| 8,192 | 0.7786 / 0.5512 | 0.7807 / 0.5396 |
| 1,024 | 0.8421 / 0.5898 | 0.8574 / 0.5850 |

Row 17 minus [E+Lrep] at the same context (32,768, 8,192 and 1,024). Noise thresholds: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Context | Score | Row | Reference | Diff | Verdict |
|---|---|---|---|---|---|
| 32,768 | GM-MASE | 0.7695 | 0.7717 | -0.0022 | within noise |
| 32,768 | GM-CRPS | 0.5440 | 0.5336 | +0.0104 | within noise |
| 8,192 | GM-MASE | 0.7786 | 0.7807 | -0.0021 | within noise |
| 8,192 | GM-CRPS | 0.5512 | 0.5396 | +0.0116 | worse |
| 1,024 | GM-MASE | 0.8421 | 0.8574 | -0.0153 | within noise |
| 1,024 | GM-CRPS | 0.5898 | 0.5850 | +0.0048 | within noise |

The terms (GM-MASE / GM-CRPS):

| Run and context | short | medium | long |
|---|---|---|---|
| Row 17 at 80k, 32,768 | 0.7725 / 0.5952 | 0.7558 / 0.4870 | 0.7757 / 0.4799 |
| Row 17 at 80k, 8,192 | 0.7753 / 0.5983 | 0.7717 / 0.4983 | 0.7942 / 0.4919 |
| Row 17 at 80k, 1,024 | 0.7963 / 0.6130 | 0.9001 / 0.5743 | 0.9121 / 0.5473 |
| [E+Lrep] at 80k, 32,768 | 0.7785 / 0.5721 | 0.7574 / 0.4941 | 0.7686 / 0.4803 |
| [E+Lrep] at 80k, 8,192 | 0.7792 / 0.5731 | 0.7732 / 0.5029 | 0.7920 / 0.4946 |
| [E+Lrep] at 80k, 1,024 | 0.8068 / 0.5912 | 0.9173 / 0.5876 | 0.9400 / 0.5664 |

The full-context GM-MASE / GM-CRPS of the other scored stops of Row 17: 10k 0.8076 / 0.5672, 40k 0.7781 / 0.5356.
