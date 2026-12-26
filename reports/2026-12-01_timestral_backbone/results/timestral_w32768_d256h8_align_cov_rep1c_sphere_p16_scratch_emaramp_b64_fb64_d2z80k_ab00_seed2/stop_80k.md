**80k stop** of `timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k_ab00_seed2`: row 0 of the ablation, the FLAGS of [E+Lrep] `timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k` with one change: `--seed 2`. 97 configs, GM-MASE / GM-CRPS. Lower is better.

The decodes: the Timestral decode with score.py of f2c21236 for this run, and with score.py of f2c21236 for the reference. The head: train_head.py of f2c21236, D2Z 15k. n/a: no score at this step.

| Context | Row 0 at 80k | [E+Lrep] at 80k |
|---|---|---|
| 32,768 | 0.7956 / 0.5509 | 0.7717 / 0.5336 |
| 8,192 | 0.8034 / 0.5571 | 0.7807 / 0.5396 |
| 1,024 | 0.8500 / 0.5850 | 0.8574 / 0.5850 |

Row 0 minus [E+Lrep] at the same context (32,768, 8,192 and 1,024). Noise thresholds: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Context | Score | Row | Reference | Diff | Verdict |
|---|---|---|---|---|---|
| 32,768 | GM-MASE | 0.7956 | 0.7717 | +0.0239 | worse |
| 32,768 | GM-CRPS | 0.5509 | 0.5336 | +0.0173 | worse |
| 8,192 | GM-MASE | 0.8034 | 0.7807 | +0.0227 | worse |
| 8,192 | GM-CRPS | 0.5571 | 0.5396 | +0.0175 | worse |
| 1,024 | GM-MASE | 0.8500 | 0.8574 | -0.0074 | within noise |
| 1,024 | GM-CRPS | 0.5850 | 0.5850 | +0.0000 | within noise |

The terms (GM-MASE / GM-CRPS):

| Run and context | short | medium | long |
|---|---|---|---|
| Row 0 at 80k, 32,768 | 0.7974 / 0.5935 | 0.7852 / 0.5051 | 0.8016 / 0.4944 |
| Row 0 at 80k, 8,192 | 0.7969 / 0.5938 | 0.8014 / 0.5168 | 0.8226 / 0.5078 |
| Row 0 at 80k, 1,024 | 0.8055 / 0.6015 | 0.9042 / 0.5751 | 0.9196 / 0.5533 |
| [E+Lrep] at 80k, 32,768 | 0.7785 / 0.5721 | 0.7574 / 0.4941 | 0.7686 / 0.4803 |
| [E+Lrep] at 80k, 8,192 | 0.7792 / 0.5731 | 0.7732 / 0.5029 | 0.7920 / 0.4946 |
| [E+Lrep] at 80k, 1,024 | 0.8068 / 0.5912 | 0.9173 / 0.5876 | 0.9400 / 0.5664 |

The full-context GM-MASE / GM-CRPS of the other scored stops of Row 0: 10k 0.8597 / 0.5797, 40k 0.8037 / 0.5617.
