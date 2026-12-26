**40k stop** of `timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k_ab18_emaconst`: row 18 of the ablation, the FLAGS of [E+Lrep] `timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k` with one change: `--ema-schedule constant`. 97 configs, GM-MASE / GM-CRPS. Lower is better.

The decodes: the Timestral decode with score.py of f2c21236 for this run, and with score.py of f2c21236 for the reference. The head: train_head.py of f2c21236, D2Z 15k. n/a: no score at this step.

| Context | Row 18 at 40k | [E+Lrep] at 40k |
|---|---|---|
| 32,768 | 0.7922 / 0.5468 | 0.7877 / 0.5478 |
| 8,192 | 0.7965 / 0.5505 | 0.7944 / 0.5522 |
| 1,024 | 0.8671 / 0.5926 | 0.8685 / 0.5960 |

Row 18 minus [E+Lrep] at the same context (32,768, 8,192 and 1,024). Noise thresholds: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Context | Score | Row | Reference | Diff | Verdict |
|---|---|---|---|---|---|
| 32,768 | GM-MASE | 0.7922 | 0.7877 | +0.0045 | within noise |
| 32,768 | GM-CRPS | 0.5468 | 0.5478 | -0.0010 | within noise |
| 8,192 | GM-MASE | 0.7965 | 0.7944 | +0.0021 | within noise |
| 8,192 | GM-CRPS | 0.5505 | 0.5522 | -0.0017 | within noise |
| 1,024 | GM-MASE | 0.8671 | 0.8685 | -0.0014 | within noise |
| 1,024 | GM-CRPS | 0.5926 | 0.5960 | -0.0034 | within noise |

The terms (GM-MASE / GM-CRPS):

| Run and context | short | medium | long |
|---|---|---|---|
| Row 18 at 40k, 32,768 | 0.8011 / 0.5898 | 0.7733 / 0.5012 | 0.7884 / 0.4891 |
| Row 18 at 40k, 8,192 | 0.7981 / 0.5883 | 0.7820 / 0.5086 | 0.8072 / 0.5008 |
| Row 18 at 40k, 1,024 | 0.8200 / 0.6028 | 0.9254 / 0.5912 | 0.9404 / 0.5679 |
| [E+Lrep] at 40k, 32,768 | 0.7961 / 0.5899 | 0.7704 / 0.5036 | 0.7832 / 0.4907 |
| [E+Lrep] at 40k, 8,192 | 0.7946 / 0.5888 | 0.7851 / 0.5127 | 0.8034 / 0.5027 |
| [E+Lrep] at 40k, 1,024 | 0.8208 / 0.6041 | 0.9281 / 0.5989 | 0.9421 / 0.5723 |

The full-context GM-MASE / GM-CRPS of the other scored stops of Row 18: 10k 0.8513 / 0.5930.
