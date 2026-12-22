**10k stop** of `timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k_ab18_emaconst`: row 18 of the ablation, the FLAGS of [E+Lrep] `timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k` with one change: `--ema-schedule constant`. 97 configs, GM-MASE / GM-CRPS. Lower is better.

The decodes: the Timestral decode with score.py of f2c21236 for this run, and with score.py of f2c21236 for the reference. The head: train_head.py of f2c21236, D2Z 15k. n/a: no score at this step.

| Context | Row 18 at 10k | [E+Lrep] at 10k |
|---|---|---|
| 32,768 | 0.8513 / 0.5930 | 0.8531 / 0.5836 |
| 8,192 | 0.8524 / 0.5932 | 0.8543 / 0.5841 |
| 1,024 | 0.9169 / 0.6387 | 0.9068 / 0.6173 |

Row 18 minus [E+Lrep] at the same context (32,768, 8,192 and 1,024). Noise thresholds: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Context | Score | Row | Reference | Diff | Verdict |
|---|---|---|---|---|---|
| 32,768 | GM-MASE | 0.8513 | 0.8531 | -0.0018 | within noise |
| 32,768 | GM-CRPS | 0.5930 | 0.5836 | +0.0094 | within noise |
| 8,192 | GM-MASE | 0.8524 | 0.8543 | -0.0019 | within noise |
| 8,192 | GM-CRPS | 0.5932 | 0.5841 | +0.0091 | within noise |
| 1,024 | GM-MASE | 0.9169 | 0.9068 | +0.0101 | within noise |
| 1,024 | GM-CRPS | 0.6387 | 0.6173 | +0.0214 | worse |

The terms (GM-MASE / GM-CRPS):

| Run and context | short | medium | long |
|---|---|---|---|
| Row 18 at 10k, 32,768 | 0.8766 / 0.6618 | 0.8131 / 0.5206 | 0.8253 / 0.5066 |
| Row 18 at 10k, 8,192 | 0.8727 / 0.6601 | 0.8175 / 0.5214 | 0.8357 / 0.5103 |
| Row 18 at 10k, 1,024 | 0.8930 / 0.6774 | 0.9423 / 0.6018 | 0.9561 / 0.5814 |
| [E+Lrep] at 10k, 32,768 | 0.8737 / 0.6392 | 0.8207 / 0.5256 | 0.8331 / 0.5104 |
| [E+Lrep] at 10k, 8,192 | 0.8696 / 0.6374 | 0.8279 / 0.5281 | 0.8416 / 0.5140 |
| [E+Lrep] at 10k, 1,024 | 0.8818 / 0.6462 | 0.9311 / 0.5898 | 0.9503 / 0.5731 |
