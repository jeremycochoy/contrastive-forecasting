**80k stop** of `timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k_ab12_nosigrege`: row 12 of the ablation, the FLAGS of [E+Lrep] `timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k` with one change: `--sigreg-e 0`. 97 configs, GM-MASE / GM-CRPS. Lower is better.

The decodes: the Timestral decode with score.py of f2c21236 for this run, and with score.py of f2c21236 for the reference. The head: train_head.py of f2c21236, D2Z 15k. n/a: no score at this step.

| Context | Row 12 at 80k | [E+Lrep] at 80k |
|---|---|---|
| 32,768 | 0.7967 / 0.5434 | 0.7717 / 0.5336 |
| 8,192 | 0.7997 / 0.5454 | 0.7807 / 0.5396 |
| 1,024 | 0.8423 / 0.5788 | 0.8574 / 0.5850 |

Row 12 minus [E+Lrep] at the same context (32,768, 8,192 and 1,024). Noise thresholds: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Context | Score | Row | Reference | Diff | Verdict |
|---|---|---|---|---|---|
| 32,768 | GM-MASE | 0.7967 | 0.7717 | +0.0250 | worse |
| 32,768 | GM-CRPS | 0.5434 | 0.5336 | +0.0098 | within noise |
| 8,192 | GM-MASE | 0.7997 | 0.7807 | +0.0190 | worse |
| 8,192 | GM-CRPS | 0.5454 | 0.5396 | +0.0058 | within noise |
| 1,024 | GM-MASE | 0.8423 | 0.8574 | -0.0151 | within noise |
| 1,024 | GM-CRPS | 0.5788 | 0.5850 | -0.0062 | within noise |

The terms (GM-MASE / GM-CRPS):

| Run and context | short | medium | long |
|---|---|---|---|
| Row 12 at 80k, 32,768 | 0.7852 / 0.5806 | 0.8051 / 0.5049 | 0.8191 / 0.4914 |
| Row 12 at 80k, 8,192 | 0.7814 / 0.5785 | 0.8123 / 0.5092 | 0.8367 / 0.5007 |
| Row 12 at 80k, 1,024 | 0.7950 / 0.5905 | 0.9016 / 0.5748 | 0.9156 / 0.5533 |
| [E+Lrep] at 80k, 32,768 | 0.7785 / 0.5721 | 0.7574 / 0.4941 | 0.7686 / 0.4803 |
| [E+Lrep] at 80k, 8,192 | 0.7792 / 0.5731 | 0.7732 / 0.5029 | 0.7920 / 0.4946 |
| [E+Lrep] at 80k, 1,024 | 0.8068 / 0.5912 | 0.9173 / 0.5876 | 0.9400 / 0.5664 |

The full-context GM-MASE / GM-CRPS of the other scored stops of Row 12: 10k 0.8255 / 0.5665, 40k 0.7967 / 0.5478.
