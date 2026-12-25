**80k stop** of `timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k_ab01_noarma`: row 1 of the ablation, the FLAGS of [E+Lrep] `timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k` with one change: `--arma-ratio 0`. 97 configs, GM-MASE / GM-CRPS. Lower is better.

The decodes: the Timestral decode with score.py of f2c21236 for this run, and with score.py of f2c21236 for the reference. The head: train_head.py of f2c21236, D2Z 15k. n/a: no score at this step.

| Context | Row 1 at 80k | [E+Lrep] at 80k |
|---|---|---|
| 32,768 | 0.7768 / 0.5394 | 0.7717 / 0.5336 |
| 8,192 | 0.7848 / 0.5452 | 0.7807 / 0.5396 |
| 1,024 | 0.8486 / 0.5856 | 0.8574 / 0.5850 |

Row 1 minus [E+Lrep] at the same context (32,768, 8,192 and 1,024). Noise thresholds: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Context | Score | Row | Reference | Diff | Verdict |
|---|---|---|---|---|---|
| 32,768 | GM-MASE | 0.7768 | 0.7717 | +0.0051 | within noise |
| 32,768 | GM-CRPS | 0.5394 | 0.5336 | +0.0058 | within noise |
| 8,192 | GM-MASE | 0.7848 | 0.7807 | +0.0041 | within noise |
| 8,192 | GM-CRPS | 0.5452 | 0.5396 | +0.0056 | within noise |
| 1,024 | GM-MASE | 0.8486 | 0.8574 | -0.0088 | within noise |
| 1,024 | GM-CRPS | 0.5856 | 0.5850 | +0.0006 | within noise |

The terms (GM-MASE / GM-CRPS):

| Run and context | short | medium | long |
|---|---|---|---|
| Row 1 at 80k, 32,768 | 0.7772 / 0.5821 | 0.7674 / 0.4943 | 0.7853 / 0.4821 |
| Row 1 at 80k, 8,192 | 0.7765 / 0.5813 | 0.7848 / 0.5070 | 0.8069 / 0.4957 |
| Row 1 at 80k, 1,024 | 0.7965 / 0.5970 | 0.9146 / 0.5811 | 0.9294 / 0.5608 |
| [E+Lrep] at 80k, 32,768 | 0.7785 / 0.5721 | 0.7574 / 0.4941 | 0.7686 / 0.4803 |
| [E+Lrep] at 80k, 8,192 | 0.7792 / 0.5731 | 0.7732 / 0.5029 | 0.7920 / 0.4946 |
| [E+Lrep] at 80k, 1,024 | 0.8068 / 0.5912 | 0.9173 / 0.5876 | 0.9400 / 0.5664 |

The full-context GM-MASE / GM-CRPS of the other scored stops of Row 1: 10k 0.8333 / 0.5674, 40k 0.7857 / 0.5398.
