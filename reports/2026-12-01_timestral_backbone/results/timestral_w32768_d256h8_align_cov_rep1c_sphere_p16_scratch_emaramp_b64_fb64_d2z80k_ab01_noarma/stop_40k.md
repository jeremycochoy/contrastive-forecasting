**40k stop** of `timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k_ab01_noarma`: row 1 of the ablation, the FLAGS of [E+Lrep] `timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k` with one change: `--arma-ratio 0`. 97 configs, GM-MASE / GM-CRPS. Lower is better.

The decodes: the Timestral decode with score.py of f2c21236 for this run, and with score.py of f2c21236 for the reference. The head: train_head.py of f2c21236, D2Z 15k. n/a: no score at this step.

| Context | Row 1 at 40k | [E+Lrep] at 40k |
|---|---|---|
| 32,768 | 0.7857 / 0.5398 | 0.7877 / 0.5478 |
| 8,192 | 0.7938 / 0.5441 | 0.7944 / 0.5522 |
| 1,024 | 0.8574 / 0.5848 | 0.8685 / 0.5960 |

Row 1 minus [E+Lrep] at the same context (32,768, 8,192 and 1,024). Noise thresholds: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Context | Score | Row | Reference | Diff | Verdict |
|---|---|---|---|---|---|
| 32,768 | GM-MASE | 0.7857 | 0.7877 | -0.0020 | within noise |
| 32,768 | GM-CRPS | 0.5398 | 0.5478 | -0.0080 | within noise |
| 8,192 | GM-MASE | 0.7938 | 0.7944 | -0.0006 | within noise |
| 8,192 | GM-CRPS | 0.5441 | 0.5522 | -0.0081 | within noise |
| 1,024 | GM-MASE | 0.8574 | 0.8685 | -0.0111 | within noise |
| 1,024 | GM-CRPS | 0.5848 | 0.5960 | -0.0112 | better |

The terms (GM-MASE / GM-CRPS):

| Run and context | short | medium | long |
|---|---|---|---|
| Row 1 at 40k, 32,768 | 0.7937 / 0.5808 | 0.7691 / 0.4975 | 0.7814 / 0.4835 |
| Row 1 at 40k, 8,192 | 0.7919 / 0.5793 | 0.7870 / 0.5057 | 0.8058 / 0.4965 |
| Row 1 at 40k, 1,024 | 0.8111 / 0.5948 | 0.9108 / 0.5797 | 0.9336 / 0.5642 |
| [E+Lrep] at 40k, 32,768 | 0.7961 / 0.5899 | 0.7704 / 0.5036 | 0.7832 / 0.4907 |
| [E+Lrep] at 40k, 8,192 | 0.7946 / 0.5888 | 0.7851 / 0.5127 | 0.8034 / 0.5027 |
| [E+Lrep] at 40k, 1,024 | 0.8208 / 0.6041 | 0.9281 / 0.5989 | 0.9421 / 0.5723 |

The full-context GM-MASE / GM-CRPS of the other scored stops of Row 1: 10k 0.8333 / 0.5674.
