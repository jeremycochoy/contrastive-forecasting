**40k stop** of `timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k_ab03_nomixup`: row 3 of the ablation, the FLAGS of [E+Lrep] `timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k` with one change: `--mixup-p 0`. 97 configs, GM-MASE / GM-CRPS. Lower is better.

The decodes: the Timestral decode with score.py of f2c21236 for this run, and with score.py of f2c21236 for the reference. The head: train_head.py of f2c21236, D2Z 15k. n/a: no score at this step.

| Context | Row 3 at 40k | [E+Lrep] at 40k |
|---|---|---|
| 32,768 | 0.7972 / 0.5516 | 0.7877 / 0.5478 |
| 8,192 | 0.8048 / 0.5585 | 0.7944 / 0.5522 |
| 1,024 | 0.8731 / 0.5956 | 0.8685 / 0.5960 |

Row 3 minus [E+Lrep] at the same context (32,768, 8,192 and 1,024). Noise thresholds: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Context | Score | Row | Reference | Diff | Verdict |
|---|---|---|---|---|---|
| 32,768 | GM-MASE | 0.7972 | 0.7877 | +0.0095 | within noise |
| 32,768 | GM-CRPS | 0.5516 | 0.5478 | +0.0038 | within noise |
| 8,192 | GM-MASE | 0.8048 | 0.7944 | +0.0104 | within noise |
| 8,192 | GM-CRPS | 0.5585 | 0.5522 | +0.0063 | within noise |
| 1,024 | GM-MASE | 0.8731 | 0.8685 | +0.0046 | within noise |
| 1,024 | GM-CRPS | 0.5956 | 0.5960 | -0.0004 | within noise |

The terms (GM-MASE / GM-CRPS):

| Run and context | short | medium | long |
|---|---|---|---|
| Row 3 at 40k, 32,768 | 0.8061 / 0.5974 | 0.7814 / 0.5030 | 0.7897 / 0.4908 |
| Row 3 at 40k, 8,192 | 0.8052 / 0.5985 | 0.7932 / 0.5130 | 0.8156 / 0.5072 |
| Row 3 at 40k, 1,024 | 0.8313 / 0.6126 | 0.9194 / 0.5831 | 0.9427 / 0.5652 |
| [E+Lrep] at 40k, 32,768 | 0.7961 / 0.5899 | 0.7704 / 0.5036 | 0.7832 / 0.4907 |
| [E+Lrep] at 40k, 8,192 | 0.7946 / 0.5888 | 0.7851 / 0.5127 | 0.8034 / 0.5027 |
| [E+Lrep] at 40k, 1,024 | 0.8208 / 0.6041 | 0.9281 / 0.5989 | 0.9421 / 0.5723 |

The full-context GM-MASE / GM-CRPS of the other scored stops of Row 3: 10k 0.8513 / 0.5756.
