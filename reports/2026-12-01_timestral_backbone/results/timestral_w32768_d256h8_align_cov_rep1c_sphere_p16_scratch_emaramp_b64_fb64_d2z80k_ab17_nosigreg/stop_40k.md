**40k stop** of `timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k_ab17_nosigreg`: row 17 of the ablation, the FLAGS of [E+Lrep] `timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k` with one change: `--sigreg-e 0 --sigreg-h 0`. 97 configs, GM-MASE / GM-CRPS. Lower is better.

The decodes: the Timestral decode with score.py of f2c21236 for this run, and with score.py of f2c21236 for the reference. The head: train_head.py of f2c21236, D2Z 15k. n/a: no score at this step.

| Context | Row 17 at 40k | [E+Lrep] at 40k |
|---|---|---|
| 32,768 | 0.7781 / 0.5356 | 0.7877 / 0.5478 |
| 8,192 | 0.7860 / 0.5424 | 0.7944 / 0.5522 |
| 1,024 | 0.8623 / 0.5884 | 0.8685 / 0.5960 |

Row 17 minus [E+Lrep] at the same context (32,768, 8,192 and 1,024). Noise thresholds: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Context | Score | Row | Reference | Diff | Verdict |
|---|---|---|---|---|---|
| 32,768 | GM-MASE | 0.7781 | 0.7877 | -0.0096 | within noise |
| 32,768 | GM-CRPS | 0.5356 | 0.5478 | -0.0122 | better |
| 8,192 | GM-MASE | 0.7860 | 0.7944 | -0.0084 | within noise |
| 8,192 | GM-CRPS | 0.5424 | 0.5522 | -0.0098 | within noise |
| 1,024 | GM-MASE | 0.8623 | 0.8685 | -0.0062 | within noise |
| 1,024 | GM-CRPS | 0.5884 | 0.5960 | -0.0076 | within noise |

The terms (GM-MASE / GM-CRPS):

| Run and context | short | medium | long |
|---|---|---|---|
| Row 17 at 40k, 32,768 | 0.7878 / 0.5764 | 0.7514 / 0.4852 | 0.7801 / 0.4881 |
| Row 17 at 40k, 8,192 | 0.7890 / 0.5781 | 0.7678 / 0.4984 | 0.7964 / 0.4995 |
| Row 17 at 40k, 1,024 | 0.8179 / 0.5977 | 0.9141 / 0.5861 | 0.9342 / 0.5667 |
| [E+Lrep] at 40k, 32,768 | 0.7961 / 0.5899 | 0.7704 / 0.5036 | 0.7832 / 0.4907 |
| [E+Lrep] at 40k, 8,192 | 0.7946 / 0.5888 | 0.7851 / 0.5127 | 0.8034 / 0.5027 |
| [E+Lrep] at 40k, 1,024 | 0.8208 / 0.6041 | 0.9281 / 0.5989 | 0.9421 / 0.5723 |

The full-context GM-MASE / GM-CRPS of the other scored stops of Row 17: 10k 0.8076 / 0.5672.
