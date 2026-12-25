**40k stop** of `timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k_ab13_nosigregh`: row 13 of the ablation, the FLAGS of [E+Lrep] `timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k` with one change: `--sigreg-h 0`. 97 configs, GM-MASE / GM-CRPS. Lower is better.

The decodes: the Timestral decode with score.py of f2c21236 for this run, and with score.py of f2c21236 for the reference. The head: train_head.py of f2c21236, D2Z 15k. n/a: no score at this step.

| Context | Row 13 at 40k | [E+Lrep] at 40k |
|---|---|---|
| 32,768 | 0.7906 / 0.5446 | 0.7877 / 0.5478 |
| 8,192 | 0.7979 / 0.5487 | 0.7944 / 0.5522 |
| 1,024 | 0.8646 / 0.5909 | 0.8685 / 0.5960 |

Row 13 minus [E+Lrep] at the same context (32,768, 8,192 and 1,024). Noise thresholds: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Context | Score | Row | Reference | Diff | Verdict |
|---|---|---|---|---|---|
| 32,768 | GM-MASE | 0.7906 | 0.7877 | +0.0029 | within noise |
| 32,768 | GM-CRPS | 0.5446 | 0.5478 | -0.0032 | within noise |
| 8,192 | GM-MASE | 0.7979 | 0.7944 | +0.0035 | within noise |
| 8,192 | GM-CRPS | 0.5487 | 0.5522 | -0.0035 | within noise |
| 1,024 | GM-MASE | 0.8646 | 0.8685 | -0.0039 | within noise |
| 1,024 | GM-CRPS | 0.5909 | 0.5960 | -0.0051 | within noise |

The terms (GM-MASE / GM-CRPS):

| Run and context | short | medium | long |
|---|---|---|---|
| Row 13 at 40k, 32,768 | 0.8014 / 0.5892 | 0.7655 / 0.4949 | 0.7881 / 0.4876 |
| Row 13 at 40k, 8,192 | 0.8007 / 0.5890 | 0.7825 / 0.5035 | 0.8060 / 0.4966 |
| Row 13 at 40k, 1,024 | 0.8245 / 0.6069 | 0.9114 / 0.5821 | 0.9289 / 0.5590 |
| [E+Lrep] at 40k, 32,768 | 0.7961 / 0.5899 | 0.7704 / 0.5036 | 0.7832 / 0.4907 |
| [E+Lrep] at 40k, 8,192 | 0.7946 / 0.5888 | 0.7851 / 0.5127 | 0.8034 / 0.5027 |
| [E+Lrep] at 40k, 1,024 | 0.8208 / 0.6041 | 0.9281 / 0.5989 | 0.9421 / 0.5723 |

The full-context GM-MASE / GM-CRPS of the other scored stops of Row 13: 10k 0.8291 / 0.5743.
