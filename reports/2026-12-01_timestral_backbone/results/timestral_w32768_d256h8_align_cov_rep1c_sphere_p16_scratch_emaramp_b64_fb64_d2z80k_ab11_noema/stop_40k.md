**40k stop** of `timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k_ab11_noema`: row 11 of the ablation, the FLAGS of [E+Lrep] `timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k` with one change: `--ema-tau 0`. 97 configs, GM-MASE / GM-CRPS. Lower is better.

The decodes: the Timestral decode with score.py of f2c21236 for this run, and with score.py of f2c21236 for the reference. The head: train_head.py of f2c21236, D2Z 15k. n/a: no score at this step.

| Context | Row 11 at 40k | [E+Lrep] at 40k |
|---|---|---|
| 32,768 | 1.7928 / 1.2083 | 0.7877 / 0.5478 |
| 8,192 | 1.6874 / 1.1469 | 0.7944 / 0.5522 |
| 1,024 | 1.5684 / 1.0603 | 0.8685 / 0.5960 |

Row 11 minus [E+Lrep] at the same context (32,768, 8,192 and 1,024). Noise thresholds: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Context | Score | Row | Reference | Diff | Verdict |
|---|---|---|---|---|---|
| 32,768 | GM-MASE | 1.7928 | 0.7877 | +1.0051 | worse |
| 32,768 | GM-CRPS | 1.2083 | 0.5478 | +0.6605 | worse |
| 8,192 | GM-MASE | 1.6874 | 0.7944 | +0.8930 | worse |
| 8,192 | GM-CRPS | 1.1469 | 0.5522 | +0.5947 | worse |
| 1,024 | GM-MASE | 1.5684 | 0.8685 | +0.6999 | worse |
| 1,024 | GM-CRPS | 1.0603 | 0.5960 | +0.4643 | worse |

The terms (GM-MASE / GM-CRPS):

| Run and context | short | medium | long |
|---|---|---|---|
| Row 11 at 40k, 32,768 | 1.8386 / 1.3385 | 1.7574 / 1.1066 | 1.7118 / 1.0094 |
| Row 11 at 40k, 8,192 | 1.7566 / 1.2876 | 1.6222 / 1.0328 | 1.5800 / 0.9406 |
| Row 11 at 40k, 1,024 | 1.6491 / 1.1960 | 1.4749 / 0.9331 | 1.4623 / 0.8787 |
| [E+Lrep] at 40k, 32,768 | 0.7961 / 0.5899 | 0.7704 / 0.5036 | 0.7832 / 0.4907 |
| [E+Lrep] at 40k, 8,192 | 0.7946 / 0.5888 | 0.7851 / 0.5127 | 0.8034 / 0.5027 |
| [E+Lrep] at 40k, 1,024 | 0.8208 / 0.6041 | 0.9281 / 0.5989 | 0.9421 / 0.5723 |

The full-context GM-MASE / GM-CRPS of the other scored stops of Row 11: 10k 1.2694 / 0.8600.
