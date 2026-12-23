**80k stop** of `timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k_ab11_noema`: row 11 of the ablation, the FLAGS of [E+Lrep] `timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k` with one change: `--ema-tau 0`. 97 configs, GM-MASE / GM-CRPS. Lower is better.

The decodes: the Timestral decode with score.py of f2c21236 for this run, and with score.py of f2c21236 for the reference. The head: train_head.py of f2c21236, D2Z 15k. n/a: no score at this step.

| Context | Row 11 at 80k | [E+Lrep] at 80k |
|---|---|---|
| 32,768 | 1.7475 / 1.1749 | 0.7717 / 0.5336 |
| 8,192 | 1.6737 / 1.1337 | 0.7807 / 0.5396 |
| 1,024 | 1.5641 / 1.0555 | 0.8574 / 0.5850 |

Row 11 minus [E+Lrep] at the same context (32,768, 8,192 and 1,024). Noise thresholds: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Context | Score | Row | Reference | Diff | Verdict |
|---|---|---|---|---|---|
| 32,768 | GM-MASE | 1.7475 | 0.7717 | +0.9758 | worse |
| 32,768 | GM-CRPS | 1.1749 | 0.5336 | +0.6413 | worse |
| 8,192 | GM-MASE | 1.6737 | 0.7807 | +0.8930 | worse |
| 8,192 | GM-CRPS | 1.1337 | 0.5396 | +0.5941 | worse |
| 1,024 | GM-MASE | 1.5641 | 0.8574 | +0.7067 | worse |
| 1,024 | GM-CRPS | 1.0555 | 0.5850 | +0.4705 | worse |

The terms (GM-MASE / GM-CRPS):

| Run and context | short | medium | long |
|---|---|---|---|
| Row 11 at 80k, 32,768 | 1.8082 / 1.3096 | 1.6897 / 1.0670 | 1.6529 / 0.9738 |
| Row 11 at 80k, 8,192 | 1.7546 / 1.2769 | 1.5937 / 1.0181 | 1.5533 / 0.9245 |
| Row 11 at 80k, 1,024 | 1.6453 / 1.1890 | 1.4702 / 0.9325 | 1.4574 / 0.8744 |
| [E+Lrep] at 80k, 32,768 | 0.7785 / 0.5721 | 0.7574 / 0.4941 | 0.7686 / 0.4803 |
| [E+Lrep] at 80k, 8,192 | 0.7792 / 0.5731 | 0.7732 / 0.5029 | 0.7920 / 0.4946 |
| [E+Lrep] at 80k, 1,024 | 0.8068 / 0.5912 | 0.9173 / 0.5876 | 0.9400 / 0.5664 |

The full-context GM-MASE / GM-CRPS of the other scored stops of Row 11: 10k 1.2694 / 0.8600, 40k 1.7928 / 1.2083.
