**80k stop** of `timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k_ab08_noconv`: row 8 of the ablation, the FLAGS of [E+Lrep] `timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k` with one change: `--conv-kernel 0`. 97 configs, GM-MASE / GM-CRPS. Lower is better.

The decodes: the Timestral decode with score.py of f2c21236 for this run, and with score.py of f2c21236 for the reference. The head: train_head.py of f2c21236, D2Z 15k. n/a: no score at this step.

| Context | Row 8 at 80k | [E+Lrep] at 80k |
|---|---|---|
| 32,768 | 0.7859 / 0.5469 | 0.7717 / 0.5336 |
| 8,192 | 0.7951 / 0.5550 | 0.7807 / 0.5396 |
| 1,024 | 0.8693 / 0.6003 | 0.8574 / 0.5850 |

Row 8 minus [E+Lrep] at the same context (32,768, 8,192 and 1,024). Noise thresholds: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Context | Score | Row | Reference | Diff | Verdict |
|---|---|---|---|---|---|
| 32,768 | GM-MASE | 0.7859 | 0.7717 | +0.0142 | within noise |
| 32,768 | GM-CRPS | 0.5469 | 0.5336 | +0.0133 | worse |
| 8,192 | GM-MASE | 0.7951 | 0.7807 | +0.0144 | within noise |
| 8,192 | GM-CRPS | 0.5550 | 0.5396 | +0.0154 | worse |
| 1,024 | GM-MASE | 0.8693 | 0.8574 | +0.0119 | within noise |
| 1,024 | GM-CRPS | 0.6003 | 0.5850 | +0.0153 | worse |

The terms (GM-MASE / GM-CRPS):

| Run and context | short | medium | long |
|---|---|---|---|
| Row 8 at 80k, 32,768 | 0.7968 / 0.6029 | 0.7665 / 0.4862 | 0.7773 / 0.4765 |
| Row 8 at 80k, 8,192 | 0.7945 / 0.6033 | 0.7861 / 0.4999 | 0.8059 / 0.4951 |
| Row 8 at 80k, 1,024 | 0.8237 / 0.6225 | 0.9258 / 0.5858 | 0.9399 / 0.5595 |
| [E+Lrep] at 80k, 32,768 | 0.7785 / 0.5721 | 0.7574 / 0.4941 | 0.7686 / 0.4803 |
| [E+Lrep] at 80k, 8,192 | 0.7792 / 0.5731 | 0.7732 / 0.5029 | 0.7920 / 0.4946 |
| [E+Lrep] at 80k, 1,024 | 0.8068 / 0.5912 | 0.9173 / 0.5876 | 0.9400 / 0.5664 |

The full-context GM-MASE / GM-CRPS of the other scored stops of Row 8: 10k 0.8413 / 0.5699, 20k 0.8191 / 0.5580, 40k 0.8017 / 0.5542.
