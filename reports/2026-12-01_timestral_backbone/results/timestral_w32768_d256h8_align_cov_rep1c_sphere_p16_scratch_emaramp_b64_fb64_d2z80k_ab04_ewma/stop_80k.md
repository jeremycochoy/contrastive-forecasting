**80k stop** of `timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k_ab04_ewma`: row 4 of the ablation, the FLAGS of [E+Lrep] `timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k` with one change: `--norm ewma`. 97 configs, GM-MASE / GM-CRPS. Lower is better.

The decodes: the Timestral decode with score.py of f2c21236 for this run, and with score.py of f2c21236 for the reference. The head: train_head.py of f2c21236, D2Z 15k. n/a: no score at this step.

| Context | Row 4 at 80k | [E+Lrep] at 80k |
|---|---|---|
| 32,768 | 0.8831 / 0.6241 | 0.7717 / 0.5336 |
| 8,192 | 0.8853 / 0.6265 | 0.7807 / 0.5396 |
| 1,024 | 0.9132 / 0.6397 | 0.8574 / 0.5850 |

Row 4 minus [E+Lrep] at the same context (32,768, 8,192 and 1,024). Noise thresholds: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Context | Score | Row | Reference | Diff | Verdict |
|---|---|---|---|---|---|
| 32,768 | GM-MASE | 0.8831 | 0.7717 | +0.1114 | worse |
| 32,768 | GM-CRPS | 0.6241 | 0.5336 | +0.0905 | worse |
| 8,192 | GM-MASE | 0.8853 | 0.7807 | +0.1046 | worse |
| 8,192 | GM-CRPS | 0.6265 | 0.5396 | +0.0869 | worse |
| 1,024 | GM-MASE | 0.9132 | 0.8574 | +0.0558 | worse |
| 1,024 | GM-CRPS | 0.6397 | 0.5850 | +0.0547 | worse |

The terms (GM-MASE / GM-CRPS):

| Run and context | short | medium | long |
|---|---|---|---|
| Row 4 at 80k, 32,768 | 0.8416 / 0.6354 | 0.9603 / 0.6422 | 0.9209 / 0.5787 |
| Row 4 at 80k, 8,192 | 0.8430 / 0.6374 | 0.9660 / 0.6461 | 0.9221 / 0.5807 |
| Row 4 at 80k, 1,024 | 0.8549 / 0.6456 | 1.0097 / 0.6618 | 0.9815 / 0.6039 |
| [E+Lrep] at 80k, 32,768 | 0.7785 / 0.5721 | 0.7574 / 0.4941 | 0.7686 / 0.4803 |
| [E+Lrep] at 80k, 8,192 | 0.7792 / 0.5731 | 0.7732 / 0.5029 | 0.7920 / 0.4946 |
| [E+Lrep] at 80k, 1,024 | 0.8068 / 0.5912 | 0.9173 / 0.5876 | 0.9400 / 0.5664 |

The full-context GM-MASE / GM-CRPS of the other scored stops of Row 4: 10k 0.9071 / 0.6375, 40k 0.8885 / 0.6283.
