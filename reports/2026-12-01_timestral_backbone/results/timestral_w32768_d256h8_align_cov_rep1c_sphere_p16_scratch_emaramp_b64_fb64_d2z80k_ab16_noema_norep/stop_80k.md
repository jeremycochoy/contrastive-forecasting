**80k stop** of `timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k_ab16_noema_norep`: row 16 of the ablation, the FLAGS of [E+Lrep] `timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k` with one change: `--ema-tau 0 --rep-weight 0` (and no `--rep-positive`). 97 configs, GM-MASE / GM-CRPS. Lower is better.

The decodes: the Timestral decode with score.py of f2c21236 for this run, and with score.py of f2c21236 for the reference. The head: train_head.py of f2c21236, D2Z 15k. n/a: no score at this step.

| Context | Row 16 at 80k | [E+Lrep] at 80k |
|---|---|---|
| 32,768 | 1.6897 / 1.1488 | 0.7717 / 0.5336 |
| 8,192 | 1.6220 / 1.1017 | 0.7807 / 0.5396 |
| 1,024 | 1.5575 / 1.0555 | 0.8574 / 0.5850 |

Row 16 minus [E+Lrep] at the same context (32,768, 8,192 and 1,024). Noise thresholds: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Context | Score | Row | Reference | Diff | Verdict |
|---|---|---|---|---|---|
| 32,768 | GM-MASE | 1.6897 | 0.7717 | +0.9180 | worse |
| 32,768 | GM-CRPS | 1.1488 | 0.5336 | +0.6152 | worse |
| 8,192 | GM-MASE | 1.6220 | 0.7807 | +0.8413 | worse |
| 8,192 | GM-CRPS | 1.1017 | 0.5396 | +0.5621 | worse |
| 1,024 | GM-MASE | 1.5575 | 0.8574 | +0.7001 | worse |
| 1,024 | GM-CRPS | 1.0555 | 0.5850 | +0.4705 | worse |

The terms (GM-MASE / GM-CRPS):

| Run and context | short | medium | long |
|---|---|---|---|
| Row 16 at 80k, 32,768 | 1.7686 / 1.2939 | 1.6148 / 1.0330 | 1.5690 / 0.9355 |
| Row 16 at 80k, 8,192 | 1.7175 / 1.2597 | 1.5301 / 0.9716 | 1.4802 / 0.8797 |
| Row 16 at 80k, 1,024 | 1.6415 / 1.1936 | 1.4668 / 0.9284 | 1.4413 / 0.8694 |
| [E+Lrep] at 80k, 32,768 | 0.7785 / 0.5721 | 0.7574 / 0.4941 | 0.7686 / 0.4803 |
| [E+Lrep] at 80k, 8,192 | 0.7792 / 0.5731 | 0.7732 / 0.5029 | 0.7920 / 0.4946 |
| [E+Lrep] at 80k, 1,024 | 0.8068 / 0.5912 | 0.9173 / 0.5876 | 0.9400 / 0.5664 |

The full-context GM-MASE / GM-CRPS of the other scored stops of Row 16: 10k 1.2704 / 0.8798, 40k 1.7496 / 1.1828.
