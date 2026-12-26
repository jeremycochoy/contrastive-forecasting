**10k stop** of `timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k_ab16_noema_norep`: row 16 of the ablation, the FLAGS of [E+Lrep] `timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k` with one change: `--ema-tau 0 --rep-weight 0` (and no `--rep-positive`). 97 configs, GM-MASE / GM-CRPS. Lower is better.

The decodes: the Timestral decode with score.py of f2c21236 for this run, and with score.py of f2c21236 for the reference. The head: train_head.py of f2c21236, D2Z 15k. n/a: no score at this step.

| Context | Row 16 at 10k | [E+Lrep] at 10k |
|---|---|---|
| 32,768 | 1.2704 / 0.8798 | 0.8531 / 0.5836 |
| 8,192 | 1.2551 / 0.8614 | 0.8543 / 0.5841 |
| 1,024 | 1.2903 / 0.8762 | 0.9068 / 0.6173 |

Row 16 minus [E+Lrep] at the same context (32,768, 8,192 and 1,024). Noise thresholds: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Context | Score | Row | Reference | Diff | Verdict |
|---|---|---|---|---|---|
| 32,768 | GM-MASE | 1.2704 | 0.8531 | +0.4173 | worse |
| 32,768 | GM-CRPS | 0.8798 | 0.5836 | +0.2962 | worse |
| 8,192 | GM-MASE | 1.2551 | 0.8543 | +0.4008 | worse |
| 8,192 | GM-CRPS | 0.8614 | 0.5841 | +0.2773 | worse |
| 1,024 | GM-MASE | 1.2903 | 0.9068 | +0.3835 | worse |
| 1,024 | GM-CRPS | 0.8762 | 0.6173 | +0.2589 | worse |

The terms (GM-MASE / GM-CRPS):

| Run and context | short | medium | long |
|---|---|---|---|
| Row 16 at 10k, 32,768 | 1.3810 / 1.0192 | 1.1504 / 0.7518 | 1.1276 / 0.7003 |
| Row 16 at 10k, 8,192 | 1.3633 / 1.0024 | 1.1332 / 0.7264 | 1.1193 / 0.6865 |
| Row 16 at 10k, 1,024 | 1.3715 / 0.9990 | 1.1915 / 0.7534 | 1.1907 / 0.7229 |
| [E+Lrep] at 10k, 32,768 | 0.8737 / 0.6392 | 0.8207 / 0.5256 | 0.8331 / 0.5104 |
| [E+Lrep] at 10k, 8,192 | 0.8696 / 0.6374 | 0.8279 / 0.5281 | 0.8416 / 0.5140 |
| [E+Lrep] at 10k, 1,024 | 0.8818 / 0.6462 | 0.9311 / 0.5898 | 0.9503 / 0.5731 |
