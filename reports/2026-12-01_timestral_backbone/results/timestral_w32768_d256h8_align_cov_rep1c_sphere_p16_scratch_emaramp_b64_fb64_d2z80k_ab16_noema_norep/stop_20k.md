**20k stop** of `timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k_ab16_noema_norep`: row 16 of the ablation, the FLAGS of [E+Lrep] `timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k` with one change: `--ema-tau 0 --rep-weight 0` (and no `--rep-positive`). 97 configs, GM-MASE / GM-CRPS. Lower is better.

The decodes: the Timestral decode with score.py of f2c21236 for this run, and with score.py of f2c21236 for the reference. The head: train_head.py of f2c21236, D2Z 15k. n/a: no score at this step.

| Context | Row 16 at 20k | [E+Lrep] at 20k |
|---|---|---|
| 32,768 | 1.6030 / 1.1045 | 0.7982 / 0.5511 |
| 8,192 | 1.5565 / 1.0735 | 0.8055 / 0.5571 |
| 1,024 | 1.5474 / 1.0492 | 0.8768 / 0.5962 |

Row 16 minus [E+Lrep] at the same context (32,768, 8,192 and 1,024). Noise thresholds: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Context | Score | Row | Reference | Diff | Verdict |
|---|---|---|---|---|---|
| 32,768 | GM-MASE | 1.6030 | 0.7982 | +0.8048 | worse |
| 32,768 | GM-CRPS | 1.1045 | 0.5511 | +0.5534 | worse |
| 8,192 | GM-MASE | 1.5565 | 0.8055 | +0.7510 | worse |
| 8,192 | GM-CRPS | 1.0735 | 0.5571 | +0.5164 | worse |
| 1,024 | GM-MASE | 1.5474 | 0.8768 | +0.6706 | worse |
| 1,024 | GM-CRPS | 1.0492 | 0.5962 | +0.4530 | worse |

The terms (GM-MASE / GM-CRPS):

| Run and context | short | medium | long |
|---|---|---|---|
| Row 16 at 20k, 32,768 | 1.6847 / 1.2386 | 1.5193 / 0.9889 | 1.4848 / 0.9136 |
| Row 16 at 20k, 8,192 | 1.6487 / 1.2175 | 1.4609 / 0.9464 | 1.4261 / 0.8757 |
| Row 16 at 20k, 1,024 | 1.6252 / 1.1854 | 1.4604 / 0.9232 | 1.4420 / 0.8663 |
| [E+Lrep] at 20k, 32,768 | 0.8103 / 0.5937 | 0.7761 / 0.5063 | 0.7893 / 0.4937 |
| [E+Lrep] at 20k, 8,192 | 0.8098 / 0.5942 | 0.7891 / 0.5161 | 0.8110 / 0.5081 |
| [E+Lrep] at 20k, 1,024 | 0.8348 / 0.6105 | 0.9278 / 0.5862 | 0.9420 / 0.5696 |

The full-context GM-MASE / GM-CRPS of the other scored stops of Row 16: 10k 1.2704 / 0.8798, 40k 1.7496 / 1.1828, 80k 1.6897 / 1.1488.
