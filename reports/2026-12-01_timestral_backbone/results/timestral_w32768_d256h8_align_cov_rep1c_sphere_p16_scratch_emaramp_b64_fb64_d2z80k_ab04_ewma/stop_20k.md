**20k stop** of `timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k_ab04_ewma`: row 4 of the ablation, the FLAGS of [E+Lrep] `timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k` with one change: `--norm ewma`. 97 configs, GM-MASE / GM-CRPS. Lower is better.

The decodes: the Timestral decode with score.py of f2c21236 for this run, and with score.py of f2c21236 for the reference. The head: train_head.py of f2c21236, D2Z 15k. n/a: no score at this step.

| Context | Row 4 at 20k | [E+Lrep] at 20k |
|---|---|---|
| 32,768 | 0.8982 / 0.6326 | 0.7982 / 0.5511 |
| 8,192 | 0.8977 / 0.6321 | 0.8055 / 0.5571 |
| 1,024 | 0.9307 / 0.6504 | 0.8768 / 0.5962 |

Row 4 minus [E+Lrep] at the same context (32,768, 8,192 and 1,024). Noise thresholds: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Context | Score | Row | Reference | Diff | Verdict |
|---|---|---|---|---|---|
| 32,768 | GM-MASE | 0.8982 | 0.7982 | +0.1000 | worse |
| 32,768 | GM-CRPS | 0.6326 | 0.5511 | +0.0815 | worse |
| 8,192 | GM-MASE | 0.8977 | 0.8055 | +0.0922 | worse |
| 8,192 | GM-CRPS | 0.6321 | 0.5571 | +0.0750 | worse |
| 1,024 | GM-MASE | 0.9307 | 0.8768 | +0.0539 | worse |
| 1,024 | GM-CRPS | 0.6504 | 0.5962 | +0.0542 | worse |

The terms (GM-MASE / GM-CRPS):

| Run and context | short | medium | long |
|---|---|---|---|
| Row 4 at 20k, 32,768 | 0.8618 / 0.6493 | 0.9682 / 0.6434 | 0.9284 / 0.5809 |
| Row 4 at 20k, 8,192 | 0.8609 / 0.6489 | 0.9687 / 0.6427 | 0.9282 / 0.5807 |
| Row 4 at 20k, 1,024 | 0.8774 / 0.6607 | 1.0194 / 0.6656 | 0.9916 / 0.6100 |
| [E+Lrep] at 20k, 32,768 | 0.8103 / 0.5937 | 0.7761 / 0.5063 | 0.7893 / 0.4937 |
| [E+Lrep] at 20k, 8,192 | 0.8098 / 0.5942 | 0.7891 / 0.5161 | 0.8110 / 0.5081 |
| [E+Lrep] at 20k, 1,024 | 0.8348 / 0.6105 | 0.9278 / 0.5862 | 0.9420 / 0.5696 |

The full-context GM-MASE / GM-CRPS of the other scored stops of Row 4: 10k 0.9071 / 0.6375, 40k 0.8885 / 0.6283, 80k 0.8831 / 0.6241.
