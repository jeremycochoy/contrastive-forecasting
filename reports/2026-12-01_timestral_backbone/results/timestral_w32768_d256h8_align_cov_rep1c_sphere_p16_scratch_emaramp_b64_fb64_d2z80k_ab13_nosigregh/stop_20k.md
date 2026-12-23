**20k stop** of `timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k_ab13_nosigregh`: row 13 of the ablation, the FLAGS of [E+Lrep] `timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k` with one change: `--sigreg-h 0`. 97 configs, GM-MASE / GM-CRPS. Lower is better.

The decodes: the Timestral decode with score.py of f2c21236 for this run, and with score.py of f2c21236 for the reference. The head: train_head.py of f2c21236, D2Z 15k. n/a: no score at this step.

| Context | Row 13 at 20k | [E+Lrep] at 20k |
|---|---|---|
| 32,768 | 0.8025 / 0.5468 | 0.7982 / 0.5511 |
| 8,192 | 0.8083 / 0.5513 | 0.8055 / 0.5571 |
| 1,024 | 0.8734 / 0.5983 | 0.8768 / 0.5962 |

Row 13 minus [E+Lrep] at the same context (32,768, 8,192 and 1,024). Noise thresholds: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Context | Score | Row | Reference | Diff | Verdict |
|---|---|---|---|---|---|
| 32,768 | GM-MASE | 0.8025 | 0.7982 | +0.0043 | within noise |
| 32,768 | GM-CRPS | 0.5468 | 0.5511 | -0.0043 | within noise |
| 8,192 | GM-MASE | 0.8083 | 0.8055 | +0.0028 | within noise |
| 8,192 | GM-CRPS | 0.5513 | 0.5571 | -0.0058 | within noise |
| 1,024 | GM-MASE | 0.8734 | 0.8768 | -0.0034 | within noise |
| 1,024 | GM-CRPS | 0.5983 | 0.5962 | +0.0021 | within noise |

The terms (GM-MASE / GM-CRPS):

| Run and context | short | medium | long |
|---|---|---|---|
| Row 13 at 20k, 32,768 | 0.8117 / 0.5922 | 0.7818 / 0.5001 | 0.7995 / 0.4849 |
| Row 13 at 20k, 8,192 | 0.8113 / 0.5928 | 0.7934 / 0.5076 | 0.8156 / 0.4950 |
| Row 13 at 20k, 1,024 | 0.8254 / 0.6086 | 0.9301 / 0.5962 | 0.9510 / 0.5741 |
| [E+Lrep] at 20k, 32,768 | 0.8103 / 0.5937 | 0.7761 / 0.5063 | 0.7893 / 0.4937 |
| [E+Lrep] at 20k, 8,192 | 0.8098 / 0.5942 | 0.7891 / 0.5161 | 0.8110 / 0.5081 |
| [E+Lrep] at 20k, 1,024 | 0.8348 / 0.6105 | 0.9278 / 0.5862 | 0.9420 / 0.5696 |

The full-context GM-MASE / GM-CRPS of the other scored stops of Row 13: 10k 0.8291 / 0.5743, 40k 0.7906 / 0.5446, 80k 0.7737 / 0.5466.
