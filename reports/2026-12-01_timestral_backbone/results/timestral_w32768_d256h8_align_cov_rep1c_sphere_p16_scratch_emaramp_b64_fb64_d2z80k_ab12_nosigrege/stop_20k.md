**20k stop** of `timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k_ab12_nosigrege`: row 12 of the ablation, the FLAGS of [E+Lrep] `timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k` with one change: `--sigreg-e 0`. 97 configs, GM-MASE / GM-CRPS. Lower is better.

The decodes: the Timestral decode with score.py of f2c21236 for this run, and with score.py of f2c21236 for the reference. The head: train_head.py of f2c21236, D2Z 15k. n/a: no score at this step.

| Context | Row 12 at 20k | [E+Lrep] at 20k |
|---|---|---|
| 32,768 | 0.8193 / 0.5645 | 0.7982 / 0.5511 |
| 8,192 | 0.8209 / 0.5661 | 0.8055 / 0.5571 |
| 1,024 | 0.8654 / 0.5989 | 0.8768 / 0.5962 |

Row 12 minus [E+Lrep] at the same context (32,768, 8,192 and 1,024). Noise thresholds: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Context | Score | Row | Reference | Diff | Verdict |
|---|---|---|---|---|---|
| 32,768 | GM-MASE | 0.8193 | 0.7982 | +0.0211 | worse |
| 32,768 | GM-CRPS | 0.5645 | 0.5511 | +0.0134 | worse |
| 8,192 | GM-MASE | 0.8209 | 0.8055 | +0.0154 | within noise |
| 8,192 | GM-CRPS | 0.5661 | 0.5571 | +0.0090 | within noise |
| 1,024 | GM-MASE | 0.8654 | 0.8768 | -0.0114 | within noise |
| 1,024 | GM-CRPS | 0.5989 | 0.5962 | +0.0027 | within noise |

The terms (GM-MASE / GM-CRPS):

| Run and context | short | medium | long |
|---|---|---|---|
| Row 12 at 20k, 32,768 | 0.8128 / 0.6109 | 0.8232 / 0.5177 | 0.8326 / 0.5005 |
| Row 12 at 20k, 8,192 | 0.8098 / 0.6094 | 0.8279 / 0.5204 | 0.8435 / 0.5076 |
| Row 12 at 20k, 1,024 | 0.8226 / 0.6208 | 0.9167 / 0.5828 | 0.9332 / 0.5601 |
| [E+Lrep] at 20k, 32,768 | 0.8103 / 0.5937 | 0.7761 / 0.5063 | 0.7893 / 0.4937 |
| [E+Lrep] at 20k, 8,192 | 0.8098 / 0.5942 | 0.7891 / 0.5161 | 0.8110 / 0.5081 |
| [E+Lrep] at 20k, 1,024 | 0.8348 / 0.6105 | 0.9278 / 0.5862 | 0.9420 / 0.5696 |

The full-context GM-MASE / GM-CRPS of the other scored stops of Row 12: 10k 0.8255 / 0.5665, 40k 0.7967 / 0.5478, 80k 0.7967 / 0.5434.
