**20k stop** of `timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k_ab08_noconv`: row 8 of the ablation, the FLAGS of [E+Lrep] `timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k` with one change: `--conv-kernel 0`. 97 configs, GM-MASE / GM-CRPS. Lower is better.

The decodes: the Timestral decode with score.py of f2c21236 for this run, and with score.py of f2c21236 for the reference. The head: train_head.py of f2c21236, D2Z 15k. n/a: no score at this step.

| Context | Row 8 at 20k | [E+Lrep] at 20k |
|---|---|---|
| 32,768 | 0.8191 / 0.5580 | 0.7982 / 0.5511 |
| 8,192 | 0.8270 / 0.5625 | 0.8055 / 0.5571 |
| 1,024 | 0.8828 / 0.6027 | 0.8768 / 0.5962 |

Row 8 minus [E+Lrep] at the same context (32,768, 8,192 and 1,024). Noise thresholds: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Context | Score | Row | Reference | Diff | Verdict |
|---|---|---|---|---|---|
| 32,768 | GM-MASE | 0.8191 | 0.7982 | +0.0209 | worse |
| 32,768 | GM-CRPS | 0.5580 | 0.5511 | +0.0069 | within noise |
| 8,192 | GM-MASE | 0.8270 | 0.8055 | +0.0215 | worse |
| 8,192 | GM-CRPS | 0.5625 | 0.5571 | +0.0054 | within noise |
| 1,024 | GM-MASE | 0.8828 | 0.8768 | +0.0060 | within noise |
| 1,024 | GM-CRPS | 0.6027 | 0.5962 | +0.0065 | within noise |

The terms (GM-MASE / GM-CRPS):

| Run and context | short | medium | long |
|---|---|---|---|
| Row 8 at 20k, 32,768 | 0.8233 / 0.6069 | 0.8165 / 0.5135 | 0.8106 / 0.4866 |
| Row 8 at 20k, 8,192 | 0.8223 / 0.6061 | 0.8300 / 0.5199 | 0.8363 / 0.5007 |
| Row 8 at 20k, 1,024 | 0.8466 / 0.6230 | 0.9242 / 0.5896 | 0.9407 / 0.5649 |
| [E+Lrep] at 20k, 32,768 | 0.8103 / 0.5937 | 0.7761 / 0.5063 | 0.7893 / 0.4937 |
| [E+Lrep] at 20k, 8,192 | 0.8098 / 0.5942 | 0.7891 / 0.5161 | 0.8110 / 0.5081 |
| [E+Lrep] at 20k, 1,024 | 0.8348 / 0.6105 | 0.9278 / 0.5862 | 0.9420 / 0.5696 |

The full-context GM-MASE / GM-CRPS of the other scored stops of Row 8: 10k 0.8413 / 0.5699, 40k 0.8017 / 0.5542, 80k 0.7859 / 0.5469.
