**40k stop** of `timestral_w32768_d256h8_tau25_cw20_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k_abC0_seed3` (row C0 of the seed band: the FLAGS of blue with the sphere `timestral_w32768_d256h8_tau25_cw20_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k` with `--seed 3` (code f2c21236), the trainer on cf-513bh, the head and the scores on cf-513bg). 97 configs, GM-MASE / GM-CRPS. Lower is better.

The decodes: this run, the Timestral decode with score.py of f2c21236 (the code of its trainer at this stop); blue with the sphere, the Timestral decode with score.py of f2c21236. n/a: no score at this step.

| Context | This run at 40k | blue with the sphere (seed 1) at 40k |
|---|---|---|
| 32,768 | 0.8050 / 0.5635 | 0.7766 / 0.5417 |
| 8,192 | 0.8091 / 0.5658 | 0.7833 / 0.5465 |
| 1,024 | 0.8803 / 0.6195 | 0.8619 / 0.5924 |

This run minus the reference at the same context (32,768, 8,192 and 1,024). Noise thresholds: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Context | Reference | Score | Ours | Reference value | Diff | Verdict |
|---|---|---|---|---|---|---|
| 32,768 | blue with the sphere (seed 1) at 40k | GM-MASE | 0.8050 | 0.7766 | +0.0284 | worse |
| 32,768 | blue with the sphere (seed 1) at 40k | GM-CRPS | 0.5635 | 0.5417 | +0.0218 | worse |
| 8,192 | blue with the sphere (seed 1) at 40k | GM-MASE | 0.8091 | 0.7833 | +0.0258 | worse |
| 8,192 | blue with the sphere (seed 1) at 40k | GM-CRPS | 0.5658 | 0.5465 | +0.0193 | worse |
| 1,024 | blue with the sphere (seed 1) at 40k | GM-MASE | 0.8803 | 0.8619 | +0.0184 | within noise |
| 1,024 | blue with the sphere (seed 1) at 40k | GM-CRPS | 0.6195 | 0.5924 | +0.0271 | worse |

The terms (GM-MASE / GM-CRPS):

| Run and context | short | medium | long |
|---|---|---|---|
| This run at 40k, 32,768 | 0.8106 / 0.6224 | 0.7959 / 0.5024 | 0.7995 / 0.4870 |
| This run at 40k, 8,192 | 0.8088 / 0.6222 | 0.8051 / 0.5053 | 0.8141 / 0.4942 |
| This run at 40k, 1,024 | 0.8381 / 0.6479 | 0.9368 / 0.5976 | 0.9406 / 0.5711 |
| blue with the sphere (seed 1) at 40k, 32,768 | 0.7923 / 0.5904 | 0.7491 / 0.4898 | 0.7638 / 0.4780 |
| blue with the sphere (seed 1) at 40k, 8,192 | 0.7909 / 0.5902 | 0.7611 / 0.4968 | 0.7861 / 0.4915 |
| blue with the sphere (seed 1) at 40k, 1,024 | 0.8196 / 0.6096 | 0.9179 / 0.5829 | 0.9233 / 0.5587 |

The full-context GM-MASE / GM-CRPS of the other scored stops of this run: 10k 0.8768 / 0.5974, 20k 0.8225 / 0.5623, 80k 0.7832 / 0.5559.
