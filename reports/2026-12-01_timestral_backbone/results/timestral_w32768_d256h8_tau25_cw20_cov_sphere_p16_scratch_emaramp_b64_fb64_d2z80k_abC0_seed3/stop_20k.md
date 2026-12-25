**20k stop** of `timestral_w32768_d256h8_tau25_cw20_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k_abC0_seed3` (row C0 of the seed band: the FLAGS of blue with the sphere `timestral_w32768_d256h8_tau25_cw20_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k` with `--seed 3` (code f2c21236), the trainer on cf-513bh, the head and the scores on cf-513bg). 97 configs, GM-MASE / GM-CRPS. Lower is better.

The decodes: this run, the Timestral decode with score.py of f2c21236 (the code of its trainer at this stop); blue with the sphere, the Timestral decode with score.py of f2c21236. n/a: no score at this step.

| Context | This run at 20k | blue with the sphere (seed 1) at 20k |
|---|---|---|
| 32,768 | 0.8225 / 0.5623 | 0.7925 / 0.5469 |
| 8,192 | 0.8257 / 0.5658 | 0.7976 / 0.5494 |
| 1,024 | 0.8892 / 0.6119 | 0.8851 / 0.6006 |

This run minus the reference at the same context (32,768, 8,192 and 1,024). Noise thresholds: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Context | Reference | Score | Ours | Reference value | Diff | Verdict |
|---|---|---|---|---|---|---|
| 32,768 | blue with the sphere (seed 1) at 20k | GM-MASE | 0.8225 | 0.7925 | +0.0300 | worse |
| 32,768 | blue with the sphere (seed 1) at 20k | GM-CRPS | 0.5623 | 0.5469 | +0.0154 | worse |
| 8,192 | blue with the sphere (seed 1) at 20k | GM-MASE | 0.8257 | 0.7976 | +0.0281 | worse |
| 8,192 | blue with the sphere (seed 1) at 20k | GM-CRPS | 0.5658 | 0.5494 | +0.0164 | worse |
| 1,024 | blue with the sphere (seed 1) at 20k | GM-MASE | 0.8892 | 0.8851 | +0.0041 | within noise |
| 1,024 | blue with the sphere (seed 1) at 20k | GM-CRPS | 0.6119 | 0.6006 | +0.0113 | worse |

The terms (GM-MASE / GM-CRPS):

| Run and context | short | medium | long |
|---|---|---|---|
| This run at 20k, 32,768 | 0.8203 / 0.6045 | 0.8159 / 0.5189 | 0.8351 / 0.5043 |
| This run at 20k, 8,192 | 0.8189 / 0.6054 | 0.8229 / 0.5234 | 0.8465 / 0.5124 |
| This run at 20k, 1,024 | 0.8388 / 0.6214 | 0.9524 / 0.6075 | 0.9674 / 0.5919 |
| blue with the sphere (seed 1) at 20k, 32,768 | 0.8143 / 0.5957 | 0.7563 / 0.4940 | 0.7734 / 0.4839 |
| blue with the sphere (seed 1) at 20k, 8,192 | 0.8130 / 0.5944 | 0.7650 / 0.4972 | 0.7911 / 0.4941 |
| blue with the sphere (seed 1) at 20k, 1,024 | 0.8492 / 0.6176 | 0.9296 / 0.5907 | 0.9390 / 0.5678 |

The full-context GM-MASE / GM-CRPS of the other scored stops of this run: 10k 0.8768 / 0.5974, 80k 0.7832 / 0.5559.
