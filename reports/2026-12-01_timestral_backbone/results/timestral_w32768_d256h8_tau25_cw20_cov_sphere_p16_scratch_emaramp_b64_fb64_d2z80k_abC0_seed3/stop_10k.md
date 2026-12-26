**10k stop** of `timestral_w32768_d256h8_tau25_cw20_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k_abC0_seed3` (row C0 of the seed band: the FLAGS of blue with the sphere `timestral_w32768_d256h8_tau25_cw20_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k` with `--seed 3` (code f2c21236), the trainer on cf-513bh, the head and the scores on cf-513bj). 97 configs, GM-MASE / GM-CRPS. Lower is better.

The decodes: this run, the Timestral decode with score.py of f2c21236 (the code of its trainer at this stop); blue with the sphere, the Timestral decode with score.py of f2c21236. n/a: no score at this step.

| Context | This run at 10k | blue with the sphere (seed 1) at 10k |
|---|---|---|
| 32,768 | 0.8768 / 0.5974 | 0.8299 / 0.5770 |
| 8,192 | 0.8741 / 0.5946 | 0.8299 / 0.5765 |
| 1,024 | 0.9204 / 0.6334 | 0.9117 / 0.6300 |

This run minus the reference at the same context (32,768, 8,192 and 1,024). Noise thresholds: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Context | Reference | Score | Ours | Reference value | Diff | Verdict |
|---|---|---|---|---|---|---|
| 32,768 | blue with the sphere (seed 1) at 10k | GM-MASE | 0.8768 | 0.8299 | +0.0469 | worse |
| 32,768 | blue with the sphere (seed 1) at 10k | GM-CRPS | 0.5974 | 0.5770 | +0.0204 | worse |
| 8,192 | blue with the sphere (seed 1) at 10k | GM-MASE | 0.8741 | 0.8299 | +0.0442 | worse |
| 8,192 | blue with the sphere (seed 1) at 10k | GM-CRPS | 0.5946 | 0.5765 | +0.0181 | worse |
| 1,024 | blue with the sphere (seed 1) at 10k | GM-MASE | 0.9204 | 0.9117 | +0.0087 | within noise |
| 1,024 | blue with the sphere (seed 1) at 10k | GM-CRPS | 0.6334 | 0.6300 | +0.0034 | within noise |

The terms (GM-MASE / GM-CRPS):

| Run and context | short | medium | long |
|---|---|---|---|
| This run at 10k, 32,768 | 0.8824 / 0.6544 | 0.8657 / 0.5373 | 0.8736 / 0.5232 |
| This run at 10k, 8,192 | 0.8774 / 0.6513 | 0.8651 / 0.5346 | 0.8746 / 0.5209 |
| This run at 10k, 1,024 | 0.8938 / 0.6641 | 0.9487 / 0.6069 | 0.9641 / 0.5837 |
| blue with the sphere (seed 1) at 10k, 32,768 | 0.8550 / 0.6410 | 0.7918 / 0.5089 | 0.8044 / 0.4965 |
| blue with the sphere (seed 1) at 10k, 8,192 | 0.8499 / 0.6378 | 0.7954 / 0.5100 | 0.8138 / 0.5002 |
| blue with the sphere (seed 1) at 10k, 1,024 | 0.8797 / 0.6600 | 0.9491 / 0.6017 | 0.9614 / 0.5841 |

The full-context GM-MASE / GM-CRPS of the other scored stops of this run: 20k 0.8225 / 0.5623, 80k 0.7832 / 0.5559.
