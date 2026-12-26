**80k stop** of `timestral_w32768_d256h8_tau25_cw20_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k_abC0_seed2` (row C0 of the seed band: the FLAGS of blue with the sphere `timestral_w32768_d256h8_tau25_cw20_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k` with `--seed 2` (code f2c21236), the trainer on cf-513be, the head and the scores on cf-513be). 97 configs, GM-MASE / GM-CRPS. Lower is better.

The decodes: this run, the Timestral decode with score.py of f2c21236 (the code of its trainer at this stop); blue with the sphere, the Timestral decode with score.py of f2c21236. n/a: no score at this step.

| Context | This run at 80k | blue with the sphere (seed 1) at 80k |
|---|---|---|
| 32,768 | 0.8164 / 0.5691 | 0.7728 / 0.5368 |
| 8,192 | 0.8232 / 0.5726 | 0.7793 / 0.5419 |
| 1,024 | 0.8713 / 0.6059 | 0.8579 / 0.5916 |

This run minus the reference at the same context (32,768, 8,192 and 1,024). Noise thresholds: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Context | Reference | Score | Ours | Reference value | Diff | Verdict |
|---|---|---|---|---|---|---|
| 32,768 | blue with the sphere (seed 1) at 80k | GM-MASE | 0.8164 | 0.7728 | +0.0436 | worse |
| 32,768 | blue with the sphere (seed 1) at 80k | GM-CRPS | 0.5691 | 0.5368 | +0.0323 | worse |
| 8,192 | blue with the sphere (seed 1) at 80k | GM-MASE | 0.8232 | 0.7793 | +0.0439 | worse |
| 8,192 | blue with the sphere (seed 1) at 80k | GM-CRPS | 0.5726 | 0.5419 | +0.0307 | worse |
| 1,024 | blue with the sphere (seed 1) at 80k | GM-MASE | 0.8713 | 0.8579 | +0.0134 | within noise |
| 1,024 | blue with the sphere (seed 1) at 80k | GM-CRPS | 0.6059 | 0.5916 | +0.0143 | worse |

The terms (GM-MASE / GM-CRPS):

| Run and context | short | medium | long |
|---|---|---|---|
| This run at 80k, 32,768 | 0.8108 / 0.6193 | 0.8160 / 0.5152 | 0.8319 / 0.5037 |
| This run at 80k, 8,192 | 0.8080 / 0.6165 | 0.8356 / 0.5249 | 0.8516 / 0.5147 |
| This run at 80k, 1,024 | 0.8308 / 0.6301 | 0.9230 / 0.5888 | 0.9315 / 0.5627 |
| blue with the sphere (seed 1) at 80k, 32,768 | 0.7835 / 0.5790 | 0.7545 / 0.4921 | 0.7638 / 0.4802 |
| blue with the sphere (seed 1) at 80k, 8,192 | 0.7828 / 0.5793 | 0.7641 / 0.4991 | 0.7856 / 0.4939 |
| blue with the sphere (seed 1) at 80k, 1,024 | 0.8125 / 0.6004 | 0.9128 / 0.5805 | 0.9298 / 0.5801 |

The full-context GM-MASE / GM-CRPS of the other scored stops of this run: 10k 0.8724 / 0.5880, 20k 0.8244 / 0.5621, 40k 0.8180 / 0.5618.
