**80k stop** of `timestral_w32768_d256h8_tau25_cw20_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k_abC0_seed3` (row C0 of the seed band: the FLAGS of blue with the sphere `timestral_w32768_d256h8_tau25_cw20_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k` with `--seed 3` (code f2c21236), the trainer on cf-513bh, the head and the scores on cf-513bj). 97 configs, GM-MASE / GM-CRPS. Lower is better.

The decodes: this run, the Timestral decode with score.py of f2c21236 (the code of its trainer at this stop); blue with the sphere, the Timestral decode with score.py of f2c21236. n/a: no score at this step.

| Context | This run at 80k | blue with the sphere (seed 1) at 80k |
|---|---|---|
| 32,768 | 0.7832 / 0.5559 | 0.7728 / 0.5368 |
| 8,192 | 0.7917 / 0.5599 | 0.7793 / 0.5419 |
| 1,024 | 0.8648 / 0.6069 | 0.8579 / 0.5916 |

This run minus the reference at the same context (32,768, 8,192 and 1,024). Noise thresholds: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Context | Reference | Score | Ours | Reference value | Diff | Verdict |
|---|---|---|---|---|---|---|
| 32,768 | blue with the sphere (seed 1) at 80k | GM-MASE | 0.7832 | 0.7728 | +0.0104 | within noise |
| 32,768 | blue with the sphere (seed 1) at 80k | GM-CRPS | 0.5559 | 0.5368 | +0.0191 | worse |
| 8,192 | blue with the sphere (seed 1) at 80k | GM-MASE | 0.7917 | 0.7793 | +0.0124 | within noise |
| 8,192 | blue with the sphere (seed 1) at 80k | GM-CRPS | 0.5599 | 0.5419 | +0.0180 | worse |
| 1,024 | blue with the sphere (seed 1) at 80k | GM-MASE | 0.8648 | 0.8579 | +0.0069 | within noise |
| 1,024 | blue with the sphere (seed 1) at 80k | GM-CRPS | 0.6069 | 0.5916 | +0.0153 | worse |

The terms (GM-MASE / GM-CRPS):

| Run and context | short | medium | long |
|---|---|---|---|
| This run at 80k, 32,768 | 0.7957 / 0.6110 | 0.7589 / 0.4961 | 0.7757 / 0.4863 |
| This run at 80k, 8,192 | 0.7953 / 0.6098 | 0.7778 / 0.5033 | 0.7965 / 0.4982 |
| This run at 80k, 1,024 | 0.8184 / 0.6288 | 0.9205 / 0.5900 | 0.9386 / 0.5690 |
| blue with the sphere (seed 1) at 80k, 32,768 | 0.7835 / 0.5790 | 0.7545 / 0.4921 | 0.7638 / 0.4802 |
| blue with the sphere (seed 1) at 80k, 8,192 | 0.7828 / 0.5793 | 0.7641 / 0.4991 | 0.7856 / 0.4939 |
| blue with the sphere (seed 1) at 80k, 1,024 | 0.8125 / 0.6004 | 0.9128 / 0.5805 | 0.9298 / 0.5801 |
