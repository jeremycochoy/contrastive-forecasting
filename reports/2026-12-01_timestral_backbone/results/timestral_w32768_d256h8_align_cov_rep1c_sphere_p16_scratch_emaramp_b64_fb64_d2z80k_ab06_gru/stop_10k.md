**10k stop** of `timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k_ab06_gru` (row 6 of the L_align ablation: the FLAGS of [E+Lrep] `timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k` with `--patch-embedding gru` (code 3f352926: the GRU reads the missing-value flags), the trainer on cf-513bb, the head and the scores on cf-513av). 97 configs, GM-MASE / GM-CRPS. Lower is better.

The decodes: this run, the Timestral decode with score.py of 3f352926 (the code of its trainer at this stop); [E+Lrep], the Timestral decode with score.py of f2c21236. n/a: no score at this step.

| Context | This run at 10k | [E+Lrep] at 10k |
|---|---|---|
| 32,768 | 0.8894 / 0.6114 | 0.8531 / 0.5836 |
| 8,192 | 0.8881 / 0.6113 | 0.8543 / 0.5841 |
| 1,024 | 0.9498 / 0.6456 | 0.9068 / 0.6173 |

This run minus the reference at the same context (32,768, 8,192 and 1,024). Noise thresholds: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Context | Reference | Score | Ours | Reference value | Diff | Verdict |
|---|---|---|---|---|---|---|
| 32,768 | [E+Lrep] at 10k | GM-MASE | 0.8894 | 0.8531 | +0.0363 | worse |
| 32,768 | [E+Lrep] at 10k | GM-CRPS | 0.6114 | 0.5836 | +0.0278 | worse |
| 8,192 | [E+Lrep] at 10k | GM-MASE | 0.8881 | 0.8543 | +0.0338 | worse |
| 8,192 | [E+Lrep] at 10k | GM-CRPS | 0.6113 | 0.5841 | +0.0272 | worse |
| 1,024 | [E+Lrep] at 10k | GM-MASE | 0.9498 | 0.9068 | +0.0430 | worse |
| 1,024 | [E+Lrep] at 10k | GM-CRPS | 0.6456 | 0.6173 | +0.0283 | worse |

The terms (GM-MASE / GM-CRPS):

| Run and context | short | medium | long |
|---|---|---|---|
| This run at 10k, 32,768 | 0.9251 / 0.6760 | 0.8406 / 0.5460 | 0.8489 / 0.5265 |
| This run at 10k, 8,192 | 0.9160 / 0.6712 | 0.8432 / 0.5477 | 0.8625 / 0.5340 |
| This run at 10k, 1,024 | 0.9293 / 0.6780 | 0.9669 / 0.6161 | 0.9879 / 0.5950 |
| [E+Lrep] at 10k, 32,768 | 0.8737 / 0.6392 | 0.8207 / 0.5256 | 0.8331 / 0.5104 |
| [E+Lrep] at 10k, 8,192 | 0.8696 / 0.6374 | 0.8279 / 0.5281 | 0.8416 / 0.5140 |
| [E+Lrep] at 10k, 1,024 | 0.8818 / 0.6462 | 0.9311 / 0.5898 | 0.9503 / 0.5731 |
