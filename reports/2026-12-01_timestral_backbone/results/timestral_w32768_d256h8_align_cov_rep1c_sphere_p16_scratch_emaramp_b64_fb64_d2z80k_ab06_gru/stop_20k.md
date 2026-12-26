**20k stop** of `timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k_ab06_gru` (row 6 of the L_align ablation: the FLAGS of [E+Lrep] `timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k` with `--patch-embedding gru` (code 3f352926: the GRU reads the missing-value flags), the trainer on cf-513bb, the head and the scores on cf-513av). 97 configs, GM-MASE / GM-CRPS. Lower is better.

The decodes: this run, the Timestral decode with score.py of 3f352926 (the code of its trainer at this stop); [E+Lrep], the Timestral decode with score.py of f2c21236. n/a: no score at this step.

| Context | This run at 20k | [E+Lrep] at 20k |
|---|---|---|
| 32,768 | 0.8592 / 0.5911 | 0.7982 / 0.5511 |
| 8,192 | 0.8642 / 0.5961 | 0.8055 / 0.5571 |
| 1,024 | 0.9242 / 0.6612 | 0.8768 / 0.5962 |

This run minus the reference at the same context (32,768, 8,192 and 1,024). Noise thresholds: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Context | Reference | Score | Ours | Reference value | Diff | Verdict |
|---|---|---|---|---|---|---|
| 32,768 | [E+Lrep] at 20k | GM-MASE | 0.8592 | 0.7982 | +0.0610 | worse |
| 32,768 | [E+Lrep] at 20k | GM-CRPS | 0.5911 | 0.5511 | +0.0400 | worse |
| 8,192 | [E+Lrep] at 20k | GM-MASE | 0.8642 | 0.8055 | +0.0587 | worse |
| 8,192 | [E+Lrep] at 20k | GM-CRPS | 0.5961 | 0.5571 | +0.0390 | worse |
| 1,024 | [E+Lrep] at 20k | GM-MASE | 0.9242 | 0.8768 | +0.0474 | worse |
| 1,024 | [E+Lrep] at 20k | GM-CRPS | 0.6612 | 0.5962 | +0.0650 | worse |

The terms (GM-MASE / GM-CRPS):

| Run and context | short | medium | long |
|---|---|---|---|
| This run at 20k, 32,768 | 0.8876 / 0.6493 | 0.8178 / 0.5310 | 0.8289 / 0.5145 |
| This run at 20k, 8,192 | 0.8828 / 0.6473 | 0.8299 / 0.5401 | 0.8511 / 0.5300 |
| This run at 20k, 1,024 | 0.9014 / 0.6702 | 0.9445 / 0.6527 | 0.9653 / 0.6464 |
| [E+Lrep] at 20k, 32,768 | 0.8103 / 0.5937 | 0.7761 / 0.5063 | 0.7893 / 0.4937 |
| [E+Lrep] at 20k, 8,192 | 0.8098 / 0.5942 | 0.7891 / 0.5161 | 0.8110 / 0.5081 |
| [E+Lrep] at 20k, 1,024 | 0.8348 / 0.6105 | 0.9278 / 0.5862 | 0.9420 / 0.5696 |

The full-context GM-MASE / GM-CRPS of the other scored stops of this run: 10k 0.8894 / 0.6114.
