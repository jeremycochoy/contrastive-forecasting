**130k stop** of `timestral_w32768_d256h8_l9_align_cov_rep1c_sphere_mupe_depthmup_p16_scratch_emaramp_b64_fb64_d2z130k`: [L9-Fixed], the FLAGS of [L9] `timestral_w32768_d256h8_l9_align_cov_rep1c_sphere_mupe_p16_scratch_emaramp_b64_fb64_d2z130k` with the code 756450d0: `--mup true` is muP for the width and Depth-muP for the depth (each residual branch x sqrt(6/9), the AdamW rate of each branch matrix x sqrt(6/9)). [L9] has the branch scale 6/9 and no depth rule of the rate. 97 configs, GM-MASE / GM-CRPS. Lower is better.

The heads: train_head.py, D2Z 15k. The scores: score.py with the Timestral decode. train_head.py and score.py are the same files in the codes of the 3 runs (756450d0 for this run, df669ea0 for [L9], f2c21236 for [E+Lrep]). model.py of each code loads the backbone with its muP rule. The boxes of this run: the trainer on cf-513bk to 35k and on cf-513bm from 35k (the Hub stream); the heads on cf-513bl (10k to 80k) and on cf-513bm (130k), the Hub stream; the scores on cf-513bk (10k) and cf-513bm (20k to 130k).

| Context | [L9-Fixed] at 130k | [L9] at 130k | [E+Lrep] at 130k |
|---|---|---|---|
| 32,768 | 0.7744 / 0.5353 | 0.7959 / 0.5426 | n/a |
| 8,192 | 0.7815 / 0.5399 | 0.8014 / 0.5469 | n/a |
| 1,024 | 0.8410 / 0.5740 | 0.8460 / 0.5794 | n/a |

[L9-Fixed] minus the reference at the same context. Noise thresholds: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Context | Score | [L9-Fixed] | Reference | Value | Diff | Verdict |
|---|---|---|---|---|---|---|
| 32,768 | GM-MASE | 0.7744 | [L9] | 0.7959 | -0.0215 | better |
| 32,768 | GM-CRPS | 0.5353 | [L9] | 0.5426 | -0.0073 | within noise |
| 8,192 | GM-MASE | 0.7815 | [L9] | 0.8014 | -0.0199 | better |
| 8,192 | GM-CRPS | 0.5399 | [L9] | 0.5469 | -0.0070 | within noise |
| 1,024 | GM-MASE | 0.8410 | [L9] | 0.8460 | -0.0050 | within noise |
| 1,024 | GM-CRPS | 0.5740 | [L9] | 0.5794 | -0.0054 | within noise |

The terms (GM-MASE / GM-CRPS):

| Run and context | short | medium | long |
|---|---|---|---|
| [L9-Fixed] at 130k, 32,768 | 0.7675 / 0.5655 | 0.7780 / 0.5053 | 0.7893 / 0.4910 |
| [L9-Fixed] at 130k, 8,192 | 0.7672 / 0.5660 | 0.7919 / 0.5127 | 0.8093 / 0.5025 |
| [L9-Fixed] at 130k, 1,024 | 0.7868 / 0.5803 | 0.9116 / 0.5770 | 0.9239 / 0.5546 |
| [L9] at 130k, 32,768 | 0.7744 / 0.5716 | 0.8216 / 0.5158 | 0.8287 / 0.4980 |
| [L9] at 130k, 8,192 | 0.7751 / 0.5726 | 0.8316 / 0.5229 | 0.8431 / 0.5073 |
| [L9] at 130k, 1,024 | 0.7916 / 0.5830 | 0.9108 / 0.5851 | 0.9354 / 0.5646 |

The score files (elisa): `score_timestral_w32768_d256h8_l9_align_cov_rep1c_sphere_mupe_depthmup_p16_scratch_emaramp_b64_fb64_d2z130k_r2_130k_ts_756450d0.txt`, `score_timestral_w32768_d256h8_l9_align_cov_rep1c_sphere_mupe_depthmup_p16_scratch_emaramp_b64_fb64_d2z130k_r2_130k_ts_c8192_756450d0.txt`, `score_timestral_w32768_d256h8_l9_align_cov_rep1c_sphere_mupe_depthmup_p16_scratch_emaramp_b64_fb64_d2z130k_r2_130k_ts_c1024_756450d0.txt`.
