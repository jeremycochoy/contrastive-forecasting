**20k stop** of `timestral_w32768_d256h8_l9_align_cov_rep1c_sphere_mupe_depthmup_p16_scratch_emaramp_b64_fb64_d2z130k`: [L9-Fixed], the FLAGS of [L9] `timestral_w32768_d256h8_l9_align_cov_rep1c_sphere_mupe_p16_scratch_emaramp_b64_fb64_d2z130k` with the code 756450d0: `--mup true` is muP for the width and Depth-muP for the depth (each residual branch x sqrt(6/9), the AdamW rate of each branch matrix x sqrt(6/9)). [L9] has the branch scale 6/9 and no depth rule of the rate. 97 configs, GM-MASE / GM-CRPS. Lower is better.

The heads: train_head.py, D2Z 15k. The scores: score.py with the Timestral decode. train_head.py and score.py are the same files in the codes of the 3 runs (756450d0 for this run, df669ea0 for [L9], f2c21236 for [E+Lrep]). model.py of each code loads the backbone with its muP rule. The boxes of this run: the trainer on cf-513bk to 35k and on cf-513bm from 35k (the Hub stream); the heads on cf-513bl (10k to 80k) and on cf-513bm (130k), the Hub stream; the scores on cf-513bk (10k) and cf-513bm (20k to 130k).

| Context | [L9-Fixed] at 20k | [L9] at 20k | [E+Lrep] at 20k |
|---|---|---|---|
| 32,768 | 0.7976 / 0.5428 | 0.8061 / 0.5482 | 0.7982 / 0.5511 |
| 8,192 | 0.8026 / 0.5472 | 0.8118 / 0.5520 | 0.8055 / 0.5571 |
| 1,024 | 0.8704 / 0.5875 | 0.8693 / 0.5888 | 0.8768 / 0.5962 |

[L9-Fixed] minus the reference at the same context. Noise thresholds: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Context | Score | [L9-Fixed] | Reference | Value | Diff | Verdict |
|---|---|---|---|---|---|---|
| 32,768 | GM-MASE | 0.7976 | [L9] | 0.8061 | -0.0085 | within noise |
| 32,768 | GM-CRPS | 0.5428 | [L9] | 0.5482 | -0.0054 | within noise |
| 32,768 | GM-MASE | 0.7976 | [E+Lrep] | 0.7982 | -0.0006 | within noise |
| 32,768 | GM-CRPS | 0.5428 | [E+Lrep] | 0.5511 | -0.0083 | within noise |
| 8,192 | GM-MASE | 0.8026 | [L9] | 0.8118 | -0.0092 | within noise |
| 8,192 | GM-CRPS | 0.5472 | [L9] | 0.5520 | -0.0048 | within noise |
| 8,192 | GM-MASE | 0.8026 | [E+Lrep] | 0.8055 | -0.0029 | within noise |
| 8,192 | GM-CRPS | 0.5472 | [E+Lrep] | 0.5571 | -0.0099 | within noise |
| 1,024 | GM-MASE | 0.8704 | [L9] | 0.8693 | +0.0011 | within noise |
| 1,024 | GM-CRPS | 0.5875 | [L9] | 0.5888 | -0.0013 | within noise |
| 1,024 | GM-MASE | 0.8704 | [E+Lrep] | 0.8768 | -0.0064 | within noise |
| 1,024 | GM-CRPS | 0.5875 | [E+Lrep] | 0.5962 | -0.0087 | within noise |

The terms (GM-MASE / GM-CRPS):

| Run and context | short | medium | long |
|---|---|---|---|
| [L9-Fixed] at 20k, 32,768 | 0.8119 / 0.5873 | 0.7700 / 0.4954 | 0.7887 / 0.4839 |
| [L9-Fixed] at 20k, 8,192 | 0.8098 / 0.5868 | 0.7798 / 0.5023 | 0.8070 / 0.4962 |
| [L9-Fixed] at 20k, 1,024 | 0.8320 / 0.6038 | 0.9092 / 0.5738 | 0.9379 / 0.5601 |
| [L9] at 20k, 32,768 | 0.8149 / 0.5920 | 0.7873 / 0.5013 | 0.8020 / 0.4902 |
| [L9] at 20k, 8,192 | 0.8137 / 0.5914 | 0.7980 / 0.5069 | 0.8207 / 0.5018 |
| [L9] at 20k, 1,024 | 0.8271 / 0.6040 | 0.9144 / 0.5771 | 0.9414 / 0.5617 |
| [E+Lrep] at 20k, 32,768 | 0.8103 / 0.5937 | 0.7761 / 0.5063 | 0.7893 / 0.4937 |
| [E+Lrep] at 20k, 8,192 | 0.8098 / 0.5942 | 0.7891 / 0.5161 | 0.8110 / 0.5081 |
| [E+Lrep] at 20k, 1,024 | 0.8348 / 0.6105 | 0.9278 / 0.5862 | 0.9420 / 0.5696 |

The score files (elisa): `score_timestral_w32768_d256h8_l9_align_cov_rep1c_sphere_mupe_depthmup_p16_scratch_emaramp_b64_fb64_d2z130k_20k_ts_756450d0.txt`, `score_timestral_w32768_d256h8_l9_align_cov_rep1c_sphere_mupe_depthmup_p16_scratch_emaramp_b64_fb64_d2z130k_20k_ts_c8192_756450d0.txt`, `score_timestral_w32768_d256h8_l9_align_cov_rep1c_sphere_mupe_depthmup_p16_scratch_emaramp_b64_fb64_d2z130k_20k_ts_c1024_756450d0.txt`.
