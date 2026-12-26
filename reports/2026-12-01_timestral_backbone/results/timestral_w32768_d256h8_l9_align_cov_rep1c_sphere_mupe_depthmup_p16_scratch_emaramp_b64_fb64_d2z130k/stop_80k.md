**80k stop** of `timestral_w32768_d256h8_l9_align_cov_rep1c_sphere_mupe_depthmup_p16_scratch_emaramp_b64_fb64_d2z130k`: [L9-Fixed], the FLAGS of [L9] `timestral_w32768_d256h8_l9_align_cov_rep1c_sphere_mupe_p16_scratch_emaramp_b64_fb64_d2z130k` with the code 756450d0: `--mup true` is muP for the width and Depth-muP for the depth (each residual branch x sqrt(6/9), the AdamW rate of each branch matrix x sqrt(6/9)). [L9] has the branch scale 6/9 and no depth rule of the rate. 97 configs, GM-MASE / GM-CRPS. Lower is better.

The heads: train_head.py, D2Z 15k. The scores: score.py with the Timestral decode. train_head.py and score.py are the same files in the codes of the 3 runs (756450d0 for this run, df669ea0 for [L9], f2c21236 for [E+Lrep]). model.py of each code loads the backbone with its muP rule. The boxes of this run: the trainer on cf-513bk to 35k and on cf-513bm from 35k (the Hub stream); the heads on cf-513bl (10k to 80k) and on cf-513bm (130k), the Hub stream; the scores on cf-513bk (10k) and cf-513bm (20k to 130k).

| Context | [L9-Fixed] at 80k | [L9] at 80k | [E+Lrep] at 80k |
|---|---|---|---|
| 32,768 | 0.7738 / 0.5442 | 0.7985 / 0.5452 | 0.7717 / 0.5336 |
| 8,192 | 0.7800 / 0.5494 | 0.8043 / 0.5498 | 0.7807 / 0.5396 |
| 1,024 | 0.8442 / 0.5833 | 0.8538 / 0.5820 | 0.8574 / 0.5850 |

[L9-Fixed] minus the reference at the same context. Noise thresholds: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Context | Score | [L9-Fixed] | Reference | Value | Diff | Verdict |
|---|---|---|---|---|---|---|
| 32,768 | GM-MASE | 0.7738 | [L9] | 0.7985 | -0.0247 | better |
| 32,768 | GM-CRPS | 0.5442 | [L9] | 0.5452 | -0.0010 | within noise |
| 32,768 | GM-MASE | 0.7738 | [E+Lrep] | 0.7717 | +0.0021 | within noise |
| 32,768 | GM-CRPS | 0.5442 | [E+Lrep] | 0.5336 | +0.0106 | worse |
| 8,192 | GM-MASE | 0.7800 | [L9] | 0.8043 | -0.0243 | better |
| 8,192 | GM-CRPS | 0.5494 | [L9] | 0.5498 | -0.0004 | within noise |
| 8,192 | GM-MASE | 0.7800 | [E+Lrep] | 0.7807 | -0.0007 | within noise |
| 8,192 | GM-CRPS | 0.5494 | [E+Lrep] | 0.5396 | +0.0098 | within noise |
| 1,024 | GM-MASE | 0.8442 | [L9] | 0.8538 | -0.0096 | within noise |
| 1,024 | GM-CRPS | 0.5833 | [L9] | 0.5820 | +0.0013 | within noise |
| 1,024 | GM-MASE | 0.8442 | [E+Lrep] | 0.8574 | -0.0132 | within noise |
| 1,024 | GM-CRPS | 0.5833 | [E+Lrep] | 0.5850 | -0.0017 | within noise |

The terms (GM-MASE / GM-CRPS):

| Run and context | short | medium | long |
|---|---|---|---|
| [L9-Fixed] at 80k, 32,768 | 0.7721 / 0.5809 | 0.7640 / 0.5033 | 0.7883 / 0.4960 |
| [L9-Fixed] at 80k, 8,192 | 0.7729 / 0.5825 | 0.7770 / 0.5128 | 0.8022 / 0.5050 |
| [L9-Fixed] at 80k, 1,024 | 0.7938 / 0.5960 | 0.9084 / 0.5797 | 0.9218 / 0.5550 |
| [L9] at 80k, 32,768 | 0.7851 / 0.5783 | 0.8105 / 0.5125 | 0.8224 / 0.4969 |
| [L9] at 80k, 8,192 | 0.7834 / 0.5776 | 0.8212 / 0.5199 | 0.8438 / 0.5107 |
| [L9] at 80k, 1,024 | 0.7996 / 0.5881 | 0.9152 / 0.5807 | 0.9456 / 0.5676 |
| [E+Lrep] at 80k, 32,768 | 0.7785 / 0.5721 | 0.7574 / 0.4941 | 0.7686 / 0.4803 |
| [E+Lrep] at 80k, 8,192 | 0.7792 / 0.5731 | 0.7732 / 0.5029 | 0.7920 / 0.4946 |
| [E+Lrep] at 80k, 1,024 | 0.8068 / 0.5912 | 0.9173 / 0.5876 | 0.9400 / 0.5664 |

The score files (elisa): `score_timestral_w32768_d256h8_l9_align_cov_rep1c_sphere_mupe_depthmup_p16_scratch_emaramp_b64_fb64_d2z130k_r2_80k_ts_756450d0.txt`, `score_timestral_w32768_d256h8_l9_align_cov_rep1c_sphere_mupe_depthmup_p16_scratch_emaramp_b64_fb64_d2z130k_r2_80k_ts_c8192_756450d0.txt`, `score_timestral_w32768_d256h8_l9_align_cov_rep1c_sphere_mupe_depthmup_p16_scratch_emaramp_b64_fb64_d2z130k_r2_80k_ts_c1024_756450d0.txt`.
