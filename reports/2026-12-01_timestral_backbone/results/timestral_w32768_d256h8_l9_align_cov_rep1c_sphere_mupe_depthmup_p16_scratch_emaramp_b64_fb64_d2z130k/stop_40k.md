**40k stop** of `timestral_w32768_d256h8_l9_align_cov_rep1c_sphere_mupe_depthmup_p16_scratch_emaramp_b64_fb64_d2z130k`: [L9-Fixed], the FLAGS of [L9] `timestral_w32768_d256h8_l9_align_cov_rep1c_sphere_mupe_p16_scratch_emaramp_b64_fb64_d2z130k` with the code 756450d0: `--mup true` is muP for the width and Depth-muP for the depth (each residual branch x sqrt(6/9), the AdamW rate of each branch matrix x sqrt(6/9)). [L9] has the branch scale 6/9 and no depth rule of the rate. 97 configs, GM-MASE / GM-CRPS. Lower is better.

The heads: train_head.py, D2Z 15k. The scores: score.py with the Timestral decode. train_head.py and score.py are the same files in the codes of the 3 runs (756450d0 for this run, df669ea0 for [L9], f2c21236 for [E+Lrep]). model.py of each code loads the backbone with its muP rule. The boxes of this run: the trainer on cf-513bk to 35k and on cf-513bm from 35k (the Hub stream); the heads on cf-513bl (10k to 80k) and on cf-513bm (130k), the Hub stream; the scores on cf-513bk (10k) and cf-513bm (20k to 130k).

| Context | [L9-Fixed] at 40k | [L9] at 40k | [E+Lrep] at 40k |
|---|---|---|---|
| 32,768 | 0.7863 / 0.5429 | 0.8030 / 0.5536 | 0.7877 / 0.5478 |
| 8,192 | 0.7915 / 0.5476 | 0.8071 / 0.5558 | 0.7944 / 0.5522 |
| 1,024 | 0.8556 / 0.5838 | 0.8626 / 0.5917 | 0.8685 / 0.5960 |

[L9-Fixed] minus the reference at the same context. Noise thresholds: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Context | Score | [L9-Fixed] | Reference | Value | Diff | Verdict |
|---|---|---|---|---|---|---|
| 32,768 | GM-MASE | 0.7863 | [L9] | 0.8030 | -0.0167 | within noise |
| 32,768 | GM-CRPS | 0.5429 | [L9] | 0.5536 | -0.0107 | better |
| 32,768 | GM-MASE | 0.7863 | [E+Lrep] | 0.7877 | -0.0014 | within noise |
| 32,768 | GM-CRPS | 0.5429 | [E+Lrep] | 0.5478 | -0.0049 | within noise |
| 8,192 | GM-MASE | 0.7915 | [L9] | 0.8071 | -0.0156 | within noise |
| 8,192 | GM-CRPS | 0.5476 | [L9] | 0.5558 | -0.0082 | within noise |
| 8,192 | GM-MASE | 0.7915 | [E+Lrep] | 0.7944 | -0.0029 | within noise |
| 8,192 | GM-CRPS | 0.5476 | [E+Lrep] | 0.5522 | -0.0046 | within noise |
| 1,024 | GM-MASE | 0.8556 | [L9] | 0.8626 | -0.0070 | within noise |
| 1,024 | GM-CRPS | 0.5838 | [L9] | 0.5917 | -0.0079 | within noise |
| 1,024 | GM-MASE | 0.8556 | [E+Lrep] | 0.8685 | -0.0129 | within noise |
| 1,024 | GM-CRPS | 0.5838 | [E+Lrep] | 0.5960 | -0.0122 | better |

The terms (GM-MASE / GM-CRPS):

| Run and context | short | medium | long |
|---|---|---|---|
| [L9-Fixed] at 40k, 32,768 | 0.7952 / 0.5842 | 0.7629 / 0.4973 | 0.7869 / 0.4892 |
| [L9-Fixed] at 40k, 8,192 | 0.7947 / 0.5842 | 0.7738 / 0.5062 | 0.8013 / 0.4998 |
| [L9-Fixed] at 40k, 1,024 | 0.8121 / 0.5972 | 0.9045 / 0.5755 | 0.9282 / 0.5582 |
| [L9] at 40k, 32,768 | 0.8049 / 0.5941 | 0.7978 / 0.5139 | 0.8031 / 0.4958 |
| [L9] at 40k, 8,192 | 0.8029 / 0.5925 | 0.8049 / 0.5172 | 0.8205 / 0.5051 |
| [L9] at 40k, 1,024 | 0.8169 / 0.6046 | 0.9168 / 0.5860 | 0.9362 / 0.5643 |
| [E+Lrep] at 40k, 32,768 | 0.7961 / 0.5899 | 0.7704 / 0.5036 | 0.7832 / 0.4907 |
| [E+Lrep] at 40k, 8,192 | 0.7946 / 0.5888 | 0.7851 / 0.5127 | 0.8034 / 0.5027 |
| [E+Lrep] at 40k, 1,024 | 0.8208 / 0.6041 | 0.9281 / 0.5989 | 0.9421 / 0.5723 |

The score files (elisa): `score_timestral_w32768_d256h8_l9_align_cov_rep1c_sphere_mupe_depthmup_p16_scratch_emaramp_b64_fb64_d2z130k_r2_40k_ts_756450d0.txt`, `score_timestral_w32768_d256h8_l9_align_cov_rep1c_sphere_mupe_depthmup_p16_scratch_emaramp_b64_fb64_d2z130k_r2_40k_ts_c8192_756450d0.txt`, `score_timestral_w32768_d256h8_l9_align_cov_rep1c_sphere_mupe_depthmup_p16_scratch_emaramp_b64_fb64_d2z130k_r2_40k_ts_c1024_756450d0.txt`.
