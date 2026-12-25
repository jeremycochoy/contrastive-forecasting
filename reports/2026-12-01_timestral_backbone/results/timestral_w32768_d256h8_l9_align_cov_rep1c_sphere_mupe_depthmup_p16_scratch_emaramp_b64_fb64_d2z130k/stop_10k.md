**10k stop** of `timestral_w32768_d256h8_l9_align_cov_rep1c_sphere_mupe_depthmup_p16_scratch_emaramp_b64_fb64_d2z130k`: [L9-Fixed], the FLAGS of [L9] `timestral_w32768_d256h8_l9_align_cov_rep1c_sphere_mupe_p16_scratch_emaramp_b64_fb64_d2z130k` with the code 756450d0: `--mup true` is muP for the width and Depth-muP for the depth (each residual branch x sqrt(6/9), the AdamW rate of each branch matrix x sqrt(6/9)). [L9] has the branch scale 6/9 and no depth rule of the rate. 97 configs, GM-MASE / GM-CRPS. Lower is better.

The heads: train_head.py, D2Z 15k. The scores: score.py with the Timestral decode. train_head.py and score.py are the same files in the codes of the 3 runs (756450d0 for this run, df669ea0 for [L9], f2c21236 for [E+Lrep]). model.py of each code loads the backbone with its muP rule. The boxes of this run: the trainer on cf-513bk to 35k and on cf-513bm from 35k (the Hub stream); the heads on cf-513bl (10k to 80k) and on cf-513bm (130k), the Hub stream; the scores on cf-513bk (10k) and cf-513bm (20k to 130k).

| Context | [L9-Fixed] at 10k | [L9] at 10k | [E+Lrep] at 10k |
|---|---|---|---|
| 32,768 | 0.8370 / 0.5746 | 0.8355 / 0.5660 | 0.8531 / 0.5836 |
| 8,192 | 0.8402 / 0.5759 | 0.8371 / 0.5649 | 0.8543 / 0.5841 |
| 1,024 | 0.9098 / 0.6183 | 0.9021 / 0.6041 | 0.9068 / 0.6173 |

[L9-Fixed] minus the reference at the same context. Noise thresholds: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Context | Score | [L9-Fixed] | Reference | Value | Diff | Verdict |
|---|---|---|---|---|---|---|
| 32,768 | GM-MASE | 0.8370 | [L9] | 0.8355 | +0.0015 | within noise |
| 32,768 | GM-CRPS | 0.5746 | [L9] | 0.5660 | +0.0086 | within noise |
| 32,768 | GM-MASE | 0.8370 | [E+Lrep] | 0.8531 | -0.0161 | within noise |
| 32,768 | GM-CRPS | 0.5746 | [E+Lrep] | 0.5836 | -0.0090 | within noise |
| 8,192 | GM-MASE | 0.8402 | [L9] | 0.8371 | +0.0031 | within noise |
| 8,192 | GM-CRPS | 0.5759 | [L9] | 0.5649 | +0.0110 | worse |
| 8,192 | GM-MASE | 0.8402 | [E+Lrep] | 0.8543 | -0.0141 | within noise |
| 8,192 | GM-CRPS | 0.5759 | [E+Lrep] | 0.5841 | -0.0082 | within noise |
| 1,024 | GM-MASE | 0.9098 | [L9] | 0.9021 | +0.0077 | within noise |
| 1,024 | GM-CRPS | 0.6183 | [L9] | 0.6041 | +0.0142 | worse |
| 1,024 | GM-MASE | 0.9098 | [E+Lrep] | 0.9068 | +0.0030 | within noise |
| 1,024 | GM-CRPS | 0.6183 | [E+Lrep] | 0.6173 | +0.0010 | within noise |

The terms (GM-MASE / GM-CRPS):

| Run and context | short | medium | long |
|---|---|---|---|
| [L9-Fixed] at 10k, 32,768 | 0.8642 / 0.6332 | 0.7987 / 0.5165 | 0.8067 / 0.4959 |
| [L9-Fixed] at 10k, 8,192 | 0.8599 / 0.6306 | 0.8072 / 0.5200 | 0.8234 / 0.5028 |
| [L9-Fixed] at 10k, 1,024 | 0.8877 / 0.6473 | 0.9245 / 0.5879 | 0.9550 / 0.5766 |
| [L9] at 10k, 32,768 | 0.8548 / 0.6123 | 0.8007 / 0.5147 | 0.8214 / 0.5065 |
| [L9] at 10k, 8,192 | 0.8522 / 0.6099 | 0.8059 / 0.5139 | 0.8298 / 0.5079 |
| [L9] at 10k, 1,024 | 0.8719 / 0.6241 | 0.9329 / 0.5877 | 0.9538 / 0.5704 |
| [E+Lrep] at 10k, 32,768 | 0.8737 / 0.6392 | 0.8207 / 0.5256 | 0.8331 / 0.5104 |
| [E+Lrep] at 10k, 8,192 | 0.8696 / 0.6374 | 0.8279 / 0.5281 | 0.8416 / 0.5140 |
| [E+Lrep] at 10k, 1,024 | 0.8818 / 0.6462 | 0.9311 / 0.5898 | 0.9503 / 0.5731 |

The score files (elisa): `score_timestral_w32768_d256h8_l9_align_cov_rep1c_sphere_mupe_depthmup_p16_scratch_emaramp_b64_fb64_d2z130k_10k_ts_756450d0.txt`, `score_timestral_w32768_d256h8_l9_align_cov_rep1c_sphere_mupe_depthmup_p16_scratch_emaramp_b64_fb64_d2z130k_10k_ts_c8192_756450d0.txt`, `score_timestral_w32768_d256h8_l9_align_cov_rep1c_sphere_mupe_depthmup_p16_scratch_emaramp_b64_fb64_d2z130k_10k_ts_c1024_756450d0.txt`.
