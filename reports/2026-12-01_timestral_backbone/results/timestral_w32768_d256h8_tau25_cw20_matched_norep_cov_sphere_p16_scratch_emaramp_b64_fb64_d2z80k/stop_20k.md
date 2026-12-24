**20k stop** of `timestral_w32768_d256h8_tau25_cw20_matched_norep_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k` (orange with the latent sphere: window 32,768, batch 64, 6 encoder and 6 forecaster layers, patch 16, width 256 (8 heads of 32), forecast blocks of 1 to 64 patches (1,024 values), from scratch, the EMA ramp; the flags of orange `timestral_w32768_d256h8_tau25_cw20_matched_norep_cov_p16_scratch_emaramp_b64_fb64_d2z80k` with `--latent-sphere true` (code f2c21236); the local copy, the trainer, the head and the scores on cf-513ar). 97 configs, GM-MASE / GM-CRPS. Lower is better.

The decodes: our runs, the Timestral decode (score.py of f2c21236; R32: 8090b8a0, the sphere runs: f2c21236, the same score.py for a backbone with no sphere); the Timestral runs, their own scores (score_runs_box of Timestral #25: the context 8,192 at each step, 32,768 and 1,024 at some steps). n/a: no score at this step.

| Context | This run at 20k | run C (no L_rep) at 20k | [C] + L_rep at 20k | blue with the sphere at 20k | Timestral 32k (moirai_cov8h_d2z_32k) at 20k | Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 20k |
|---|---|---|---|---|---|---|
| 32,768 | 0.8115 / 0.5535 | 0.8095 / 0.5507 | 0.8022 / 0.5471 | 0.7925 / 0.5469 | 0.8261 / 0.5619 | 0.8153 / 0.5580 |
| 8,192 | 0.8149 / 0.5552 | 0.8179 / 0.5556 | 0.8091 / 0.5522 | 0.7976 / 0.5494 | 0.8304 / 0.5648 | 0.8208 / 0.5613 |
| 1,024 | 0.8735 / 0.5942 | 0.8754 / 0.5962 | 0.8701 / 0.5940 | 0.8851 / 0.6006 | 0.9157 / 0.6181 | 0.8981 / 0.6085 |

This run minus the reference at the same context (32,768, 8,192 and 1,024). Noise thresholds: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Context | Reference | Score | Ours | Reference value | Diff | Verdict |
|---|---|---|---|---|---|---|
| 32,768 | run C (no L_rep) at 20k | GM-MASE | 0.8115 | 0.8095 | +0.0020 | within noise |
| 32,768 | run C (no L_rep) at 20k | GM-CRPS | 0.5535 | 0.5507 | +0.0028 | within noise |
| 32,768 | [C] + L_rep at 20k | GM-MASE | 0.8115 | 0.8022 | +0.0093 | within noise |
| 32,768 | [C] + L_rep at 20k | GM-CRPS | 0.5535 | 0.5471 | +0.0064 | within noise |
| 32,768 | blue with the sphere at 20k | GM-MASE | 0.8115 | 0.7925 | +0.0190 | worse |
| 32,768 | blue with the sphere at 20k | GM-CRPS | 0.5535 | 0.5469 | +0.0066 | within noise |
| 32,768 | Timestral 32k (moirai_cov8h_d2z_32k) at 20k | GM-MASE | 0.8115 | 0.8261 | -0.0146 | within noise |
| 32,768 | Timestral 32k (moirai_cov8h_d2z_32k) at 20k | GM-CRPS | 0.5535 | 0.5619 | -0.0084 | within noise |
| 32,768 | Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 20k | GM-MASE | 0.8115 | 0.8153 | -0.0038 | within noise |
| 32,768 | Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 20k | GM-CRPS | 0.5535 | 0.5580 | -0.0045 | within noise |
| 8,192 | run C (no L_rep) at 20k | GM-MASE | 0.8149 | 0.8179 | -0.0030 | within noise |
| 8,192 | run C (no L_rep) at 20k | GM-CRPS | 0.5552 | 0.5556 | -0.0004 | within noise |
| 8,192 | [C] + L_rep at 20k | GM-MASE | 0.8149 | 0.8091 | +0.0058 | within noise |
| 8,192 | [C] + L_rep at 20k | GM-CRPS | 0.5552 | 0.5522 | +0.0030 | within noise |
| 8,192 | blue with the sphere at 20k | GM-MASE | 0.8149 | 0.7976 | +0.0173 | within noise |
| 8,192 | blue with the sphere at 20k | GM-CRPS | 0.5552 | 0.5494 | +0.0058 | within noise |
| 8,192 | Timestral 32k (moirai_cov8h_d2z_32k) at 20k | GM-MASE | 0.8149 | 0.8304 | -0.0155 | within noise |
| 8,192 | Timestral 32k (moirai_cov8h_d2z_32k) at 20k | GM-CRPS | 0.5552 | 0.5648 | -0.0096 | within noise |
| 8,192 | Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 20k | GM-MASE | 0.8149 | 0.8208 | -0.0059 | within noise |
| 8,192 | Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 20k | GM-CRPS | 0.5552 | 0.5613 | -0.0061 | within noise |
| 1,024 | run C (no L_rep) at 20k | GM-MASE | 0.8735 | 0.8754 | -0.0019 | within noise |
| 1,024 | run C (no L_rep) at 20k | GM-CRPS | 0.5942 | 0.5962 | -0.0020 | within noise |
| 1,024 | [C] + L_rep at 20k | GM-MASE | 0.8735 | 0.8701 | +0.0034 | within noise |
| 1,024 | [C] + L_rep at 20k | GM-CRPS | 0.5942 | 0.5940 | +0.0002 | within noise |
| 1,024 | blue with the sphere at 20k | GM-MASE | 0.8735 | 0.8851 | -0.0116 | within noise |
| 1,024 | blue with the sphere at 20k | GM-CRPS | 0.5942 | 0.6006 | -0.0064 | within noise |
| 1,024 | Timestral 32k (moirai_cov8h_d2z_32k) at 20k | GM-MASE | 0.8735 | 0.9157 | -0.0422 | better |
| 1,024 | Timestral 32k (moirai_cov8h_d2z_32k) at 20k | GM-CRPS | 0.5942 | 0.6181 | -0.0239 | better |
| 1,024 | Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 20k | GM-MASE | 0.8735 | 0.8981 | -0.0246 | better |
| 1,024 | Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 20k | GM-CRPS | 0.5942 | 0.6085 | -0.0143 | better |

The terms (GM-MASE / GM-CRPS):

| Run and context | short | medium | long |
|---|---|---|---|
| This run at 20k, 32,768 | 0.8225 / 0.6008 | 0.7884 / 0.5008 | 0.8064 / 0.4937 |
| This run at 20k, 8,192 | 0.8192 / 0.5988 | 0.7953 / 0.5036 | 0.8235 / 0.5023 |
| This run at 20k, 1,024 | 0.8344 / 0.6117 | 0.9134 / 0.5769 | 0.9419 / 0.5671 |
| run C (no L_rep) at 20k, 32,768 | 0.8145 / 0.5937 | 0.7967 / 0.5069 | 0.8093 / 0.4914 |
| run C (no L_rep) at 20k, 8,192 | 0.8153 / 0.5945 | 0.8110 / 0.5135 | 0.8318 / 0.5035 |
| run C (no L_rep) at 20k, 1,024 | 0.8306 / 0.6068 | 0.9252 / 0.5900 | 0.9505 / 0.5754 |
| [C] + L_rep at 20k, 32,768 | 0.8162 / 0.5952 | 0.7818 / 0.4971 | 0.7868 / 0.4827 |
| [C] + L_rep at 20k, 8,192 | 0.8140 / 0.5947 | 0.7941 / 0.5048 | 0.8115 / 0.4976 |
| [C] + L_rep at 20k, 1,024 | 0.8306 / 0.6112 | 0.9111 / 0.5790 | 0.9386 / 0.5656 |
| blue with the sphere at 20k, 32,768 | 0.8143 / 0.5957 | 0.7563 / 0.4940 | 0.7734 / 0.4839 |
| blue with the sphere at 20k, 8,192 | 0.8130 / 0.5944 | 0.7650 / 0.4972 | 0.7911 / 0.4941 |
| blue with the sphere at 20k, 1,024 | 0.8492 / 0.6176 | 0.9296 / 0.5907 | 0.9390 / 0.5678 |
| Timestral 32k (moirai_cov8h_d2z_32k) at 20k, 32,768 | 0.8292 / 0.6084 | 0.8185 / 0.5144 | 0.8258 / 0.4983 |
| Timestral 32k (moirai_cov8h_d2z_32k) at 20k, 8,192 | 0.8275 / 0.6078 | 0.8260 / 0.5189 | 0.8426 / 0.5071 |
| Timestral 32k (moirai_cov8h_d2z_32k) at 20k, 1,024 | 0.8601 / 0.6308 | 0.9856 / 0.6131 | 1.0023 / 0.5910 |
| Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 20k, 32,768 | 0.8337 / 0.6089 | 0.7870 / 0.5054 | 0.7967 / 0.4900 |
| Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 20k, 8,192 | 0.8322 / 0.6078 | 0.7976 / 0.5113 | 0.8147 / 0.5003 |
| Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 20k, 1,024 | 0.8604 / 0.6294 | 0.9405 / 0.5932 | 0.9595 / 0.5715 |

The full-context GM-MASE / GM-CRPS of the other scored stops of this run: 10k 0.8562 / 0.5848, 80k 0.7737 / 0.5344.
