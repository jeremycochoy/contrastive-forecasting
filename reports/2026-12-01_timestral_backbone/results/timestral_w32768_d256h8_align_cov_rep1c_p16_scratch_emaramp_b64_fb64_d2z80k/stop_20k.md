**20k stop** of `timestral_w32768_d256h8_align_cov_rep1c_p16_scratch_emaramp_b64_fb64_d2z80k` ([C] + L_rep: window 32,768, batch 64, 6 encoder and 6 forecaster layers, patch 16, width 256 (8 heads of 32), forecast blocks of 1 to 64 patches (1,024 values), from scratch, the EMA ramp, L_rep weight 1 with the positive pair removed; the flags of run C `timestral_w32768_d256h8_align_cov_rep0_p16_scratch_emaramp_b64_fb64_d2z80k` with `--rep-weight 1 --rep-positive constant`; the trainer on elisa GPU 0 to 25k (the Hub stream); the head and the scores on cf-513at, the head on the local copy of GiftEvalPretrain (`--data-root /workspace/gift`)). 97 configs, GM-MASE / GM-CRPS. Lower is better.

[C] + L_rep read the Hub stream on elisa to its 25k save, then the local copy of cf-513ar. Its chunk order differs from [C] from step 10,400 on (the elisa outage drew 33 chunks again) and from its resume at 25k. The data mix and the flags stay the same.

The decodes: this run, the Timestral decode with score.py of e2c14843 (train_head.py of e2c14843, D2Z 15k); R32: score.py of 8090b8a0, run C: score.py of e2c14843, the Timestral decode; the Timestral runs, their own scores (score_runs_box of Timestral #25: the context 8,192 at each step, 32,768 at 80k only, 1,024 at 10k only). n/a: no score at this step.

| Context | This run at 20k | run C (no L_rep) at 20k | R32 (L_rep 1, width 192, 8 + 8 layers) at 20k | Timestral 32k (moirai_cov8h_d2z_32k) at 20k | Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 20k |
|---|---|---|---|---|---|
| 32,768 | 0.8022 / 0.5471 | 0.8095 / 0.5507 | 0.8279 / 0.5582 | 0.8261 / 0.5619 | n/a |
| 8,192 | 0.8091 / 0.5522 | 0.8179 / 0.5556 | 0.8336 / 0.5618 | 0.8304 / 0.5648 | 0.8208 / 0.5613 |
| 1,024 | 0.8701 / 0.5940 | 0.8754 / 0.5962 | 0.8808 / 0.5989 | 0.9157 / 0.6181 | 0.8981 / 0.6085 |

This run minus the reference at the same context (32,768, 8,192 and 1,024). Noise thresholds: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Context | Reference | Score | Ours | Reference value | Diff | Verdict |
|---|---|---|---|---|---|---|
| 32,768 | run C (no L_rep) at 20k | GM-MASE | 0.8022 | 0.8095 | -0.0073 | within noise |
| 32,768 | run C (no L_rep) at 20k | GM-CRPS | 0.5471 | 0.5507 | -0.0036 | within noise |
| 32,768 | R32 (L_rep 1, width 192, 8 + 8 layers) at 20k | GM-MASE | 0.8022 | 0.8279 | -0.0257 | better |
| 32,768 | R32 (L_rep 1, width 192, 8 + 8 layers) at 20k | GM-CRPS | 0.5471 | 0.5582 | -0.0111 | better |
| 32,768 | Timestral 32k (moirai_cov8h_d2z_32k) at 20k | GM-MASE | 0.8022 | 0.8261 | -0.0239 | better |
| 32,768 | Timestral 32k (moirai_cov8h_d2z_32k) at 20k | GM-CRPS | 0.5471 | 0.5619 | -0.0148 | better |
| 8,192 | run C (no L_rep) at 20k | GM-MASE | 0.8091 | 0.8179 | -0.0088 | within noise |
| 8,192 | run C (no L_rep) at 20k | GM-CRPS | 0.5522 | 0.5556 | -0.0034 | within noise |
| 8,192 | R32 (L_rep 1, width 192, 8 + 8 layers) at 20k | GM-MASE | 0.8091 | 0.8336 | -0.0245 | better |
| 8,192 | R32 (L_rep 1, width 192, 8 + 8 layers) at 20k | GM-CRPS | 0.5522 | 0.5618 | -0.0096 | within noise |
| 8,192 | Timestral 32k (moirai_cov8h_d2z_32k) at 20k | GM-MASE | 0.8091 | 0.8304 | -0.0213 | better |
| 8,192 | Timestral 32k (moirai_cov8h_d2z_32k) at 20k | GM-CRPS | 0.5522 | 0.5648 | -0.0126 | better |
| 8,192 | Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 20k | GM-MASE | 0.8091 | 0.8208 | -0.0117 | within noise |
| 8,192 | Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 20k | GM-CRPS | 0.5522 | 0.5613 | -0.0091 | within noise |
| 1,024 | run C (no L_rep) at 20k | GM-MASE | 0.8701 | 0.8754 | -0.0053 | within noise |
| 1,024 | run C (no L_rep) at 20k | GM-CRPS | 0.5940 | 0.5962 | -0.0022 | within noise |
| 1,024 | R32 (L_rep 1, width 192, 8 + 8 layers) at 20k | GM-MASE | 0.8701 | 0.8808 | -0.0107 | within noise |
| 1,024 | R32 (L_rep 1, width 192, 8 + 8 layers) at 20k | GM-CRPS | 0.5940 | 0.5989 | -0.0049 | within noise |
| 1,024 | Timestral 32k (moirai_cov8h_d2z_32k) at 20k | GM-MASE | 0.8701 | 0.9157 | -0.0456 | better |
| 1,024 | Timestral 32k (moirai_cov8h_d2z_32k) at 20k | GM-CRPS | 0.5940 | 0.6181 | -0.0241 | better |
| 1,024 | Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 20k | GM-MASE | 0.8701 | 0.8981 | -0.0280 | better |
| 1,024 | Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 20k | GM-CRPS | 0.5940 | 0.6085 | -0.0145 | better |

The terms (GM-MASE / GM-CRPS):

| Run and context | short | medium | long |
|---|---|---|---|
| This run at 20k, 32,768 | 0.8162 / 0.5952 | 0.7818 / 0.4971 | 0.7868 / 0.4827 |
| This run at 20k, 8,192 | 0.8140 / 0.5947 | 0.7941 / 0.5048 | 0.8115 / 0.4976 |
| This run at 20k, 1,024 | 0.8306 / 0.6112 | 0.9111 / 0.5790 | 0.9386 / 0.5656 |
| run C (no L_rep) at 20k, 32,768 | 0.8145 / 0.5937 | 0.7967 / 0.5069 | 0.8093 / 0.4914 |
| run C (no L_rep) at 20k, 8,192 | 0.8153 / 0.5945 | 0.8110 / 0.5135 | 0.8318 / 0.5035 |
| run C (no L_rep) at 20k, 1,024 | 0.8306 / 0.6068 | 0.9252 / 0.5900 | 0.9505 / 0.5754 |
| R32 (L_rep 1, width 192, 8 + 8 layers) at 20k, 32,768 | 0.8255 / 0.5992 | 0.8242 / 0.5177 | 0.8379 / 0.5000 |
| R32 (L_rep 1, width 192, 8 + 8 layers) at 20k, 8,192 | 0.8248 / 0.5996 | 0.8381 / 0.5236 | 0.8527 / 0.5083 |
| R32 (L_rep 1, width 192, 8 + 8 layers) at 20k, 1,024 | 0.8412 / 0.6152 | 0.9224 / 0.5878 | 0.9485 / 0.5689 |
| Timestral 32k (moirai_cov8h_d2z_32k) at 20k, 32,768 | 0.8292 / 0.6084 | 0.8185 / 0.5144 | 0.8258 / 0.4983 |
| Timestral 32k (moirai_cov8h_d2z_32k) at 20k, 8,192 | 0.8275 / 0.6078 | 0.8260 / 0.5189 | 0.8426 / 0.5071 |
| Timestral 32k (moirai_cov8h_d2z_32k) at 20k, 1,024 | 0.8601 / 0.6308 | 0.9856 / 0.6131 | 1.0023 / 0.5910 |
| Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 20k, 8,192 | 0.8322 / 0.6078 | 0.7976 / 0.5113 | 0.8147 / 0.5003 |
| Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 20k, 1,024 | 0.8604 / 0.6294 | 0.9405 / 0.5932 | 0.9595 / 0.5715 |

The full-context GM-MASE / GM-CRPS of the other scored stops of this run: 10k 0.8372 / 0.5768.
