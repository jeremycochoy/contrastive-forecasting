**20k stop** of `timestral_w32768_d256h8_align_cov_rep0_sphere_p16_scratch_emaramp_b64_fb64_d2z80k` ([E] = [C] + the latent sphere: window 32,768, batch 64, 6 encoder and 6 forecaster layers, patch 16, width 256 (8 heads of 32), forecast blocks of 1 to 64 patches (1,024 values), from scratch, the EMA ramp, L_rep weight 0; the latent sphere: the context latents that the forecaster reads and its output f at the norm 16, after SIGReg; e and the query tokens not on the sphere; the flags of [C] `timestral_w32768_d256h8_align_cov_rep0_p16_scratch_emaramp_b64_fb64_d2z80k` with `--latent-sphere true`; the trainer on cf-513as; the head and the scores on cf-513at, the head on the local copy of GiftEvalPretrain (`--data-root /workspace/gift`)). 97 configs, GM-MASE / GM-CRPS. Lower is better.

The decodes: this run, the Timestral decode with score.py of f2c21236 (train_head.py of f2c21236, D2Z 15k); [C]: score.py of e2c14843, the Timestral decode; the Timestral runs, their own scores (score_runs_box of Timestral #25: the context 8,192 at each step, 32,768 at 80k only, 1,024 at 10k only). n/a: no score at this step.

| Context | This run at 20k | [C] (no sphere) at 20k | Timestral 32k (moirai_cov8h_d2z_32k) at 20k | Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 20k |
|---|---|---|---|---|
| 32,768 | 0.8017 / 0.5502 | 0.8095 / 0.5507 | 0.8261 / 0.5619 | n/a |
| 8,192 | 0.8065 / 0.5545 | 0.8179 / 0.5556 | 0.8304 / 0.5648 | 0.8208 / 0.5613 |
| 1,024 | 0.8855 / 0.5976 | 0.8754 / 0.5962 | 0.9157 / 0.6181 | 0.8981 / 0.6085 |

This run minus the reference at the same context (32,768, 8,192 and 1,024). Noise thresholds: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Context | Reference | Score | Ours | Reference value | Diff | Verdict |
|---|---|---|---|---|---|---|
| 32,768 | [C] (no sphere) at 20k | GM-MASE | 0.8017 | 0.8095 | -0.0078 | within noise |
| 32,768 | [C] (no sphere) at 20k | GM-CRPS | 0.5502 | 0.5507 | -0.0005 | within noise |
| 32,768 | Timestral 32k (moirai_cov8h_d2z_32k) at 20k | GM-MASE | 0.8017 | 0.8261 | -0.0244 | better |
| 32,768 | Timestral 32k (moirai_cov8h_d2z_32k) at 20k | GM-CRPS | 0.5502 | 0.5619 | -0.0117 | better |
| 8,192 | [C] (no sphere) at 20k | GM-MASE | 0.8065 | 0.8179 | -0.0114 | within noise |
| 8,192 | [C] (no sphere) at 20k | GM-CRPS | 0.5545 | 0.5556 | -0.0011 | within noise |
| 8,192 | Timestral 32k (moirai_cov8h_d2z_32k) at 20k | GM-MASE | 0.8065 | 0.8304 | -0.0239 | better |
| 8,192 | Timestral 32k (moirai_cov8h_d2z_32k) at 20k | GM-CRPS | 0.5545 | 0.5648 | -0.0103 | within noise |
| 8,192 | Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 20k | GM-MASE | 0.8065 | 0.8208 | -0.0143 | within noise |
| 8,192 | Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 20k | GM-CRPS | 0.5545 | 0.5613 | -0.0068 | within noise |
| 1,024 | [C] (no sphere) at 20k | GM-MASE | 0.8855 | 0.8754 | +0.0101 | within noise |
| 1,024 | [C] (no sphere) at 20k | GM-CRPS | 0.5976 | 0.5962 | +0.0014 | within noise |
| 1,024 | Timestral 32k (moirai_cov8h_d2z_32k) at 20k | GM-MASE | 0.8855 | 0.9157 | -0.0302 | better |
| 1,024 | Timestral 32k (moirai_cov8h_d2z_32k) at 20k | GM-CRPS | 0.5976 | 0.6181 | -0.0205 | better |
| 1,024 | Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 20k | GM-MASE | 0.8855 | 0.8981 | -0.0126 | within noise |
| 1,024 | Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 20k | GM-CRPS | 0.5976 | 0.6085 | -0.0109 | better |

The terms (GM-MASE / GM-CRPS):

| Run and context | short | medium | long |
|---|---|---|---|
| This run at 20k, 32,768 | 0.8177 / 0.5967 | 0.7745 / 0.5012 | 0.7880 / 0.4885 |
| This run at 20k, 8,192 | 0.8144 / 0.5957 | 0.7861 / 0.5086 | 0.8065 / 0.5012 |
| This run at 20k, 1,024 | 0.8487 / 0.6140 | 0.9236 / 0.5847 | 0.9487 / 0.5691 |
| [C] (no sphere) at 20k, 32,768 | 0.8145 / 0.5937 | 0.7967 / 0.5069 | 0.8093 / 0.4914 |
| [C] (no sphere) at 20k, 8,192 | 0.8153 / 0.5945 | 0.8110 / 0.5135 | 0.8318 / 0.5035 |
| [C] (no sphere) at 20k, 1,024 | 0.8306 / 0.6068 | 0.9252 / 0.5900 | 0.9505 / 0.5754 |
| Timestral 32k (moirai_cov8h_d2z_32k) at 20k, 32,768 | 0.8292 / 0.6084 | 0.8185 / 0.5144 | 0.8258 / 0.4983 |
| Timestral 32k (moirai_cov8h_d2z_32k) at 20k, 8,192 | 0.8275 / 0.6078 | 0.8260 / 0.5189 | 0.8426 / 0.5071 |
| Timestral 32k (moirai_cov8h_d2z_32k) at 20k, 1,024 | 0.8601 / 0.6308 | 0.9856 / 0.6131 | 1.0023 / 0.5910 |
| Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 20k, 8,192 | 0.8322 / 0.6078 | 0.7976 / 0.5113 | 0.8147 / 0.5003 |
| Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 20k, 1,024 | 0.8604 / 0.6294 | 0.9405 / 0.5932 | 0.9595 / 0.5715 |

The full-context GM-MASE / GM-CRPS of the other scored stops of this run: 10k 0.8365 / 0.5872.
