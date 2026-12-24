**20k stop** of `timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k` ([E+Lrep] = [C] + L_rep + the latent sphere: window 32,768, batch 64, 6 encoder and 6 forecaster layers, patch 16, width 256 (8 heads of 32), forecast blocks of 1 to 64 patches (1,024 values), from scratch, the EMA ramp, L_rep weight 1 with the positive pair removed; the latent sphere: the context latents that the forecaster reads and its output f at the norm 16, after SIGReg; e and the query tokens not on the sphere; the flags of [C] + L_rep `timestral_w32768_d256h8_align_cov_rep1c_p16_scratch_emaramp_b64_fb64_d2z80k` with `--data-root /workspace/gift --latent-sphere true`; the trainer on cf-513as; the head and the scores on cf-513at, the head on the local copy of GiftEvalPretrain (`--data-root /workspace/gift`)). 97 configs, GM-MASE / GM-CRPS. Lower is better.

[C] + L_rep read the Hub stream on elisa to its 25k save, then the local copy of cf-513ar. Its chunk order differs from [C] from step 10,400 on (the elisa outage drew 33 chunks again) and from its resume at 25k. The data mix and the flags stay the same.

The decodes: this run, the Timestral decode with score.py of f2c21236 (train_head.py of f2c21236, D2Z 15k); [C] + L_rep: score.py of e2c14843, the Timestral decode; the Timestral runs, their own scores (score_runs_box of Timestral #25: the context 8,192 at each step, 32,768 at 80k only, 1,024 at 10k only). n/a: no score at this step.

| Context | This run at 20k | [C] + L_rep (no sphere) at 20k | Timestral 32k (moirai_cov8h_d2z_32k) at 20k | Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 20k |
|---|---|---|---|---|
| 32,768 | 0.7982 / 0.5511 | 0.8022 / 0.5471 | 0.8261 / 0.5619 | n/a |
| 8,192 | 0.8055 / 0.5571 | 0.8091 / 0.5522 | 0.8304 / 0.5648 | 0.8208 / 0.5613 |
| 1,024 | 0.8768 / 0.5962 | 0.8701 / 0.5940 | 0.9157 / 0.6181 | 0.8981 / 0.6085 |

This run minus the reference at the same context (32,768, 8,192 and 1,024). Noise thresholds: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Context | Reference | Score | Ours | Reference value | Diff | Verdict |
|---|---|---|---|---|---|---|
| 32,768 | [C] + L_rep (no sphere) at 20k | GM-MASE | 0.7982 | 0.8022 | -0.0040 | within noise |
| 32,768 | [C] + L_rep (no sphere) at 20k | GM-CRPS | 0.5511 | 0.5471 | +0.0040 | within noise |
| 32,768 | Timestral 32k (moirai_cov8h_d2z_32k) at 20k | GM-MASE | 0.7982 | 0.8261 | -0.0279 | better |
| 32,768 | Timestral 32k (moirai_cov8h_d2z_32k) at 20k | GM-CRPS | 0.5511 | 0.5619 | -0.0108 | better |
| 8,192 | [C] + L_rep (no sphere) at 20k | GM-MASE | 0.8055 | 0.8091 | -0.0036 | within noise |
| 8,192 | [C] + L_rep (no sphere) at 20k | GM-CRPS | 0.5571 | 0.5522 | +0.0049 | within noise |
| 8,192 | Timestral 32k (moirai_cov8h_d2z_32k) at 20k | GM-MASE | 0.8055 | 0.8304 | -0.0249 | better |
| 8,192 | Timestral 32k (moirai_cov8h_d2z_32k) at 20k | GM-CRPS | 0.5571 | 0.5648 | -0.0077 | within noise |
| 8,192 | Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 20k | GM-MASE | 0.8055 | 0.8208 | -0.0153 | within noise |
| 8,192 | Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 20k | GM-CRPS | 0.5571 | 0.5613 | -0.0042 | within noise |
| 1,024 | [C] + L_rep (no sphere) at 20k | GM-MASE | 0.8768 | 0.8701 | +0.0067 | within noise |
| 1,024 | [C] + L_rep (no sphere) at 20k | GM-CRPS | 0.5962 | 0.5940 | +0.0022 | within noise |
| 1,024 | Timestral 32k (moirai_cov8h_d2z_32k) at 20k | GM-MASE | 0.8768 | 0.9157 | -0.0389 | better |
| 1,024 | Timestral 32k (moirai_cov8h_d2z_32k) at 20k | GM-CRPS | 0.5962 | 0.6181 | -0.0219 | better |
| 1,024 | Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 20k | GM-MASE | 0.8768 | 0.8981 | -0.0213 | better |
| 1,024 | Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 20k | GM-CRPS | 0.5962 | 0.6085 | -0.0123 | better |

The terms (GM-MASE / GM-CRPS):

| Run and context | short | medium | long |
|---|---|---|---|
| This run at 20k, 32,768 | 0.8103 / 0.5937 | 0.7761 / 0.5063 | 0.7893 / 0.4937 |
| This run at 20k, 8,192 | 0.8098 / 0.5942 | 0.7891 / 0.5161 | 0.8110 / 0.5081 |
| This run at 20k, 1,024 | 0.8348 / 0.6105 | 0.9278 / 0.5862 | 0.9420 / 0.5696 |
| [C] + L_rep (no sphere) at 20k, 32,768 | 0.8162 / 0.5952 | 0.7818 / 0.4971 | 0.7868 / 0.4827 |
| [C] + L_rep (no sphere) at 20k, 8,192 | 0.8140 / 0.5947 | 0.7941 / 0.5048 | 0.8115 / 0.4976 |
| [C] + L_rep (no sphere) at 20k, 1,024 | 0.8306 / 0.6112 | 0.9111 / 0.5790 | 0.9386 / 0.5656 |
| Timestral 32k (moirai_cov8h_d2z_32k) at 20k, 32,768 | 0.8292 / 0.6084 | 0.8185 / 0.5144 | 0.8258 / 0.4983 |
| Timestral 32k (moirai_cov8h_d2z_32k) at 20k, 8,192 | 0.8275 / 0.6078 | 0.8260 / 0.5189 | 0.8426 / 0.5071 |
| Timestral 32k (moirai_cov8h_d2z_32k) at 20k, 1,024 | 0.8601 / 0.6308 | 0.9856 / 0.6131 | 1.0023 / 0.5910 |
| Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 20k, 8,192 | 0.8322 / 0.6078 | 0.7976 / 0.5113 | 0.8147 / 0.5003 |
| Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 20k, 1,024 | 0.8604 / 0.6294 | 0.9405 / 0.5932 | 0.9595 / 0.5715 |

The full-context GM-MASE / GM-CRPS of the other scored stops of this run: 10k 0.8531 / 0.5836.
