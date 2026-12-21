**10k stop** of `timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k` ([E+Lrep] = [C] + L_rep + the latent sphere: window 32,768, batch 64, 6 encoder and 6 forecaster layers, patch 16, width 256 (8 heads of 32), forecast blocks of 1 to 64 patches (1,024 values), from scratch, the EMA ramp, L_rep weight 1 with the positive pair removed; the latent sphere: the context latents that the forecaster reads and its output f at the norm 16, after SIGReg; e and the query tokens not on the sphere; the flags of [C] + L_rep `timestral_w32768_d256h8_align_cov_rep1c_p16_scratch_emaramp_b64_fb64_d2z80k` with `--data-root /workspace/gift --latent-sphere true`; the trainer on cf-513as; the head and the scores on cf-513at, the head on the local copy of GiftEvalPretrain (`--data-root /workspace/gift`)). 97 configs, GM-MASE / GM-CRPS. Lower is better.

[C] + L_rep read the Hub stream on elisa to its 25k save, then the local copy of cf-513ar. Its chunk order differs from [C] from step 10,400 on (the elisa outage drew 33 chunks again) and from its resume at 25k. The data mix and the flags stay the same.

The decodes: this run, the Timestral decode with score.py of f2c21236 (train_head.py of f2c21236, D2Z 15k); [C] + L_rep: score.py of e2c14843, the Timestral decode; the Timestral runs, their own scores (score_runs_box of Timestral #25: the context 8,192 at each step, 32,768 at 80k only, 1,024 at 10k only). n/a: no score at this step.

| Context | This run at 10k | [C] + L_rep (no sphere) at 10k | Timestral 32k (moirai_cov8h_d2z_32k) at 10k | Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 10k |
|---|---|---|---|---|
| 32,768 | 0.8531 / 0.5836 | 0.8372 / 0.5768 | 0.8600 / 0.5892 | n/a |
| 8,192 | 0.8543 / 0.5841 | 0.8364 / 0.5766 | 0.8626 / 0.5904 | 0.8493 / 0.5778 |
| 1,024 | 0.9068 / 0.6173 | 0.9058 / 0.6168 | 0.9555 / 0.6492 | 0.9229 / 0.6285 |

This run minus the reference at the same context (32,768, 8,192 and 1,024). Noise thresholds: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Context | Reference | Score | Ours | Reference value | Diff | Verdict |
|---|---|---|---|---|---|---|
| 32,768 | [C] + L_rep (no sphere) at 10k | GM-MASE | 0.8531 | 0.8372 | +0.0159 | within noise |
| 32,768 | [C] + L_rep (no sphere) at 10k | GM-CRPS | 0.5836 | 0.5768 | +0.0068 | within noise |
| 32,768 | Timestral 32k (moirai_cov8h_d2z_32k) at 10k | GM-MASE | 0.8531 | 0.8600 | -0.0069 | within noise |
| 32,768 | Timestral 32k (moirai_cov8h_d2z_32k) at 10k | GM-CRPS | 0.5836 | 0.5892 | -0.0056 | within noise |
| 8,192 | [C] + L_rep (no sphere) at 10k | GM-MASE | 0.8543 | 0.8364 | +0.0179 | within noise |
| 8,192 | [C] + L_rep (no sphere) at 10k | GM-CRPS | 0.5841 | 0.5766 | +0.0075 | within noise |
| 8,192 | Timestral 32k (moirai_cov8h_d2z_32k) at 10k | GM-MASE | 0.8543 | 0.8626 | -0.0083 | within noise |
| 8,192 | Timestral 32k (moirai_cov8h_d2z_32k) at 10k | GM-CRPS | 0.5841 | 0.5904 | -0.0063 | within noise |
| 8,192 | Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 10k | GM-MASE | 0.8543 | 0.8493 | +0.0050 | within noise |
| 8,192 | Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 10k | GM-CRPS | 0.5841 | 0.5778 | +0.0063 | within noise |
| 1,024 | [C] + L_rep (no sphere) at 10k | GM-MASE | 0.9068 | 0.9058 | +0.0010 | within noise |
| 1,024 | [C] + L_rep (no sphere) at 10k | GM-CRPS | 0.6173 | 0.6168 | +0.0005 | within noise |
| 1,024 | Timestral 32k (moirai_cov8h_d2z_32k) at 10k | GM-MASE | 0.9068 | 0.9555 | -0.0487 | better |
| 1,024 | Timestral 32k (moirai_cov8h_d2z_32k) at 10k | GM-CRPS | 0.6173 | 0.6492 | -0.0319 | better |
| 1,024 | Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 10k | GM-MASE | 0.9068 | 0.9229 | -0.0161 | within noise |
| 1,024 | Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 10k | GM-CRPS | 0.6173 | 0.6285 | -0.0112 | better |

The terms (GM-MASE / GM-CRPS):

| Run and context | short | medium | long |
|---|---|---|---|
| This run at 10k, 32,768 | 0.8737 / 0.6392 | 0.8207 / 0.5256 | 0.8331 / 0.5104 |
| This run at 10k, 8,192 | 0.8696 / 0.6374 | 0.8279 / 0.5281 | 0.8416 / 0.5140 |
| This run at 10k, 1,024 | 0.8818 / 0.6462 | 0.9311 / 0.5898 | 0.9503 / 0.5731 |
| [C] + L_rep (no sphere) at 10k, 32,768 | 0.8588 / 0.6327 | 0.8031 / 0.5162 | 0.8165 / 0.5057 |
| [C] + L_rep (no sphere) at 10k, 8,192 | 0.8556 / 0.6310 | 0.8039 / 0.5170 | 0.8199 / 0.5079 |
| [C] + L_rep (no sphere) at 10k, 1,024 | 0.8765 / 0.6439 | 0.9329 / 0.5902 | 0.9585 / 0.5758 |
| Timestral 32k (moirai_cov8h_d2z_32k) at 10k, 32,768 | 0.8991 / 0.6565 | 0.8019 / 0.5171 | 0.8211 / 0.5056 |
| Timestral 32k (moirai_cov8h_d2z_32k) at 10k, 8,192 | 0.8962 / 0.6543 | 0.8075 / 0.5202 | 0.8338 / 0.5121 |
| Timestral 32k (moirai_cov8h_d2z_32k) at 10k, 1,024 | 0.9354 / 0.6830 | 0.9694 / 0.6196 | 0.9956 / 0.5955 |
| Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 10k, 8,192 | 0.8671 / 0.6321 | 0.8159 / 0.5170 | 0.8373 / 0.5105 |
| Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 10k, 1,024 | 0.8926 / 0.6573 | 0.9568 / 0.6053 | 0.9716 / 0.5805 |
