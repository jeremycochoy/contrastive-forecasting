**10k stop** of `timestral_w32768_d256h8_align_cov_rep0_sphere_p16_scratch_emaramp_b64_fb64_d2z80k` ([E] = [C] + the latent sphere: window 32,768, batch 64, 6 encoder and 6 forecaster layers, patch 16, width 256 (8 heads of 32), forecast blocks of 1 to 64 patches (1,024 values), from scratch, the EMA ramp, L_rep weight 0; the latent sphere: the context latents that the forecaster reads and its output f at the norm 16, after SIGReg; e and the query tokens not on the sphere; the flags of [C] `timestral_w32768_d256h8_align_cov_rep0_p16_scratch_emaramp_b64_fb64_d2z80k` with `--latent-sphere true`; the trainer on cf-513as; the head and the scores on cf-513at, the head on the local copy of GiftEvalPretrain (`--data-root /workspace/gift`)). 97 configs, GM-MASE / GM-CRPS. Lower is better.

The decodes: this run, the Timestral decode with score.py of f2c21236 (train_head.py of f2c21236, D2Z 15k); [C]: score.py of e2c14843, the Timestral decode; the Timestral runs, their own scores (score_runs_box of Timestral #25: the context 8,192 at each step, 32,768 at 80k only, 1,024 at 10k only). n/a: no score at this step.

| Context | This run at 10k | [C] (no sphere) at 10k | Timestral 32k (moirai_cov8h_d2z_32k) at 10k | Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 10k |
|---|---|---|---|---|
| 32,768 | 0.8365 / 0.5872 | 0.8472 / 0.5968 | 0.8600 / 0.5892 | n/a |
| 8,192 | 0.8373 / 0.5871 | 0.8493 / 0.5965 | 0.8626 / 0.5904 | 0.8493 / 0.5778 |
| 1,024 | 0.9026 / 0.6297 | 0.9195 / 0.6437 | 0.9555 / 0.6492 | 0.9229 / 0.6285 |

This run minus the reference at the same context (32,768, 8,192 and 1,024). Noise thresholds: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Context | Reference | Score | Ours | Reference value | Diff | Verdict |
|---|---|---|---|---|---|---|
| 32,768 | [C] (no sphere) at 10k | GM-MASE | 0.8365 | 0.8472 | -0.0107 | within noise |
| 32,768 | [C] (no sphere) at 10k | GM-CRPS | 0.5872 | 0.5968 | -0.0096 | within noise |
| 32,768 | Timestral 32k (moirai_cov8h_d2z_32k) at 10k | GM-MASE | 0.8365 | 0.8600 | -0.0235 | better |
| 32,768 | Timestral 32k (moirai_cov8h_d2z_32k) at 10k | GM-CRPS | 0.5872 | 0.5892 | -0.0020 | within noise |
| 8,192 | [C] (no sphere) at 10k | GM-MASE | 0.8373 | 0.8493 | -0.0120 | within noise |
| 8,192 | [C] (no sphere) at 10k | GM-CRPS | 0.5871 | 0.5965 | -0.0094 | within noise |
| 8,192 | Timestral 32k (moirai_cov8h_d2z_32k) at 10k | GM-MASE | 0.8373 | 0.8626 | -0.0253 | better |
| 8,192 | Timestral 32k (moirai_cov8h_d2z_32k) at 10k | GM-CRPS | 0.5871 | 0.5904 | -0.0033 | within noise |
| 8,192 | Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 10k | GM-MASE | 0.8373 | 0.8493 | -0.0120 | within noise |
| 8,192 | Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 10k | GM-CRPS | 0.5871 | 0.5778 | +0.0093 | within noise |
| 1,024 | [C] (no sphere) at 10k | GM-MASE | 0.9026 | 0.9195 | -0.0169 | within noise |
| 1,024 | [C] (no sphere) at 10k | GM-CRPS | 0.6297 | 0.6437 | -0.0140 | better |
| 1,024 | Timestral 32k (moirai_cov8h_d2z_32k) at 10k | GM-MASE | 0.9026 | 0.9555 | -0.0529 | better |
| 1,024 | Timestral 32k (moirai_cov8h_d2z_32k) at 10k | GM-CRPS | 0.6297 | 0.6492 | -0.0195 | better |
| 1,024 | Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 10k | GM-MASE | 0.9026 | 0.9229 | -0.0203 | better |
| 1,024 | Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 10k | GM-CRPS | 0.6297 | 0.6285 | +0.0012 | within noise |

The terms (GM-MASE / GM-CRPS):

| Run and context | short | medium | long |
|---|---|---|---|
| This run at 10k, 32,768 | 0.8588 / 0.6568 | 0.8007 / 0.5120 | 0.8157 / 0.5024 |
| This run at 10k, 8,192 | 0.8548 / 0.6546 | 0.8060 / 0.5131 | 0.8238 / 0.5052 |
| This run at 10k, 1,024 | 0.8750 / 0.6683 | 0.9309 / 0.5903 | 0.9496 / 0.5745 |
| [C] (no sphere) at 10k, 32,768 | 0.8702 / 0.6661 | 0.8083 / 0.5235 | 0.8277 / 0.5103 |
| [C] (no sphere) at 10k, 8,192 | 0.8700 / 0.6650 | 0.8115 / 0.5228 | 0.8344 / 0.5121 |
| [C] (no sphere) at 10k, 1,024 | 0.8829 / 0.6762 | 0.9554 / 0.6115 | 0.9842 / 0.5957 |
| Timestral 32k (moirai_cov8h_d2z_32k) at 10k, 32,768 | 0.8991 / 0.6565 | 0.8019 / 0.5171 | 0.8211 / 0.5056 |
| Timestral 32k (moirai_cov8h_d2z_32k) at 10k, 8,192 | 0.8962 / 0.6543 | 0.8075 / 0.5202 | 0.8338 / 0.5121 |
| Timestral 32k (moirai_cov8h_d2z_32k) at 10k, 1,024 | 0.9354 / 0.6830 | 0.9694 / 0.6196 | 0.9956 / 0.5955 |
| Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 10k, 8,192 | 0.8671 / 0.6321 | 0.8159 / 0.5170 | 0.8373 / 0.5105 |
| Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 10k, 1,024 | 0.8926 / 0.6573 | 0.9568 / 0.6053 | 0.9716 / 0.5805 |
