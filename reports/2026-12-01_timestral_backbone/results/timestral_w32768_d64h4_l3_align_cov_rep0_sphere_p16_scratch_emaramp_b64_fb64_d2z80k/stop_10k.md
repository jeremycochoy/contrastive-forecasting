**10k stop** of `timestral_w32768_d64h4_l3_align_cov_rep0_sphere_p16_scratch_emaramp_b64_fb64_d2z80k` ([S64] = the recipe of run C at a small size: window 32,768, batch 64, 3 encoder and 3 forecaster layers, patch 16, width 64 (4 heads of 16), forecast blocks of 1 to 64 patches (1,024 values), from scratch, the EMA ramp, L_rep weight 0; the latent sphere: the context latents that the forecaster reads and its output f at the norm 16, after SIGReg; e and the query tokens not on the sphere; the trainer on elisa GPU 0 (the Hub stream); the head and the scores on cf-513at, the head on the local copy of GiftEvalPretrain (`--data-root /workspace/gift`)). 97 configs, GM-MASE / GM-CRPS. Lower is better.

The decodes: this run, the Timestral decode with score.py of f2c21236 (train_head.py of f2c21236, D2Z 15k); run C: score.py of e2c14843, the Timestral decode; the Timestral runs, their own scores (score_runs_box of Timestral #25: the context 8,192 at each step, 32,768 at 80k only, 1,024 at 10k only). n/a: no score at this step.

| Context | This run at 10k | run C (no sphere) at 10k | Timestral 32k (moirai_cov8h_d2z_32k) at 10k | Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 10k |
|---|---|---|---|---|
| 32,768 | 1.0282 / 0.7015 | 0.8472 / 0.5968 | 0.8600 / 0.5892 | n/a |
| 8,192 | 1.0088 / 0.6865 | 0.8493 / 0.5965 | 0.8626 / 0.5904 | 0.8493 / 0.5778 |
| 1,024 | 1.0098 / 0.6917 | 0.9195 / 0.6437 | 0.9555 / 0.6492 | 0.9229 / 0.6285 |

This run minus the reference at the same context (32,768, 8,192 and 1,024). Noise thresholds: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Context | Reference | Score | Ours | Reference value | Diff | Verdict |
|---|---|---|---|---|---|---|
| 32,768 | run C (no sphere) at 10k | GM-MASE | 1.0282 | 0.8472 | +0.1810 | worse |
| 32,768 | run C (no sphere) at 10k | GM-CRPS | 0.7015 | 0.5968 | +0.1047 | worse |
| 32,768 | Timestral 32k (moirai_cov8h_d2z_32k) at 10k | GM-MASE | 1.0282 | 0.8600 | +0.1682 | worse |
| 32,768 | Timestral 32k (moirai_cov8h_d2z_32k) at 10k | GM-CRPS | 0.7015 | 0.5892 | +0.1123 | worse |
| 8,192 | run C (no sphere) at 10k | GM-MASE | 1.0088 | 0.8493 | +0.1595 | worse |
| 8,192 | run C (no sphere) at 10k | GM-CRPS | 0.6865 | 0.5965 | +0.0900 | worse |
| 8,192 | Timestral 32k (moirai_cov8h_d2z_32k) at 10k | GM-MASE | 1.0088 | 0.8626 | +0.1462 | worse |
| 8,192 | Timestral 32k (moirai_cov8h_d2z_32k) at 10k | GM-CRPS | 0.6865 | 0.5904 | +0.0961 | worse |
| 8,192 | Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 10k | GM-MASE | 1.0088 | 0.8493 | +0.1595 | worse |
| 8,192 | Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 10k | GM-CRPS | 0.6865 | 0.5778 | +0.1087 | worse |
| 1,024 | run C (no sphere) at 10k | GM-MASE | 1.0098 | 0.9195 | +0.0903 | worse |
| 1,024 | run C (no sphere) at 10k | GM-CRPS | 0.6917 | 0.6437 | +0.0480 | worse |
| 1,024 | Timestral 32k (moirai_cov8h_d2z_32k) at 10k | GM-MASE | 1.0098 | 0.9555 | +0.0543 | worse |
| 1,024 | Timestral 32k (moirai_cov8h_d2z_32k) at 10k | GM-CRPS | 0.6917 | 0.6492 | +0.0425 | worse |
| 1,024 | Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 10k | GM-MASE | 1.0098 | 0.9229 | +0.0869 | worse |
| 1,024 | Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 10k | GM-CRPS | 0.6917 | 0.6285 | +0.0632 | worse |

The terms (GM-MASE / GM-CRPS):

| Run and context | short | medium | long |
|---|---|---|---|
| This run at 10k, 32,768 | 0.9963 / 0.7336 | 1.0676 / 0.6726 | 1.0754 / 0.6507 |
| This run at 10k, 8,192 | 0.9806 / 0.7215 | 1.0381 / 0.6522 | 1.0557 / 0.6343 |
| This run at 10k, 1,024 | 0.9766 / 0.7157 | 1.0540 / 0.6794 | 1.0558 / 0.6441 |
| run C (no sphere) at 10k, 32,768 | 0.8702 / 0.6661 | 0.8083 / 0.5235 | 0.8277 / 0.5103 |
| run C (no sphere) at 10k, 8,192 | 0.8700 / 0.6650 | 0.8115 / 0.5228 | 0.8344 / 0.5121 |
| run C (no sphere) at 10k, 1,024 | 0.8829 / 0.6762 | 0.9554 / 0.6115 | 0.9842 / 0.5957 |
| Timestral 32k (moirai_cov8h_d2z_32k) at 10k, 32,768 | 0.8991 / 0.6565 | 0.8019 / 0.5171 | 0.8211 / 0.5056 |
| Timestral 32k (moirai_cov8h_d2z_32k) at 10k, 8,192 | 0.8962 / 0.6543 | 0.8075 / 0.5202 | 0.8338 / 0.5121 |
| Timestral 32k (moirai_cov8h_d2z_32k) at 10k, 1,024 | 0.9354 / 0.6830 | 0.9694 / 0.6196 | 0.9956 / 0.5955 |
| Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 10k, 8,192 | 0.8671 / 0.6321 | 0.8159 / 0.5170 | 0.8373 / 0.5105 |
| Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 10k, 1,024 | 0.8926 / 0.6573 | 0.9568 / 0.6053 | 0.9716 / 0.5805 |
