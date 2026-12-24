**10k stop** of `timestral_w32768_d128h8_l3_align_cov_rep0_sphere_p16_scratch_emaramp_b64_fb64_d2z80k` ([S128] = the recipe of run C at width 128 (8 heads of 16), 3 encoder and 3 forecaster layers: window 32,768, batch 64, patch 16, forecast blocks of 1 to 64 patches (1,024 values), from scratch, the EMA ramp, L_rep weight 0; the latent sphere (the context latents that the forecaster reads and its output f at the norm sqrt(128) = 11.31, after SIGReg; e and the query tokens not on the sphere); the trainer on cf-513au GPU 0 (the local copy); the head and the scores on cf-513au, the head on the local copy of GiftEvalPretrain (`--data-root /workspace/gift`)). 97 configs, GM-MASE / GM-CRPS. Lower is better.

The decodes: the Timestral decode for all runs; [S128] and [S64] with train_head.py and score.py of f2c21236 (D2Z 15k); run C with score.py of e2c14843. n/a: no score of this run at this step yet.

| Context | [S128] at 10k | run C (width 256, 8 heads of 32, 6 + 6 layers, no sphere) at 10k | [S64] at 10k |
|---|---|---|---|
| 32,768 | 0.9332 / 0.6352 | 0.8472 / 0.5968 | 1.0282 / 0.7015 |
| 8,192 | 0.9251 / 0.6311 | 0.8493 / 0.5965 | 1.0088 / 0.6865 |
| 1,024 | 0.9598 / 0.6498 | 0.9195 / 0.6437 | 1.0098 / 0.6917 |

[S128] minus the reference at the same context. Noise thresholds: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Context | Reference | Score | Ours | Reference value | Diff | Verdict |
|---|---|---|---|---|---|---|
| 32,768 | run C at 10k | GM-MASE | 0.9332 | 0.8472 | +0.0860 | worse |
| 32,768 | run C at 10k | GM-CRPS | 0.6352 | 0.5968 | +0.0384 | worse |
| 32,768 | [S64] at 10k | GM-MASE | 0.9332 | 1.0282 | -0.0950 | better |
| 32,768 | [S64] at 10k | GM-CRPS | 0.6352 | 0.7015 | -0.0663 | better |
| 8,192 | run C at 10k | GM-MASE | 0.9251 | 0.8493 | +0.0758 | worse |
| 8,192 | run C at 10k | GM-CRPS | 0.6311 | 0.5965 | +0.0346 | worse |
| 8,192 | [S64] at 10k | GM-MASE | 0.9251 | 1.0088 | -0.0837 | better |
| 8,192 | [S64] at 10k | GM-CRPS | 0.6311 | 0.6865 | -0.0554 | better |
| 1,024 | run C at 10k | GM-MASE | 0.9598 | 0.9195 | +0.0403 | worse |
| 1,024 | run C at 10k | GM-CRPS | 0.6498 | 0.6437 | +0.0061 | within noise |
| 1,024 | [S64] at 10k | GM-MASE | 0.9598 | 1.0098 | -0.0500 | better |
| 1,024 | [S64] at 10k | GM-CRPS | 0.6498 | 0.6917 | -0.0419 | better |

The terms (GM-MASE / GM-CRPS):

| Run and context | short | medium | long |
|---|---|---|---|
| [S128] at 10k, 32,768 | 0.9171 / 0.6669 | 0.9418 / 0.5985 | 0.9675 / 0.5935 |
| [S128] at 10k, 8,192 | 0.9094 / 0.6625 | 0.9330 / 0.5940 | 0.9593 / 0.5906 |
| [S128] at 10k, 1,024 | 0.9195 / 0.6685 | 1.0169 / 0.6447 | 1.0134 / 0.6083 |
| run C at 10k, 32,768 | 0.8702 / 0.6661 | 0.8083 / 0.5235 | 0.8277 / 0.5103 |
| run C at 10k, 8,192 | 0.8700 / 0.6650 | 0.8115 / 0.5228 | 0.8344 / 0.5121 |
| run C at 10k, 1,024 | 0.8829 / 0.6762 | 0.9554 / 0.6115 | 0.9842 / 0.5957 |
| [S64] at 10k, 32,768 | 0.9963 / 0.7336 | 1.0676 / 0.6726 | 1.0754 / 0.6507 |
| [S64] at 10k, 8,192 | 0.9806 / 0.7215 | 1.0381 / 0.6522 | 1.0557 / 0.6343 |
| [S64] at 10k, 1,024 | 0.9766 / 0.7157 | 1.0540 / 0.6794 | 1.0558 / 0.6441 |
