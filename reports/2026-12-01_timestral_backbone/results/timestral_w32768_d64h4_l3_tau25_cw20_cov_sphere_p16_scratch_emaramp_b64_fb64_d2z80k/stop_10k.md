**10k stop** of `timestral_w32768_d64h4_l3_tau25_cw20_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k` ([SC64] = blue with the sphere at width 64 (4 heads of 16) and 3 + 3 layers: window 32,768, batch 64, patch 16, forecast blocks of 1 to 64 patches (1,024 values), from scratch, the EMA ramp, the latent sphere, and the loss of blue (contrastive, tau 2.5, contrastive weight 20, SIGReg 0.025 on e and 0.25 on h). The flags of blue with the sphere `timestral_w32768_d256h8_tau25_cw20_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k` with the size flags of [S64] and the Hub stream. The trainer, the head and the scores on cf-513aw). 97 configs, GM-MASE / GM-CRPS. Lower is better.

The decodes: the Timestral decode with score.py of f2c21236 for this run, and with score.py of f2c21236 for the references. n/a: no score at this step.

| Context | This run at 10k | [S64] (the same size, L_align) at 10k | blue with the sphere (width 256, 6 + 6 layers) at 10k |
|---|---|---|---|
| 32,768 | 1.0153 / 0.7022 | 1.0282 / 0.7015 | 0.8299 / 0.5770 |
| 8,192 | 1.0060 / 0.6957 | 1.0088 / 0.6865 | 0.8299 / 0.5765 |
| 1,024 | 1.0320 / 0.7077 | 1.0098 / 0.6917 | 0.9117 / 0.6300 |

This run minus the reference at the same context (32,768, 8,192 and 1,024). Noise thresholds: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Context | Reference | Score | Ours | Reference value | Diff | Verdict |
|---|---|---|---|---|---|---|
| 32,768 | [S64] (the same size, L_align) at 10k | GM-MASE | 1.0153 | 1.0282 | -0.0129 | within noise |
| 32,768 | [S64] (the same size, L_align) at 10k | GM-CRPS | 0.7022 | 0.7015 | +0.0007 | within noise |
| 32,768 | blue with the sphere (width 256, 6 + 6 layers) at 10k | GM-MASE | 1.0153 | 0.8299 | +0.1854 | worse |
| 32,768 | blue with the sphere (width 256, 6 + 6 layers) at 10k | GM-CRPS | 0.7022 | 0.5770 | +0.1252 | worse |
| 8,192 | [S64] (the same size, L_align) at 10k | GM-MASE | 1.0060 | 1.0088 | -0.0028 | within noise |
| 8,192 | [S64] (the same size, L_align) at 10k | GM-CRPS | 0.6957 | 0.6865 | +0.0092 | within noise |
| 8,192 | blue with the sphere (width 256, 6 + 6 layers) at 10k | GM-MASE | 1.0060 | 0.8299 | +0.1761 | worse |
| 8,192 | blue with the sphere (width 256, 6 + 6 layers) at 10k | GM-CRPS | 0.6957 | 0.5765 | +0.1192 | worse |
| 1,024 | [S64] (the same size, L_align) at 10k | GM-MASE | 1.0320 | 1.0098 | +0.0222 | worse |
| 1,024 | [S64] (the same size, L_align) at 10k | GM-CRPS | 0.7077 | 0.6917 | +0.0160 | worse |
| 1,024 | blue with the sphere (width 256, 6 + 6 layers) at 10k | GM-MASE | 1.0320 | 0.9117 | +0.1203 | worse |
| 1,024 | blue with the sphere (width 256, 6 + 6 layers) at 10k | GM-CRPS | 0.7077 | 0.6300 | +0.0777 | worse |

The terms (GM-MASE / GM-CRPS):

| Run and context | short | medium | long |
|---|---|---|---|
| This run at 10k, 32,768 | 1.0230 / 0.7608 | 1.0025 / 0.6464 | 1.0081 / 0.6183 |
| This run at 10k, 8,192 | 1.0157 / 0.7557 | 0.9893 / 0.6382 | 0.9975 / 0.6106 |
| This run at 10k, 1,024 | 1.0187 / 0.7527 | 1.0511 / 0.6738 | 1.0482 / 0.6323 |
| [S64] (the same size, L_align) at 10k, 32,768 | 0.9963 / 0.7336 | 1.0676 / 0.6726 | 1.0754 / 0.6507 |
| [S64] (the same size, L_align) at 10k, 8,192 | 0.9806 / 0.7215 | 1.0381 / 0.6522 | 1.0557 / 0.6343 |
| [S64] (the same size, L_align) at 10k, 1,024 | 0.9766 / 0.7157 | 1.0540 / 0.6794 | 1.0558 / 0.6441 |
| blue with the sphere (width 256, 6 + 6 layers) at 10k, 32,768 | 0.8550 / 0.6410 | 0.7918 / 0.5089 | 0.8044 / 0.4965 |
| blue with the sphere (width 256, 6 + 6 layers) at 10k, 8,192 | 0.8499 / 0.6378 | 0.7954 / 0.5100 | 0.8138 / 0.5002 |
| blue with the sphere (width 256, 6 + 6 layers) at 10k, 1,024 | 0.8797 / 0.6600 | 0.9491 / 0.6017 | 0.9614 / 0.5841 |

The full-context GM-MASE / GM-CRPS of the other scored stops of this run: 80k 0.9269 / 0.6316.

The head (train_head.py of f2c21236, D2Z 15k, the local copy of GiftEvalPretrain) and the 3 scores of this stop ran on cf-513ax (the shared queue of the ablation boxes), not on cf-513aw.
