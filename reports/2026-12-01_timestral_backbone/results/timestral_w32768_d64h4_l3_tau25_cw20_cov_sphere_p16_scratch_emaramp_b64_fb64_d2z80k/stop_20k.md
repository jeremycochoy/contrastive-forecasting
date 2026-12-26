**20k stop** of `timestral_w32768_d64h4_l3_tau25_cw20_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k` ([SC64] = blue with the sphere at width 64 (4 heads of 16) and 3 + 3 layers: window 32,768, batch 64, patch 16, forecast blocks of 1 to 64 patches (1,024 values), from scratch, the EMA ramp, the latent sphere, and the loss of blue (contrastive, tau 2.5, contrastive weight 20, SIGReg 0.025 on e and 0.25 on h). The flags of blue with the sphere `timestral_w32768_d256h8_tau25_cw20_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k` with the size flags of [S64] and the Hub stream. The trainer, the head and the scores on cf-513aw). 97 configs, GM-MASE / GM-CRPS. Lower is better.

The decodes: the Timestral decode with score.py of f2c21236 for this run, and with score.py of f2c21236 for the references. n/a: no score at this step.

| Context | This run at 20k | [S64] (the same size, L_align) at 20k | blue with the sphere (width 256, 6 + 6 layers) at 20k |
|---|---|---|---|
| 32,768 | 1.0157 / 0.6919 | 0.9436 / 0.6499 | 0.7925 / 0.5469 |
| 8,192 | 0.9882 / 0.6719 | 0.9359 / 0.6447 | 0.7976 / 0.5494 |
| 1,024 | 1.0169 / 0.6864 | 1.0007 / 0.6850 | 0.8851 / 0.6006 |

This run minus the reference at the same context (32,768, 8,192 and 1,024). Noise thresholds: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Context | Reference | Score | Ours | Reference value | Diff | Verdict |
|---|---|---|---|---|---|---|
| 32,768 | [S64] (the same size, L_align) at 20k | GM-MASE | 1.0157 | 0.9436 | +0.0721 | worse |
| 32,768 | [S64] (the same size, L_align) at 20k | GM-CRPS | 0.6919 | 0.6499 | +0.0420 | worse |
| 32,768 | blue with the sphere (width 256, 6 + 6 layers) at 20k | GM-MASE | 1.0157 | 0.7925 | +0.2232 | worse |
| 32,768 | blue with the sphere (width 256, 6 + 6 layers) at 20k | GM-CRPS | 0.6919 | 0.5469 | +0.1450 | worse |
| 8,192 | [S64] (the same size, L_align) at 20k | GM-MASE | 0.9882 | 0.9359 | +0.0523 | worse |
| 8,192 | [S64] (the same size, L_align) at 20k | GM-CRPS | 0.6719 | 0.6447 | +0.0272 | worse |
| 8,192 | blue with the sphere (width 256, 6 + 6 layers) at 20k | GM-MASE | 0.9882 | 0.7976 | +0.1906 | worse |
| 8,192 | blue with the sphere (width 256, 6 + 6 layers) at 20k | GM-CRPS | 0.6719 | 0.5494 | +0.1225 | worse |
| 1,024 | [S64] (the same size, L_align) at 20k | GM-MASE | 1.0169 | 1.0007 | +0.0162 | within noise |
| 1,024 | [S64] (the same size, L_align) at 20k | GM-CRPS | 0.6864 | 0.6850 | +0.0014 | within noise |
| 1,024 | blue with the sphere (width 256, 6 + 6 layers) at 20k | GM-MASE | 1.0169 | 0.8851 | +0.1318 | worse |
| 1,024 | blue with the sphere (width 256, 6 + 6 layers) at 20k | GM-CRPS | 0.6864 | 0.6006 | +0.0858 | worse |

The terms (GM-MASE / GM-CRPS):

| Run and context | short | medium | long |
|---|---|---|---|
| This run at 20k, 32,768 | 1.0116 / 0.7334 | 1.0128 / 0.6513 | 1.0295 / 0.6309 |
| This run at 20k, 8,192 | 0.9914 / 0.7210 | 0.9764 / 0.6231 | 0.9917 / 0.6023 |
| This run at 20k, 1,024 | 0.9948 / 0.7173 | 1.0522 / 0.6687 | 1.0408 / 0.6281 |
| [S64] (the same size, L_align) at 20k, 32,768 | 0.9402 / 0.6959 | 0.9341 / 0.5970 | 0.9623 / 0.5914 |
| [S64] (the same size, L_align) at 20k, 8,192 | 0.9313 / 0.6910 | 0.9248 / 0.5903 | 0.9596 / 0.5873 |
| [S64] (the same size, L_align) at 20k, 1,024 | 0.9638 / 0.7123 | 1.0460 / 0.6643 | 1.0563 / 0.6374 |
| blue with the sphere (width 256, 6 + 6 layers) at 20k, 32,768 | 0.8143 / 0.5957 | 0.7563 / 0.4940 | 0.7734 / 0.4839 |
| blue with the sphere (width 256, 6 + 6 layers) at 20k, 8,192 | 0.8130 / 0.5944 | 0.7650 / 0.4972 | 0.7911 / 0.4941 |
| blue with the sphere (width 256, 6 + 6 layers) at 20k, 1,024 | 0.8492 / 0.6176 | 0.9296 / 0.5907 | 0.9390 / 0.5678 |

The full-context GM-MASE / GM-CRPS of the other scored stops of this run: 10k 1.0153 / 0.7022, 80k 0.9269 / 0.6316.

The head (train_head.py of f2c21236, D2Z 15k, the local copy of GiftEvalPretrain) and the 3 scores of this stop ran on cf-513ax (the shared queue of the ablation boxes), not on cf-513aw.
