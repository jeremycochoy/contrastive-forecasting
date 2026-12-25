**10k stop** of `timestral_w32768_d128h4_l3_align_cov_rep0_sphere_mups64_p16_scratch_emaramp_b64_fb64_d2z80k`. [S64-muP-1.45M] = the FLAGS of [S64] with `--width 128 --heads 4` (4 heads of 32) and muP from the base width 64 and 3 layers (`--mup true --mup-base-width 64 --mup-base-layers 3 --mup-init-input 1 --mup-init-output 1`: the hidden rate x 0.5, the attention scale 0.125, the init of no muP). L_rep weight 0, 1,450,315 parameters, 3 encoder and 3 forecaster layers, window 32,768, batch 64, patch 16, forecast blocks of 1 to 64 patches (1,024 values), from scratch, the EMA ramp, the latent sphere, code 4f5f4dc7. The trainer ran on cf-528e GPU 2 (the local copy of GiftEvalPretrain). The head and the scores ran on cf-528f, the head on the local copy (`--data-root /workspace/gift`). 97 configs, GM-MASE / GM-CRPS. Lower is better.

The decodes: the Timestral decode for all runs, with train_head.py and score.py of 4f5f4dc7 (D2Z 15k) for [S64-muP-1.45M], and of f2c21236 for [S128] and [S64].

| Context | [S64-muP-1.45M] at 10k | [S128] (1.45M, 8 heads of 16, no muP) at 10k | [S64] (0.37M, the base width of muP) at 10k |
|---|---|---|---|
| 32,768 | 0.9441 / 0.6381 | 0.9332 / 0.6352 | 1.0282 / 0.7015 |
| 8,192 | 0.9318 / 0.6290 | 0.9251 / 0.6311 | 1.0088 / 0.6865 |
| 1,024 | 0.9864 / 0.6697 | 0.9598 / 0.6498 | 1.0098 / 0.6917 |

[S64-muP-1.45M] minus the reference at the same context. Noise thresholds: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Context | Reference | Score | Ours | Reference value | Diff | Verdict |
|---|---|---|---|---|---|---|
| 32,768 | [S128] at 10k | GM-MASE | 0.9441 | 0.9332 | +0.0109 | within noise |
| 32,768 | [S128] at 10k | GM-CRPS | 0.6381 | 0.6352 | +0.0029 | within noise |
| 32,768 | [S64] at 10k | GM-MASE | 0.9441 | 1.0282 | -0.0841 | better |
| 32,768 | [S64] at 10k | GM-CRPS | 0.6381 | 0.7015 | -0.0634 | better |
| 8,192 | [S128] at 10k | GM-MASE | 0.9318 | 0.9251 | +0.0067 | within noise |
| 8,192 | [S128] at 10k | GM-CRPS | 0.6290 | 0.6311 | -0.0021 | within noise |
| 8,192 | [S64] at 10k | GM-MASE | 0.9318 | 1.0088 | -0.0770 | better |
| 8,192 | [S64] at 10k | GM-CRPS | 0.6290 | 0.6865 | -0.0575 | better |
| 1,024 | [S128] at 10k | GM-MASE | 0.9864 | 0.9598 | +0.0266 | worse |
| 1,024 | [S128] at 10k | GM-CRPS | 0.6697 | 0.6498 | +0.0199 | worse |
| 1,024 | [S64] at 10k | GM-MASE | 0.9864 | 1.0098 | -0.0234 | better |
| 1,024 | [S64] at 10k | GM-CRPS | 0.6697 | 0.6917 | -0.0220 | better |

The terms (GM-MASE / GM-CRPS):

| Run and context | short | medium | long |
|---|---|---|---|
| [S64-muP-1.45M] at 10k, 32,768 | 0.9473 / 0.6916 | 0.9380 / 0.5831 | 0.9417 / 0.5654 |
| [S64-muP-1.45M] at 10k, 8,192 | 0.9350 / 0.6809 | 0.9250 / 0.5747 | 0.9303 / 0.5593 |
| [S64-muP-1.45M] at 10k, 1,024 | 0.9581 / 0.6999 | 1.0261 / 0.6509 | 1.0236 / 0.6138 |
| [S128] at 10k, 32,768 | 0.9171 / 0.6669 | 0.9418 / 0.5985 | 0.9675 / 0.5935 |
| [S128] at 10k, 8,192 | 0.9094 / 0.6625 | 0.9330 / 0.5940 | 0.9593 / 0.5906 |
| [S128] at 10k, 1,024 | 0.9195 / 0.6685 | 1.0169 / 0.6447 | 1.0134 / 0.6083 |
| [S64] at 10k, 32,768 | 0.9963 / 0.7336 | 1.0676 / 0.6726 | 1.0754 / 0.6507 |
| [S64] at 10k, 8,192 | 0.9806 / 0.7215 | 1.0381 / 0.6522 | 1.0557 / 0.6343 |
| [S64] at 10k, 1,024 | 0.9766 / 0.7157 | 1.0540 / 0.6794 | 1.0558 / 0.6441 |

[S64-muP-1.45M] minus the reference in each term (GM-MASE / GM-CRPS):

| Reference and context | short | medium | long |
|---|---|---|---|
| [S128] at 10k, 32,768 | +0.0302 / +0.0247 | -0.0038 / -0.0154 | -0.0258 / -0.0281 |
| [S128] at 10k, 8,192 | +0.0256 / +0.0184 | -0.0080 / -0.0193 | -0.0290 / -0.0313 |
| [S128] at 10k, 1,024 | +0.0386 / +0.0314 | +0.0092 / +0.0062 | +0.0102 / +0.0055 |
| [S64] at 10k, 32,768 | -0.0490 / -0.0420 | -0.1296 / -0.0895 | -0.1337 / -0.0853 |
| [S64] at 10k, 8,192 | -0.0456 / -0.0406 | -0.1131 / -0.0775 | -0.1254 / -0.0750 |
| [S64] at 10k, 1,024 | -0.0185 / -0.0158 | -0.0279 / -0.0285 | -0.0322 / -0.0303 |

The full-context GM-MASE / GM-CRPS of the other scored stops of [S64-muP-1.45M]: 20k 0.8776 / 0.6001, 40k 0.8617 / 0.5888, 80k 0.8637 / 0.5916.
