**20k stop** of `timestral_w32768_d128h4_l3_align_cov_rep0_sphere_mups64_p16_scratch_emaramp_b64_fb64_d2z80k`. [S64-muP-1.45M] = the FLAGS of [S64] with `--width 128 --heads 4` (4 heads of 32) and muP from the base width 64 and 3 layers (`--mup true --mup-base-width 64 --mup-base-layers 3 --mup-init-input 1 --mup-init-output 1`: the hidden rate x 0.5, the attention scale 0.125, the init of no muP). L_rep weight 0, 1,450,315 parameters, 3 encoder and 3 forecaster layers, window 32,768, batch 64, patch 16, forecast blocks of 1 to 64 patches (1,024 values), from scratch, the EMA ramp, the latent sphere, code 4f5f4dc7. The trainer ran on cf-528e GPU 2 (the local copy of GiftEvalPretrain). The head and the scores ran on cf-528f, the head on the local copy (`--data-root /workspace/gift`). 97 configs, GM-MASE / GM-CRPS. Lower is better.

The decodes: the Timestral decode for all runs, with train_head.py and score.py of 4f5f4dc7 (D2Z 15k) for [S64-muP-1.45M], and of f2c21236 for [S128] and [S64].

| Context | [S64-muP-1.45M] at 20k | [S128] (1.45M, 8 heads of 16, no muP) at 20k | [S64] (0.37M, the base width of muP) at 20k |
|---|---|---|---|
| 32,768 | 0.8776 / 0.6001 | 0.8752 / 0.5851 | 0.9436 / 0.6499 |
| 8,192 | 0.8738 / 0.5956 | 0.8719 / 0.5827 | 0.9359 / 0.6447 |
| 1,024 | 0.9512 / 0.6414 | 0.9346 / 0.6329 | 1.0007 / 0.6850 |

[S64-muP-1.45M] minus the reference at the same context. Noise thresholds: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Context | Reference | Score | Ours | Reference value | Diff | Verdict |
|---|---|---|---|---|---|---|
| 32,768 | [S128] at 20k | GM-MASE | 0.8776 | 0.8752 | +0.0024 | within noise |
| 32,768 | [S128] at 20k | GM-CRPS | 0.6001 | 0.5851 | +0.0150 | worse |
| 32,768 | [S64] at 20k | GM-MASE | 0.8776 | 0.9436 | -0.0660 | better |
| 32,768 | [S64] at 20k | GM-CRPS | 0.6001 | 0.6499 | -0.0498 | better |
| 8,192 | [S128] at 20k | GM-MASE | 0.8738 | 0.8719 | +0.0019 | within noise |
| 8,192 | [S128] at 20k | GM-CRPS | 0.5956 | 0.5827 | +0.0129 | worse |
| 8,192 | [S64] at 20k | GM-MASE | 0.8738 | 0.9359 | -0.0621 | better |
| 8,192 | [S64] at 20k | GM-CRPS | 0.5956 | 0.6447 | -0.0491 | better |
| 1,024 | [S128] at 20k | GM-MASE | 0.9512 | 0.9346 | +0.0166 | within noise |
| 1,024 | [S128] at 20k | GM-CRPS | 0.6414 | 0.6329 | +0.0085 | within noise |
| 1,024 | [S64] at 20k | GM-MASE | 0.9512 | 1.0007 | -0.0495 | better |
| 1,024 | [S64] at 20k | GM-CRPS | 0.6414 | 0.6850 | -0.0436 | better |

The terms (GM-MASE / GM-CRPS):

| Run and context | short | medium | long |
|---|---|---|---|
| [S64-muP-1.45M] at 20k, 32,768 | 0.8992 / 0.6495 | 0.8408 / 0.5473 | 0.8597 / 0.5347 |
| [S64-muP-1.45M] at 20k, 8,192 | 0.8929 / 0.6451 | 0.8370 / 0.5406 | 0.8622 / 0.5323 |
| [S64-muP-1.45M] at 20k, 1,024 | 0.9171 / 0.6631 | 0.9886 / 0.6262 | 1.0074 / 0.6022 |
| [S128] at 20k, 32,768 | 0.8678 / 0.6259 | 0.8796 / 0.5424 | 0.8905 / 0.5290 |
| [S128] at 20k, 8,192 | 0.8647 / 0.6239 | 0.8739 / 0.5383 | 0.8889 / 0.5273 |
| [S128] at 20k, 1,024 | 0.8879 / 0.6437 | 0.9915 / 0.6301 | 1.0075 / 0.6080 |
| [S64] at 20k, 32,768 | 0.9402 / 0.6959 | 0.9341 / 0.5970 | 0.9623 / 0.5914 |
| [S64] at 20k, 8,192 | 0.9313 / 0.6910 | 0.9248 / 0.5903 | 0.9596 / 0.5873 |
| [S64] at 20k, 1,024 | 0.9638 / 0.7123 | 1.0460 / 0.6643 | 1.0563 / 0.6374 |

[S64-muP-1.45M] minus the reference in each term (GM-MASE / GM-CRPS):

| Reference and context | short | medium | long |
|---|---|---|---|
| [S128] at 20k, 32,768 | +0.0314 / +0.0236 | -0.0388 / +0.0049 | -0.0308 / +0.0057 |
| [S128] at 20k, 8,192 | +0.0282 / +0.0212 | -0.0369 / +0.0023 | -0.0267 / +0.0050 |
| [S128] at 20k, 1,024 | +0.0292 / +0.0194 | -0.0029 / -0.0039 | -0.0001 / -0.0058 |
| [S64] at 20k, 32,768 | -0.0410 / -0.0464 | -0.0933 / -0.0497 | -0.1026 / -0.0567 |
| [S64] at 20k, 8,192 | -0.0384 / -0.0459 | -0.0878 / -0.0497 | -0.0974 / -0.0550 |
| [S64] at 20k, 1,024 | -0.0467 / -0.0492 | -0.0574 / -0.0381 | -0.0489 / -0.0352 |

The full-context GM-MASE / GM-CRPS of the other scored stops of [S64-muP-1.45M]: 10k 0.9441 / 0.6381, 40k 0.8617 / 0.5888, 80k 0.8637 / 0.5916.
