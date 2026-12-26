**80k stop** of `timestral_w32768_d128h4_l3_align_cov_rep0_sphere_mups64_p16_scratch_emaramp_b64_fb64_d2z80k`. [S64-muP-1.45M] = the FLAGS of [S64] with `--width 128 --heads 4` (4 heads of 32) and muP from the base width 64 and 3 layers (`--mup true --mup-base-width 64 --mup-base-layers 3 --mup-init-input 1 --mup-init-output 1`: the hidden rate x 0.5, the attention scale 0.125, the init of no muP). L_rep weight 0, 1,450,315 parameters, 3 encoder and 3 forecaster layers, window 32,768, batch 64, patch 16, forecast blocks of 1 to 64 patches (1,024 values), from scratch, the EMA ramp, the latent sphere, code 4f5f4dc7. The trainer ran on cf-528e GPU 2 (the local copy of GiftEvalPretrain). The head and the scores ran on cf-528f, the head on the local copy (`--data-root /workspace/gift`). 97 configs, GM-MASE / GM-CRPS. Lower is better.

The decodes: the Timestral decode for all runs, with train_head.py and score.py of 4f5f4dc7 (D2Z 15k) for [S64-muP-1.45M], and of f2c21236 for [S128] and [S64].

| Context | [S64-muP-1.45M] at 80k | [S128] (1.45M, 8 heads of 16, no muP) at 80k | [S64] (0.37M, the base width of muP) at 80k |
|---|---|---|---|
| 32,768 | 0.8637 / 0.5916 | 0.8443 / 0.5784 | 0.8909 / 0.6024 |
| 8,192 | 0.8632 / 0.5909 | 0.8409 / 0.5763 | 0.8910 / 0.6014 |
| 1,024 | 0.9154 / 0.6286 | 0.8928 / 0.6135 | 0.9523 / 0.6504 |

[S64-muP-1.45M] minus the reference at the same context. Noise thresholds: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Context | Reference | Score | Ours | Reference value | Diff | Verdict |
|---|---|---|---|---|---|---|
| 32,768 | [S128] at 80k | GM-MASE | 0.8637 | 0.8443 | +0.0194 | worse |
| 32,768 | [S128] at 80k | GM-CRPS | 0.5916 | 0.5784 | +0.0132 | worse |
| 32,768 | [S64] at 80k | GM-MASE | 0.8637 | 0.8909 | -0.0272 | better |
| 32,768 | [S64] at 80k | GM-CRPS | 0.5916 | 0.6024 | -0.0108 | better |
| 8,192 | [S128] at 80k | GM-MASE | 0.8632 | 0.8409 | +0.0223 | worse |
| 8,192 | [S128] at 80k | GM-CRPS | 0.5909 | 0.5763 | +0.0146 | worse |
| 8,192 | [S64] at 80k | GM-MASE | 0.8632 | 0.8910 | -0.0278 | better |
| 8,192 | [S64] at 80k | GM-CRPS | 0.5909 | 0.6014 | -0.0105 | within noise |
| 1,024 | [S128] at 80k | GM-MASE | 0.9154 | 0.8928 | +0.0226 | worse |
| 1,024 | [S128] at 80k | GM-CRPS | 0.6286 | 0.6135 | +0.0151 | worse |
| 1,024 | [S64] at 80k | GM-MASE | 0.9154 | 0.9523 | -0.0369 | better |
| 1,024 | [S64] at 80k | GM-CRPS | 0.6286 | 0.6504 | -0.0218 | better |

The terms (GM-MASE / GM-CRPS):

| Run and context | short | medium | long |
|---|---|---|---|
| [S64-muP-1.45M] at 80k, 32,768 | 0.8667 / 0.6404 | 0.8544 / 0.5412 | 0.8651 / 0.5255 |
| [S64-muP-1.45M] at 80k, 8,192 | 0.8632 / 0.6389 | 0.8554 / 0.5400 | 0.8711 / 0.5269 |
| [S64-muP-1.45M] at 80k, 1,024 | 0.8866 / 0.6554 | 0.9460 / 0.6053 | 0.9631 / 0.5854 |
| [S128] at 80k, 32,768 | 0.8425 / 0.6266 | 0.8362 / 0.5264 | 0.8574 / 0.5155 |
| [S128] at 80k, 8,192 | 0.8381 / 0.6243 | 0.8315 / 0.5231 | 0.8577 / 0.5150 |
| [S128] at 80k, 1,024 | 0.8539 / 0.6397 | 0.9376 / 0.5917 | 0.9554 / 0.5701 |
| [S64] at 80k, 32,768 | 0.8981 / 0.6553 | 0.8762 / 0.5477 | 0.8868 / 0.5314 |
| [S64] at 80k, 8,192 | 0.8920 / 0.6519 | 0.8816 / 0.5478 | 0.8981 / 0.5346 |
| [S64] at 80k, 1,024 | 0.9136 / 0.6745 | 1.0010 / 0.6334 | 1.0100 / 0.6072 |

[S64-muP-1.45M] minus the reference in each term (GM-MASE / GM-CRPS):

| Reference and context | short | medium | long |
|---|---|---|---|
| [S128] at 80k, 32,768 | +0.0242 / +0.0138 | +0.0182 / +0.0148 | +0.0077 / +0.0100 |
| [S128] at 80k, 8,192 | +0.0251 / +0.0146 | +0.0239 / +0.0169 | +0.0134 / +0.0119 |
| [S128] at 80k, 1,024 | +0.0327 / +0.0157 | +0.0084 / +0.0136 | +0.0077 / +0.0153 |
| [S64] at 80k, 32,768 | -0.0314 / -0.0149 | -0.0218 / -0.0065 | -0.0217 / -0.0059 |
| [S64] at 80k, 8,192 | -0.0288 / -0.0130 | -0.0262 / -0.0078 | -0.0270 / -0.0077 |
| [S64] at 80k, 1,024 | -0.0270 / -0.0191 | -0.0550 / -0.0281 | -0.0469 / -0.0218 |

The full-context GM-MASE / GM-CRPS of the other scored stops of [S64-muP-1.45M]: 10k 0.9441 / 0.6381, 20k 0.8776 / 0.6001, 40k 0.8617 / 0.5888.
