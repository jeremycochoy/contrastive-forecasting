**40k stop** of `timestral_w32768_d128h4_l3_align_cov_rep0_sphere_mups64_p16_scratch_emaramp_b64_fb64_d2z80k`. [S64-muP-1.45M] = the FLAGS of [S64] with `--width 128 --heads 4` (4 heads of 32) and muP from the base width 64 and 3 layers (`--mup true --mup-base-width 64 --mup-base-layers 3 --mup-init-input 1 --mup-init-output 1`: the hidden rate x 0.5, the attention scale 0.125, the init of no muP). L_rep weight 0, 1,450,315 parameters, 3 encoder and 3 forecaster layers, window 32,768, batch 64, patch 16, forecast blocks of 1 to 64 patches (1,024 values), from scratch, the EMA ramp, the latent sphere, code 4f5f4dc7. The trainer ran on cf-528e GPU 2 (the local copy of GiftEvalPretrain). The head and the scores ran on cf-528f, the head on the local copy (`--data-root /workspace/gift`). 97 configs, GM-MASE / GM-CRPS. Lower is better.

The decodes: the Timestral decode for all runs, with train_head.py and score.py of 4f5f4dc7 (D2Z 15k) for [S64-muP-1.45M], and of f2c21236 for [S128] and [S64].

| Context | [S64-muP-1.45M] at 40k | [S128] (1.45M, 8 heads of 16, no muP) at 40k | [S64] (0.37M, the base width of muP) at 40k |
|---|---|---|---|
| 32,768 | 0.8617 / 0.5888 | 0.8615 / 0.5809 | 0.8899 / 0.6049 |
| 8,192 | 0.8610 / 0.5878 | 0.8575 / 0.5774 | 0.8888 / 0.6037 |
| 1,024 | 0.9351 / 0.6347 | 0.9025 / 0.6185 | 0.9584 / 0.6574 |

[S64-muP-1.45M] minus the reference at the same context. Noise thresholds: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Context | Reference | Score | Ours | Reference value | Diff | Verdict |
|---|---|---|---|---|---|---|
| 32,768 | [S128] at 40k | GM-MASE | 0.8617 | 0.8615 | +0.0002 | within noise |
| 32,768 | [S128] at 40k | GM-CRPS | 0.5888 | 0.5809 | +0.0079 | within noise |
| 32,768 | [S64] at 40k | GM-MASE | 0.8617 | 0.8899 | -0.0282 | better |
| 32,768 | [S64] at 40k | GM-CRPS | 0.5888 | 0.6049 | -0.0161 | better |
| 8,192 | [S128] at 40k | GM-MASE | 0.8610 | 0.8575 | +0.0035 | within noise |
| 8,192 | [S128] at 40k | GM-CRPS | 0.5878 | 0.5774 | +0.0104 | within noise |
| 8,192 | [S64] at 40k | GM-MASE | 0.8610 | 0.8888 | -0.0278 | better |
| 8,192 | [S64] at 40k | GM-CRPS | 0.5878 | 0.6037 | -0.0159 | better |
| 1,024 | [S128] at 40k | GM-MASE | 0.9351 | 0.9025 | +0.0326 | worse |
| 1,024 | [S128] at 40k | GM-CRPS | 0.6347 | 0.6185 | +0.0162 | worse |
| 1,024 | [S64] at 40k | GM-MASE | 0.9351 | 0.9584 | -0.0233 | better |
| 1,024 | [S64] at 40k | GM-CRPS | 0.6347 | 0.6574 | -0.0227 | better |

The terms (GM-MASE / GM-CRPS):

| Run and context | short | medium | long |
|---|---|---|---|
| [S64-muP-1.45M] at 40k, 32,768 | 0.8833 / 0.6405 | 0.8246 / 0.5325 | 0.8439 / 0.5222 |
| [S64-muP-1.45M] at 40k, 8,192 | 0.8790 / 0.6389 | 0.8253 / 0.5301 | 0.8512 / 0.5240 |
| [S64-muP-1.45M] at 40k, 1,024 | 0.9027 / 0.6560 | 0.9690 / 0.6169 | 0.9896 / 0.5991 |
| [S128] at 40k, 32,768 | 0.8536 / 0.6234 | 0.8626 / 0.5345 | 0.8815 / 0.5247 |
| [S128] at 40k, 8,192 | 0.8501 / 0.6208 | 0.8563 / 0.5292 | 0.8784 / 0.5211 |
| [S128] at 40k, 1,024 | 0.8671 / 0.6370 | 0.9455 / 0.6046 | 0.9567 / 0.5857 |
| [S64] at 40k, 32,768 | 0.9039 / 0.6624 | 0.8650 / 0.5450 | 0.8785 / 0.5291 |
| [S64] at 40k, 8,192 | 0.8972 / 0.6581 | 0.8672 / 0.5453 | 0.8890 / 0.5330 |
| [S64] at 40k, 1,024 | 0.9214 / 0.6796 | 1.0081 / 0.6436 | 1.0100 / 0.6158 |

[S64-muP-1.45M] minus the reference in each term (GM-MASE / GM-CRPS):

| Reference and context | short | medium | long |
|---|---|---|---|
| [S128] at 40k, 32,768 | +0.0297 / +0.0171 | -0.0380 / -0.0020 | -0.0376 / -0.0025 |
| [S128] at 40k, 8,192 | +0.0289 / +0.0181 | -0.0310 / +0.0009 | -0.0272 / +0.0029 |
| [S128] at 40k, 1,024 | +0.0356 / +0.0190 | +0.0235 / +0.0123 | +0.0329 / +0.0134 |
| [S64] at 40k, 32,768 | -0.0206 / -0.0219 | -0.0404 / -0.0125 | -0.0346 / -0.0069 |
| [S64] at 40k, 8,192 | -0.0182 / -0.0192 | -0.0419 / -0.0152 | -0.0378 / -0.0090 |
| [S64] at 40k, 1,024 | -0.0187 / -0.0236 | -0.0391 / -0.0267 | -0.0204 / -0.0167 |

The full-context GM-MASE / GM-CRPS of the other scored stops of [S64-muP-1.45M]: 10k 0.9441 / 0.6381, 20k 0.8776 / 0.6001, 80k 0.8637 / 0.5916.
