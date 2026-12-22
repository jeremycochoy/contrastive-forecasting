**80k stop** of `timestral_w32768_d64h4_l3_align_cov_rep0_sphere_p16_scratch_emaramp_b64_fb64_d2z80k` ([S64] = the recipe of run C at width 64 (4 heads of 16), 3 encoder and 3 forecaster layers: window 32,768, batch 64, patch 16, forecast blocks of 1 to 64 patches (1,024 values), from scratch, the EMA ramp, L_rep weight 0; the latent sphere (the context latents that the forecaster reads and its output f at the norm sqrt(64) = 8, after SIGReg; e and the query tokens not on the sphere); the trainer on elisa GPU 0 to 20k (the Hub stream), then on cf-513ar (a resume from the 20k pair, the local copy); the head and the scores on cf-513au, the head on the local copy of GiftEvalPretrain (`--data-root /workspace/gift`)). 97 configs, GM-MASE / GM-CRPS. Lower is better.

The decodes: the Timestral decode for all runs; [S64] and [S128] with train_head.py and score.py of f2c21236 (D2Z 15k); run C with score.py of e2c14843. n/a: no score of this run at this step yet.

| Context | [S64] at 80k | run C (width 256, 8 heads of 32, 6 + 6 layers, no sphere) at 80k | [S128] at 80k |
|---|---|---|---|
| 32,768 | 0.8909 / 0.6024 | 0.7849 / 0.5464 | 0.8443 / 0.5784 |
| 8,192 | 0.8910 / 0.6014 | 0.7915 / 0.5512 | 0.8409 / 0.5763 |
| 1,024 | 0.9523 / 0.6504 | 0.8540 / 0.5916 | 0.8928 / 0.6135 |

[S64] minus the reference at the same context. Noise thresholds: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Context | Reference | Score | Ours | Reference value | Diff | Verdict |
|---|---|---|---|---|---|---|
| 32,768 | run C at 80k | GM-MASE | 0.8909 | 0.7849 | +0.1060 | worse |
| 32,768 | run C at 80k | GM-CRPS | 0.6024 | 0.5464 | +0.0560 | worse |
| 32,768 | [S128] at 80k | GM-MASE | 0.8909 | 0.8443 | +0.0466 | worse |
| 32,768 | [S128] at 80k | GM-CRPS | 0.6024 | 0.5784 | +0.0240 | worse |
| 8,192 | run C at 80k | GM-MASE | 0.8910 | 0.7915 | +0.0995 | worse |
| 8,192 | run C at 80k | GM-CRPS | 0.6014 | 0.5512 | +0.0502 | worse |
| 8,192 | [S128] at 80k | GM-MASE | 0.8910 | 0.8409 | +0.0501 | worse |
| 8,192 | [S128] at 80k | GM-CRPS | 0.6014 | 0.5763 | +0.0251 | worse |
| 1,024 | run C at 80k | GM-MASE | 0.9523 | 0.8540 | +0.0983 | worse |
| 1,024 | run C at 80k | GM-CRPS | 0.6504 | 0.5916 | +0.0588 | worse |
| 1,024 | [S128] at 80k | GM-MASE | 0.9523 | 0.8928 | +0.0595 | worse |
| 1,024 | [S128] at 80k | GM-CRPS | 0.6504 | 0.6135 | +0.0369 | worse |

The terms (GM-MASE / GM-CRPS):

| Run and context | short | medium | long |
|---|---|---|---|
| [S64] at 80k, 32,768 | 0.8981 / 0.6553 | 0.8762 / 0.5477 | 0.8868 / 0.5314 |
| [S64] at 80k, 8,192 | 0.8920 / 0.6519 | 0.8816 / 0.5478 | 0.8981 / 0.5346 |
| [S64] at 80k, 1,024 | 0.9136 / 0.6745 | 1.0010 / 0.6334 | 1.0100 / 0.6072 |
| run C at 80k, 32,768 | 0.7915 / 0.5944 | 0.7685 / 0.4951 | 0.7846 / 0.4836 |
| run C at 80k, 8,192 | 0.7915 / 0.5943 | 0.7802 / 0.5033 | 0.8027 / 0.4957 |
| run C at 80k, 1,024 | 0.8067 / 0.6079 | 0.9116 / 0.5823 | 0.9291 / 0.5597 |
| [S128] at 80k, 32,768 | 0.8425 / 0.6266 | 0.8362 / 0.5264 | 0.8574 / 0.5155 |
| [S128] at 80k, 8,192 | 0.8381 / 0.6243 | 0.8315 / 0.5231 | 0.8577 / 0.5150 |
| [S128] at 80k, 1,024 | 0.8539 / 0.6397 | 0.9376 / 0.5917 | 0.9554 / 0.5701 |

The full-context GM-MASE / GM-CRPS of the other scored stops of [S64]: 10k 1.0282 / 0.7015, 20k 0.9436 / 0.6499, 40k 0.8899 / 0.6049, 60k 0.8981 / 0.6054.
